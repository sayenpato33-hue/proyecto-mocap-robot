#!/usr/bin/env python3
"""
mocap_producer.py - Productor de captura de movimiento para NOVA-07 (Camino 1).

Camara (OpenCV) -> MediaPipe Pose (33 landmarks 3D) -> conversion de ejes a
Blender -> Filtro One Euro -> cuaterniones por hueso -> paquete UDP JSON no
bloqueante hacia blender_consumer_modal.py.

Teclas (ventana de vista previa):
  c  calibrar pose neutral (el usuario adopta la pose de reposo del avatar)
  j  guardar teleop_joint_state_payload.json con los datos actuales
  q  salir (tambien ESC)

Uso:
  pip install -r requirements.txt
  python mocap_producer.py --host 127.0.0.1 --port 5005 --camera 0
"""
import argparse
import json
import math
import socket
import time

import numpy as np

CONTRACT_VERSION = 1

# --------------------------------------------------------------------------
# Landmarks de MediaPipe Pose (indices oficiales, 33 puntos)
# --------------------------------------------------------------------------
LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer", "left_ear", "right_ear",
    "mouth_left", "mouth_right", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_pinky", "right_pinky", "left_index", "right_index",
    "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
]
NUM_LANDMARKS = 33

# Huesos del contrato: nombre -> (landmark padre, landmark hijo)
BONES = {
    "upper_arm.L": (11, 13), "forearm.L": (13, 15),
    "upper_arm.R": (12, 14), "forearm.R": (14, 16),
    "thigh.L": (23, 25), "shin.L": (25, 27),
    "thigh.R": (24, 26), "shin.R": (26, 28),
}

# Direccion de reposo por defecto (ejes Blender: X izq del personaje, Y atras,
# Z arriba) para una pose en T. Se reemplaza al calibrar con la tecla 'c'.
DEFAULT_REST_DIRS = {
    "upper_arm.L": (1.0, 0.0, 0.0), "forearm.L": (1.0, 0.0, 0.0),
    "upper_arm.R": (-1.0, 0.0, 0.0), "forearm.R": (-1.0, 0.0, 0.0),
    "thigh.L": (0.0, 0.0, -1.0), "shin.L": (0.0, 0.0, -1.0),
    "thigh.R": (0.0, 0.0, -1.0), "shin.R": (0.0, 0.0, -1.0),
}


# --------------------------------------------------------------------------
# Filtro One Euro (Casiez et al., 2012)
# --------------------------------------------------------------------------
class OneEuroFilter:
    """Filtro pasa-bajos adaptativo: y = a*x + (1-a)*y_prev, a = 1/(1+tau/dt),
    tau = 1/(2*pi*fc), fc = fmin + beta*|dx_filtrado|."""

    def __init__(self, min_cutoff=1.0, beta=0.05, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, t, x):
        x = np.asarray(x, dtype=float)
        if self.t_prev is None:
            self.t_prev, self.x_prev, self.dx_prev = t, x, np.zeros_like(x)
            return x
        dt = max(t - self.t_prev, 1e-6)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.t_prev, self.x_prev, self.dx_prev = t, x_hat, dx_hat
        return x_hat


# --------------------------------------------------------------------------
# Matematica: ejes, vectores y cuaterniones
# --------------------------------------------------------------------------
def mediapipe_to_blender(p):
    """MediaPipe (x derecha de la imagen, y abajo, z profundidad) ->
    Blender (X, Y, Z arriba): X=x, Y=z, Z=-y."""
    return np.array([p[0], p[2], -p[1]], dtype=float)


def unit(v, eps=1e-9):
    n = np.linalg.norm(v)
    return v / n if n > eps else None


def quat_from_vectors(r, u):
    """Cuaternion (w, x, y, z) de rotacion minima que lleva el vector unitario
    r al vector unitario u:  q = normalize([1 + r.u, r x u])."""
    d = float(np.dot(r, u))
    if d < -0.999999:  # vectores opuestos: eje perpendicular cualquiera
        axis = np.cross(r, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(r, [0.0, 1.0, 0.0])
        axis = axis / np.linalg.norm(axis)
        return np.array([0.0, *axis])
    c = np.cross(r, u)
    q = np.array([1.0 + d, c[0], c[1], c[2]])
    return q / np.linalg.norm(q)


def angle_between(a, b, c):
    """Angulo en b (radianes) formado por los puntos a-b-c: arccos(u.v/|u||v|)."""
    u, v = a - b, c - b
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return 0.0
    return math.acos(max(-1.0, min(1.0, float(np.dot(u, v) / (nu * nv)))))


def bone_directions(pts):
    """pts: (33,3) en ejes Blender -> dict hueso -> vector unitario."""
    out = {}
    for name, (a, b) in BONES.items():
        u = unit(pts[b] - pts[a])
        if u is not None:
            out[name] = u
    return out


def build_bone_quats(dirs, rest_dirs):
    return {n: quat_from_vectors(np.asarray(rest_dirs[n]), u) for n, u in dirs.items()}


def joint_angles(pts):
    """Angulos articulares en radianes (convencion documentada en spec.md)."""
    def shoulder(side, sh, el):
        u = unit(pts[el] - pts[sh])
        if u is None:
            return 0.0, 0.0
        pitch = math.atan2(-u[1], -u[2])          # adelante/atras
        roll = math.atan2(side * u[0], -u[2])     # abduccion
        return pitch, roll

    lp, lr = shoulder(+1, 11, 13)
    rp, rr = shoulder(-1, 12, 14)
    return {
        "left_shoulder_pitch_joint": lp, "left_shoulder_roll_joint": lr,
        "left_elbow_joint": math.pi - angle_between(pts[11], pts[13], pts[15]),
        "right_shoulder_pitch_joint": rp, "right_shoulder_roll_joint": rr,
        "right_elbow_joint": math.pi - angle_between(pts[12], pts[14], pts[16]),
        "left_knee_joint": math.pi - angle_between(pts[23], pts[25], pts[27]),
        "right_knee_joint": math.pi - angle_between(pts[24], pts[26], pts[28]),
    }


def build_joint_state(angles, t):
    """Payload bajo la convencion sensor_msgs/msg/JointState (radianes)."""
    sec = int(t)
    return {
        "header": {"stamp": {"sec": sec, "nanosec": int((t - sec) * 1e9)},
                   "frame_id": "nova07_base"},
        "name": list(angles.keys()),
        "position": [round(v, 5) for v in angles.values()],
        "velocity": [],
        "effort": [],
    }


# --------------------------------------------------------------------------
# Paquete UDP y envio no bloqueante
# --------------------------------------------------------------------------
def build_packet(frame_id, t, pts, vis, quats, calibrated):
    return {
        "version": CONTRACT_VERSION,
        "frame_id": frame_id,
        "timestamp": round(t, 4),
        "units": "meters",
        "coord_system": "blender_z_up",
        "calibrated": bool(calibrated),
        "landmarks": [
            {"id": i, "name": LANDMARK_NAMES[i],
             "x": round(float(pts[i][0]), 4), "y": round(float(pts[i][1]), 4),
             "z": round(float(pts[i][2]), 4), "visibility": round(float(vis[i]), 3)}
            for i in range(NUM_LANDMARKS)
        ],
        "bones": {n: {"quat_wxyz": [round(float(c), 5) for c in q]} for n, q in quats.items()},
    }


class UdpSender:
    """Socket UDP no bloqueante: si el buffer del SO esta lleno, el paquete se
    descarta (el siguiente frame lo reemplaza) y el bucle de captura no se frena."""

    def __init__(self, host, port):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.sent = 0
        self.dropped = 0

    def send(self, packet):
        data = json.dumps(packet, separators=(",", ":")).encode("utf-8")
        try:
            self.sock.sendto(data, self.addr)
            self.sent += 1
        except (BlockingIOError, InterruptedError, OSError):
            self.dropped += 1

    def close(self):
        self.sock.close()


# --------------------------------------------------------------------------
# Bucle principal
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--min-cutoff", type=float, default=1.0, help="fmin del One Euro (Hz)")
    ap.add_argument("--beta", type=float, default=0.05, help="beta del One Euro")
    ap.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2])
    ap.add_argument("--no-preview", action="store_true", help="sin ventana de video")
    args = ap.parse_args()

    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la camara {args.camera}")

    pose = mp.solutions.pose.Pose(
        static_image_mode=False, model_complexity=args.complexity,
        smooth_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    drawer, styles = mp.solutions.drawing_utils, mp.solutions.drawing_styles

    sender = UdpSender(args.host, args.port)
    filters = [OneEuroFilter(args.min_cutoff, args.beta) for _ in range(NUM_LANDMARKS)]
    rest_dirs = dict(DEFAULT_REST_DIRS)
    calibrated = False
    last_pts, last_t = None, 0.0
    frame_id = 0

    print(f"Enviando UDP a {args.host}:{args.port} | c=calibrar j=JointState q=salir")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.time()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res = pose.process(rgb)

            if res.pose_world_landmarks is not None:
                raw = res.pose_world_landmarks.landmark
                vis = [lm.visibility for lm in raw]
                pts = np.array([filters[i](t, mediapipe_to_blender((lm.x, lm.y, lm.z)))
                                for i, lm in enumerate(raw)])
                last_pts, last_t = pts, t
                dirs = bone_directions(pts)
                quats = build_bone_quats(dirs, rest_dirs)
                sender.send(build_packet(frame_id, t, pts, vis, quats, calibrated))
                frame_id += 1

            if not args.no_preview:
                if res.pose_landmarks is not None:
                    drawer.draw_landmarks(frame, res.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS,
                                          landmark_drawing_spec=styles.get_default_pose_landmarks_style())
                msg = f"ENVIANDO UDP | {NUM_LANDMARKS if res.pose_world_landmarks else 0} puntos | " \
                      f"{'CALIBRADO' if calibrated else 'sin calibrar'} | perdidos {sender.dropped}"
                cv2.putText(frame, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow("NOVA-07 captura", frame)
                key = cv2.waitKey(1) & 0xFF
            else:
                key = 255

            if key in (ord("q"), 27):
                break
            if key == ord("c") and last_pts is not None:
                rest_dirs = {n: u for n, u in bone_directions(last_pts).items()}
                for n, d in DEFAULT_REST_DIRS.items():
                    rest_dirs.setdefault(n, d)
                calibrated = True
                print("Pose neutral calibrada.")
            if key == ord("j") and last_pts is not None:
                payload = build_joint_state(joint_angles(last_pts), last_t)
                with open("teleop_joint_state_payload.json", "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2, ensure_ascii=False)
                print("Guardado teleop_joint_state_payload.json")
    finally:
        cap.release()
        pose.close()
        sender.close()
        cv2.destroyAllWindows()
        print(f"Paquetes enviados: {sender.sent} | descartados: {sender.dropped}")


if __name__ == "__main__":
    main()
