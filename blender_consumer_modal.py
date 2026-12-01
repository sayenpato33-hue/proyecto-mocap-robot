"""
blender_consumer_modal.py - Consumidor UDP para NOVA-07 (Camino 1).

Operator Modal de Blender (bpy) que recibe los paquetes JSON de
mocap_producer.py en segundo plano (socket UDP no bloqueante + temporizador),
sin congelar la interfaz, y aplica rotaciones a pose.bones.

Uso: Blender -> Scripting -> abrir este archivo -> Run Script.
     Detener: ESC o clic derecho en el viewport 3D.
Antes de ejecutar, revisar ARMATURE_NAME y BONE_MAP.
"""
import json
import socket

import bpy
from mathutils import Matrix, Quaternion, Vector

# ------------------------------ Configuracion ------------------------------
HOST = "127.0.0.1"
PORT = 5005
ARMATURE_NAME = "NOVA07_Rig"
TIMER_SECONDS = 1.0 / 60.0
SUPPORTED_VERSION = 1

# Nombre del hueso en el contrato -> nombre del hueso en la Armature de NOVA-07.
# Ajustar los valores de la derecha a los nombres reales del rig.
BONE_MAP = {
    "upper_arm.L": "upper_arm.L", "forearm.L": "forearm.L",
    "upper_arm.R": "upper_arm.R", "forearm.R": "forearm.R",
    "thigh.L": "thigh.L", "shin.L": "shin.L",
    "thigh.R": "thigh.R", "shin.R": "shin.R",
}
# ---------------------------------------------------------------------------


def parse_packet(data):
    """bytes -> dict validado, o None si el paquete no cumple el contrato."""
    try:
        pkt = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(pkt, dict) or pkt.get("version") != SUPPORTED_VERSION:
        return None
    if not isinstance(pkt.get("bones"), dict):
        return None
    return pkt


def order_by_depth_contract(arm, targets):
    """Nombres del contrato ordenados para procesar siempre el padre antes que el hijo."""
    def depth(contract):
        d, pb = 0, arm.pose.bones[targets[contract]].parent
        while pb is not None:
            d, pb = d + 1, pb.parent
        return d
    return sorted(targets, key=depth)


def apply_bones(arm, bones):
    """Aplica a cada pose.bone la rotacion que orienta el hueso segun el
    cuaternion recibido: direccion = q * direccion_de_reposo (espacio mundo)."""
    m_world = arm.matrix_world.to_3x3()
    m_world_inv = m_world.inverted()
    targets = {c: r for c, r in BONE_MAP.items() if c in bones and r in arm.pose.bones}
    posed = {}  # matriz posada (espacio armature) de huesos ya calculados

    for contract in order_by_depth_contract(arm, targets):
        q_list = bones[contract].get("quat_wxyz")
        if not q_list or len(q_list) != 4:
            continue
        q = Quaternion(q_list)
        if q.magnitude < 1e-6:
            continue
        q.normalize()

        pb = arm.pose.bones[targets[contract]]
        rest = pb.bone.matrix_local
        rest_dir = (pb.bone.tail_local - pb.bone.head_local).normalized()  # espacio armature

        d_world = q @ (m_world @ rest_dir)
        d_arm = (m_world_inv @ d_world).normalized()

        if pb.parent is not None:
            parent_posed = posed.get(pb.parent.name, pb.parent.matrix)
            frame = parent_posed @ (pb.parent.bone.matrix_local.inverted() @ rest)
        else:
            frame = rest

        d_local = (frame.to_3x3().inverted() @ d_arm).normalized()
        rot = Vector((0.0, 1.0, 0.0)).rotation_difference(d_local)

        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = rot
        posed[pb.name] = frame @ rot.to_matrix().to_4x4()


class NOVA07_OT_mocap_receiver(bpy.types.Operator):
    bl_idname = "wm.nova07_mocap_receiver"
    bl_label = "NOVA-07 receptor de captura (UDP)"

    _timer = None
    _sock = None
    _last_frame = -1

    def _open_socket(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((HOST, PORT))
        s.setblocking(False)
        return s

    def _latest_packet(self):
        """Vacia el buffer del socket y devuelve solo el paquete mas reciente."""
        latest = None
        while True:
            try:
                data, _ = self._sock.recvfrom(65535)
            except (BlockingIOError, InterruptedError):
                break
            except OSError:
                break
            pkt = parse_packet(data)
            if pkt is not None:
                latest = pkt
        return latest

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"}:
            self.cancel(context)
            return {"CANCELLED"}
        if event.type == "TIMER":
            pkt = self._latest_packet()
            if pkt is not None and pkt.get("frame_id", 0) != self._last_frame:
                self._last_frame = pkt.get("frame_id", 0)
                arm = bpy.data.objects.get(ARMATURE_NAME)
                if arm is not None and arm.type == "ARMATURE":
                    apply_bones(arm, pkt["bones"])
        return {"PASS_THROUGH"}

    def execute(self, context):
        arm = bpy.data.objects.get(ARMATURE_NAME)
        if arm is None or arm.type != "ARMATURE":
            self.report({"ERROR"}, f"No existe la Armature '{ARMATURE_NAME}'")
            return {"CANCELLED"}
        missing = [r for r in BONE_MAP.values() if r not in arm.pose.bones]
        if missing:
            self.report({"WARNING"}, f"Huesos no encontrados (se omiten): {missing}")
        try:
            self._sock = self._open_socket()
        except OSError as exc:
            self.report({"ERROR"}, f"No se pudo abrir UDP {HOST}:{PORT}: {exc}")
            return {"CANCELLED"}
        wm = context.window_manager
        self._timer = wm.event_timer_add(TIMER_SECONDS, window=context.window)
        wm.modal_handler_add(self)
        self.report({"INFO"}, f"Escuchando UDP {HOST}:{PORT} (ESC para detener)")
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if self._sock is not None:
            self._sock.close()
            self._sock = None


def register():
    try:
        bpy.utils.unregister_class(NOVA07_OT_mocap_receiver)
    except RuntimeError:
        pass
    bpy.utils.register_class(NOVA07_OT_mocap_receiver)


def unregister():
    bpy.utils.unregister_class(NOVA07_OT_mocap_receiver)


if __name__ == "__main__":
    register()
    bpy.ops.wm.nova07_mocap_receiver("INVOKE_DEFAULT")
