"""
extract_telemetry_ros.py  -  Camino 2 (FreeMoCap + retargeting en Blender)

USO: abrir retargeting_humanoide.blend (con la animación "Retarget" ya bakeada en
el Armature del humanoide), ir a Scripting > Open > este archivo > Run Script.

Recorre los frames de la animación, lee la rotación local de 4 articulaciones
clave (hombros y codos) y guarda en la carpeta del .blend:
  - joint_telemetry_ros.csv        (tiempo en s y ángulos en radianes)
  - joint_trajectory_ros.json      (formato trajectory_msgs/JointTrajectory)
"""
import bpy
import csv
import json
import math
import os
import re

# ---------------------------------------------------------------- CONFIG
ARMATURE_NAME = "Armature"      # si no existe, usa el armature activo o el primero con acción

# Articulación ROS -> patrones (regex, sin distinguir mayúsculas) del nombre del hueso.
# Se acepta cualquier prefijo (mixamorig:, etc.). Se toma el primer hueso que coincida.
JOINTS = {
    "left_shoulder":  [r"left.?arm$", r"upper.?arm.?l$", r"arm.?l$"],
    "right_shoulder": [r"right.?arm$", r"upper.?arm.?r$", r"arm.?r$"],
    "left_elbow":     [r"left.?fore.?arm$", r"fore.?arm.?l$", r"lower.?arm.?l$"],
    "right_elbow":    [r"right.?fore.?arm$", r"fore.?arm.?r$", r"lower.?arm.?r$"],
}
# Límites mecánicos de ejemplo (rad) para recortar. Ajustar al URDF del humanoide.
LIMIT_RAD = math.pi
# ----------------------------------------------------------------------


def find_armature():
    objs = bpy.data.objects
    if ARMATURE_NAME in objs and objs[ARMATURE_NAME].type == "ARMATURE":
        return objs[ARMATURE_NAME]
    act = bpy.context.view_layer.objects.active
    if act is not None and act.type == "ARMATURE":
        return act
    for o in objs:
        if o.type == "ARMATURE" and o.animation_data and o.animation_data.action:
            return o
    raise RuntimeError("No se encontró un Armature con animación. "
                       "Selecciona el Armature del humanoide y vuelve a ejecutar.")


def find_bone(arm, patterns):
    for pb in arm.pose.bones:
        short = pb.name.split(":")[-1]
        for p in patterns:
            if re.search(p, short, re.IGNORECASE):
                return pb
    return None


def clamp(v):
    return max(-LIMIT_RAD, min(LIMIT_RAD, v))


def main():
    scene = bpy.context.scene
    arm = find_armature()

    if arm.animation_data is None or arm.animation_data.action is None:
        raise RuntimeError(f"'{arm.name}' no tiene acción asignada (¿hiciste Bake Action?).")

    action = arm.animation_data.action
    f0, f1 = (int(round(x)) for x in action.frame_range)
    fps = scene.render.fps / scene.render.fps_base

    bones = {}
    for ros_name, patterns in JOINTS.items():
        pb = find_bone(arm, patterns)
        if pb is None:
            print("Huesos disponibles:", [b.name for b in arm.pose.bones])
            raise RuntimeError(f"No se encontró hueso para '{ros_name}'. "
                               "Edita JOINTS con los nombres de tu Armature.")
        bones[ros_name] = pb
        print(f"{ros_name:15s} -> {pb.name}")

    header = ["frame", "time_s"]
    for j in JOINTS:
        header += [f"{j}_x_rad", f"{j}_y_rad", f"{j}_z_rad", f"{j}_flex_rad"]

    rows = []
    original_frame = scene.frame_current
    for frame in range(f0, f1 + 1):          # un keyframe por frame (animación bakeada)
        scene.frame_set(frame)
        row = [frame, round((frame - f0) / fps, 5)]
        for pb in bones.values():
            q = pb.matrix_basis.to_quaternion()
            e = q.to_euler("XYZ")
            flex = 2.0 * math.acos(max(-1.0, min(1.0, abs(q.w))))   # ángulo total de giro
            row += [round(clamp(e.x), 6), round(clamp(e.y), 6),
                    round(clamp(e.z), 6), round(clamp(flex), 6)]
        rows.append(row)
    scene.frame_set(original_frame)

    folder = os.path.dirname(bpy.data.filepath) or os.path.expanduser("~")
    csv_path = os.path.join(folder, "joint_telemetry_ros.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)

    # JointTrajectory: un punto por frame, posiciones = [x, y, z] de cada articulación
    names, idx = [], []
    for j in JOINTS:
        for axis in ("x", "y", "z"):
            names.append(f"{j}_{axis}")
    traj = {"joint_names": names, "points": []}
    for r in rows:
        pos = []
        for k in range(len(JOINTS)):
            base = 2 + k * 4
            pos += r[base:base + 3]
        sec = int(r[1])
        traj["points"].append({
            "positions": pos,
            "time_from_start": {"sec": sec, "nanosec": int(round((r[1] - sec) * 1e9))},
        })
    json_path = os.path.join(folder, "joint_trajectory_ros.json")
    with open(json_path, "w") as fh:
        json.dump(traj, fh)

    print("=" * 50)
    print(f"Armature: {arm.name} | acción: {action.name} | frames {f0}-{f1} | {fps:.2f} fps")
    print(f"Filas: {len(rows)}  ->  {csv_path}")
    print(f"JSON:  {json_path}")
    print("=" * 50)


main()
