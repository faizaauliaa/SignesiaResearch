import bpy
import csv
import math
from mathutils import Vector

INPUT_FILE = r"D:\SignesiaResearch\research\motion_mapping\a_3d_representation.csv"

BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20)
]

# Baca data landmark
with open(INPUT_FILE, "r", newline="", encoding="utf-8-sig") as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise ValueError("CSV tidak memiliki data.")

# Hapus objek visualisasi lama dari script ini
for obj in list(bpy.data.objects):
    if obj.name.startswith("SM_Bone_") or obj.name.startswith("SM_Joint_"):
        bpy.data.objects.remove(obj, do_unlink=True)

# Material sederhana
mat_bone = bpy.data.materials.get("SM_Bone_Material")
if mat_bone is None:
    mat_bone = bpy.data.materials.new("SM_Bone_Material")
    mat_bone.diffuse_color = (0.35, 0.75, 1.0, 1.0)

mat_joint = bpy.data.materials.get("SM_Joint_Material")
if mat_joint is None:
    mat_joint = bpy.data.materials.new("SM_Joint_Material")
    mat_joint.diffuse_color = (1.0, 0.55, 0.25, 1.0)

def get_point(row, index):
    x = float(row[f"relative_x_{index}"])
    y = float(row[f"relative_y_{index}"])
    z = float(row[f"relative_z_{index}"])

    # Konversi koordinat MediaPipe ke sumbu Blender
    return Vector((x, z, -y))

def make_material(obj, material):
    obj.data.materials.append(material)

# Buat silinder untuk setiap tulang
bone_objects = []

for a, b in BONES:
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=12,
        radius=0.004,
        depth=1.0,
        location=(0, 0, 0)
    )

    obj = bpy.context.object
    obj.name = f"SM_Bone_{a}_{b}"
    make_material(obj, mat_bone)
    bone_objects.append((obj, a, b))

# Buat bola untuk setiap sendi
joint_objects = []

for i in range(21):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=12,
        ring_count=8,
        radius=0.007,
        location=(0, 0, 0)
    )

    obj = bpy.context.object
    obj.name = f"SM_Joint_{i}"
    make_material(obj, mat_joint)
    joint_objects.append((obj, i))

# Animasikan berdasarkan setiap frame CSV
scene = bpy.context.scene
scene.frame_start = 1
scene.frame_end = len(rows)

for frame_number, row in enumerate(rows, start=1):
    scene.frame_set(frame_number)

    points = [get_point(row, i) for i in range(21)]

    # Posisi dan rotasi setiap tulang
    for obj, a, b in bone_objects:
        start = points[a]
        end = points[b]
        direction = end - start
        length = direction.length

        if length < 1e-8:
            continue

        obj.location = (start + end) / 2
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = direction.to_track_quat("Z", "Y")
        obj.scale = (1.0, 1.0, length)

        obj.keyframe_insert(data_path="location", frame=frame_number)
        obj.keyframe_insert(data_path="rotation_quaternion", frame=frame_number)
        obj.keyframe_insert(data_path="scale", frame=frame_number)

    # Posisi setiap sendi
    for obj, index in joint_objects:
        obj.location = points[index]
        obj.keyframe_insert(data_path="location", frame=frame_number)

# Atur interpolasi supaya gerakan lebih halus
for obj in bpy.data.objects:
    if obj.name.startswith("SM_Bone_") or obj.name.startswith("SM_Joint_"):
        if obj.animation_data and obj.animation_data.action:
            for curve in obj.animation_data.action.fcurves:
                for key in curve.keyframe_points:
                    key.interpolation = "LINEAR"

scene.frame_set(1)

print("VISUALISASI TANGAN 3D")
print("Jumlah frame:", len(rows))
print("Jumlah tulang:", len(BONES))
print("Jumlah sendi:", len(joint_objects))