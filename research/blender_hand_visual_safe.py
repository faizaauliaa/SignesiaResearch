import bpy
import csv
from mathutils import Vector

INPUT_FILE = r"D:\SignesiaResearch\research\motion_mapping\a_3d_representation.csv"

BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20)
]

# Baca data CSV
with open(INPUT_FILE, "r", newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise ValueError("CSV tidak memiliki data.")

# Hapus visual landmark lama saja.
# Armature yang sudah ada tidak dihapus.
for obj in list(bpy.data.objects):
    if obj.name.startswith(("SM_Bone_", "SM_Joint_")):
        bpy.data.objects.remove(obj, do_unlink=True)


def material(name, color):
    mat = bpy.data.materials.get(name)

    if mat is None:
        mat = bpy.data.materials.new(name)

    mat.diffuse_color = (*color, 1.0)
    return mat


bone_mat = material(
    "SM_Bone_Material",
    (0.30, 0.68, 0.95)
)

joint_mat = material(
    "SM_Joint_Material",
    (1.0, 0.48, 0.40)
)


def point(row, i):
    x = float(row[f"relative_x_{i}"])
    y = float(row[f"relative_y_{i}"])
    z = float(row[f"relative_z_{i}"])

    return Vector((x, z, -y))


def assign(obj, mat):
    obj.data.materials.append(mat)


# Buat tulang visual
bones = []

for a, b in BONES:
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=12,
        radius=0.012,
        depth=1.0,
        location=(0, 0, 0)
    )

    obj = bpy.context.object
    obj.name = f"SM_Bone_{a}_{b}"

    assign(obj, bone_mat)
    bones.append((obj, a, b))


# Buat sendi visual
joints = []

for i in range(21):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=12,
        ring_count=8,
        radius=0.015,
        location=(0, 0, 0)
    )

    obj = bpy.context.object
    obj.name = f"SM_Joint_{i}"

    assign(obj, joint_mat)
    joints.append((obj, i))


# Atur rentang animasi
scene = bpy.context.scene
scene.frame_start = 1
scene.frame_end = len(rows)


# Animasi berdasarkan setiap baris CSV
for frame, row in enumerate(rows, start=1):
    scene.frame_set(frame)

    pts = [point(row, i) for i in range(21)]

    for obj, a, b in bones:
        start = pts[a]
        end = pts[b]
        direction = end - start

        if direction.length < 1e-8:
            continue

        obj.location = (start + end) / 2
        obj.rotation_mode = 'QUATERNION'
        obj.rotation_quaternion = direction.to_track_quat('Z', 'Y')
        obj.scale = (1, 1, direction.length)

        obj.keyframe_insert(
            data_path='location',
            frame=frame
        )
        obj.keyframe_insert(
            data_path='rotation_quaternion',
            frame=frame
        )
        obj.keyframe_insert(
            data_path='scale',
            frame=frame
        )

    for obj, i in joints:
        obj.location = pts[i]

        obj.keyframe_insert(
            data_path='location',
            frame=frame
        )


# Gunakan interpolasi linear agar gerakan mengikuti frame CSV
for obj in bpy.data.objects:
    if (
        obj.name.startswith(("SM_Bone_", "SM_Joint_"))
        and obj.animation_data
        and obj.animation_data.action
    ):
        for fc in obj.animation_data.action.fcurves:
            for key in fc.keyframe_points:
                key.interpolation = 'LINEAR'


scene.frame_set(1)

print(
    "Signesia visual selesai.",
    "Frame:", len(rows),
    "Tulang:", len(BONES),
    "Sendi:", len(joints)
)