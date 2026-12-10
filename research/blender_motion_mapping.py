import bpy
import csv
import math
import os

from mathutils import Vector, Quaternion, Matrix


INPUT_FILE = r"D:\SignesiaResearch\research\motion_mapping\a_3d_representation.csv"

ARMATURE_NAME = "Signesia_Hand_Armature"

BONES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),

    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),

    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),

    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),

    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20)
]


def get_point(row, landmark):
    return Vector((
        float(row[f"relative_x_{landmark}"]),
        float(row[f"relative_z_{landmark}"]),
        -float(row[f"relative_y_{landmark}"])
    ))


def make_quaternion(vector):
    vector = vector.normalized()

    source = Vector((0, 1, 0))

    dot = source.dot(vector)
    dot = max(-1.0, min(1.0, dot))

    if dot > 0.999999:
        return Quaternion((1, 0, 0, 0))

    if dot < -0.999999:
        return Quaternion((0, 0, 0, 1))

    axis = source.cross(vector)
    axis.normalize()

    angle = math.acos(dot)

    return Quaternion(axis, angle)


# Cek file
if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"File tidak ditemukan:\n{INPUT_FILE}"
    )


# Baca CSV
with open(
    INPUT_FILE,
    "r",
    newline="",
    encoding="utf-8"
) as file:

    reader = csv.DictReader(file)
    rows = list(reader)


if len(rows) == 0:
    raise ValueError("CSV tidak memiliki data.")


# Ambil armature
armature = bpy.data.objects.get(ARMATURE_NAME)

if armature is None:
    raise ValueError(
        f"Armature '{ARMATURE_NAME}' tidak ditemukan."
    )


# Aktifkan armature
bpy.context.view_layer.objects.active = armature
armature.select_set(True)


# Pastikan Object Mode
if armature.mode != "OBJECT":
    bpy.ops.object.mode_set(mode="OBJECT")


# Bersihkan animasi sebelumnya
armature.animation_data_clear()


# Tentukan frame awal dan akhir
scene = bpy.context.scene

scene.frame_start = 1
scene.frame_end = len(rows)


# Masuk Pose Mode
bpy.ops.object.mode_set(mode="POSE")


# Simpan panjang bone dari armature awal
rest_lengths = {}

for start, end in BONES:

    bone_name = f"bone_{start}_{end}"

    bone = armature.data.bones.get(bone_name)

    if bone is None:
        continue

    rest_lengths[bone_name] = bone.length


# Proses setiap frame
for frame_index, row in enumerate(rows, start=1):

    scene.frame_set(frame_index)

    for start, end in BONES:

        bone_name = f"bone_{start}_{end}"

        pose_bone = armature.pose.bones.get(bone_name)

        if pose_bone is None:
            continue

        try:
            start_point = get_point(row, start)
            end_point = get_point(row, end)

        except KeyError:
            continue

        vector = end_point - start_point

        length = vector.length

        if length < 0.000001:
            continue

        # Quaternion orientasi bone
        rotation = make_quaternion(vector)

        # Skala panjang bone
        rest_length = rest_lengths[bone_name]

        scale_y = length / rest_length

        # Matrix transform dalam koordinat armature
        translation = Matrix.Translation(start_point)

        rotation_matrix = rotation.to_matrix().to_4x4()

        scale_matrix = Matrix.Diagonal(
            (1.0, scale_y, 1.0, 1.0)
        )

        target_matrix = (
            translation
            @ rotation_matrix
            @ scale_matrix
        )

        pose_bone.matrix = target_matrix

        # Simpan keyframe
        pose_bone.keyframe_insert(
            data_path="location",
            frame=frame_index
        )

        pose_bone.keyframe_insert(
            data_path="rotation_quaternion",
            frame=frame_index
        )

        pose_bone.keyframe_insert(
            data_path="scale",
            frame=frame_index
        )


# Kembali Object Mode
bpy.ops.object.mode_set(mode="OBJECT")


# Atur timeline
scene.frame_start = 1
scene.frame_end = len(rows)
scene.frame_set(1)


print("")
print("SIGNESIA MOTION MAPPING")
print("-----------------------")
print(f"Jumlah frame : {len(rows)}")
print(f"Jumlah bone  : {len(BONES)}")
print(f"Frame start  : {scene.frame_start}")
print(f"Frame end    : {scene.frame_end}")
print("Animasi berhasil dibuat.")
print("")