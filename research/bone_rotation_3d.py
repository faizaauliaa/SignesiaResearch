import pandas as pd
import numpy as np
import os

INPUT_FILE = "research/motion_mapping/a_3d_representation.csv"
OUTPUT_FILE = "research/motion_mapping/a_bone_rotation_3d.csv"

HAND = "Left"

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
    return np.array([
        row[f"relative_x_{landmark}"],
        row[f"relative_y_{landmark}"],
        row[f"relative_z_{landmark}"]
    ], dtype=float)


def vector_to_quaternion(vector):
    """
    Menghitung quaternion yang memutar sumbu +Y
    agar mengarah ke vector bone.

    Output:
    [w, x, y, z]
    """

    vector = np.asarray(vector, dtype=float)

    norm = np.linalg.norm(vector)

    if norm < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0])

    vector = vector / norm

    source = np.array([0.0, 1.0, 0.0])

    dot = np.dot(source, vector)

    if dot > 1.0 - 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0])

    if dot < -1.0 + 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0])

    axis = np.cross(source, vector)

    w = 1.0 + dot

    quaternion = np.array([
        w,
        axis[0],
        axis[1],
        axis[2]
    ])

    quaternion /= np.linalg.norm(quaternion)

    return quaternion


df = pd.read_csv(INPUT_FILE)

df = df.sort_values(["frame"]).reset_index(drop=True)

results = []

for _, row in df.iterrows():

    frame = int(row["frame"])
    timestamp = int(row["timestamp_ms"])

    output = {
        "frame": frame,
        "timestamp_ms": timestamp
    }

    valid_frame = True

    for start, end in BONES:

        try:
            start_point = get_point(row, start)
            end_point = get_point(row, end)

            if (
                np.isnan(start_point).any()
                or np.isnan(end_point).any()
            ):
                valid_frame = False
                break

            bone_vector = end_point - start_point

            bone_length = np.linalg.norm(bone_vector)

            quaternion = vector_to_quaternion(bone_vector)

            bone_name = f"bone_{start}_{end}"

            output[f"{bone_name}_length"] = bone_length

            output[f"{bone_name}_dir_x"] = bone_vector[0]
            output[f"{bone_name}_dir_y"] = bone_vector[1]
            output[f"{bone_name}_dir_z"] = bone_vector[2]

            output[f"{bone_name}_qw"] = quaternion[0]
            output[f"{bone_name}_qx"] = quaternion[1]
            output[f"{bone_name}_qy"] = quaternion[2]
            output[f"{bone_name}_qz"] = quaternion[3]

        except KeyError:
            valid_frame = False
            break

    if valid_frame:
        results.append(output)


result_df = pd.DataFrame(results)

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

result_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("3D BONE ROTATION")
print(f"Jumlah frame : {len(result_df)}")
print(f"Jumlah bone  : {len(BONES)}")
print(f"Jumlah kolom : {len(result_df.columns)}")
print(f"Output       : {OUTPUT_FILE}")

print("\nContoh hasil:")
print(result_df.iloc[:, :16].head())