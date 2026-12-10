import pandas as pd
import numpy as np
import os

INPUT_FILE = "research/optimized/a_optimized.csv"
OUTPUT_FILE = "research/motion_mapping/a_joint_rotation.csv"

HAND = "Left"

df = pd.read_csv(INPUT_FILE)
df = df[df["hand"] == HAND].copy()
df = df.sort_values("frame").reset_index(drop=True)

# Struktur tiga titik untuk setiap sendi jari
joints = {
    "thumb": [
        (0, 1, 2),
        (1, 2, 3),
        (2, 3, 4)
    ],
    "index": [
        (0, 5, 6),
        (5, 6, 7),
        (6, 7, 8)
    ],
    "middle": [
        (0, 9, 10),
        (9, 10, 11),
        (10, 11, 12)
    ],
    "ring": [
        (0, 13, 14),
        (13, 14, 15),
        (14, 15, 16)
    ],
    "pinky": [
        (0, 17, 18),
        (17, 18, 19),
        (18, 19, 20)
    ]
}


def get_landmark(row, index):
    return np.array([
        row[f"relative_x_{index}"],
        row[f"relative_y_{index}"]
    ], dtype=float)


def calculate_angle(a, b, c):
    """
    Menghitung sudut ABC dari tiga titik 2D.
    """
    ba = a - b
    bc = c - b

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    if norm_ba == 0 or norm_bc == 0:
        return np.nan

    cosine = np.dot(ba, bc) / (norm_ba * norm_bc)
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


results = []

for _, row in df.iterrows():

    result = {
        "frame": int(row["frame"])
    }

    for finger, finger_joints in joints.items():

        for joint_number, (a, b, c) in enumerate(
            finger_joints,
            start=1
        ):

            point_a = get_landmark(row, a)
            point_b = get_landmark(row, b)
            point_c = get_landmark(row, c)

            angle = calculate_angle(
                point_a,
                point_b,
                point_c
            )

            result[
                f"{finger}_joint_{joint_number}_angle"
            ] = angle

    results.append(result)


result_df = pd.DataFrame(results)

os.makedirs(
    "research/motion_mapping",
    exist_ok=True
)

result_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("JOINT ROTATION")
print(f"Jumlah frame : {len(result_df)}")
print(f"Jumlah jari  : {len(joints)}")
print(f"Jumlah sudut : {len(result_df.columns) - 1}")
print(f"Output       : {OUTPUT_FILE}")
print()

print(result_df.head())