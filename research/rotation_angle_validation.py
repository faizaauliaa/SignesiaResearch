import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

INPUT_FILE = "research/motion_mapping/a_bone_rotation_3d.csv"
OUTPUT_FILE = "research/motion_mapping/a_rotation_angle_validation.png"

df = pd.read_csv(INPUT_FILE)

bones = {
    "Thumb": "bone_0_1",
    "Index": "bone_0_5",
    "Middle": "bone_0_9",
    "Ring": "bone_0_13",
    "Pinky": "bone_0_17"
}


def normalize_quaternion(q):
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q)

    if norm < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0])

    return q / norm


def rotation_difference(q1, q2):
    q1 = normalize_quaternion(q1)
    q2 = normalize_quaternion(q2)

    dot = np.abs(np.dot(q1, q2))

    dot = np.clip(dot, -1.0, 1.0)

    angle = 2.0 * np.arccos(dot)

    return np.degrees(angle)


plt.figure(figsize=(12, 7))

for finger, bone in bones.items():

    angles = [np.nan]

    for i in range(1, len(df)):

        q_previous = [
            df.iloc[i - 1][f"{bone}_qw"],
            df.iloc[i - 1][f"{bone}_qx"],
            df.iloc[i - 1][f"{bone}_qy"],
            df.iloc[i - 1][f"{bone}_qz"]
        ]

        q_current = [
            df.iloc[i][f"{bone}_qw"],
            df.iloc[i][f"{bone}_qx"],
            df.iloc[i][f"{bone}_qy"],
            df.iloc[i][f"{bone}_qz"]
        ]

        angle = rotation_difference(
            q_previous,
            q_current
        )

        angles.append(angle)

    plt.plot(
        df["frame"],
        angles,
        marker="o",
        markersize=3,
        label=finger
    )


plt.xlabel("Frame")
plt.ylabel("Rotation Change (degrees)")
plt.title("3D Bone Rotation Angle Change Over Time")

plt.legend()
plt.grid(True) 
plt.tight_layout()

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

plt.savefig(
    OUTPUT_FILE,
    dpi=200
)

plt.show()

print("3D ROTATION ANGLE VALIDATION")
print(f"Jumlah frame : {len(df)}")
print(f"Jumlah bone  : {len(bones)}")
print(f"Output       : {OUTPUT_FILE}")