import pandas as pd
import matplotlib.pyplot as plt
import os

INPUT_FILE = "research/motion_mapping/a_joint_rotation_3d.csv"
OUTPUT_FILE = "research/motion_mapping/a_joint_angles_plot.png"

df = pd.read_csv(INPUT_FILE)

fingers = {
    "Thumb": [
        "thumb_joint_1_angle",
        "thumb_joint_2_angle",
        "thumb_joint_3_angle"
    ],
    "Index": [
        "index_joint_1_angle",
        "index_joint_2_angle",
        "index_joint_3_angle"
    ],
    "Middle": [
        "middle_joint_1_angle",
        "middle_joint_2_angle",
        "middle_joint_3_angle"
    ],
    "Ring": [
        "ring_joint_1_angle",
        "ring_joint_2_angle",
        "ring_joint_3_angle"
    ],
    "Pinky": [
        "pinky_joint_1_angle",
        "pinky_joint_2_angle",
        "pinky_joint_3_angle"
    ]
}

os.makedirs(
    "research/motion_mapping",
    exist_ok=True
)

plt.figure(figsize=(12, 7))

for finger, columns in fingers.items():

    mean_angle = df[columns].mean(axis=1)

    plt.plot(
        df["frame"],
        mean_angle,
        marker="o",
        markersize=3,
        label=finger
    )

plt.xlabel("Frame")
plt.ylabel("Mean Joint Angle (degrees)")
plt.title("3D Hand Joint Angle Over Time")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    OUTPUT_FILE,
    dpi=200
)

plt.show()

print("JOINT ANGLE VALIDATION")
print(f"Jumlah frame : {len(df)}")
print(f"Jumlah jari  : {len(fingers)}")
print(f"Output       : {OUTPUT_FILE}")