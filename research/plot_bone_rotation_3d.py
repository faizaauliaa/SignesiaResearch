import pandas as pd
import matplotlib.pyplot as plt
import os

INPUT_FILE = "research/motion_mapping/a_bone_rotation_3d.csv"
OUTPUT_FILE = "research/motion_mapping/a_bone_rotation_validation.png"

df = pd.read_csv(INPUT_FILE)

bones = {
    "Thumb": "bone_0_1",
    "Index": "bone_0_5",
    "Middle": "bone_0_9",
    "Ring": "bone_0_13",
    "Pinky": "bone_0_17"
}

plt.figure(figsize=(12, 7))

for finger, bone in bones.items():

    qw = df[f"{bone}_qw"]
    qx = df[f"{bone}_qx"]
    qy = df[f"{bone}_qy"]
    qz = df[f"{bone}_qz"]

    rotation_change = (
        abs(qw.diff())
        + abs(qx.diff())
        + abs(qy.diff())
        + abs(qz.diff())
    )

    plt.plot(
        df["frame"],
        rotation_change,
        marker="o",
        markersize=3,
        label=finger
    )

plt.xlabel("Frame")
plt.ylabel("Quaternion Change")
plt.title("3D Bone Rotation Change Over Time")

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

print("3D BONE ROTATION VALIDATION")
print(f"Jumlah frame : {len(df)}")
print(f"Jumlah bone  : {len(bones)}")
print(f"Output       : {OUTPUT_FILE}")