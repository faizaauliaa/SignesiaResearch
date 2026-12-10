import pandas as pd
import numpy as np
import os

INPUT_FILE = "research/batch_test/a.csv"
OUTPUT_FILE = "research/motion_mapping/a_3d_representation.csv"

HAND = "Left"

df = pd.read_csv(INPUT_FILE)

df = df[df["hand"] == HAND].copy()
df = df.sort_values(["frame", "landmark"]).reset_index(drop=True)

results = []

for frame in sorted(df["frame"].unique()):

    frame_data = df[df["frame"] == frame]

    if len(frame_data) != 21:
        continue

    wrist = frame_data[
        frame_data["landmark"] == 0
    ].iloc[0]

    wrist_x = wrist["x"]
    wrist_y = wrist["y"]
    wrist_z = wrist["z"]

    result = {
        "frame": int(frame),
        "timestamp_ms": int(wrist["timestamp_ms"])
    }

    for _, row in frame_data.iterrows():

        landmark = int(row["landmark"])

        result[f"relative_x_{landmark}"] = (
            row["x"] - wrist_x
        )

        result[f"relative_y_{landmark}"] = (
            row["y"] - wrist_y
        )

        result[f"relative_z_{landmark}"] = (
            row["z"] - wrist_z
        )

    results.append(result)


result_df = pd.DataFrame(results)

# Inisialisasi delta sebagai NaN
for i in range(21):

    result_df[f"delta_x_{i}"] = np.nan
    result_df[f"delta_y_{i}"] = np.nan
    result_df[f"delta_z_{i}"] = np.nan


# Hitung delta hanya jika frame berurutan
for current in range(1, len(result_df)):

    previous_frame = result_df.loc[current - 1, "frame"]
    current_frame = result_df.loc[current, "frame"]

    if current_frame - previous_frame != 1:
        continue

    for i in range(21):

        result_df.loc[current, f"delta_x_{i}"] = (
            result_df.loc[current, f"relative_x_{i}"]
            - result_df.loc[current - 1, f"relative_x_{i}"]
        )

        result_df.loc[current, f"delta_y_{i}"] = (
            result_df.loc[current, f"relative_y_{i}"]
            - result_df.loc[current - 1, f"relative_y_{i}"]
        )

        result_df.loc[current, f"delta_z_{i}"] = (
            result_df.loc[current, f"relative_z_{i}"]
            - result_df.loc[current - 1, f"relative_z_{i}"]
        )


os.makedirs(
    "research/motion_mapping",
    exist_ok=True
)

result_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("3D SPATIAL REPRESENTATION")
print(f"Jumlah frame    : {len(result_df)}")
print(f"Jumlah landmark : 21")
print("Dimensi posisi  : X, Y, Z")
print("Dimensi gerakan : delta X, delta Y, delta Z")

print()
print("Frame yang tersedia:")
print(result_df["frame"].tolist())

print()
print("Frame gap:")

frames = result_df["frame"].tolist()

for i in range(1, len(frames)):

    gap = frames[i] - frames[i - 1]

    if gap > 1:
        print(
            f"Frame {frames[i - 1]} -> {frames[i]} "
            f"(gap {gap})"
        )

print()
print(f"Jumlah fitur    : {len(result_df.columns)}")
print(f"Output          : {OUTPUT_FILE}")