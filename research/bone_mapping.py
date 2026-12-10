import pandas as pd
import numpy as np
import os

INPUT_FILE = "research/optimized/a_optimized.csv"
OUTPUT_FILE = "research/motion_mapping/a_bone_mapping.csv"

HAND = "Left"

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20)
]

df = pd.read_csv(INPUT_FILE)
df = df[df["hand"] == HAND].copy()
df = df.sort_values("frame").reset_index(drop=True)

results = []

for _, row in df.iterrows():
    frame = int(row["frame"])

    landmark = {}

    for i in range(21):
        landmark[i] = np.array([
            row[f"relative_x_{i}"],
            row[f"relative_y_{i}"]
        ])

    result = {
        "frame": frame
    }

    for start, end in connections:
        vector = landmark[end] - landmark[start]

        length = np.linalg.norm(vector)

        angle = np.degrees(
            np.arctan2(vector[1], vector[0])
        )

        result[f"bone_{start}_{end}_length"] = length
        result[f"bone_{start}_{end}_angle"] = angle

    results.append(result)

result_df = pd.DataFrame(results)

os.makedirs("research/motion_mapping", exist_ok=True)
result_df.to_csv(OUTPUT_FILE, index=False)

print("BONE MAPPING")
print(f"Jumlah frame : {len(result_df)}")
print(f"Jumlah bone  : {len(connections)}")
print(f"Output       : {OUTPUT_FILE}")
print()
print(result_df.head())