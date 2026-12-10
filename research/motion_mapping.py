import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

INPUT_FILE = "research/optimized/a_optimized.csv"

# Struktur bone tangan berdasarkan landmark MediaPipe
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20)  # Pinky
]

df = pd.read_csv(INPUT_FILE)

# Gunakan satu tangan terlebih dahulu
df = df[df["hand"] == "Left"].copy()
df = df.sort_values("frame").reset_index(drop=True)

print("MOTION MAPPING")
print(f"Jumlah frame    : {len(df)}")
print("Tangan          : Left")
print("Jumlah landmark : 21")

frames = []

for _, row in df.iterrows():
    landmarks = []

    for i in range(21):
        x = row[f"relative_x_{i}"]
        y = row[f"relative_y_{i}"]

        landmarks.append([x, y])

    frames.append(np.array(landmarks))

all_points = np.concatenate(frames, axis=0)

min_x = all_points[:, 0].min()
max_x = all_points[:, 0].max()
min_y = all_points[:, 1].min()
max_y = all_points[:, 1].max()

margin = 0.05

fig, ax = plt.subplots(figsize=(7, 7))


def update(frame_idx):
    ax.clear()

    points = frames[frame_idx]

    # Gambar bone
    for start, end in HAND_CONNECTIONS:
        ax.plot(
            [points[start, 0], points[end, 0]],
            [points[start, 1], points[end, 1]],
            linewidth=2
        )

    # Gambar landmark
    ax.scatter(
        points[:, 0],
        points[:, 1],
        s=45
    )

    # Nomor landmark
    for i, (x, y) in enumerate(points):
        ax.text(
            x,
            y,
            str(i),
            fontsize=8,
            ha="center",
            va="bottom"
        )

    ax.set_xlim(min_x - margin, max_x + margin)
    ax.set_ylim(max_y + margin, min_y - margin)

    ax.set_title(
        f"Motion Mapping - Frame {df.iloc[frame_idx]['frame']}"
    )

    ax.set_xlabel("Relative X")
    ax.set_ylabel("Relative Y")

    ax.grid(True)
    ax.set_aspect("equal")


animation = FuncAnimation(
    fig,
    update,
    frames=len(frames),
    interval=50,
    repeat=True
)

plt.show()