
import os
import pandas as pd
import numpy as np

INPUT_DIR = "research/batch_test"
POSE_DIR = os.path.join(INPUT_DIR, "pose")
OUTPUT_DIR = "research/spatiotemporal/upper_body_graphs"

VIDEOS = ["a", "abjad", "acak", "adab", "adaptasi"]

# Slot node tetap:
# Pose: 0-32
# Left hand: 33-53
# Right hand: 54-74
POSE_OFFSET = 0
LEFT_HAND_OFFSET = 33
RIGHT_HAND_OFFSET = 54
NODES_PER_FRAME = 75

# Skeleton koneksi Pose MediaPipe.
POSE_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31),
    (27, 31), (24, 26), (26, 28),
    (28, 30), (30, 32), (28, 32)
]

HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20)
]

os.makedirs(OUTPUT_DIR, exist_ok=True)

all_nodes = []
all_edges = []

print("UPPER BODY GRAPH REPRESENTATION")
print("=" * 60)

for video in VIDEOS:
    hand_path = os.path.join(INPUT_DIR, f"{video}.csv")
    pose_path = os.path.join(POSE_DIR, f"{video}_pose.csv")

    if not os.path.exists(hand_path) or not os.path.exists(pose_path):
        print(f"[SKIP] CSV tidak lengkap untuk {video}")
        continue

    hands = pd.read_csv(hand_path)
    poses = pd.read_csv(pose_path)

    video_frames = sorted(
        set(hands["frame"].astype(int))
        | set(poses["frame"].astype(int))
    )

    if not video_frames:
        print(f"[SKIP] Tidak ada frame untuk {video}")
        continue

    # Membuat node untuk setiap slot pada setiap frame.
    node_rows = []

    for frame in video_frames:
        pose_frame = poses[poses["frame"] == frame]
        hand_frame = hands[hands["frame"] == frame]

        pose_map = {
            int(row["landmark"]): row
            for _, row in pose_frame.iterrows()
        }

        hand_maps = {}
        for label in ["Left", "Right"]:
            selected = hand_frame[hand_frame["hand"] == label]
            hand_maps[label] = {
                int(row["landmark"]): row
                for _, row in selected.iterrows()
            }

        # Slot Pose 0-32
        for landmark in range(33):
            row = pose_map.get(landmark)
            valid = row is not None

            node_rows.append({
                "video": video,
                "frame": int(frame),
                "timestamp_ms": int(
                    pose_frame["timestamp_ms"].iloc[0]
                    if not pose_frame.empty
                    else hand_frame["timestamp_ms"].iloc[0]
                ),
                "node": POSE_OFFSET + landmark,
                "node_type": "pose",
                "landmark": landmark,
                "hand": "None",
                "x": float(row["x"]) if valid else np.nan,
                "y": float(row["y"]) if valid else np.nan,
                "z": float(row["z"]) if valid else np.nan,
                "confidence": float(row["visibility"])
                    if valid and pd.notna(row["visibility"]) else 0.0,
                "valid": int(valid)
            })

        # Slot tangan kiri dan kanan, masing-masing 21 node
        for label, offset in [
            ("Left", LEFT_HAND_OFFSET),
            ("Right", RIGHT_HAND_OFFSET)
        ]:
            landmark_map = hand_maps[label]

            for landmark in range(21):
                row = landmark_map.get(landmark)
                valid = row is not None

                node_rows.append({
                    "video": video,
                    "frame": int(frame),
                    "timestamp_ms": int(
                        pose_frame["timestamp_ms"].iloc[0]
                        if not pose_frame.empty
                        else hand_frame["timestamp_ms"].iloc[0]
                    ),
                    "node": offset + landmark,
                    "node_type": "hand",
                    "landmark": landmark,
                    "hand": label,
                    "x": float(row["x"]) if valid else np.nan,
                    "y": float(row["y"]) if valid else np.nan,
                    "z": float(row["z"]) if valid else np.nan,
                    "confidence": 1.0 if valid else 0.0,
                    "valid": int(valid)
                })

    nodes_df = pd.DataFrame(node_rows)

    # Spatial edges: semua koneksi dua arah.
    edge_rows = []

    def add_edge(frame, source, target, edge_type):
        edge_rows.append({
            "video": video,
            "frame": int(frame),
            "source": int(source),
            "target": int(target),
            "edge_type": edge_type
        })
        edge_rows.append({
            "video": video,
            "frame": int(frame),
            "source": int(target),
            "target": int(source),
            "edge_type": edge_type
        })

    for frame in video_frames:
        valid_nodes = set(
            nodes_df[
                (nodes_df["frame"] == frame)
                & (nodes_df["valid"] == 1)
            ]["node"]
        )

        for source, target in POSE_EDGES:
            if source in valid_nodes and target in valid_nodes:
                add_edge(frame, source, target, "spatial_pose")

        for offset in [LEFT_HAND_OFFSET, RIGHT_HAND_OFFSET]:
            for source, target in HAND_EDGES:
                s = offset + source
                t = offset + target
                if s in valid_nodes and t in valid_nodes:
                    add_edge(frame, s, t, "spatial_hand")

        # Hubungkan wrist Pose ke wrist tangan.
        # Pose 15 = left wrist, Pose 16 = right wrist.
        for pose_wrist, hand_offset in [
            (15, LEFT_HAND_OFFSET),
            (16, RIGHT_HAND_OFFSET)
        ]:
            hand_wrist = hand_offset
            if pose_wrist in valid_nodes and hand_wrist in valid_nodes:
                add_edge(frame, pose_wrist, hand_wrist, "body_hand")

    # Temporal edges untuk slot node yang valid pada dua frame berurutan.
    for i in range(len(video_frames) - 1):
        current_frame = video_frames[i]
        next_frame = video_frames[i + 1]

        if next_frame != current_frame + 1:
            continue

        current_valid = nodes_df[
            (nodes_df["frame"] == current_frame)
            & (nodes_df["valid"] == 1)
        ].set_index("node")

        next_valid = nodes_df[
            (nodes_df["frame"] == next_frame)
            & (nodes_df["valid"] == 1)
        ].set_index("node")

        shared_nodes = set(current_valid.index) & set(next_valid.index)

        for node in shared_nodes:
            edge_rows.append({
                "video": video,
                "frame": int(current_frame),
                "next_frame": int(next_frame),
                "source": int(node),
                "target": int(node),
                "edge_type": "temporal"
            })
            edge_rows.append({
                "video": video,
                "frame": int(next_frame),
                "next_frame": int(current_frame),
                "source": int(node),
                "target": int(node),
                "edge_type": "temporal"
            })

    edges_df = pd.DataFrame(edge_rows)

    nodes_path = os.path.join(
        OUTPUT_DIR, f"{video}_upper_body_nodes.csv"
    )
    edges_path = os.path.join(
        OUTPUT_DIR, f"{video}_upper_body_edges.csv"
    )

    nodes_df.to_csv(nodes_path, index=False)
    edges_df.to_csv(edges_path, index=False)

    all_nodes.append(nodes_df)
    all_edges.append(edges_df)

    print(f"\nVideo: {video}")
    print(f"Frame: {len(video_frames)}")
    print(f"Node slots: {len(nodes_df)}")
    print(f"Node valid: {int(nodes_df['valid'].sum())}")
    print(f"Edges: {len(edges_df)}")

if all_nodes:
    pd.concat(all_nodes, ignore_index=True).to_csv(
        os.path.join(OUTPUT_DIR, "all_upper_body_nodes.csv"),
        index=False
    )
    pd.concat(all_edges, ignore_index=True).to_csv(
        os.path.join(OUTPUT_DIR, "all_upper_body_edges.csv"),
        index=False
    )

    print("\nSemua graf upper body berhasil disimpan.")
else:
    print("\nTidak ada graf yang dibuat. Periksa file input.")
