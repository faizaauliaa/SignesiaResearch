
import os
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

INPUT_DIR = "research/spatiotemporal/upper_body_graphs"
OUTPUT_DIR = "research/gcn"
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, "upper_body_temporal_dataset.pt"
)

WINDOW_SIZE = 5
NODES_PER_FRAME = 75
FEATURE_NAMES = [
    "x", "y", "z", "dx", "dy", "dz", "confidence", "valid"
]

print("MEMBANGUN UPPER BODY TEMPORAL DATASET")
print("=" * 60)

os.makedirs(OUTPUT_DIR, exist_ok=True)

node_file = os.path.join(
    INPUT_DIR, "all_upper_body_nodes.csv"
)
edge_file = os.path.join(
    INPUT_DIR, "all_upper_body_edges.csv"
)

nodes = pd.read_csv(node_file)
edges = pd.read_csv(edge_file)

graphs = []

# Proses setiap video secara terpisah.
for video, video_nodes in nodes.groupby("video", sort=False):
    video_edges = edges[edges["video"] == video].copy()

    video_nodes = video_nodes.copy()
    video_nodes["frame"] = video_nodes["frame"].astype(int)
    video_nodes["node"] = video_nodes["node"].astype(int)

    frames = sorted(video_nodes["frame"].unique())

    # Pastikan satu slot untuk setiap node pada setiap frame.
    frame_maps = {}
    for frame in frames:
        frame_data = video_nodes[
            video_nodes["frame"] == frame
        ].sort_values("node")

        if len(frame_data) != NODES_PER_FRAME:
            raise ValueError(
                f"{video}, frame {frame}: "
                f"ada {len(frame_data)} node, "
                f"seharusnya {NODES_PER_FRAME}"
            )

        if frame_data["node"].tolist() != list(
            range(NODES_PER_FRAME)
        ):
            raise ValueError(
                f"Indeks node tidak lengkap pada {video}, frame {frame}"
            )

        frame_maps[frame] = frame_data.set_index("node")

    # Hitung delta posisi dari frame sebelumnya.
    for frame in frames:
        current = frame_maps[frame]
        previous_frame = frame - 1

        dx = np.zeros(NODES_PER_FRAME, dtype=np.float32)
        dy = np.zeros(NODES_PER_FRAME, dtype=np.float32)
        dz = np.zeros(NODES_PER_FRAME, dtype=np.float32)

        if previous_frame in frame_maps:
            previous = frame_maps[previous_frame]

            current_valid = current["valid"].to_numpy() == 1
            previous_valid = previous["valid"].to_numpy() == 1
            both_valid = current_valid & previous_valid

            for node in np.where(both_valid)[0]:
                dx[node] = (
                    current.loc[node, "x"]
                    - previous.loc[node, "x"]
                )
                dy[node] = (
                    current.loc[node, "y"]
                    - previous.loc[node, "y"]
                )
                dz[node] = (
                    current.loc[node, "z"]
                    - previous.loc[node, "z"]
                )

        video_nodes.loc[
            (video_nodes["frame"] == frame), "dx"
        ] = dx
        video_nodes.loc[
            (video_nodes["frame"] == frame), "dy"
        ] = dy
        video_nodes.loc[
            (video_nodes["frame"] == frame), "dz"
        ] = dz

    # Perbarui mapping setelah fitur delta ditambahkan.
    for frame in frames:
        frame_maps[frame] = (
            video_nodes[video_nodes["frame"] == frame]
            .sort_values("node")
            .set_index("node")
        )

    # Hanya window yang frame-nya berurutan yang digunakan.
    for start in range(len(frames) - WINDOW_SIZE + 1):
        window_frames = frames[start:start + WINDOW_SIZE]

        if window_frames != list(
            range(window_frames[0], window_frames[0] + WINDOW_SIZE)
        ):
            continue

        feature_blocks = []
        valid_blocks = []

        for frame in window_frames:
            frame_data = frame_maps[frame]

            feature_blocks.append(
                frame_data[FEATURE_NAMES[:-1]]
                .to_numpy(dtype=np.float32)
            )
            valid_blocks.append(
                frame_data["valid"].to_numpy(dtype=np.float32)
            )

        features = np.concatenate(feature_blocks, axis=0)
        valid_mask = np.concatenate(valid_blocks)

        # Ganti nilai yang tidak tersedia dengan nol.
        # Kolom valid tetap membedakan data hilang dari nilai asli nol.
        features = np.nan_to_num(
            features, nan=0.0, posinf=0.0, neginf=0.0
        )

        x = torch.tensor(features, dtype=torch.float32)
        valid = torch.tensor(valid_mask, dtype=torch.float32)

        # Tambahkan validitas sebagai fitur terakhir.
        x = torch.cat([x, valid.unsqueeze(1)], dim=1)

        # Pemetaan (frame, node) ke indeks lokal graf.
        def local_index(frame, node):
            frame_offset = (
                window_frames.index(int(frame)) * NODES_PER_FRAME
            )
            return frame_offset + int(node)

        edge_pairs = []

        # Spatial edges dari CSV.
        spatial_edges = video_edges[
            video_edges["edge_type"] != "temporal"
        ]

        for _, edge in spatial_edges.iterrows():
            frame = int(edge["frame"])

            if frame not in window_frames:
                continue

            source = int(edge["source"])
            target = int(edge["target"])

            if (
                valid_mask[local_index(frame, source)] == 1
                and valid_mask[local_index(frame, target)] == 1
            ):
                edge_pairs.append([
                    local_index(frame, source),
                    local_index(frame, target)
                ])

        # Temporal edges: node sama pada dua frame berurutan.
        for i in range(WINDOW_SIZE - 1):
            current_frame = window_frames[i]
            next_frame = window_frames[i + 1]

            current_valid = frame_maps[current_frame]["valid"].to_numpy()
            next_valid = frame_maps[next_frame]["valid"].to_numpy()

            for node in range(NODES_PER_FRAME):
                if current_valid[node] != 1 or next_valid[node] != 1:
                    continue

                source = local_index(current_frame, node)
                target = local_index(next_frame, node)

                edge_pairs.append([source, target])
                edge_pairs.append([target, source])

        if edge_pairs:
            edge_index = torch.tensor(
                edge_pairs, dtype=torch.long
            ).t().contiguous()
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)

        data = Data(
            x=x,
            edge_index=edge_index,
            valid_mask=valid
        )

        data.video = str(video)
        data.start_frame = int(window_frames[0])
        data.end_frame = int(window_frames[-1])
        data.num_valid_nodes = int(valid.sum().item())

        graphs.append(data)

    print(
        f"{video:12s} | frame={len(frames):3d} "
        f"| graph sementara={max(0, len(frames) - WINDOW_SIZE + 1):3d}"
    )

torch.save(graphs, OUTPUT_FILE)

print("\nDATASET SELESAI")
print(f"Jumlah graph       : {len(graphs)}")
print(f"Node per graph     : {WINDOW_SIZE * NODES_PER_FRAME}")
print(f"Fitur per node     : {len(FEATURE_NAMES)}")
print(f"Output             : {OUTPUT_FILE}")
