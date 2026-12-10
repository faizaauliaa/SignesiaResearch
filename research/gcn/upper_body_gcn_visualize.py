from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "research" / "gcn" / "upper_body_temporal_dataset.pt"
CHECKPOINT_PATH = ROOT / "research" / "gcn" / "upper_body_lovo" / "fold_5_best.pt"
OUTPUT_DIR = ROOT / "research" / "gcn" / "upper_body_lovo" / "visualizations"

TEST_VIDEO = "adaptasi"


class UpperBodyGCN(torch.nn.Module):
    def __init__(self, input_channels=8, hidden_channels=64):
        super().__init__()
        self.conv1 = GCNConv(input_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.decoder = torch.nn.Linear(hidden_channels, input_channels)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        return self.decoder(x)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = torch.load(
        DATASET_PATH, map_location="cpu", weights_only=False
    )
    checkpoint = torch.load(
        CHECKPOINT_PATH, map_location="cpu", weights_only=False
    )

    model = UpperBodyGCN(
        input_channels=checkpoint["input_channels"],
        hidden_channels=checkpoint["hidden_channels"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    graphs = sorted(
        [g for g in dataset if str(g.video) == TEST_VIDEO],
        key=lambda g: int(g.start_frame),
    )

    if not graphs:
        raise ValueError(f"Tidak ada graph untuk video {TEST_VIDEO}")

    original_by_frame = {}
    prediction_sum_by_frame = {}
    prediction_count_by_frame = {}

    with torch.no_grad():
        for graph in graphs:
            prediction = model(graph.x, graph.edge_index)
            start = int(graph.start_frame)

            for offset in range(5):
                frame = start + offset
                begin = offset * 75
                end = begin + 75

                x_true = graph.x[begin:end, :7].cpu().numpy()
                x_pred = prediction[begin:end, :7].cpu().numpy()
                valid = graph.valid_mask[begin:end].cpu().numpy().astype(bool)

                if frame not in original_by_frame:
                    original_by_frame[frame] = x_true.copy()
                    prediction_sum_by_frame[frame] = np.zeros_like(x_pred)
                    prediction_count_by_frame[frame] = np.zeros(
                        (75, 1), dtype=np.int32
                    )

                prediction_sum_by_frame[frame][valid] += x_pred[valid]
                prediction_count_by_frame[frame][valid] += 1

    frames = sorted(original_by_frame)
    original = np.stack([original_by_frame[f] for f in frames])
    reconstructed = np.full_like(original, np.nan, dtype=np.float32)

    for i, frame in enumerate(frames):
        sums = prediction_sum_by_frame[frame]
        counts = prediction_count_by_frame[frame]
        mask = counts[:, 0] > 0
        reconstructed[i, mask] = sums[mask] / counts[mask]

        invalid = ~np.isfinite(original[i, :, :3]).all(axis=1)
        original[i, invalid, :3] = np.nan
        reconstructed[i, invalid, :3] = np.nan

    rows = []
    for i, frame in enumerate(frames):
        for coord_idx, coord in enumerate(["x", "y", "z"]):
            valid = (
                np.isfinite(original[i, :, coord_idx])
                & np.isfinite(reconstructed[i, :, coord_idx])
            )

            mae = (
                np.mean(np.abs(
                    original[i, valid, coord_idx]
                    - reconstructed[i, valid, coord_idx]
                ))
                if valid.any()
                else np.nan
            )
            rows.append((frame, coord, mae))

    csv_path = OUTPUT_DIR / f"{TEST_VIDEO}_frame_mae.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        f.write("frame,feature,mae\n")
        for frame, feature, mae in rows:
            f.write(f"{frame},{feature},{mae}\n")

    landmark_slots = {
        "Pose shoulder kiri": 11,
        "Pose shoulder kanan": 12,
        "Pose wrist kiri": 15,
        "Pose wrist kanan": 16,
        "Hand kiri wrist": 33,
        "Hand kanan wrist": 54,
    }

    for coord_idx, coord_name in enumerate(["x", "y", "z"]):
        fig, axes = plt.subplots(
            len(landmark_slots), 1,
            figsize=(12, 14), sharex=True
        )

        for ax, (label, slot) in zip(axes, landmark_slots.items()):
            ax.plot(
                frames, original[:, slot, coord_idx],
                label="Asli", linewidth=1.8
            )
            ax.plot(
                frames, reconstructed[:, slot, coord_idx],
                label="Rekonstruksi GCN",
                linewidth=1.5, linestyle="--"
            )
            ax.set_title(label)
            ax.set_ylabel(coord_name)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right")

        axes[-1].set_xlabel("Frame")
        fig.suptitle(
            f"{TEST_VIDEO}: koordinat asli vs rekonstruksi ({coord_name})",
            fontsize=14
        )
        fig.tight_layout()

        plot_path = OUTPUT_DIR / f"{TEST_VIDEO}_{coord_name}_comparison.png"
        fig.savefig(plot_path, dpi=160, bbox_inches="tight")
        plt.close(fig)

        print("Plot tersimpan:", plot_path)

    print("\nVisualisasi selesai.")
    print("Video:", TEST_VIDEO)
    print("Jumlah frame:", len(frames))
    print("CSV MAE per frame:", csv_path)
    print("Folder output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
