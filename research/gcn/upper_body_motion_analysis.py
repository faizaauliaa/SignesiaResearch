import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "research" / "gcn" / "upper_body_temporal_dataset.pt"
GCN_DIR = ROOT / "research" / "gcn" / "upper_body_lovo"
GRU_DIR = ROOT / "research" / "gcn" / "upper_body_gcn_gru_lovo"
OUT_DIR = ROOT / "research" / "gcn" / "upper_body_motion_analysis"

N_NODES = 75
WINDOW = 5
HIDDEN = 64
DEVICE = torch.device("cpu")

VIDEO_FOLDS = ["a", "abjad", "acak", "adab", "adaptasi"]

NODE_GROUPS = {
    "Pose": (0, 33),
    "Tangan_kiri": (33, 54),
    "Tangan_kanan": (54, 75),
}


class BaselineGCN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(8, HIDDEN)
        self.conv2 = GCNConv(HIDDEN, HIDDEN)
        self.decoder = torch.nn.Linear(HIDDEN, 8)

    def forward(self, graph):
        x = F.relu(self.conv1(graph.x, graph.edge_index))
        x = F.relu(self.conv2(x, graph.edge_index))
        return self.decoder(x)


class UpperBodyGCNGRU(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gcn1 = GCNConv(8, HIDDEN)
        self.gcn2 = GCNConv(HIDDEN, HIDDEN)
        self.gru = torch.nn.GRU(HIDDEN, HIDDEN, batch_first=True)
        self.decoder = torch.nn.Linear(HIDDEN, 7)

    def forward(self, graph):
        x = graph.x
        edge_index = graph.edge_index
        frames = []

        for i in range(WINDOW):
            start = i * N_NODES
            end = start + N_NODES

            mask = (
                (edge_index[0] >= start)
                & (edge_index[0] < end)
                & (edge_index[1] >= start)
                & (edge_index[1] < end)
            )
            edges = edge_index[:, mask] - start

            frame_x = F.relu(self.gcn1(x[start:end], edges))
            frame_x = F.relu(self.gcn2(frame_x, edges))
            frames.append(frame_x)

        # [5, 75, 64] -> [75, 5, 64]
        sequence = torch.stack(frames).permute(1, 0, 2)
        sequence, _ = self.gru(sequence)
        return self.decoder(sequence).permute(1, 0, 2).reshape(-1, 7)


def load_model(model_class, checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path, map_location=DEVICE, weights_only=False
    )
    model = model_class().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def reconstruct_video(model, dataset, video):
    selected = [g for g in dataset if g.video == video]
    if not selected:
        raise ValueError(f"Graph untuk video {video} tidak ditemukan.")

    n_frames = max(int(g.end_frame) for g in selected) + 1

    pred_sum = torch.zeros(n_frames, N_NODES, 3)
    pred_count = torch.zeros(n_frames, N_NODES)
    true_sum = torch.zeros(n_frames, N_NODES, 3)
    true_count = torch.zeros(n_frames, N_NODES)

    with torch.no_grad():
        for graph in selected:
            pred = model(graph)[:, :3].reshape(WINDOW, N_NODES, 3)
            truth = graph.x[:, :3].reshape(WINDOW, N_NODES, 3)
            valid = graph.valid_mask.reshape(WINDOW, N_NODES) > 0
            first_frame = int(graph.start_frame)

            for offset in range(WINDOW):
                frame = first_frame + offset
                if frame >= n_frames:
                    continue

                mask = valid[offset]
                pred_sum[frame, mask] += pred[offset, mask]
                pred_count[frame, mask] += 1
                true_sum[frame, mask] += truth[offset, mask]
                true_count[frame, mask] += 1

    usable = (pred_count > 0) & (true_count > 0)
    pred_avg = pred_sum / pred_count.clamp_min(1).unsqueeze(-1)
    true_avg = true_sum / true_count.clamp_min(1).unsqueeze(-1)

    return pred_avg, true_avg, usable


def analyze_group(pred, truth, usable, start, end):
    # Restrict metrics to one node group.
    pred = pred[:, start:end]
    truth = truth[:, start:end]
    valid = usable[:, start:end]

    if not valid.any():
        return {
            "valid_frame_nodes": 0,
            "mae_x": float("nan"),
            "mae_y": float("nan"),
            "mae_z": float("nan"),
            "delta_mae_x": float("nan"),
            "delta_mae_y": float("nan"),
            "delta_mae_z": float("nan"),
            "motion_magnitude_mae": float("nan"),
        }

    coordinate_error = (pred - truth).abs()
    coordinate_mae = coordinate_error[valid].mean(dim=0)

    pair_valid = valid[1:] & valid[:-1]
    pred_delta = pred[1:] - pred[:-1]
    true_delta = truth[1:] - truth[:-1]

    if pair_valid.any():
        delta_error = (pred_delta - true_delta).abs()
        delta_mae = delta_error[pair_valid].mean(dim=0)

        # Compare the magnitude of movement, not just signed displacement.
        pred_magnitude = torch.linalg.vector_norm(pred_delta, dim=-1)
        true_magnitude = torch.linalg.vector_norm(true_delta, dim=-1)
        magnitude_error = (pred_magnitude - true_magnitude).abs()
        magnitude_mae = magnitude_error[pair_valid].mean().item()
    else:
        delta_mae = torch.full((3,), float("nan"))
        magnitude_mae = float("nan")

    return {
        "valid_frame_nodes": int(valid.sum()),
        "mae_x": coordinate_mae[0].item(),
        "mae_y": coordinate_mae[1].item(),
        "mae_z": coordinate_mae[2].item(),
        "delta_mae_x": delta_mae[0].item(),
        "delta_mae_y": delta_mae[1].item(),
        "delta_mae_z": delta_mae[2].item(),
        "motion_magnitude_mae": magnitude_mae,
    }


def analyze_motion_magnitude(pred, truth, usable, start, end):
    pred = pred[:, start:end]
    truth = truth[:, start:end]
    valid = usable[:, start:end]

    pair_valid = valid[1:] & valid[:-1]

    pred_delta = pred[1:] - pred[:-1]
    true_delta = truth[1:] - truth[:-1]

    pred_magnitude = torch.linalg.vector_norm(pred_delta, dim=-1)
    true_magnitude = torch.linalg.vector_norm(true_delta, dim=-1)

    if not pair_valid.any():
        return float("nan"), float("nan"), float("nan")

    true_mean = true_magnitude[pair_valid].mean().item()
    pred_mean = pred_magnitude[pair_valid].mean().item()
    magnitude_mae = (
        (pred_magnitude - true_magnitude).abs()[pair_valid].mean().item()
    )

    return true_mean, pred_mean, magnitude_mae

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = torch.load(
        DATA_PATH, map_location="cpu", weights_only=False
    )

    models = [
        ("GCN", BaselineGCN, GCN_DIR),
        ("GCN+GRU", UpperBodyGCNGRU, GRU_DIR),
    ]

    rows = []

    for fold, video in enumerate(VIDEO_FOLDS, start=1):
        print(f"\nFold {fold}/5 | Video uji: {video}")

        for model_name, model_class, model_dir in models:
            checkpoint_path = model_dir / f"fold_{fold}_best.pt"
            model = load_model(model_class, checkpoint_path)
            pred, truth, usable = reconstruct_video(model, dataset, video)

            
            for group_name, (start, end) in NODE_GROUPS.items():
                true_motion, pred_motion, motion_mae = analyze_motion_magnitude(
                    pred, truth, usable, start, end
                )

                print(
                    f"    Gerakan {group_name}: "
                    f"asli={true_motion:.6f} | "
                    f"prediksi={pred_motion:.6f} | "
                    f"selisih={motion_mae:.6f}"
                )


            for group_name, (start, end) in NODE_GROUPS.items():
                metrics = analyze_group(
                    pred, truth, usable, start, end
                )
                row = {
                    "fold": fold,
                    "test_video": video,
                    "model": model_name,
                    "node_group": group_name,
                    **metrics,
                }
                rows.append(row)

                print(
                    f"  {model_name:7s} | {group_name:13s} | "
                    f"XYZ=({metrics['mae_x']:.5f}, "
                    f"{metrics['mae_y']:.5f}, "
                    f"{metrics['mae_z']:.5f}) | "
                    f"motion magnitude MAE="
                    f"{metrics['motion_magnitude_mae']:.5f}"
                )

    detail_path = OUT_DIR / "upper_body_motion_by_fold.csv"
    with detail_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Macro-average: each video/fold contributes equally.
    metric_names = [
        "mae_x", "mae_y", "mae_z",
        "delta_mae_x", "delta_mae_y", "delta_mae_z",
        "motion_magnitude_mae",
    ]
    summary = []

    for model_name, _, _ in models:
        for group_name in NODE_GROUPS:
            subset = [
                r for r in rows
                if r["model"] == model_name
                and r["node_group"] == group_name
            ]
            item = {
                "model": model_name,
                "node_group": group_name,
            }

            for metric in metric_names:
                values = [
                    float(r[metric]) for r in subset
                    if r[metric] is not None
                    and float(r[metric]) == float(r[metric])
                ]
                item[metric] = (
                    sum(values) / len(values) if values else float("nan")
                )
            summary.append(item)

    summary_path = OUT_DIR / "upper_body_motion_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    print("\nANALISIS SELESAI")
    print("Detail  :", detail_path)
    print("Ringkasan:", summary_path)
    print("\nRINGKASAN RATA-RATA")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
