import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "research" / "gcn" / "upper_body_temporal_dataset.pt"
GCN_DIR = ROOT / "research" / "gcn" / "upper_body_lovo"
GRU_DIR = ROOT / "research" / "gcn" / "upper_body_gcn_gru_lovo"
OUT_DIR = ROOT / "research" / "gcn" / "upper_body_model_comparison"

N_NODES = 75
WINDOW = 5
HIDDEN = 64
DEVICE = torch.device("cpu")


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
        self.gru = torch.nn.GRU(
            input_size=HIDDEN,
            hidden_size=HIDDEN,
            batch_first=True,
        )
        self.decoder = torch.nn.Linear(HIDDEN, 7)

    def forward(self, graph):
        x = graph.x
        edge_index = graph.edge_index
        encoded_frames = []

        for frame_idx in range(WINDOW):
            start = frame_idx * N_NODES
            end = start + N_NODES

            mask = (
                (edge_index[0] >= start)
                & (edge_index[0] < end)
                & (edge_index[1] >= start)
                & (edge_index[1] < end)
            )
            local_edges = edge_index[:, mask] - start

            frame_x = x[start:end]
            frame_x = F.relu(self.gcn1(frame_x, local_edges))
            frame_x = F.relu(self.gcn2(frame_x, local_edges))
            encoded_frames.append(frame_x)

        # [5, 75, 64] -> [75, 5, 64]
        sequence = torch.stack(encoded_frames, dim=0)
        sequence = sequence.permute(1, 0, 2)

        sequence, _ = self.gru(sequence)
        return self.decoder(sequence).permute(1, 0, 2).reshape(-1, 7)


def load_model(model_class, checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )
    model = model_class().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def get_prediction(model, graph, is_gru):
    with torch.no_grad():
        prediction = model(graph)

    # GCN baseline output: x, y, z, dx, dy, dz, confidence, valid
    # GCN+GRU output:      x, y, z, dx, dy, dz, confidence
    return prediction[:, :3].reshape(WINDOW, N_NODES, 3)


def evaluate_video(model, graphs, video, is_gru):
    selected = [
        g for g in graphs
        if g.video == video
    ]
    if not selected:
        raise ValueError(f"Tidak ada graph untuk video {video}")

    n_frames = max(int(g.end_frame) for g in selected) + 1

    pred_sum = torch.zeros(n_frames, N_NODES, 3)
    pred_count = torch.zeros(n_frames, N_NODES, 1)
    true_sum = torch.zeros(n_frames, N_NODES, 3)
    true_count = torch.zeros(n_frames, N_NODES, 1)

    for graph in selected:
        pred = get_prediction(model, graph, is_gru)
        true = graph.x[:, :3].reshape(WINDOW, N_NODES, 3)
        valid = graph.valid_mask.reshape(WINDOW, N_NODES) > 0

        start_frame = int(graph.start_frame)

        for offset in range(WINDOW):
            frame_idx = start_frame + offset
            if frame_idx >= n_frames:
                continue

            frame_valid = valid[offset]
            pred_sum[frame_idx, frame_valid] += pred[offset, frame_valid]
            pred_count[frame_idx, frame_valid] += 1

            true_sum[frame_idx, frame_valid] += true[offset, frame_valid]
            true_count[frame_idx, frame_valid] += 1

    usable = (pred_count[..., 0] > 0) & (true_count[..., 0] > 0)

    pred_avg = pred_sum / pred_count.clamp_min(1)
    true_avg = true_sum / true_count.clamp_min(1)

    coordinate_mae = (
        (pred_avg - true_avg).abs()[usable].mean(dim=0)
    )

    # Bandingkan perubahan koordinat antarframe untuk node yang valid
    # pada kedua frame berturut-turut.
    pair_valid = usable[1:] & usable[:-1]

    if pair_valid.any():
        pred_delta = pred_avg[1:] - pred_avg[:-1]
        true_delta = true_avg[1:] - true_avg[:-1]
        delta_mae = (
            (pred_delta - true_delta).abs()[pair_valid].mean(dim=0)
        )
    else:
        delta_mae = torch.full((3,), float("nan"))

    return coordinate_mae.tolist(), delta_mae.tolist(), int(usable.sum())


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = torch.load(
        DATA_PATH,
        map_location="cpu",
        weights_only=False,
    )

    # Urutan fold harus sama dengan urutan eksperimen LOVO.
    fold_videos = ["a", "abjad", "acak", "adab", "adaptasi"]
    rows = []

    for fold, video in enumerate(fold_videos, start=1):
        print(f"\nFold {fold}/5 | Video uji: {video}")

        for model_name, model_class, model_dir, is_gru in [
            ("GCN", BaselineGCN, GCN_DIR, False),
            ("GCN+GRU", UpperBodyGCNGRU, GRU_DIR, True),
        ]:
            checkpoint_path = model_dir / f"fold_{fold}_best.pt"
            model = load_model(model_class, checkpoint_path)

            coord, delta, valid_frame_nodes = evaluate_video(
                model, dataset, video, is_gru
            )

            row = {
                "fold": fold,
                "test_video": video,
                "model": model_name,
                "mae_x": coord[0],
                "mae_y": coord[1],
                "mae_z": coord[2],
                "delta_mae_x": delta[0],
                "delta_mae_y": delta[1],
                "delta_mae_z": delta[2],
                "valid_frame_nodes": valid_frame_nodes,
            }
            rows.append(row)

            print(
                f"  {model_name:7s} | "
                f"MAE XYZ=({coord[0]:.6f}, {coord[1]:.6f}, {coord[2]:.6f}) | "
                f"Delta MAE=({delta[0]:.6f}, {delta[1]:.6f}, {delta[2]:.6f})"
            )

    result_path = OUT_DIR / "upper_body_model_comparison.csv"
    with result_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary_path = OUT_DIR / "upper_body_model_comparison_summary.csv"
    summary = []

    for model_name in ["GCN", "GCN+GRU"]:
        model_rows = [r for r in rows if r["model"] == model_name]
        metrics = [
            "mae_x", "mae_y", "mae_z",
            "delta_mae_x", "delta_mae_y", "delta_mae_z",
        ]
        item = {"model": model_name}
        for metric in metrics:
            values = [float(r[metric]) for r in model_rows]
            values = [v for v in values if v == v]
            item[metric] = sum(values) / len(values) if values else float("nan")
        summary.append(item)

    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    print("\nEVALUASI SELESAI")
    print("Hasil per fold :", result_path)
    print("Ringkasan      :", summary_path)
    print("\nRingkasan rata-rata:")
    for item in summary:
        print(item)


if __name__ == "__main__":
    main()

