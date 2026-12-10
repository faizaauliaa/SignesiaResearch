
from pathlib import Path
import csv

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

DATASET_PATH = Path("research/gcn/upper_body_temporal_dataset.pt")
MODEL_PATH = Path("research/gcn/upper_body_gcn_best.pt")
OUTPUT_PATH = Path("research/gcn/upper_body_gcn_evaluation.csv")

DEVICE = torch.device("cpu")


class UpperBodyGCN(nn.Module):
    def __init__(self, input_channels=8, hidden_channels=64):
        super().__init__()
        self.conv1 = GCNConv(input_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.decoder = nn.Linear(hidden_channels, input_channels)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        return self.decoder(x)


def get_mask(graph):
    if hasattr(graph, "valid_mask"):
        return graph.valid_mask.reshape(-1).bool()
    return graph.x[:, -1] > 0.5


def main():
    dataset = torch.load(
        DATASET_PATH, map_location="cpu", weights_only=False
    )
    if isinstance(dataset, dict):
        for key in ("dataset", "graphs", "data_list"):
            if key in dataset:
                dataset = dataset[key]
                break

    checkpoint = torch.load(
        MODEL_PATH, map_location=DEVICE, weights_only=False
    )

    model = UpperBodyGCN(
        input_channels=checkpoint["input_channels"],
        hidden_channels=checkpoint["hidden_channels"]
    ).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Fitur yang dievaluasi:
    # 0-2 = koordinat x,y,z
    # 3-5 = delta koordinat dx,dy,dz
    # 6 = confidence
    feature_names = ["x", "y", "z", "dx", "dy", "dz", "confidence"]
    sums = {name: 0.0 for name in feature_names}
    counts = {name: 0 for name in feature_names}
    rows = []

    with torch.no_grad():
        for index, graph in enumerate(dataset):
            graph = graph.to(DEVICE)
            prediction = model(graph.x, graph.edge_index)
            mask = get_mask(graph)

            if not mask.any():
                continue

            target = graph.x[mask, :7]
            pred = prediction[mask, :7]
            errors = (pred - target).abs()

            row = {
                "graph_index": index,
                "video": getattr(graph, "video", "unknown"),
                "start_frame": getattr(graph, "start_frame", ""),
                "end_frame": getattr(graph, "end_frame", ""),
                "valid_nodes": int(mask.sum().item()),
                "mae_all_features": errors.mean().item()
            }

            for i, name in enumerate(feature_names):
                value = errors[:, i].mean().item()
                row[f"mae_{name}"] = value
                sums[name] += errors[:, i].sum().item()
                counts[name] += errors[:, i].numel()

            rows.append(row)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "graph_index", "video", "start_frame", "end_frame",
        "valid_nodes", "mae_all_features"
    ]
    columns += [f"mae_{name}" for name in feature_names]

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print("EVALUASI REKONSTRUKSI SELESAI")
    print("=" * 45)
    for name in feature_names:
        mae = sums[name] / counts[name] if counts[name] else float("nan")
        print(f"MAE {name:10s}: {mae:.6f}")

    print(f"\nJumlah graph dievaluasi: {len(rows)}")
    print(f"CSV hasil: {OUTPUT_PATH}")
    print(
        "\nCATATAN: ini evaluasi rekonstruksi pada seluruh dataset, "
        "bukan evaluasi generalisasi pada video yang belum dilatih."
    )


if __name__ == "__main__":
    main()
