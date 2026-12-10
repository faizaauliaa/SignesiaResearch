from pathlib import Path
import copy
import csv
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


# ============================================================
# KONFIGURASI
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "research" / "gcn" / "upper_body_temporal_dataset.pt"
OUTPUT_DIR = ROOT / "research" / "gcn" / "upper_body_lovo"

EPOCHS = 100
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
SEED = 42

FEATURE_NAMES = ["x", "y", "z", "dx", "dy", "dz", "confidence"]


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================
# MODEL: SAMA DENGAN MODEL TRAINING SEBELUMNYA
# ============================================================

class UpperBodyGCN(torch.nn.Module):
    def __init__(self, input_channels=8, hidden_channels=64):
        super().__init__()

        self.conv1 = GCNConv(input_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.decoder = torch.nn.Linear(hidden_channels, input_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)

        x = self.conv2(x, edge_index)
        x = F.relu(x)

        return self.decoder(x)


# ============================================================
# LOSS DAN EVALUASI
# ============================================================

def graph_loss(model, graph, device):
    graph = graph.to(device)

    prediction = model(graph.x, graph.edge_index)
    valid = graph.valid_mask.bool()

    if not valid.any():
        return None

    # Rekonstruksi fitur 0-6; fitur validitas tidak dijadikan target.
    return F.l1_loss(
        prediction[valid, :7],
        graph.x[valid, :7]
    )


def evaluate(model, graphs, device):
    model.eval()

    absolute_errors = torch.zeros(7, dtype=torch.float64)
    element_counts = torch.zeros(7, dtype=torch.float64)
    graph_losses = []

    with torch.no_grad():
        for graph in graphs:
            graph = graph.to(device)
            prediction = model(graph.x, graph.edge_index)
            valid = graph.valid_mask.bool()

            if not valid.any():
                continue

            difference = (
                prediction[valid, :7] - graph.x[valid, :7]
            ).abs().double()

            absolute_errors += difference.sum(dim=0).cpu()
            element_counts += difference.shape[0]

            graph_losses.append(difference.mean().item())

    mae = absolute_errors / element_counts.clamp_min(1)

    return {
        "mae": mae.tolist(),
        "mean_graph_mae": (
            float(np.mean(graph_losses)) if graph_losses else float("nan")
        ),
        "graphs": len(graph_losses),
    }


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATASET_PATH}"
        )

    dataset = torch.load(
        DATASET_PATH,
        map_location="cpu",
        weights_only=False
    )

    videos = sorted({
        str(graph.video)
        for graph in dataset
        if hasattr(graph, "video")
    })

    if not videos:
        raise ValueError(
            "Metadata video tidak ditemukan pada graph."
        )

    missing = [
        i for i, graph in enumerate(dataset)
        if not hasattr(graph, "video")
    ]

    if missing:
        raise ValueError(
            f"Ada {len(missing)} graph tanpa metadata video."
        )

    print("Video tersedia:", videos)
    print("Jumlah graph:", len(dataset))

    for video in videos:
        count = sum(str(g.video) == video for g in dataset)
        print(f"  {video:12s}: {count} graph")

    return dataset, videos


# ============================================================
# LEAVE-ONE-VIDEO-OUT
# ============================================================

def main():
    set_seed(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nUPPER BODY GCN - LEAVE-ONE-VIDEO-OUT")
    print("=" * 60)
    print("Device:", device)

    dataset, videos = load_dataset()

    if len(videos) < 3:
        raise ValueError(
            "Minimal tiga video diperlukan untuk training, "
            "validasi, dan testing."
        )

    all_results = []

    for fold_index, test_video in enumerate(videos):
        # Pilih video validasi berbeda dari video testing.
        validation_video = videos[(fold_index + 1) % len(videos)]

        train_videos = [
            v for v in videos
            if v not in {test_video, validation_video}
        ]

        train_graphs = [
            g for g in dataset if str(g.video) in train_videos
        ]
        val_graphs = [
            g for g in dataset if str(g.video) == validation_video
        ]
        test_graphs = [
            g for g in dataset if str(g.video) == test_video
        ]

        print("\n" + "=" * 60)
        print(f"FOLD {fold_index + 1}/{len(videos)}")
        print("Training :", train_videos)
        print("Validasi :", validation_video)
        print("Testing  :", test_video)
        print(
            f"Jumlah graph: train={len(train_graphs)}, "
            f"val={len(val_graphs)}, test={len(test_graphs)}"
        )

        # Seed berbeda tetapi dapat direproduksi untuk setiap fold.
        set_seed(SEED + fold_index)

        model = UpperBodyGCN().to(device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY
        )

        best_val_loss = float("inf")
        best_state = None
        best_epoch = 0

        for epoch in range(1, EPOCHS + 1):
            model.train()
            train_losses = []

            # Urutan graph diacak, tetapi pembagian video tetap.
            order = list(range(len(train_graphs)))
            random.shuffle(order)

            for index in order:
                graph = train_graphs[index]
                loss = graph_loss(model, graph, device)

                if loss is None or not torch.isfinite(loss):
                    continue

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_losses.append(loss.item())

            model.eval()
            val_losses = []

            with torch.no_grad():
                for graph in val_graphs:
                    loss = graph_loss(model, graph, device)

                    if loss is not None and torch.isfinite(loss):
                        val_losses.append(loss.item())

            train_loss = (
                float(np.mean(train_losses))
                if train_losses else float("nan")
            )
            val_loss = (
                float(np.mean(val_losses))
                if val_losses else float("inf")
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())

            if epoch == 1 or epoch % 10 == 0:
                print(
                    f"Epoch {epoch:03d}/{EPOCHS} | "
                    f"train={train_loss:.6f} | "
                    f"val={val_loss:.6f}"
                )

        if best_state is None:
            raise RuntimeError(
                f"Fold {fold_index + 1}: model terbaik tidak tersedia."
            )

        model.load_state_dict(best_state)

        # Testing hanya dilakukan setelah pemilihan model selesai.
        test_metrics = evaluate(model, test_graphs, device)

        result = {
            "fold": fold_index + 1,
            "test_video": test_video,
            "validation_video": validation_video,
            "train_videos": ",".join(train_videos),
            "train_graphs": len(train_graphs),
            "validation_graphs": len(val_graphs),
            "test_graphs": test_metrics["graphs"],
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "test_mean_graph_mae": test_metrics["mean_graph_mae"],
        }

        for feature_index, feature_name in enumerate(FEATURE_NAMES):
            result[f"mae_{feature_name}"] = test_metrics["mae"][feature_index]

        all_results.append(result)

        # Simpan checkpoint per fold dengan nama terpisah.
        checkpoint_path = OUTPUT_DIR / f"fold_{fold_index + 1}_best.pt"

        torch.save(
            {
                "model_state_dict": best_state,
                "input_channels": 8,
                "hidden_channels": 64,
                "test_video": test_video,
                "validation_video": validation_video,
                "train_videos": train_videos,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "seed": SEED + fold_index,
            },
            checkpoint_path
        )

        print(f"Best epoch: {best_epoch}")
        print(f"Best validation loss: {best_val_loss:.6f}")
        print(f"Test mean graph MAE: {test_metrics['mean_graph_mae']:.6f}")

        for feature_index, feature_name in enumerate(FEATURE_NAMES):
            print(
                f"Test MAE {feature_name:10s}: "
                f"{test_metrics['mae'][feature_index]:.6f}"
            )

        print("Checkpoint:", checkpoint_path)

    # Simpan hasil seluruh fold.
    results_path = OUTPUT_DIR / "upper_body_lovo_results.csv"

    fieldnames = list(all_results[0].keys())

    with results_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    # Ringkasan rata-rata MAE antarvideo.
    summary_path = OUTPUT_DIR / "upper_body_lovo_summary.csv"

    with summary_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["feature", "mean_test_mae", "std_test_mae"])

        for feature_name in FEATURE_NAMES:
            values = [
                row[f"mae_{feature_name}"]
                for row in all_results
            ]

            writer.writerow([
                feature_name,
                float(np.mean(values)),
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            ])

    print("\n" + "=" * 60)
    print("LEAVE-ONE-VIDEO-OUT SELESAI")
    print("Hasil per fold :", results_path)
    print("Ringkasan      :", summary_path)
    print("Checkpoint     :", OUTPUT_DIR)
    print(
        "\nCatatan: ini menguji rekonstruksi fitur pada video "
        "yang tidak dipakai saat training. MAE rendah saja "
        "belum membuktikan kualitas animasi avatar."
    )


if __name__ == "__main__":
    main()
