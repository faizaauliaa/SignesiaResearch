
from pathlib import Path
import random
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

# ==========================================
# KONFIGURASI
# ==========================================
SEED = 42
EPOCHS = 100
LEARNING_RATE = 0.001
HIDDEN_CHANNELS = 64
VALIDATION_RATIO = 0.2

DATASET_PATH = Path("research/gcn/upper_body_temporal_dataset.pt")
MODEL_PATH = Path("research/gcn/upper_body_gcn_best.pt")
HISTORY_PATH = Path("research/gcn/upper_body_gcn_history.csv")

random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# MODEL GCN AUTOENCODER
# ==========================================
class UpperBodyGCN(nn.Module):
    def __init__(self, input_channels=8, hidden_channels=64):
        super().__init__()

        self.conv1 = GCNConv(input_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.decoder = nn.Linear(hidden_channels, input_channels)

    def forward(self, x, edge_index):
        h = self.conv1(x, edge_index)
        h = F.relu(h)
        h = self.conv2(h, edge_index)
        h = F.relu(h)
        return self.decoder(h)


def masked_reconstruction_loss(pred, target, valid_mask):
    # Rekonstruksi fitur hanya pada node yang terdeteksi.
    mask = valid_mask.bool()

    if mask.sum() == 0:
        return None

    # Kolom terakhir adalah validitas, bukan target rekonstruksi.
    pred_features = pred[mask, :7]
    target_features = target[mask, :7]

    return F.mse_loss(pred_features, target_features)


def get_valid_mask(data):
    # Mendukung dataset dengan mask eksplisit maupun fitur valid di kolom terakhir.
    if hasattr(data, "valid_mask"):
        return data.valid_mask.reshape(-1).bool()

    return data.x[:, -1] > 0.5


# ==========================================
# MEMUAT DATASET
# ==========================================
def main():
    print("UPPER BODY GCN TRAINING")
    print("=" * 55)
    print(f"Device: {DEVICE}")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATASET_PATH}"
        )

    # Dataset lokal buatan sendiri; gunakan weights_only=False
    # hanya untuk file yang memang kamu buat dan percaya.
    try:
        dataset = torch.load(
            DATASET_PATH,
            map_location="cpu",
            weights_only=False
        )
    except TypeError:
        dataset = torch.load(DATASET_PATH, map_location="cpu")

    if isinstance(dataset, dict):
        for key in ("dataset", "graphs", "data_list"):
            if key in dataset:
                dataset = dataset[key]
                break

    if not isinstance(dataset, (list, tuple)):
        raise TypeError(
            "Format dataset bukan list/tuple graph. "
            f"Tipe yang ditemukan: {type(dataset)}. "
            "Periksa format output upper_body_temporal_dataset.py."
        )

    dataset = list(dataset)

    if len(dataset) < 3:
        raise ValueError("Dataset terlalu sedikit untuk training dan validasi.")

    print(f"Jumlah graph: {len(dataset)}")
    print(f"Tipe graph pertama: {type(dataset[0]).__name__}")

    first = dataset[0]
    if not hasattr(first, "x") or not hasattr(first, "edge_index"):
        raise AttributeError(
            "Graph harus memiliki atribut x dan edge_index."
        )

    print(f"Shape x: {tuple(first.x.shape)}")
    print(f"Shape edge_index: {tuple(first.edge_index.shape)}")

    if first.x.ndim != 2 or first.x.shape[1] != 8:
        raise ValueError(
            f"Diharapkan 8 fitur per node, ditemukan {tuple(first.x.shape)}"
        )

    # Buang graph tanpa node valid.
    dataset = [
        graph for graph in dataset
        if get_valid_mask(graph).any().item()
    ]

    # Split acak untuk tahap pemeriksaan awal.
    # Catatan: window yang berdekatan dapat saling tumpang tindih.
    # Evaluasi ilmiah akhir sebaiknya split berdasarkan video.
    generator = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(len(dataset), generator=generator).tolist()

    n_val = max(1, round(len(indices) * VALIDATION_RATIO))
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]

    train_data = [dataset[i] for i in train_indices]
    val_data = [dataset[i] for i in val_indices]

    print(f"Graph training: {len(train_data)}")
    print(f"Graph validasi: {len(val_data)}")

    model = UpperBodyGCN(
        input_channels=8,
        hidden_channels=HIDDEN_CHANNELS
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    best_val_loss = float("inf")
    best_state = None
    history = []

    # ==========================================
    # TRAINING
    # ==========================================
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []

        random.shuffle(train_data)

        for graph in train_data:
            graph = graph.to(DEVICE)
            valid_mask = get_valid_mask(graph)

            optimizer.zero_grad()

            prediction = model(graph.x, graph.edge_index)
            loss = masked_reconstruction_loss(
                prediction, graph.x, valid_mask
            )

            if loss is None or not torch.isfinite(loss):
                continue

            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []

        with torch.no_grad():
            for graph in val_data:
                graph = graph.to(DEVICE)
                prediction = model(graph.x, graph.edge_index)
                loss = masked_reconstruction_loss(
                    prediction, graph.x, get_valid_mask(graph)
                )

                if loss is not None and torch.isfinite(loss):
                    val_losses.append(loss.item())

        if not train_losses or not val_losses:
            raise RuntimeError(
                "Loss training/validasi kosong. Periksa valid_mask dan dataset."
            )

        train_loss = sum(train_losses) / len(train_losses)
        val_loss = sum(val_losses) / len(val_losses)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"train={train_loss:.6f} | "
                f"val={val_loss:.6f}"
            )

    # ==========================================
    # SIMPAN HASIL
    # ==========================================
    if best_state is None:
        raise RuntimeError("Model terbaik tidak berhasil diperoleh.")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model_state_dict": best_state,
        "input_channels": 8,
        "hidden_channels": HIDDEN_CHANNELS,
        "best_val_loss": best_val_loss,
        "seed": SEED,
    }, MODEL_PATH)

    import csv

    with HISTORY_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["epoch", "train_loss", "val_loss"]
        )
        writer.writeheader()
        writer.writerows(history)

    print("\nTRAINING SELESAI")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Checkpoint: {MODEL_PATH}")
    print(f"Riwayat loss: {HISTORY_PATH}")


if __name__ == "__main__":
    main()
