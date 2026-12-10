
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

from torch_geometric.nn import GCNConv


ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    ROOT / "research" / "gcn" / "upper_body_temporal_dataset.pt"
)

GCN_PATH = (
    ROOT / "research" / "gcn" / "upper_body_lovo" / "fold_5_best.pt"
)

GRU_PATH = (
    ROOT / "research" / "gcn" / "upper_body_gcn_gru_lovo"
    / "fold_5_best.pt"
)

OUTPUT_DIR = (
    ROOT / "research" / "gcn" / "upper_body_model_comparison"
    / "visualizations"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_VIDEO = "adaptasi"

N_NODES = 75
WINDOW_SIZE = 5
N_FEATURES = 8

DEVICE = torch.device("cpu")

class BaselineGCN(torch.nn.Module):

    def __init__(self, input_channels=8, hidden_channels=64):
        super().__init__()

        self.conv1 = GCNConv(input_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)

        self.decoder = torch.nn.Linear(hidden_channels, 8)

    def forward(self, x, edge_index):

        x = torch.relu(self.conv1(x, edge_index))
        x = torch.relu(self.conv2(x, edge_index))

        return self.decoder(x)

class GCNGRU(torch.nn.Module):

    def __init__(self, input_channels=8, hidden_channels=64):
        super().__init__()

        self.gcn1 = GCNConv(input_channels, hidden_channels)
        self.gcn2 = GCNConv(hidden_channels, hidden_channels)

        self.gru = torch.nn.GRU(
            input_size=hidden_channels,
            hidden_size=hidden_channels,
            batch_first=True,
        )

        self.decoder = torch.nn.Linear(hidden_channels, 7)

    def forward(self, x, edge_index):

        encoded_frames = []

        for frame_idx in range(WINDOW_SIZE):

            start = frame_idx * N_NODES
            end = start + N_NODES

            frame_x = x[start:end]

            # Mengambil edge spasial pada frame yang sama.
            same_frame = (
                (edge_index[0] >= start)
                & (edge_index[0] < end)
                & (edge_index[1] >= start)
                & (edge_index[1] < end)
            )

            frame_edges = edge_index[:, same_frame] - start

            h = torch.relu(self.gcn1(frame_x, frame_edges))
            h = torch.relu(self.gcn2(h, frame_edges))

            encoded_frames.append(h)

        # [5, 75, 64] -> [75, 5, 64]
        sequence = torch.stack(encoded_frames, dim=0)
        sequence = sequence.permute(1, 0, 2)

        recurrent_output, _ = self.gru(sequence)

        # [75, 5, 64] -> [5, 75, 64]
        recurrent_output = recurrent_output.permute(1, 0, 2)

        predictions = self.decoder(recurrent_output)

        return predictions.reshape(WINDOW_SIZE * N_NODES, 7)


def load_checkpoint(model, path):

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    return model


@torch.no_grad()
def predict_video(model, graphs, model_type):

    """
    Menggabungkan prediksi dari window yang tumpang tindih.

    Prediksi hanya dihitung untuk landmark yang valid
    berdasarkan fitur validitas pada indeks 7.
    """

    max_frame = max(int(g.end_frame) for g in graphs)

    sums = torch.zeros(
        max_frame + 1,
        N_NODES,
        7
    )

    counts = torch.zeros(
        max_frame + 1,
        N_NODES,
        1
    )

    for graph in graphs:

        x = graph.x.to(DEVICE)
        edge_index = graph.edge_index.to(DEVICE)

        # Prediksi model GCN.
        if model_type == "GCN":

            pred = model(x, edge_index)

            pred = pred.reshape(
                WINDOW_SIZE,
                N_NODES,
                8
            )

            pred = pred[:, :, :7]

        # Prediksi model GCN + GRU.
        else:

            pred = model(x, edge_index)

            pred = pred.reshape(
                WINDOW_SIZE,
                N_NODES,
                7
            )

        # Mengambil fitur validitas dari dataset.
        frame_features = x.reshape(
            WINDOW_SIZE,
            N_NODES,
            N_FEATURES
        )

        valid_mask = frame_features[:, :, 7] > 0.5

        for t in range(WINDOW_SIZE):

            frame_id = int(graph.start_frame) + t

            valid_nodes = valid_mask[t]

            sums[frame_id, valid_nodes] += (
                pred[t, valid_nodes].cpu()
            )

            counts[frame_id, valid_nodes] += 1

    # Membuat array prediksi.
    predictions = torch.full_like(
        sums,
        float("nan")
    )

    valid_mask = counts[:, :, 0] > 0

    predictions[valid_mask] = (
        sums[valid_mask]
        / counts[:, :, 0][valid_mask].unsqueeze(-1)
    )

    return predictions.numpy(), valid_mask.numpy()



def get_original_data(graphs):

    """
    Menggabungkan nilai asli dari seluruh window.

    Hanya landmark valid yang dihitung.
    """

    max_frame = max(int(g.end_frame) for g in graphs)

    truth_sum = torch.zeros(
        max_frame + 1,
        N_NODES,
        7
    )

    truth_count = torch.zeros(
        max_frame + 1,
        N_NODES,
        1
    )

    for graph in graphs:

        features = graph.x.reshape(
            WINDOW_SIZE,
            N_NODES,
            N_FEATURES
        )

        for t in range(WINDOW_SIZE):

            frame_id = int(graph.start_frame) + t

            valid_mask = features[t, :, 7] > 0.5

            truth_sum[frame_id, valid_mask] += (
                features[t, valid_mask, :7]
            )

            truth_count[frame_id, valid_mask] += 1

    # Menggunakan NaN untuk landmark yang tidak valid.
    truth = np.full(
        (max_frame + 1, N_NODES, 7),
        np.nan
    )

    valid_truth = truth_count[:, :, 0] > 0

    truth[valid_truth] = (
        truth_sum[valid_truth]
        / truth_count[:, :, 0][valid_truth].unsqueeze(-1)
    ).numpy()

    return truth, valid_truth.numpy()


def get_selected_nodes():

    selected_nodes = {

        # Pose: bahu dan pergelangan tangan.
        "Bahu kiri (Pose 11)": 11,
        "Bahu kanan (Pose 12)": 12,

        "Pergelangan kiri (Pose 15)": 15,
        "Pergelangan kanan (Pose 16)": 16,

        # Seluruh 21 landmark tangan kiri.
        **{
            f"Tangan kiri landmark {i}": 33 + i
            for i in range(21)
        },

        # Seluruh 21 landmark tangan kanan.
        **{
            f"Tangan kanan landmark {i}": 54 + i
            for i in range(21)
        },
    }

    return selected_nodes


def create_visualizations(
    truth,
    gcn_pred,
    gru_pred,
    valid_nodes
):

    selected_nodes = get_selected_nodes()

    axis_names = ["X", "Y", "Z"]

    total_graphs = 0

    for node_name, node_idx in selected_nodes.items():

        node_valid = valid_nodes[:, node_idx]

        if not node_valid.any():

            print(
                f"Melewati {node_name}: "
                "tidak ada landmark valid."
            )

            continue

        for axis_idx, axis_name in enumerate(axis_names):

            plt.figure(figsize=(12, 5))

            # Data asli.
            plt.plot(
                truth[:, node_idx, axis_idx],
                label="Asli",
                linewidth=2
            )

            # Prediksi GCN.
            plt.plot(
                gcn_pred[:, node_idx, axis_idx],
                label="GCN",
                alpha=0.85
            )

            # Prediksi GCN + GRU.
            plt.plot(
                gru_pred[:, node_idx, axis_idx],
                label="GCN+GRU",
                alpha=0.85
            )

            plt.title(
                f"{TEST_VIDEO} - {node_name} "
                f"- Koordinat {axis_name}"
            )

            plt.xlabel("Frame")
            plt.ylabel(f"Koordinat {axis_name}")

            plt.legend()
            plt.grid(alpha=0.25)

            plt.tight_layout()

            safe_name = (
                node_name.lower()
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
            )

            output_path = (
                OUTPUT_DIR
                / f"{safe_name}_{axis_name.lower()}.png"
            )

            plt.savefig(
                output_path,
                dpi=150
            )

            plt.close()

            total_graphs += 1

    print(f"\nTotal grafik dibuat: {total_graphs}")


def main():

    print("=" * 65)
    print("VISUALISASI PERBANDINGAN GCN DAN GCN+GRU")
    print("=" * 65)

    # Memuat dataset.
    print("\n[1/5] Memuat dataset...")

    if not DATASET_PATH.exists():

        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATASET_PATH}"
        )

    dataset = torch.load(
        DATASET_PATH,
        map_location="cpu",
        weights_only=False,
    )

    # Memilih graph berdasarkan video.
    test_graphs = [
        graph
        for graph in dataset
        if graph.video == TEST_VIDEO
    ]

    test_graphs.sort(
        key=lambda graph: int(graph.start_frame)
    )

    if not test_graphs:

        raise ValueError(
            f"Video {TEST_VIDEO} tidak ditemukan di dataset."
        )

    print(f"Video uji: {TEST_VIDEO}")
    print(f"Jumlah window: {len(test_graphs)}")

    # Memuat model.
    print("\n[2/5] Memuat checkpoint model...")

    gcn = load_checkpoint(
        BaselineGCN(),
        GCN_PATH
    )

    gru = load_checkpoint(
        GCNGRU(),
        GRU_PATH
    )

    print("Checkpoint GCN berhasil dimuat.")
    print("Checkpoint GCN+GRU berhasil dimuat.")

    # Prediksi GCN.
    print("\n[3/5] Membuat prediksi GCN...")

    gcn_pred, gcn_valid = predict_video(
        gcn,
        test_graphs,
        "GCN"
    )

    # Prediksi GCN + GRU.
    print("\n[4/5] Membuat prediksi GCN+GRU...")

    gru_pred, gru_valid = predict_video(
        gru,
        test_graphs,
        "GCN+GRU"
    )

    # Mengambil data asli.
    truth, truth_valid = get_original_data(
        test_graphs
    )

    # Memastikan jumlah frame sesuai.
    if not (
        len(gcn_pred)
        == len(gru_pred)
        == len(truth)
    ):

        raise ValueError(
            "Jumlah frame hasil prediksi dan data asli tidak cocok."
        )

    # Hanya gunakan frame-node yang valid pada data asli
    # dan tersedia pada kedua hasil prediksi.
    valid_nodes = (
        truth_valid
        & gcn_valid
        & gru_valid
    )

    # Hilangkan prediksi pada node yang tidak valid.
    gcn_pred[~valid_nodes] = np.nan
    gru_pred[~valid_nodes] = np.nan

    # Membuat grafik.
    print("\n[5/5] Membuat grafik perbandingan...")

    create_visualizations(
        truth,
        gcn_pred,
        gru_pred,
        valid_nodes
    )

    print("\nVISUALISASI SELESAI")

    print(f"Video uji       : {TEST_VIDEO}")
    print(f"Jumlah frame    : {len(truth)}")
    print(f"Jumlah window   : {len(test_graphs)}")
    print(f"Folder hasil    : {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
