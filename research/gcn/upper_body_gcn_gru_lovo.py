
from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = ROOT / "research" / "gcn" / "upper_body_temporal_dataset.pt"
OUTPUT_DIR = ROOT / "research" / "gcn" / "upper_body_gcn_gru_lovo"

VIDEO_NAMES = ["a", "abjad", "acak", "adab", "adaptasi"]

SEED = 42
EPOCHS = 100
LEARNING_RATE = 0.001
HIDDEN_CHANNELS = 64
TEMPORAL_WEIGHT = 0.5
PATIENCE = 15

N_FRAMES = 5
N_NODES = 75
N_FEATURES = 8
N_TARGET_FEATURES = 7


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class GCNGRU(nn.Module):
    def __init__(self, input_channels=8, hidden_channels=64):
        super().__init__()

        self.gcn1 = GCNConv(input_channels, hidden_channels)
        self.gcn2 = GCNConv(hidden_channels, hidden_channels)

        self.gru = nn.GRU(
            input_size=hidden_channels,
            hidden_size=hidden_channels,
            batch_first=True,
        )

        self.decoder = nn.Linear(hidden_channels, N_TARGET_FEATURES)

    def forward(self, x, edge_index):
        # x: [5 * 75, 8]
        x = x.reshape(N_FRAMES, N_NODES, N_FEATURES)

        # Gunakan hanya edge spasial dalam frame yang sama.
        src, dst = edge_index
        same_frame = (src // N_NODES) == (dst // N_NODES)

        spatial_edges = edge_index[:, same_frame] % N_NODES

        # Encode setiap frame secara spasial.
        encoded_frames = []

        for frame_idx in range(N_FRAMES):
            h = x[frame_idx]
            h = F.relu(self.gcn1(h, spatial_edges))
            h = F.relu(self.gcn2(h, spatial_edges))
            encoded_frames.append(h)

        # [5, 75, hidden] -> [75, 5, hidden]
        h = torch.stack(encoded_frames, dim=0)
        h = h.permute(1, 0, 2)

        # Setiap landmark mempelajari urutan temporalnya.
        h, _ = self.gru(h)

        # Prediksi fitur setiap landmark pada setiap frame.
        out = self.decoder(h)
        out = out.permute(1, 0, 2)

        return out.reshape(N_FRAMES * N_NODES, N_TARGET_FEATURES)


def get_spatial_temporal_loss(pred, target, valid_mask):
    # Loss rekonstruksi fitur pada node yang valid.
    mask = valid_mask.bool()

    if mask.any():
        reconstruction_loss = F.mse_loss(
            pred[mask],
            target[mask, :N_TARGET_FEATURES],
        )
    else:
        reconstruction_loss = torch.tensor(
            0.0, device=pred.device
        )

    # Loss perubahan XYZ antar-frame.
    pred_xyz = pred.reshape(N_FRAMES, N_NODES, -1)[..., :3]
    true_xyz = target.reshape(N_FRAMES, N_NODES, -1)[..., :3]
    valid = mask.reshape(N_FRAMES, N_NODES)

    pred_delta = pred_xyz[1:] - pred_xyz[:-1]
    true_delta = true_xyz[1:] - true_xyz[:-1]

    pair_valid = valid[1:] & valid[:-1]

    if pair_valid.any():
        temporal_loss = F.mse_loss(
            pred_delta[pair_valid],
            true_delta[pair_valid],
        )
    else:
        temporal_loss = torch.tensor(
            0.0, device=pred.device
        )

    total_loss = reconstruction_loss + TEMPORAL_WEIGHT * temporal_loss

    return total_loss, reconstruction_loss, temporal_loss


def evaluate(model, graphs, device):
    model.eval()

    total_loss = 0.0
    total_reconstruction = 0.0
    total_temporal = 0.0
    count = 0

    feature_errors = []
    temporal_errors = []

    with torch.no_grad():
        for graph in graphs:
            graph = graph.to(device)

            pred = model(graph.x, graph.edge_index)
            target = graph.x[:, :N_TARGET_FEATURES]
            valid = graph.valid_mask.bool()

            loss, rec_loss, temp_loss = get_spatial_temporal_loss(
                pred, graph.x, valid
            )

            total_loss += loss.item()
            total_reconstruction += rec_loss.item()
            total_temporal += temp_loss.item()
            count += 1

            if valid.any():
                error = (pred[valid] - target[valid]).abs()
                feature_errors.append(error.cpu().numpy())

            pred_xyz = pred.reshape(N_FRAMES, N_NODES, -1)[..., :3]
            true_xyz = target.reshape(N_FRAMES, N_NODES, -1)[..., :3]
            valid_frames = valid.reshape(N_FRAMES, N_NODES)

            pred_delta = pred_xyz[1:] - pred_xyz[:-1]
            true_delta = true_xyz[1:] - true_xyz[:-1]
            pair_valid = valid_frames[1:] & valid_frames[:-1]

            if pair_valid.any():
                error = (
                    pred_delta[pair_valid] - true_delta[pair_valid]
                ).abs()
                temporal_errors.append(error.cpu().numpy())

    if count == 0:
        return None

    feature_mae = np.concatenate(feature_errors).mean(axis=0)
    temporal_mae = (
        np.concatenate(temporal_errors).mean(axis=0)
        if temporal_errors else np.zeros(3)
    )

    return {
        "loss": total_loss / count,
        "reconstruction_loss": total_reconstruction / count,
        "temporal_loss": total_temporal / count,
        "mae_x": feature_mae[0],
        "mae_y": feature_mae[1],
        "mae_z": feature_mae[2],
        "mae_dx": feature_mae[3],
        "mae_dy": feature_mae[4],
        "mae_dz": feature_mae[5],
        "mae_confidence": feature_mae[6],
        "delta_mae_x": temporal_mae[0],
        "delta_mae_y": temporal_mae[1],
        "delta_mae_z": temporal_mae[2],
    }


def main():
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")

    dataset = torch.load(
        DATASET_PATH,
        map_location="cpu",
        weights_only=False,
    )

    # Pastikan dataset berisi kelima video yang diharapkan.
    present_videos = sorted(set(str(g.video) for g in dataset))
    print("Video dalam dataset:", present_videos)
    print("Jumlah graph:", len(dataset))

    if set(present_videos) != set(VIDEO_NAMES):
        raise ValueError(
            "Daftar video tidak sesuai. Periksa dataset sebelum training."
        )

    results = []
    histories = []

    for fold_idx, test_video in enumerate(VIDEO_NAMES):
        # Satu video uji, satu video validasi, tiga video training.
        test_index = VIDEO_NAMES.index(test_video)
        val_video = VIDEO_NAMES[(test_index + 1) % len(VIDEO_NAMES)]

        train_videos = [
            video for video in VIDEO_NAMES
            if video not in {test_video, val_video}
        ]

        train_graphs = [
            g for g in dataset if str(g.video) in train_videos
        ]
        val_graphs = [
            g for g in dataset if str(g.video) == val_video
        ]
        test_graphs = [
            g for g in dataset if str(g.video) == test_video
        ]

        print("\n" + "=" * 65)
        print(f"FOLD {fold_idx + 1}/5")
        print("Training:", train_videos)
        print("Validasi:", val_video)
        print("Testing:", test_video)
        print(
            f"Jumlah graph: train={len(train_graphs)}, "
            f"val={len(val_graphs)}, test={len(test_graphs)}"
        )

        set_seed(SEED + fold_idx)

        model = GCNGRU(
            input_channels=N_FEATURES,
            hidden_channels=HIDDEN_CHANNELS,
        ).to(device)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=1e-4,
        )

        best_val_loss = float("inf")
        best_state = None
        best_epoch = 0
        patience_counter = 0

        fold_history = []

        for epoch in range(1, EPOCHS + 1):
            model.train()

            train_losses = []

            # Urutan graph diacak, tetapi pemisahan video tetap.
            order = list(range(len(train_graphs)))
            random.shuffle(order)

            for graph_idx in order:
                graph = train_graphs[graph_idx].to(device)
                optimizer.zero_grad()

                pred = model(graph.x, graph.edge_index)

                loss, _, _ = get_spatial_temporal_loss(
                    pred,
                    graph.x,
                    graph.valid_mask,
                )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )
                optimizer.step()

                train_losses.append(loss.item())

            val_metrics = evaluate(model, val_graphs, device)
            train_loss = float(np.mean(train_losses))

            fold_history.append({
                "fold": fold_idx + 1,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "val_reconstruction_loss":
                    val_metrics["reconstruction_loss"],
                "val_temporal_loss": val_metrics["temporal_loss"],
            })

            if epoch == 1 or epoch % 10 == 0:
                print(
                    f"Epoch {epoch:03d}/{EPOCHS} | "
                    f"train={train_loss:.6f} | "
                    f"val={val_metrics['loss']:.6f} | "
                    f"val_temporal={val_metrics['temporal_loss']:.6f}"
                )

            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= PATIENCE:
                print("Early stopping pada epoch", epoch)
                break

        model.load_state_dict(best_state)

        checkpoint_path = OUTPUT_DIR / f"fold_{fold_idx + 1}_best.pt"

        torch.save({
            "model_state_dict": model.state_dict(),
            "input_channels": N_FEATURES,
            "hidden_channels": HIDDEN_CHANNELS,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "test_video": test_video,
            "val_video": val_video,
            "train_videos": train_videos,
            "temporal_weight": TEMPORAL_WEIGHT,
            "seed": SEED + fold_idx,
        }, checkpoint_path)

        test_metrics = evaluate(model, test_graphs, device)

        row = {
            "fold": fold_idx + 1,
            "train_videos": ",".join(train_videos),
            "val_video": val_video,
            "test_video": test_video,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            **test_metrics,
        }

        results.append(row)
        histories.extend(fold_history)

        print("Best epoch:", best_epoch)
        print("Best validation loss:", f"{best_val_loss:.6f}")
        print("Test MAE XYZ:",
              f"{test_metrics['mae_x']:.6f}",
              f"{test_metrics['mae_y']:.6f}",
              f"{test_metrics['mae_z']:.6f}")
        print("Test delta MAE XYZ:",
              f"{test_metrics['delta_mae_x']:.6f}",
              f"{test_metrics['delta_mae_y']:.6f}",
              f"{test_metrics['delta_mae_z']:.6f}")
        print("Checkpoint:", checkpoint_path)

    results_df = pd.DataFrame(results)
    history_df = pd.DataFrame(histories)

    results_df.to_csv(
        OUTPUT_DIR / "upper_body_gcn_gru_lovo_results.csv",
        index=False,
    )
    history_df.to_csv(
        OUTPUT_DIR / "upper_body_gcn_gru_history.csv",
        index=False,
    )

    metric_columns = [
        "mae_x", "mae_y", "mae_z",
        "mae_dx", "mae_dy", "mae_dz",
        "mae_confidence",
        "delta_mae_x", "delta_mae_y", "delta_mae_z",
    ]

    summary = results_df[metric_columns].agg(["mean", "std"])
    summary.to_csv(
        OUTPUT_DIR / "upper_body_gcn_gru_lovo_summary.csv"
    )

    print("\n" + "=" * 65)
    print("TRAINING GCN + GRU SELESAI")
    print("Hasil:", OUTPUT_DIR)
    print("\nRata-rata metrik LOVO:")
    print(results_df[metric_columns].mean().round(6).to_string())
    print("\nHasil per fold:")
    print(results_df[
        ["fold", "test_video", "best_epoch", "mae_x", "mae_y",
         "mae_z", "delta_mae_x", "delta_mae_y", "delta_mae_z"]
    ].round(6).to_string(index=False))


if __name__ == "__main__":
    main()

