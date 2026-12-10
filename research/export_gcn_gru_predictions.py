from pathlib import Path
import csv
import json
import pickle
import zipfile
import numpy as np

from signesia_zfilter import smooth_1d_series, smooth_motion_dict

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "research" / "gcn" / "upper_body_temporal_dataset.pt"
GCN_GRU_DIR = ROOT / "research" / "gcn" / "upper_body_gcn_gru_lovo"
NODES_CSV_DIR = ROOT / "research" / "spatiotemporal" / "upper_body_graphs"
OUTPUT_DIR = ROOT / "research" / "motion_mapping" / "gcn_gru_predictions"

VIDEO_FOLDS = ["a", "abjad", "acak", "adab", "adaptasi"]
WINDOW_SIZE = 5
N_NODES = 75
N_FEATURES = 8
N_TARGET_FEATURES = 7
HIDDEN_CHANNELS = 64

POSE_OFFSET = 0
LEFT_HAND_OFFSET = 33
RIGHT_HAND_OFFSET = 54


def get_node_metadata(node_idx):
    if node_idx < LEFT_HAND_OFFSET:
        return "pose", node_idx - POSE_OFFSET, "None"
    elif node_idx < RIGHT_HAND_OFFSET:
        return "hand", node_idx - LEFT_HAND_OFFSET, "Left"
    else:
        return "hand", node_idx - RIGHT_HAND_OFFSET, "Right"


class NumpyPtUnpickler(pickle.Unpickler):
    def __init__(self, file, zf, prefix):
        super().__init__(file)
        self.zf = zf
        self.prefix = prefix

    def persistent_load(self, pid):
        _, stype, key, _, size = pid
        sname = getattr(stype, "__name__", str(stype))
        if "Float" in sname:
            dtype = np.float32
        elif "Bool" in sname:
            dtype = np.bool_
        else:
            dtype = np.int64
        raw = self.zf.read(f"{self.prefix}/data/{key}")
        return np.frombuffer(raw, dtype=dtype, count=size)

    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return lambda storage, offset, size, stride, req_grad, hooks: (
                storage[offset : offset + int(np.prod(size))].reshape(size)
            )
        if module.startswith("torch"):
            class DummyObj:
                def __init__(self, *args, **kwargs):
                    pass

                def __setstate__(self, state):
                    if isinstance(state, dict):
                        self.__dict__.update(state)
                    else:
                        self._state = state

            DummyObj.__name__ = name
            return DummyObj
        return super().find_class(module, name)


def load_pt_numpy(path):
    with zipfile.ZipFile(path) as zf:
        prefix = zf.namelist()[0].split("/")[0]
        with zf.open(f"{prefix}/data.pkl") as f:
            return NumpyPtUnpickler(f, zf, prefix).load()


def gcn_conv_np(x, edge_index, weight, bias):
    n_nodes = x.shape[0]
    h = x @ weight.T
    if edge_index.shape[1] > 0:
        mask = edge_index[0] != edge_index[1]
        src, dst = edge_index[0, mask], edge_index[1, mask]
    else:
        src = np.array([], dtype=np.int64)
        dst = np.array([], dtype=np.int64)
    loop = np.arange(n_nodes, dtype=np.int64)
    src = np.concatenate([src, loop])
    dst = np.concatenate([dst, loop])
    deg = np.bincount(dst, minlength=n_nodes).astype(np.float32)
    deg_inv_sqrt = np.power(deg, -0.5)
    deg_inv_sqrt[np.isinf(deg_inv_sqrt)] = 0.0
    norm = deg_inv_sqrt[src] * deg_inv_sqrt[dst]
    out = np.zeros_like(h)
    np.add.at(out, dst, h[src] * norm[:, None])
    return np.maximum(0.0, out + bias)


def sigmoid_np(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


def gru_forward_np(seq, w_ih, w_hh, b_ih, b_hh):
    batch_size, seq_len, hidden_size = seq.shape
    h = np.zeros((batch_size, hidden_size), dtype=np.float32)
    out = np.zeros((batch_size, seq_len, hidden_size), dtype=np.float32)
    for t in range(seq_len):
        x_t = seq[:, t, :]
        gi = x_t @ w_ih.T + b_ih
        gh = h @ w_hh.T + b_hh
        r_i, z_i, n_i = np.split(gi, 3, axis=-1)
        r_h, z_h, n_h = np.split(gh, 3, axis=-1)
        r = sigmoid_np(r_i + r_h)
        z = sigmoid_np(z_i + z_h)
        n = np.tanh(n_i + r * n_h)
        h = (1.0 - z) * n + z * h
        out[:, t, :] = h
    return out


def predict_graph_np(x, edge_index, state):
    encoded_frames = []
    for frame_idx in range(WINDOW_SIZE):
        start = frame_idx * N_NODES
        end = start + N_NODES
        mask = (
            (edge_index[0] >= start)
            & (edge_index[0] < end)
            & (edge_index[1] >= start)
            & (edge_index[1] < end)
        )
        local_edges = edge_index[:, mask] - start
        h = gcn_conv_np(
            x[start:end],
            local_edges,
            state["gcn1.lin.weight"],
            state["gcn1.bias"],
        )
        h = gcn_conv_np(
            h,
            local_edges,
            state["gcn2.lin.weight"],
            state["gcn2.bias"],
        )
        encoded_frames.append(h)

    sequence = np.stack(encoded_frames, axis=0).transpose(1, 0, 2)
    sequence = gru_forward_np(
        sequence,
        state["gru.weight_ih_l0"],
        state["gru.weight_hh_l0"],
        state["gru.bias_ih_l0"],
        state["gru.bias_hh_l0"],
    )
    out = (
        sequence.transpose(1, 0, 2) @ state["decoder.weight"].T
        + state["decoder.bias"]
    )
    return out.reshape(WINDOW_SIZE, N_NODES, N_TARGET_FEATURES)


def load_timestamps(video):
    csv_path = NODES_CSV_DIR / f"{video}_upper_body_nodes.csv"
    timestamps = {}
    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                frame = int(row["frame"])
                if frame not in timestamps:
                    timestamps[frame] = int(float(row["timestamp_ms"]))
    return timestamps


def reconstruct_video_sequences(graphs, checkpoint_path):
    if HAS_TORCH:
        class UpperBodyGCNGRU(nn.Module):
            def __init__(self):
                super().__init__()
                self.gcn1 = GCNConv(N_FEATURES, HIDDEN_CHANNELS)
                self.gcn2 = GCNConv(HIDDEN_CHANNELS, HIDDEN_CHANNELS)
                self.gru = nn.GRU(
                    HIDDEN_CHANNELS, HIDDEN_CHANNELS, batch_first=True
                )
                self.decoder = nn.Linear(HIDDEN_CHANNELS, N_TARGET_FEATURES)

            def forward(self, x, edge_index):
                frames = []
                for i in range(WINDOW_SIZE):
                    s, e = i * N_NODES, (i + 1) * N_NODES
                    m = (
                        (edge_index[0] >= s)
                        & (edge_index[0] < e)
                        & (edge_index[1] >= s)
                        & (edge_index[1] < e)
                    )
                    edges = edge_index[:, m] - s
                    h = F.relu(self.gcn1(x[s:e], edges))
                    h = F.relu(self.gcn2(h, edges))
                    frames.append(h)
                seq = torch.stack(frames, dim=0).permute(1, 0, 2)
                seq, _ = self.gru(seq)
                return (
                    self.decoder(seq)
                    .permute(1, 0, 2)
                    .reshape(WINDOW_SIZE, N_NODES, N_TARGET_FEATURES)
                )

        ckpt = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        model = UpperBodyGCNGRU()
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        state = None
    else:
        ckpt = load_pt_numpy(checkpoint_path)
        state = ckpt["model_state_dict"]
        model = None

    def get_attr(g, key):
        if hasattr(g, key):
            return getattr(g, key)
        return g.__dict__["_store"].__dict__["_mapping"][key]

    n_frames = max(int(get_attr(g, "end_frame")) for g in graphs) + 1

    pred_sum = np.zeros((n_frames, N_NODES, N_TARGET_FEATURES), dtype=np.float64)
    pred_count = np.zeros((n_frames, N_NODES, 1), dtype=np.float64)
    true_sum = np.zeros((n_frames, N_NODES, N_TARGET_FEATURES), dtype=np.float64)
    true_count = np.zeros((n_frames, N_NODES, 1), dtype=np.float64)

    for g in graphs:
        x_val = get_attr(g, "x")
        edge_val = get_attr(g, "edge_index")
        valid_val = get_attr(g, "valid_mask")
        start_frame = int(get_attr(g, "start_frame"))

        if HAS_TORCH:
            with torch.no_grad():
                pred = model(x_val, edge_val).cpu().numpy()
            truth = (
                x_val[:, :N_TARGET_FEATURES]
                .reshape(WINDOW_SIZE, N_NODES, N_TARGET_FEATURES)
                .cpu()
                .numpy()
            )
            valid = (
                valid_val.reshape(WINDOW_SIZE, N_NODES).cpu().numpy() > 0.5
            )
        else:
            pred = predict_graph_np(x_val, edge_val, state)
            truth = x_val[:, :N_TARGET_FEATURES].reshape(
                WINDOW_SIZE, N_NODES, N_TARGET_FEATURES
            )
            valid = valid_val.reshape(WINDOW_SIZE, N_NODES) > 0.5

        for offset in range(WINDOW_SIZE):
            frame_idx = start_frame + offset
            if frame_idx >= n_frames:
                continue
            v_mask = valid[offset]
            pred_sum[frame_idx, v_mask] += pred[offset, v_mask]
            pred_count[frame_idx, v_mask] += 1.0
            true_sum[frame_idx, v_mask] += truth[offset, v_mask]
            true_count[frame_idx, v_mask] += 1.0

    usable = (pred_count[..., 0] > 0) & (true_count[..., 0] > 0)
    pred_avg = np.full(
        (n_frames, N_NODES, N_TARGET_FEATURES), np.nan, dtype=np.float64
    )
    true_avg = np.full(
        (n_frames, N_NODES, N_TARGET_FEATURES), np.nan, dtype=np.float64
    )

    pred_avg[usable] = pred_sum[usable] / pred_count[usable]
    true_avg[usable] = true_sum[usable] / true_count[usable]

    return pred_avg, true_avg, usable, pred_count[..., 0].astype(int)


def compute_sequence_deltas(seq_xyz, usable):
    n_frames, n_nodes, _ = seq_xyz.shape
    deltas = np.zeros((n_frames, n_nodes, 3), dtype=np.float64)
    pair_valid = usable[1:] & usable[:-1]
    raw_diff = seq_xyz[1:] - seq_xyz[:-1]
    deltas[1:][pair_valid] = raw_diff[pair_valid]
    deltas[~usable] = np.nan
    return deltas


def write_long_csv(
    path, video, fold, source_label, seq_features, seq_deltas, usable, counts, timestamps
):
    fieldnames = [
        "video",
        "fold",
        "source",
        "frame",
        "timestamp_ms",
        "node",
        "node_type",
        "landmark",
        "hand",
        "x",
        "y",
        "z",
        "dx",
        "dy",
        "dz",
        "confidence",
        "valid",
        "window_overlap_count",
    ]
    n_frames = seq_features.shape[0]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for frame_idx in range(n_frames):
            ts = timestamps.get(frame_idx, int(frame_idx * 1000 / 30))
            for node_idx in range(N_NODES):
                node_type, landmark, hand = get_node_metadata(node_idx)
                is_valid = int(usable[frame_idx, node_idx])
                if is_valid:
                    x, y, z = seq_features[frame_idx, node_idx, :3]
                    dx, dy, dz = seq_deltas[frame_idx, node_idx, :3]
                    conf = float(seq_features[frame_idx, node_idx, 6])
                else:
                    x = y = z = dx = dy = dz = ""
                    conf = 0.0

                writer.writerow({
                    "video": video,
                    "fold": fold,
                    "source": source_label,
                    "frame": frame_idx,
                    "timestamp_ms": ts,
                    "node": node_idx,
                    "node_type": node_type,
                    "landmark": landmark,
                    "hand": hand,
                    "x": f"{x:.8f}" if is_valid else "",
                    "y": f"{y:.8f}" if is_valid else "",
                    "z": f"{z:.8f}" if is_valid else "",
                    "dx": f"{dx:.8f}" if is_valid else "",
                    "dy": f"{dy:.8f}" if is_valid else "",
                    "dz": f"{dz:.8f}" if is_valid else "",
                    "confidence": f"{conf:.6f}",
                    "valid": is_valid,
                    "window_overlap_count": int(counts[frame_idx, node_idx]),
                })


def write_wide_csv(path, video, fold, source_label, seq_features, usable, timestamps):
    fieldnames = ["video", "fold", "source", "frame", "timestamp_ms"]
    for node_idx in range(N_NODES):
        fieldnames.extend([
            f"x_{node_idx}",
            f"y_{node_idx}",
            f"z_{node_idx}",
            f"valid_{node_idx}",
        ])

    n_frames = seq_features.shape[0]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for frame_idx in range(n_frames):
            ts = timestamps.get(frame_idx, int(frame_idx * 1000 / 30))
            row = {
                "video": video,
                "fold": fold,
                "source": source_label,
                "frame": frame_idx,
                "timestamp_ms": ts,
            }
            for node_idx in range(N_NODES):
                is_valid = int(usable[frame_idx, node_idx])
                if is_valid:
                    x, y, z = seq_features[frame_idx, node_idx, :3]
                    row[f"x_{node_idx}"] = f"{x:.8f}"
                    row[f"y_{node_idx}"] = f"{y:.8f}"
                    row[f"z_{node_idx}"] = f"{z:.8f}"
                else:
                    row[f"x_{node_idx}"] = ""
                    row[f"y_{node_idx}"] = ""
                    row[f"z_{node_idx}"] = ""
                row[f"valid_{node_idx}"] = is_valid
            writer.writerow(row)


def write_hand_3d_csv(path, seq_features, usable, timestamps, hand="Left"):
    offset = LEFT_HAND_OFFSET if hand == "Left" else RIGHT_HAND_OFFSET
    fieldnames = ["frame", "timestamp_ms"]
    for i in range(21):
        fieldnames.extend([f"relative_x_{i}", f"relative_y_{i}", f"relative_z_{i}"])
    for i in range(21):
        fieldnames.extend([f"delta_x_{i}", f"delta_y_{i}", f"delta_z_{i}"])

    n_frames = seq_features.shape[0]
    valid_rows = []

    for frame_idx in range(n_frames):
        hand_valid = usable[frame_idx, offset : offset + 21]
        if not np.all(hand_valid):
            continue
        wrist = seq_features[frame_idx, offset, :3]
        row = {
            "frame": frame_idx,
            "timestamp_ms": timestamps.get(frame_idx, int(frame_idx * 1000 / 30)),
        }
        for i in range(21):
            pt = seq_features[frame_idx, offset + i, :3] - wrist
            row[f"relative_x_{i}"] = float(pt[0])
            row[f"relative_y_{i}"] = float(pt[1])
            row[f"relative_z_{i}"] = float(pt[2])
        valid_rows.append(row)

    for idx in range(len(valid_rows)):
        for i in range(21):
            if idx > 0 and (valid_rows[idx]["frame"] - valid_rows[idx - 1]["frame"] == 1):
                valid_rows[idx][f"delta_x_{i}"] = (
                    valid_rows[idx][f"relative_x_{i}"]
                    - valid_rows[idx - 1][f"relative_x_{i}"]
                )
                valid_rows[idx][f"delta_y_{i}"] = (
                    valid_rows[idx][f"relative_y_{i}"]
                    - valid_rows[idx - 1][f"relative_y_{i}"]
                )
                valid_rows[idx][f"delta_z_{i}"] = (
                    valid_rows[idx][f"relative_z_{i}"]
                    - valid_rows[idx - 1][f"relative_z_{i}"]
                )
            else:
                valid_rows[idx][f"delta_x_{i}"] = ""
                valid_rows[idx][f"delta_y_{i}"] = ""
                valid_rows[idx][f"delta_z_{i}"] = ""

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(valid_rows)


def write_zfilter_json(path, video, seq_features, usable, timestamps):
    """
    Mengekspor sekuens 75 node ke format JSON standar signesia_zfilter.py
    (lm_0..lm_32 untuk Pose, lm_501..lm_521 untuk Left Hand, lm_522..lm_542 untuk Right Hand).
    """
    n_frames = seq_features.shape[0]
    ts_list = [
        float(timestamps.get(f_idx, round(f_idx * 1000.0 / 30.0, 3)))
        for f_idx in range(n_frames)
    ]
    frames_list = []

    for f_idx in range(n_frames):
        frame_dict = {}
        # Pose landmarks (0..32 -> lm_0..lm_32)
        for p_idx in range(33):
            key = f"lm_{p_idx}"
            if usable[f_idx, p_idx]:
                pt = seq_features[f_idx, p_idx, :3]
                frame_dict[key] = [
                    round(float(pt[0]), 6),
                    round(float(pt[1]), 6),
                    round(float(pt[2]), 6),
                ]
            else:
                frame_dict[key] = None

        # Left Hand (node 33..53 -> lm_501..lm_521)
        for h_idx in range(21):
            node_idx = LEFT_HAND_OFFSET + h_idx
            key = f"lm_{501 + h_idx}"
            if usable[f_idx, node_idx]:
                pt = seq_features[f_idx, node_idx, :3]
                frame_dict[key] = [
                    round(float(pt[0]), 6),
                    round(float(pt[1]), 6),
                    round(float(pt[2]), 6),
                ]
            else:
                frame_dict[key] = None

        # Right Hand (node 54..74 -> lm_522..lm_542)
        for h_idx in range(21):
            node_idx = RIGHT_HAND_OFFSET + h_idx
            key = f"lm_{522 + h_idx}"
            if usable[f_idx, node_idx]:
                pt = seq_features[f_idx, node_idx, :3]
                frame_dict[key] = [
                    round(float(pt[0]), 6),
                    round(float(pt[1]), 6),
                    round(float(pt[2]), 6),
                ]
            else:
                frame_dict[key] = None

        frames_list.append(frame_dict)

    payload = {
        "clip": video,
        "fps": 30.0,
        "coordinate_space": "normalized_mediapipe",
        "depth_axis": "z",
        "timestamps_ms": ts_list,
        "frames": frames_list,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def apply_zfilter_to_sequence(seq_features, usable, timestamps, preset="offline"):
    """
    Menerapkan filter sumbu kedalaman Z dari signesia_zfilter.py (Savitzky-Golay / Kalman)
    ke array sekuens [n_frames, 75, 7].
    """
    n_frames = seq_features.shape[0]
    ts_arr = np.array(
        [float(timestamps.get(f_idx, f_idx * 1000.0 / 30.0)) for f_idx in range(n_frames)],
        dtype=np.float64,
    )
    filtered = seq_features.copy()
    for n_idx in range(N_NODES):
        v_mask = usable[:, n_idx]
        if np.any(v_mask):
            z_series = np.where(v_mask, filtered[:, n_idx, 2], 0.0)
            z_smooth = smooth_1d_series(z_series, v_mask, ts_arr, preset=preset)
            filtered[v_mask, n_idx, 2] = z_smooth[v_mask]
    return filtered


def main():
    print("=" * 70)
    print("TAHAP 1: EKSPOR KOORDINAT LANDMARK HASIL PREDIKSI GCN+GRU & URUTAN FRAME")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if HAS_TORCH:
        dataset = torch.load(
            DATASET_PATH, map_location="cpu", weights_only=False
        )
    else:
        dataset = load_pt_numpy(DATASET_PATH)

    def get_video(g):
        if hasattr(g, "video"):
            return str(g.video)
        return str(g.__dict__["_store"].__dict__["_mapping"]["video"])

    def get_start_frame(g):
        if hasattr(g, "start_frame"):
            return int(g.start_frame)
        return int(g.__dict__["_store"].__dict__["_mapping"]["start_frame"])

    summary_rows = []

    for fold_idx, video in enumerate(VIDEO_FOLDS, start=1):
        checkpoint_path = GCN_GRU_DIR / f"fold_{fold_idx}_best.pt"
        video_graphs = [g for g in dataset if get_video(g) == video]
        video_graphs.sort(key=get_start_frame)

        if not video_graphs:
            raise ValueError(f"Tidak ada graph untuk video: {video}")

        timestamps = load_timestamps(video)
        pred_avg, true_avg, usable, counts = reconstruct_video_sequences(
            video_graphs, checkpoint_path
        )

        pred_deltas = compute_sequence_deltas(pred_avg[..., :3], usable)
        true_deltas = compute_sequence_deltas(true_avg[..., :3], usable)

        pred_long_path = OUTPUT_DIR / f"{video}_gcn_gru_upper_body_nodes.csv"
        true_long_path = OUTPUT_DIR / f"{video}_ground_truth_upper_body_nodes.csv"
        pred_wide_path = OUTPUT_DIR / f"{video}_gcn_gru_upper_body_frames.csv"
        true_wide_path = OUTPUT_DIR / f"{video}_ground_truth_upper_body_frames.csv"

        write_long_csv(
            pred_long_path,
            video,
            fold_idx,
            "GCN+GRU",
            pred_avg,
            pred_deltas,
            usable,
            counts,
            timestamps,
        )
        write_long_csv(
            true_long_path,
            video,
            fold_idx,
            "GroundTruth",
            true_avg,
            true_deltas,
            usable,
            counts,
            timestamps,
        )
        write_wide_csv(
            pred_wide_path,
            video,
            fold_idx,
            "GCN+GRU",
            pred_avg,
            usable,
            timestamps,
        )
        write_wide_csv(
            true_wide_path,
            video,
            fold_idx,
            "GroundTruth",
            true_avg,
            usable,
            timestamps,
        )

        # Ekspor juga format 3D representation per tangan untuk kompatibilitas script tangan
        for hand_label in ["Left", "Right"]:
            hand_slug = hand_label.lower()
            write_hand_3d_csv(
                OUTPUT_DIR / f"{video}_gcn_gru_{hand_slug}_hand_3d.csv",
                pred_avg,
                usable,
                timestamps,
                hand=hand_label,
            )

        # Integrasi dengan signesia_zfilter.py (JSON & Z-Filtered CSV/JSON)
        json_dir = OUTPUT_DIR / "zfilter_json"
        raw_payload = write_zfilter_json(
            json_dir / f"{video}_raw.json",
            video,
            pred_avg,
            usable,
            timestamps,
        )
        sg_payload = smooth_motion_dict(raw_payload, preset="offline", depth_axis="z")
        (json_dir / f"{video}_sg_centered.json").write_text(
            json.dumps(sg_payload, indent=2), encoding="utf-8"
        )
        kalman_payload = smooth_motion_dict(raw_payload, preset="realtime", depth_axis="z")
        (json_dir / f"{video}_kalman_causal.json").write_text(
            json.dumps(kalman_payload, indent=2), encoding="utf-8"
        )

        # Simpan juga CSV wide frames yang sudah dihaluskan sumbu Z-nya dengan signesia_zfilter (offline SG W=7, p=2)
        pred_zfiltered = apply_zfilter_to_sequence(
            pred_avg, usable, timestamps, preset="offline"
        )
        write_wide_csv(
            OUTPUT_DIR / f"{video}_gcn_gru_zfiltered_upper_body_frames.csv",
            video,
            fold_idx,
            "GCN+GRU+ZFilter_SG",
            pred_zfiltered,
            usable,
            timestamps,
        )

        n_frames = pred_avg.shape[0]
        pose_valid_frames = int(np.any(usable[:, 0:33], axis=1).sum())
        left_hand_frames = int(np.all(usable[:, 33:54], axis=1).sum())
        right_hand_frames = int(np.all(usable[:, 54:75], axis=1).sum())

        coord_mae = np.abs(pred_avg[..., :3] - true_avg[..., :3])[usable].mean(axis=0)
        pair_valid = usable[1:] & usable[:-1]
        delta_mae = np.abs(
            (pred_avg[1:, :, :3] - pred_avg[:-1, :, :3])
            - (true_avg[1:, :, :3] - true_avg[:-1, :, :3])
        )[pair_valid].mean(axis=0)

        summary_rows.append({
            "fold": fold_idx,
            "video": video,
            "total_frames": n_frames,
            "num_windows": len(video_graphs),
            "valid_node_observations": int(usable.sum()),
            "pose_active_frames": pose_valid_frames,
            "left_hand_active_frames": left_hand_frames,
            "right_hand_active_frames": right_hand_frames,
            "mae_x": float(coord_mae[0]),
            "mae_y": float(coord_mae[1]),
            "mae_z": float(coord_mae[2]),
            "delta_mae_x": float(delta_mae[0]),
            "delta_mae_y": float(delta_mae[1]),
            "delta_mae_z": float(delta_mae[2]),
            "pred_nodes_csv": str(pred_long_path.relative_to(ROOT)),
            "pred_frames_csv": str(pred_wide_path.relative_to(ROOT)),
        })

        print(
            f"[Fold {fold_idx}] {video:8s} | frames={n_frames:3d} | "
            f"windows={len(video_graphs):3d} | "
            f"L_hand={left_hand_frames:3d}f, R_hand={right_hand_frames:3d}f | "
            f"MAE=({coord_mae[0]:.5f}, {coord_mae[1]:.5f}, {coord_mae[2]:.5f})"
        )

    summary_path = OUTPUT_DIR / "prediction_sequence_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nRINGKASAN EKSPOR SELESAI")
    print(f"Folder output : {OUTPUT_DIR}")
    print(f"File ringkasan: {summary_path}")


if __name__ == "__main__":
    main()
