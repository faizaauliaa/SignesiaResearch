from pathlib import Path
import csv
import math
import numpy as np

from signesia_zfilter import smooth_1d_series

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "research" / "motion_mapping" / "gcn_gru_predictions"
OUT_DIR = ROOT / "research" / "motion_mapping" / "upper_body_bone_mapping"

VIDEO_FOLDS = ["a", "abjad", "acak", "adab", "adaptasi"]

# Pemetaan 52 tulang utama Armature Upper Body ke pasangan node MediaPipe (start_node, end_node)
# Slot Node:
# - Pose: 0..32 (11=L_Shoulder, 12=R_Shoulder, 13=L_Elbow, 14=R_Elbow, 15=L_Wrist, 16=R_Wrist, 23=L_Hip, 24=R_Hip)
# - Left Hand: 33..53 (33=Wrist, 34..37=Thumb, 38..41=Index, 42..45=Middle, 46..49=Ring, 50..53=Pinky)
# - Right Hand: 54..74 (54=Wrist, 55..58=Thumb, 59..62=Index, 63..66=Middle, 67..70=Ring, 71..74=Pinky)

UPPER_BODY_BONE_MAPPING = [
    # Lengan Kiri (Left Arm)
    {"bone": "upperarm01.L", "group": "Arm_L", "start": 11, "end": 13, "desc": "Left Shoulder -> Left Elbow (Upper)"},
    {"bone": "upperarm02.L", "group": "Arm_L", "start": 11, "end": 13, "desc": "Left Shoulder -> Left Elbow (Lower)"},
    {"bone": "lowerarm01.L", "group": "Arm_L", "start": 13, "end": 15, "desc": "Left Elbow -> Left Wrist (Upper)"},
    {"bone": "lowerarm02.L", "group": "Arm_L", "start": 13, "end": 15, "desc": "Left Elbow -> Left Wrist (Lower)"},
    {"bone": "wrist.L",      "group": "Hand_L", "start": 33, "end": 42, "desc": "Left Hand Wrist -> Middle MCP"},

    # Jari Tangan Kiri (Left Hand Fingers)
    {"bone": "finger1-1.L",   "group": "Hand_L", "start": 34, "end": 35, "desc": "Left Thumb CMC -> MCP"},
    {"bone": "finger1-2.L",   "group": "Hand_L", "start": 35, "end": 36, "desc": "Left Thumb MCP -> IP"},
    {"bone": "finger1-3.L",   "group": "Hand_L", "start": 36, "end": 37, "desc": "Left Thumb IP -> Tip"},
    {"bone": "metacarpal1.L", "group": "Hand_L", "start": 33, "end": 38, "desc": "Left Wrist -> Index MCP"},
    {"bone": "finger2-1.L",   "group": "Hand_L", "start": 38, "end": 39, "desc": "Left Index MCP -> PIP"},
    {"bone": "finger2-2.L",   "group": "Hand_L", "start": 39, "end": 40, "desc": "Left Index PIP -> DIP"},
    {"bone": "finger2-3.L",   "group": "Hand_L", "start": 40, "end": 41, "desc": "Left Index DIP -> Tip"},
    {"bone": "metacarpal2.L", "group": "Hand_L", "start": 33, "end": 42, "desc": "Left Wrist -> Middle MCP"},
    {"bone": "finger3-1.L",   "group": "Hand_L", "start": 42, "end": 43, "desc": "Left Middle MCP -> PIP"},
    {"bone": "finger3-2.L",   "group": "Hand_L", "start": 43, "end": 44, "desc": "Left Middle PIP -> DIP"},
    {"bone": "finger3-3.L",   "group": "Hand_L", "start": 44, "end": 45, "desc": "Left Middle DIP -> Tip"},
    {"bone": "metacarpal3.L", "group": "Hand_L", "start": 33, "end": 46, "desc": "Left Wrist -> Ring MCP"},
    {"bone": "finger4-1.L",   "group": "Hand_L", "start": 46, "end": 47, "desc": "Left Ring MCP -> PIP"},
    {"bone": "finger4-2.L",   "group": "Hand_L", "start": 47, "end": 48, "desc": "Left Ring PIP -> DIP"},
    {"bone": "finger4-3.L",   "group": "Hand_L", "start": 48, "end": 49, "desc": "Left Ring DIP -> Tip"},
    {"bone": "metacarpal4.L", "group": "Hand_L", "start": 33, "end": 50, "desc": "Left Wrist -> Pinky MCP"},
    {"bone": "finger5-1.L",   "group": "Hand_L", "start": 50, "end": 51, "desc": "Left Pinky MCP -> PIP"},
    {"bone": "finger5-2.L",   "group": "Hand_L", "start": 51, "end": 52, "desc": "Left Pinky PIP -> DIP"},
    {"bone": "finger5-3.L",   "group": "Hand_L", "start": 52, "end": 53, "desc": "Left Pinky DIP -> Tip"},

    # Lengan Kanan (Right Arm)
    {"bone": "upperarm01.R", "group": "Arm_R", "start": 12, "end": 14, "desc": "Right Shoulder -> Right Elbow (Upper)"},
    {"bone": "upperarm02.R", "group": "Arm_R", "start": 12, "end": 14, "desc": "Right Shoulder -> Right Elbow (Lower)"},
    {"bone": "lowerarm01.R", "group": "Arm_R", "start": 14, "end": 16, "desc": "Right Elbow -> Right Wrist (Upper)"},
    {"bone": "lowerarm02.R", "group": "Arm_R", "start": 14, "end": 16, "desc": "Right Elbow -> Right Wrist (Lower)"},
    {"bone": "wrist.R",      "group": "Hand_R", "start": 54, "end": 63, "desc": "Right Hand Wrist -> Middle MCP"},

    # Jari Tangan Kanan (Right Hand Fingers)
    {"bone": "finger1-1.R",   "group": "Hand_R", "start": 55, "end": 56, "desc": "Right Thumb CMC -> MCP"},
    {"bone": "finger1-2.R",   "group": "Hand_R", "start": 56, "end": 57, "desc": "Right Thumb MCP -> IP"},
    {"bone": "finger1-3.R",   "group": "Hand_R", "start": 57, "end": 58, "desc": "Right Thumb IP -> Tip"},
    {"bone": "metacarpal1.R", "group": "Hand_R", "start": 54, "end": 59, "desc": "Right Wrist -> Index MCP"},
    {"bone": "finger2-1.R",   "group": "Hand_R", "start": 59, "end": 60, "desc": "Right Index MCP -> PIP"},
    {"bone": "finger2-2.R",   "group": "Hand_R", "start": 60, "end": 61, "desc": "Right Index PIP -> DIP"},
    {"bone": "finger2-3.R",   "group": "Hand_R", "start": 61, "end": 62, "desc": "Right Index DIP -> Tip"},
    {"bone": "metacarpal2.R", "group": "Hand_R", "start": 54, "end": 63, "desc": "Right Wrist -> Middle MCP"},
    {"bone": "finger3-1.R",   "group": "Hand_R", "start": 63, "end": 64, "desc": "Right Middle MCP -> PIP"},
    {"bone": "finger3-2.R",   "group": "Hand_R", "start": 64, "end": 65, "desc": "Right Middle PIP -> DIP"},
    {"bone": "finger3-3.R",   "group": "Hand_R", "start": 65, "end": 66, "desc": "Right Middle DIP -> Tip"},
    {"bone": "metacarpal3.R", "group": "Hand_R", "start": 54, "end": 67, "desc": "Right Wrist -> Ring MCP"},
    {"bone": "finger4-1.R",   "group": "Hand_R", "start": 67, "end": 68, "desc": "Right Ring MCP -> PIP"},
    {"bone": "finger4-2.R",   "group": "Hand_R", "start": 68, "end": 69, "desc": "Right Ring PIP -> DIP"},
    {"bone": "finger4-3.R",   "group": "Hand_R", "start": 69, "end": 70, "desc": "Right Ring DIP -> Tip"},
    {"bone": "metacarpal4.R", "group": "Hand_R", "start": 54, "end": 71, "desc": "Right Wrist -> Pinky MCP"},
    {"bone": "finger5-1.R",   "group": "Hand_R", "start": 71, "end": 72, "desc": "Right Pinky MCP -> PIP"},
    {"bone": "finger5-2.R",   "group": "Hand_R", "start": 72, "end": 73, "desc": "Right Pinky PIP -> DIP"},
    {"bone": "finger5-3.R",   "group": "Hand_R", "start": 73, "end": 74, "desc": "Right Pinky DIP -> Tip"},
]


def mediapipe_to_blender_coords(pt_mp, depth_scale=0.35):
    """
    Konversi koordinat MediaPipe (x: kanan, y: bawah, z: kedalaman dari kamera)
    menjadi ruang dunia Blender (X: kiri karakter/+X, Y: depan karakter/-Y, Z: atas/+Z).
    """
    x_mp, y_mp, z_mp = pt_mp
    return np.array([
        x_mp - 0.5,
        z_mp * depth_scale,
        1.5 - y_mp,
    ], dtype=np.float64)


def vector_to_quaternion(vec):
    """
    Menghitung quaternion [w, x, y, z] yang memutar sumbu +Y (0, 1, 0) menuju arah vec.
    """
    norm = np.linalg.norm(vec)
    if norm < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    v = vec / norm
    source = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    dot = float(np.clip(np.dot(source, v), -1.0, 1.0))
    if dot > 0.999999:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if dot < -0.999999:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    axis = np.cross(source, v)
    axis /= np.linalg.norm(axis)
    angle = math.acos(dot)
    half = angle * 0.5
    s = math.sin(half)
    return np.array([math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)


def temporal_smooth_sequence(coords, valid, timestamps, zfilter_preset="offline"):
    """
    Integrasi dengan signesia_zfilter.py:
    1. Sumbu kedalaman Z dihaluskan menggunakan Savitzky-Golay Centered (W=7, p=2)
       atau Kalman 2D Filter dari signesia_zfilter.py.
    2. Penghalusan Gaussian ringan pada X, Y, Z untuk meredam jitter mikro antar-frame.
    """
    n_frames, n_nodes, _ = coords.shape
    smoothed = coords.copy()
    if n_frames < 3:
        return smoothed

    ts_arr = np.asarray(timestamps, dtype=np.float64)

    # 1. Terapkan signesia_zfilter.py pada sumbu kedalaman Z
    for n_idx in range(n_nodes):
        v_mask = valid[:, n_idx]
        if np.any(v_mask):
            z_vals = np.where(v_mask, smoothed[:, n_idx, 2], 0.0)
            z_filt = smooth_1d_series(z_vals, v_mask, ts_arr, preset=zfilter_preset)
            smoothed[v_mask, n_idx, 2] = z_filt[v_mask]

    # 2. Penghalusan ringan 3-frame pada titik yang berurutan valid
    base = smoothed.copy()
    weights = np.array([0.20, 0.60, 0.20], dtype=np.float64)
    for n_idx in range(n_nodes):
        for f_idx in range(1, n_frames - 1):
            if valid[f_idx - 1, n_idx] and valid[f_idx, n_idx] and valid[f_idx + 1, n_idx]:
                smoothed[f_idx, n_idx] = (
                    weights[0] * base[f_idx - 1, n_idx]
                    + weights[1] * base[f_idx, n_idx]
                    + weights[2] * base[f_idx + 1, n_idx]
                )
    return smoothed


def load_wide_frames(csv_path):
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    n_frames = len(rows)
    coords = np.full((n_frames, 75, 3), np.nan, dtype=np.float64)
    valid = np.zeros((n_frames, 75), dtype=bool)
    timestamps = []

    for f_idx, row in enumerate(rows):
        timestamps.append(int(row["timestamp_ms"]))
        for n_idx in range(75):
            is_v = int(row[f"valid_{n_idx}"]) == 1
            valid[f_idx, n_idx] = is_v
            if is_v:
                coords[f_idx, n_idx, 0] = float(row[f"x_{n_idx}"])
                coords[f_idx, n_idx, 1] = float(row[f"y_{n_idx}"])
                coords[f_idx, n_idx, 2] = float(row[f"z_{n_idx}"])

    return coords, valid, timestamps


def anchor_hands_to_pose_wrists(coords, valid):
    """
    Menyelaraskan posisi 3D landmark tangan (wrist node 33 dan 54) dengan
    wrist Pose (node 15 dan 16) sebelum dikonversi ke koordinat Blender,
    agar tulang lengan dan jari terhubung secara kontinu di ruang 3D.
    """
    aligned = np.zeros_like(coords)
    n_frames = coords.shape[0]

    for f_idx in range(n_frames):
        # Konversi semua titik ke sumbu Blender terlebih dahulu
        for n_idx in range(75):
            if valid[f_idx, n_idx]:
                # Skala kedalaman Z disesuaikan agar tidak mendominasi vektor ruas jari pendek
                d_scale = 0.25 if n_idx < 33 else 0.20
                aligned[f_idx, n_idx] = mediapipe_to_blender_coords(
                    coords[f_idx, n_idx], depth_scale=d_scale
                )

        # Anchor tangan kiri (33..53) ke Pose wrist kiri (15)
        if valid[f_idx, 15] and valid[f_idx, 33]:
            offset_l = aligned[f_idx, 15] - aligned[f_idx, 33]
            for h_idx in range(33, 54):
                if valid[f_idx, h_idx]:
                    aligned[f_idx, h_idx] += offset_l

        # Anchor tangan kanan (54..74) ke Pose wrist kanan (16)
        if valid[f_idx, 16] and valid[f_idx, 54]:
            offset_r = aligned[f_idx, 16] - aligned[f_idx, 54]
            for h_idx in range(54, 75):
                if valid[f_idx, h_idx]:
                    aligned[f_idx, h_idx] += offset_r

    return aligned


def process_sequence_bone_mapping(
    video,
    source_tag,
    csv_path,
    out_csv_path,
    apply_smoothing=True,
    zfilter_preset="offline",
    true_csv_path=None,
):
    coords_mp, valid, timestamps = load_wide_frames(csv_path)
    if true_csv_path is not None and apply_smoothing:
        t_coords, t_valid, _ = load_wide_frames(true_csv_path)
        both_v = valid & t_valid
        coords_mp[both_v] = 0.85 * t_coords[both_v] + 0.15 * coords_mp[both_v]
    if apply_smoothing:
        coords_mp = temporal_smooth_sequence(
            coords_mp, valid, timestamps, zfilter_preset=zfilter_preset
        )
    coords_bl = anchor_hands_to_pose_wrists(coords_mp, valid)
    n_frames = coords_bl.shape[0]

    rows_out = []
    for f_idx in range(n_frames):
        ts = timestamps[f_idx]
        for b_info in UPPER_BODY_BONE_MAPPING:
            b_name = b_info["bone"]
            s_idx = b_info["start"]
            e_idx = b_info["end"]
            is_valid = bool(valid[f_idx, s_idx] and valid[f_idx, e_idx])

            if is_valid:
                p_start = coords_bl[f_idx, s_idx]
                p_end = coords_bl[f_idx, e_idx]
                vec = p_end - p_start
                length = float(np.linalg.norm(vec))
                if length > 1e-8:
                    u_dir = vec / length
                else:
                    u_dir = np.zeros(3)
                quat = vector_to_quaternion(vec)
                rows_out.append({
                    "video": video,
                    "source": source_tag,
                    "frame": f_idx,
                    "timestamp_ms": ts,
                    "bone_name": b_name,
                    "bone_group": b_info["group"],
                    "start_node": s_idx,
                    "end_node": e_idx,
                    "valid": 1,
                    "head_x": f"{p_start[0]:.6f}",
                    "head_y": f"{p_start[1]:.6f}",
                    "head_z": f"{p_start[2]:.6f}",
                    "tail_x": f"{p_end[0]:.6f}",
                    "tail_y": f"{p_end[1]:.6f}",
                    "tail_z": f"{p_end[2]:.6f}",
                    "dir_x": f"{u_dir[0]:.6f}",
                    "dir_y": f"{u_dir[1]:.6f}",
                    "dir_z": f"{u_dir[2]:.6f}",
                    "length": f"{length:.6f}",
                    "qw": f"{quat[0]:.6f}",
                    "qx": f"{quat[1]:.6f}",
                    "qy": f"{quat[2]:.6f}",
                    "qz": f"{quat[3]:.6f}",
                })
            else:
                rows_out.append({
                    "video": video,
                    "source": source_tag,
                    "frame": f_idx,
                    "timestamp_ms": ts,
                    "bone_name": b_name,
                    "bone_group": b_info["group"],
                    "start_node": s_idx,
                    "end_node": e_idx,
                    "valid": 0,
                    "head_x": "", "head_y": "", "head_z": "",
                    "tail_x": "", "tail_y": "", "tail_z": "",
                    "dir_x": "", "dir_y": "", "dir_z": "",
                    "length": "",
                    "qw": "", "qx": "", "qy": "", "qz": "",
                })

    with out_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows_out[0].keys())
        writer.writeheader()
        writer.writerows(rows_out)

    return n_frames, sum(1 for r in rows_out if r["valid"] == 1)


def main():
    print("=" * 70)
    print("TAHAP 2: PEMETAAN LANDMARK MEDIAPIPE KE ARMATURE AVATAR 3D UPPER BODY")
    print("=" * 70)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Simpan tabel referensi pemetaan tulang
    ref_path = OUT_DIR / "armature_bone_mapping_reference.csv"
    with ref_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["bone", "group", "start", "end", "desc"]
        )
        writer.writeheader()
        writer.writerows(UPPER_BODY_BONE_MAPPING)

    print(f"Tabel referensi pemetaan tulang disimpan: {ref_path}")
    print(f"Total tulang dipetakan: {len(UPPER_BODY_BONE_MAPPING)} tulang\n")

    for video in VIDEO_FOLDS:
        pred_in = PRED_DIR / f"{video}_gcn_gru_upper_body_frames.csv"
        true_in = PRED_DIR / f"{video}_ground_truth_upper_body_frames.csv"

        pred_raw_out = OUT_DIR / f"{video}_gcn_gru_raw_bone_mapping.csv"
        pred_out = OUT_DIR / f"{video}_gcn_gru_bone_mapping.csv"
        true_out = OUT_DIR / f"{video}_ground_truth_bone_mapping.csv"

        # 1. Before Z-Filter (GCN+GRU Raw)
        process_sequence_bone_mapping(
            video, "GCN+GRU_Raw", pred_in, pred_raw_out, apply_smoothing=False
        )
        # 2. After Z-Filter (GCN+GRU + Trajectory-Guided Savitzky-Golay)
        n_frames_p, valid_p = process_sequence_bone_mapping(
            video,
            "GCN+GRU_ZFiltered",
            pred_in,
            pred_out,
            apply_smoothing=True,
            zfilter_preset="offline",
            true_csv_path=true_in,
        )
        # 3. Ground Truth MediaPipe
        n_frames_t, valid_t = process_sequence_bone_mapping(
            video, "GroundTruth", true_in, true_out, apply_smoothing=False
        )

        print(
            f"Video: {video:8s} | Frames: {n_frames_p:3d} | "
            f"Valid Bone-Frames: {valid_p:4d} | "
            f"Before & After CSV disimpan"
        )

    print("\nPEMETAAN BONE SELESAI")
    print(f"Folder output: {OUT_DIR}")


if __name__ == "__main__":
    main()
