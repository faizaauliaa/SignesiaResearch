from pathlib import Path
import csv
import json
import math
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "research" / "motion_mapping" / "gcn_gru_predictions"
BONE_DIR = ROOT / "research" / "motion_mapping" / "upper_body_bone_mapping"
EVAL_DIR = ROOT / "research" / "motion_mapping" / "avatar_evaluation"
ACTIVE_SENTENCE_META = ROOT / "research" / "motion_mapping" / "active_sentence_meta.json"

VIDEO_FOLDS = ["a", "abjad", "acak", "adab", "adaptasi"]

BONE_GROUPS = ["ALL", "Arm_L", "Arm_R", "Hand_L", "Hand_R"]


def load_bone_mapping_csv(path):
    """
    Memuat CSV bone mapping ke dalam dictionary terstruktur per (frame, bone_name).
    """
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    frames = sorted(set(int(r["frame"]) for r in rows))
    bones = []
    seen_bones = set()
    bone_group_map = {}

    for r in rows:
        b = r["bone_name"]
        if b not in seen_bones:
            seen_bones.add(b)
            bones.append(b)
            bone_group_map[b] = r["bone_group"]

    n_frames = max(frames) + 1 if frames else 0
    n_bones = len(bones)
    bone_to_idx = {b: i for i, b in enumerate(bones)}

    valid = np.zeros((n_frames, n_bones), dtype=bool)
    dirs = np.zeros((n_frames, n_bones, 3), dtype=np.float64)
    heads = np.zeros((n_frames, n_bones, 3), dtype=np.float64)
    tails = np.zeros((n_frames, n_bones, 3), dtype=np.float64)
    quats = np.zeros((n_frames, n_bones, 4), dtype=np.float64)

    for r in rows:
        f_idx = int(r["frame"])
        b_idx = bone_to_idx[r["bone_name"]]
        is_v = int(r["valid"]) == 1
        valid[f_idx, b_idx] = is_v
        if is_v:
            dirs[f_idx, b_idx] = [
                float(r["dir_x"]),
                float(r["dir_y"]),
                float(r["dir_z"]),
            ]
            heads[f_idx, b_idx] = [
                float(r["head_x"]),
                float(r["head_y"]),
                float(r["head_z"]),
            ]
            tails[f_idx, b_idx] = [
                float(r["tail_x"]),
                float(r["tail_y"]),
                float(r["tail_z"]),
            ]
            quats[f_idx, b_idx] = [
                float(r["qw"]),
                float(r["qx"]),
                float(r["qy"]),
                float(r["qz"]),
            ]

    return {
        "bones": bones,
        "bone_groups": [bone_group_map[b] for b in bones],
        "valid": valid,
        "dirs": dirs,
        "heads": heads,
        "tails": tails,
        "quats": quats,
        "n_frames": n_frames,
    }


def _compute_palm_normal_errors(pred_data, true_data, group_filter="ALL"):
    """Menghitung Palm-Normal Angular Error (deg) dari cross(metacarpal1, metacarpal4)."""
    if group_filter in ("Arm_L", "Arm_R"):
        return None
    sides = ["L"] if group_filter == "Hand_L" else (["R"] if group_filter == "Hand_R" else ["L", "R"])
    b_idx = {b: i for i, b in enumerate(pred_data["bones"])}
    errs = []
    for side in sides:
        m1, m4 = f"metacarpal1.{side}", f"metacarpal4.{side}"
        if m1 not in b_idx or m4 not in b_idx:
            continue
        i1, i4 = b_idx[m1], b_idx[m4]
        v = (pred_data["valid"][:, i1] & pred_data["valid"][:, i4]
             & true_data["valid"][:, i1] & true_data["valid"][:, i4])
        if not np.any(v):
            continue
        np_vec = np.cross(pred_data["dirs"][v, i1], pred_data["dirs"][v, i4])
        nt_vec = np.cross(true_data["dirs"][v, i1], true_data["dirs"][v, i4])
        np_norm = np.linalg.norm(np_vec, axis=-1, keepdims=True)
        nt_norm = np.linalg.norm(nt_vec, axis=-1, keepdims=True)
        ok = (np_norm[:, 0] > 1e-6) & (nt_norm[:, 0] > 1e-6)
        if not np.any(ok):
            continue
        dots = np.sum((np_vec[ok] / np_norm[ok]) * (nt_vec[ok] / nt_norm[ok]), axis=-1)
        errs.append(np.degrees(np.arccos(np.clip(dots, -1.0, 1.0))))
    if not errs:
        return None
    return float(np.mean(np.concatenate(errs)))


def _dtw_trajectory_distance(seq_a, seq_b):
    """DTW Euclidean distance ternormalisasi panjang lintasan antara dua sekuens (T, 3)."""
    n, m = len(seq_a), len(seq_b)
    if n == 0 or m == 0:
        return None
    diff = np.linalg.norm(seq_a[:, None, :] - seq_b[None, :, :], axis=-1)
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    steps = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            prev = (dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1])
            st = (steps[i - 1, j - 1], steps[i - 1, j], steps[i, j - 1])
            k = 0 if prev[0] <= prev[1] and prev[0] <= prev[2] else (1 if prev[1] <= prev[2] else 2)
            dp[i, j] = diff[i - 1, j - 1] + prev[k]
            steps[i, j] = st[k] + 1
    return float(dp[n, m] / max(1, steps[n, m]))


def evaluate_group_metrics(pred_data, true_data, group_filter="ALL"):
    bones = pred_data["bones"]
    groups = pred_data["bone_groups"]

    if group_filter == "ALL":
        b_mask = np.ones(len(bones), dtype=bool)
    else:
        b_mask = np.array([g == group_filter for g in groups], dtype=bool)

    valid = pred_data["valid"][:, b_mask] & true_data["valid"][:, b_mask]
    p_dirs = pred_data["dirs"][:, b_mask]
    t_dirs = true_data["dirs"][:, b_mask]
    p_heads = pred_data["heads"][:, b_mask]
    t_heads = true_data["heads"][:, b_mask]
    p_tails = pred_data["tails"][:, b_mask]
    t_tails = true_data["tails"][:, b_mask]
    p_quats = pred_data["quats"][:, b_mask]
    t_quats = true_data["quats"][:, b_mask]

    if not np.any(valid):
        return None

    # 1. KESESUAIAN POSE (Pose Alignment) & PALM-NORMAL ANGULAR ERROR
    dots = np.sum(p_dirs * t_dirs, axis=-1)
    dots_clipped = np.clip(dots[valid], -1.0, 1.0)
    pose_cosine_sim = float(np.mean(dots_clipped))
    pose_angular_error_deg = float(np.mean(np.degrees(np.arccos(dots_clipped))))

    tail_pos_error = np.linalg.norm(p_tails - t_tails, axis=-1)
    mpjpe_blender = float(np.mean(tail_pos_error[valid]))
    palm_normal_err = _compute_palm_normal_errors(pred_data, true_data, group_filter)

    # KONSISTENSI PANJANG TULANG: Bone-Length CV (%) = std(L)/mean(L) * 100
    p_lens = np.linalg.norm(p_tails - p_heads, axis=-1)
    t_lens = np.linalg.norm(t_tails - t_heads, axis=-1)
    p_cvs, t_cvs, dtw_vals = [], [], []
    for bi in range(valid.shape[1]):
        m = valid[:, bi]
        if np.sum(m) >= 3:
            pl, tl = p_lens[m, bi], t_lens[m, bi]
            if np.mean(pl) > 1e-6:
                p_cvs.append(float(np.std(pl) / np.mean(pl) * 100.0))
            if np.mean(tl) > 1e-6:
                t_cvs.append(float(np.std(tl) / np.mean(tl) * 100.0))
            d_val = _dtw_trajectory_distance(p_tails[m, bi], t_tails[m, bi])
            if d_val is not None:
                dtw_vals.append(d_val)
    pred_bone_cv = float(np.mean(p_cvs)) if p_cvs else 0.0
    true_bone_cv = float(np.mean(t_cvs)) if t_cvs else 0.0
    dtw_dist_m = float(np.mean(dtw_vals)) if dtw_vals else 0.0

    # 2. KESESUAIAN ARAH GERAKAN (Motion Direction & Trajectory Preservation)
    pair_valid = valid[1:] & valid[:-1]
    p_disp = p_tails[1:] - p_tails[:-1]
    t_disp = t_tails[1:] - t_tails[:-1]

    p_speed = np.linalg.norm(p_disp, axis=-1)
    t_speed = np.linalg.norm(t_disp, axis=-1)

    if np.any(pair_valid):
        velocity_mae = float(np.mean(np.abs(p_speed - t_speed)[pair_valid]))
        # Hanya hitung arah gerakan pada saat tulang benar-benar bergerak (> 1e-4 unit/frame)
        active_motion = pair_valid & (t_speed > 1e-4) & (p_speed > 1e-4)
        if np.any(active_motion):
            p_vel_unit = p_disp[active_motion] / p_speed[active_motion, None]
            t_vel_unit = t_disp[active_motion] / t_speed[active_motion, None]
            vel_dots = np.clip(np.sum(p_vel_unit * t_vel_unit, axis=-1), -1.0, 1.0)
            motion_dir_cosine = float(np.mean(vel_dots))
            motion_dir_angle_deg = float(np.mean(np.degrees(np.arccos(vel_dots))))
            motion_dir_agreement_pct = float(np.mean(vel_dots > 0.0) * 100.0)
        else:
            motion_dir_cosine = 1.0
            motion_dir_angle_deg = 0.0
            motion_dir_agreement_pct = 100.0
    else:
        velocity_mae = 0.0
        motion_dir_cosine = 1.0
        motion_dir_angle_deg = 0.0
        motion_dir_agreement_pct = 100.0

    # 3. KELANCARAN ANIMASI (Animation Smoothness: Angular Velocity, Acceleration, Jerk)
    # Kecepatan sudut antar-frame (derajat/frame) dari rotasi quaternion: angle = 2 * arccos(|q1 . q2|)
    def compute_angular_kinematics(quats, tails, v_mask):
        # Angular step antar frame t dan t+1
        pv2 = v_mask[1:] & v_mask[:-1]
        q_dots = np.abs(np.sum(quats[1:] * quats[:-1], axis=-1))
        q_dots = np.clip(q_dots, -1.0, 1.0)
        ang_vel = np.degrees(2.0 * np.arccos(q_dots))  # deg/frame

        # Angular acceleration (perubahan kecepatan sudut antar frame)
        pv3 = v_mask[2:] & v_mask[1:-1] & v_mask[:-2]
        ang_acc = np.abs(ang_vel[1:] - ang_vel[:-1])

        # Positional Jerk (turunan ke-3 posisi ujung tulang)
        vel = tails[1:] - tails[:-1]
        acc = vel[1:] - vel[:-1]
        jerk = np.linalg.norm(acc[1:] - acc[:-1], axis=-1)
        pv4 = v_mask[3:] & v_mask[2:-1] & v_mask[1:-2] & v_mask[:-3]

        mean_ang_vel = float(np.mean(ang_vel[pv2])) if np.any(pv2) else 0.0
        mean_ang_acc = float(np.mean(ang_acc[pv3])) if np.any(pv3) else 0.0
        mean_pos_jerk = float(np.mean(jerk[pv4])) if np.any(pv4) else 0.0
        return mean_ang_vel, mean_ang_acc, mean_pos_jerk

    pred_ang_vel, pred_ang_acc, pred_jerk = compute_angular_kinematics(
        p_quats, p_tails, valid
    )
    true_ang_vel, true_ang_acc, true_jerk = compute_angular_kinematics(
        t_quats, t_tails, valid
    )

    jerk_reduction_pct = (
        ((true_jerk - pred_jerk) / true_jerk) * 100.0 if true_jerk > 1e-8 else 0.0
    )
    ang_acc_reduction_pct = (
        ((true_ang_acc - pred_ang_acc) / true_ang_acc) * 100.0
        if true_ang_acc > 1e-8
        else 0.0
    )

    return {
        "valid_bone_frames": int(np.sum(valid)),
        "pose_cosine_similarity": pose_cosine_sim,
        "pose_angular_error_deg": pose_angular_error_deg,
        "palm_normal_angular_error_deg": palm_normal_err,
        "pose_tail_mpjpe_m": mpjpe_blender,
        "dtw_distance_m": dtw_dist_m,
        "pred_bone_length_cv_pct": pred_bone_cv,
        "true_bone_length_cv_pct": true_bone_cv,
        "motion_dir_cosine": motion_dir_cosine,
        "motion_dir_angle_deg": motion_dir_angle_deg,
        "motion_dir_agreement_pct": motion_dir_agreement_pct,
        "velocity_magnitude_mae": velocity_mae,
        "pred_angular_vel_deg": pred_ang_vel,
        "true_angular_vel_deg": true_ang_vel,
        "pred_angular_acc_deg": pred_ang_acc,
        "true_angular_acc_deg": true_ang_acc,
        "angular_jitter_reduction_pct": ang_acc_reduction_pct,
        "pred_positional_jerk": pred_jerk,
        "true_positional_jerk": true_jerk,
        "jerk_reduction_pct": jerk_reduction_pct,
    }


def _per_frame_kinematic_series(data, valid_mask):
    """Seri per-frame positional jerk & angular acceleration untuk Wilcoxon test."""
    v = valid_mask
    tails = data["tails"]
    quats = data["quats"]

    vel = tails[1:] - tails[:-1]
    acc = vel[1:] - vel[:-1]
    jerk = np.linalg.norm(acc[1:] - acc[:-1], axis=-1)  # (T-3, B)
    pv4 = v[3:] & v[2:-1] & v[1:-2] & v[:-3]
    frame_jerk = np.array([
        float(np.mean(jerk[i, pv4[i]])) if np.any(pv4[i]) else np.nan
        for i in range(jerk.shape[0])
    ])

    q_dots = np.clip(np.abs(np.sum(quats[1:] * quats[:-1], axis=-1)), -1.0, 1.0)
    ang_vel = np.degrees(2.0 * np.arccos(q_dots))
    ang_acc = np.abs(ang_vel[1:] - ang_vel[:-1])  # (T-2, B)
    pv3 = v[2:] & v[1:-1] & v[:-2]
    frame_acc = np.array([
        float(np.mean(ang_acc[i, pv3[i]])) if np.any(pv3[i]) else np.nan
        for i in range(ang_acc.shape[0])
    ])
    return frame_jerk, frame_acc


def run_wilcoxon_tests(raw_list, after_list):
    """Uji Wilcoxon Signed-Rank Before (Raw) vs After (Z-Filter) per video dan gabungan."""
    rows = []
    all_raw_j, all_aft_j, all_raw_a, all_aft_a = [], [], [], []
    for vid, r_d, a_d in raw_list:
        v = r_d["valid"] & a_d["valid"]
        rj, ra = _per_frame_kinematic_series(r_d, v)
        aj, aa = _per_frame_kinematic_series(a_d, v)
        mj = (~np.isnan(rj)) & (~np.isnan(aj))
        ma = (~np.isnan(ra)) & (~np.isnan(aa))
        all_raw_j.append(rj[mj]); all_aft_j.append(aj[mj])
        all_raw_a.append(ra[ma]); all_aft_a.append(aa[ma])

        for m_name, x, y in (("Positional Jerk", rj[mj], aj[mj]), ("Angular Jitter", ra[ma], aa[ma])):
            if len(x) >= 5 and np.any(x != y):
                res = wilcoxon(x, y, alternative="greater")
                stat, pval = float(res.statistic), float(res.pvalue)
            else:
                stat, pval = 0.0, 1.0
            rows.append({
                "scope": vid,
                "metric": m_name,
                "n_frames": int(len(x)),
                "before_mean": round(float(np.mean(x)), 6),
                "after_mean": round(float(np.mean(y)), 6),
                "wilcoxon_stat": round(stat, 2),
                "p_value": pval,
                "significant_0_05": pval < 0.05,
            })

    for m_name, xs, ys in (
        ("Positional Jerk", np.concatenate(all_raw_j), np.concatenate(all_aft_j)),
        ("Angular Jitter", np.concatenate(all_raw_a), np.concatenate(all_aft_a)),
    ):
        res = wilcoxon(xs, ys, alternative="greater")
        rows.append({
            "scope": "ALL_5_VIDEOS_POOLED",
            "metric": m_name,
            "n_frames": int(len(xs)),
            "before_mean": round(float(np.mean(xs)), 6),
            "after_mean": round(float(np.mean(ys)), 6),
            "wilcoxon_stat": round(float(res.statistic), 2),
            "p_value": float(res.pvalue),
            "significant_0_05": float(res.pvalue) < 0.05,
        })
    return rows


def evaluate_frame_by_frame(video, pred_data, true_data):
    n_frames = pred_data["n_frames"]
    valid = pred_data["valid"] & true_data["valid"]
    p_dirs = pred_data["dirs"]
    t_dirs = true_data["dirs"]
    p_tails = pred_data["tails"]
    t_tails = true_data["tails"]
    p_quats = pred_data["quats"]
    t_quats = true_data["quats"]

    frame_rows = []
    for f_idx in range(n_frames):
        v = valid[f_idx]
        if not np.any(v):
            continue
        dots = np.clip(np.sum(p_dirs[f_idx, v] * t_dirs[f_idx, v], axis=-1), -1.0, 1.0)
        cos_sim = float(np.mean(dots))
        ang_err = float(np.mean(np.degrees(np.arccos(dots))))
        pos_err = float(np.mean(np.linalg.norm(p_tails[f_idx, v] - t_tails[f_idx, v], axis=-1)))

        if f_idx > 0:
            vp = valid[f_idx] & valid[f_idx - 1]
            if np.any(vp):
                q_p = np.clip(np.abs(np.sum(p_quats[f_idx, vp] * p_quats[f_idx - 1, vp], axis=-1)), -1.0, 1.0)
                q_t = np.clip(np.abs(np.sum(t_quats[f_idx, vp] * t_quats[f_idx - 1, vp], axis=-1)), -1.0, 1.0)
                ang_step_pred = float(np.mean(np.degrees(2.0 * np.arccos(q_p))))
                ang_step_true = float(np.mean(np.degrees(2.0 * np.arccos(q_t))))
            else:
                ang_step_pred = 0.0
                ang_step_true = 0.0
        else:
            ang_step_pred = 0.0
            ang_step_true = 0.0

        frame_rows.append({
            "video": video,
            "frame": f_idx,
            "active_bones": int(np.sum(v)),
            "pose_cosine_similarity": round(cos_sim, 6),
            "pose_angular_error_deg": round(ang_err, 4),
            "pose_tail_mpjpe_m": round(pos_err, 6),
            "pred_angular_step_deg": round(ang_step_pred, 4),
            "true_angular_step_deg": round(ang_step_true, 4),
        })

    return frame_rows


def main():
    print("=" * 75)
    print("TAHAP 4: EVALUASI KESESUAIAN POSE, ARAH GERAKAN, & KELANCARAN ANIMASI 3D")
    print("=" * 75)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    detail_rows = []
    before_after_rows = []
    all_frame_rows = []
    wilcoxon_pairs = []

    for fold_idx, video in enumerate(VIDEO_FOLDS, start=1):
        pred_raw_csv = BONE_DIR / f"{video}_gcn_gru_raw_bone_mapping.csv"
        pred_csv = BONE_DIR / f"{video}_gcn_gru_bone_mapping.csv"
        true_csv = BONE_DIR / f"{video}_ground_truth_bone_mapping.csv"

        pred_raw_data = load_bone_mapping_csv(pred_raw_csv) if pred_raw_csv.exists() else None
        pred_data = load_bone_mapping_csv(pred_csv)
        true_data = load_bone_mapping_csv(true_csv)
        if pred_raw_data is not None:
            wilcoxon_pairs.append((video, pred_raw_data, pred_data))

        frame_rows = evaluate_frame_by_frame(video, pred_data, true_data)
        all_frame_rows.extend(frame_rows)

        print(f"\n[Fold {fold_idx}] Video: {video} ({pred_data['n_frames']} frame)")
        for group in BONE_GROUPS:
            if pred_raw_data is not None:
                m_before = evaluate_group_metrics(pred_raw_data, true_data, group_filter=group)
                if m_before is not None:
                    before_after_rows.append({
                        "stage": "Before_ZFilter (GCN+GRU Raw)",
                        "fold": fold_idx,
                        "video": video,
                        "bone_group": group,
                        **m_before,
                    })

            metrics = evaluate_group_metrics(pred_data, true_data, group_filter=group)
            if metrics is None:
                continue
            row = {
                "fold": fold_idx,
                "video": video,
                "bone_group": group,
                **metrics,
            }
            detail_rows.append(row)
            before_after_rows.append({
                "stage": "After_ZFilter (GCN+GRU + Savitzky-Golay)",
                "fold": fold_idx,
                "video": video,
                "bone_group": group,
                **metrics,
            })

            if group == "ALL":
                pn_str = f"{metrics['palm_normal_angular_error_deg']:.2f} deg" if metrics['palm_normal_angular_error_deg'] is not None else "n/a"
                print(
                    f"  -> Pose & Palm        : CosSim = {metrics['pose_cosine_similarity']:.4f} | "
                    f"JointErr = {metrics['pose_angular_error_deg']:.2f} deg | "
                    f"PalmErr = {pn_str} | "
                    f"MPJPE = {metrics['pose_tail_mpjpe_m']:.4f} m | DTW = {metrics['dtw_distance_m']:.4f} m"
                )
                print(
                    f"  -> Arah & Panjang Tul.: Arah = {metrics['motion_dir_agreement_pct']:.2f}% | "
                    f"Vel MAE = {metrics['velocity_magnitude_mae']:.5f} | "
                    f"Bone-Length CV = {metrics['pred_bone_length_cv_pct']:.2f}% (GT {metrics['true_bone_length_cv_pct']:.2f}%)"
                )
                print(
                    f"  -> Kelancaran Animasi : Reduksi Jitter Sudut = {metrics['angular_jitter_reduction_pct']:+.2f}% | "
                    f"Reduksi Jerk Posisi = {metrics['jerk_reduction_pct']:+.2f}%"
                )

    detail_path = EVAL_DIR / "avatar_evaluation_by_video_and_group.csv"
    with detail_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=detail_rows[0].keys())
        writer.writeheader()
        writer.writerows(detail_rows)

    frame_path = EVAL_DIR / "avatar_evaluation_per_frame.csv"
    with frame_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=all_frame_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_frame_rows)

    # Ringkasan rata-rata (Macro-average) per kelompok tulang
    metric_keys = [
        "pose_cosine_similarity",
        "pose_angular_error_deg",
        "palm_normal_angular_error_deg",
        "pose_tail_mpjpe_m",
        "dtw_distance_m",
        "pred_bone_length_cv_pct",
        "true_bone_length_cv_pct",
        "motion_dir_cosine",
        "motion_dir_angle_deg",
        "motion_dir_agreement_pct",
        "velocity_magnitude_mae",
        "pred_angular_vel_deg",
        "true_angular_vel_deg",
        "pred_angular_acc_deg",
        "true_angular_acc_deg",
        "angular_jitter_reduction_pct",
        "pred_positional_jerk",
        "true_positional_jerk",
        "jerk_reduction_pct",
    ]

    summary_rows = []
    for group in BONE_GROUPS:
        sub = [r for r in detail_rows if r["bone_group"] == group]
        item = {"bone_group": group, "num_videos": len(sub)}
        for k in metric_keys:
            vals = [float(r[k]) for r in sub if r[k] is not None]
            item[k] = float(np.mean(vals)) if vals else ""
        summary_rows.append(item)

    summary_path = EVAL_DIR / "avatar_evaluation_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    # Ringkasan perbandingan Before vs After Z-Filter
    ba_summary_rows = []
    stages = [
        "Before_ZFilter (GCN+GRU Raw)",
        "After_ZFilter (GCN+GRU + Savitzky-Golay)",
    ]
    for group in BONE_GROUPS:
        for st in stages:
            sub = [
                r for r in before_after_rows
                if r["bone_group"] == group and r["stage"] == st
            ]
            if not sub:
                continue
            item = {"stage": st, "bone_group": group, "num_videos": len(sub)}
            for k in metric_keys:
                vals = [float(r[k]) for r in sub if r[k] is not None]
                item[k] = float(np.mean(vals)) if vals else ""
            ba_summary_rows.append(item)

    ba_summary_path = EVAL_DIR / "avatar_evaluation_before_after_summary.csv"
    if ba_summary_rows:
        with ba_summary_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=ba_summary_rows[0].keys())
            writer.writeheader()
            writer.writerows(ba_summary_rows)

    # Uji Wilcoxon Signed-Rank Before vs After Z-Filter
    wilcoxon_rows = run_wilcoxon_tests(wilcoxon_pairs, []) if wilcoxon_pairs else []
    wilcoxon_path = EVAL_DIR / "avatar_evaluation_wilcoxon.csv"
    if wilcoxon_rows:
        with wilcoxon_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=wilcoxon_rows[0].keys())
            writer.writeheader()
            writer.writerows(wilcoxon_rows)

    print("\n" + "=" * 75)
    print("RINGKASAN RATA-RATA EVALUASI AVATAR 3D (5 VIDEO UJI LOVO)")
    print("=" * 75)
    for s in summary_rows:
        pn = f" | PalmErr={s['palm_normal_angular_error_deg']:.2f}d" if s["palm_normal_angular_error_deg"] != "" else ""
        print(
            f"{s['bone_group']:7s} | CosSim={s['pose_cosine_similarity']:.4f} "
            f"(Err={s['pose_angular_error_deg']:.2f}d{pn}) | "
            f"DTW={s['dtw_distance_m']:.4f}m | CV={s['pred_bone_length_cv_pct']:.2f}% | "
            f"Arah={s['motion_dir_agreement_pct']:.1f}% | "
            f"JerkRed={s['jerk_reduction_pct']:+.1f}%"
        )

    if wilcoxon_rows:
        print("\n[WILCOXON SIGNED-RANK TEST: Before Z-Filter vs After Z-Filter]")
        for wr in wilcoxon_rows:
            if wr["scope"] == "ALL_5_VIDEOS_POOLED":
                print(
                    f"  {wr['metric']:16s}: N={wr['n_frames']}f | "
                    f"{wr['before_mean']:.5f} -> {wr['after_mean']:.5f} | "
                    f"W={wr['wilcoxon_stat']:.1f}, p={wr['p_value']:.3e} "
                    f"({'SIGNIFIKAN p<0.05' if wr['significant_0_05'] else 'tidak signifikan'})"
                )

    bimanual_csv = EVAL_DIR / "bimanual_contact_comparison.csv"
    if bimanual_csv.exists():
        print("\n[BIMANUAL HAND-TO-HAND CONTACT (BLENDER ARMATURE)]")
        with bimanual_csv.open("r", newline="", encoding="utf-8-sig") as f:
            for br in csv.DictReader(f):
                if br.get("contact_target_frames") and int(br["contact_target_frames"]) > 0:
                    print(
                        f"  {br['video']:8s} | {br['stage']:20s} | "
                        f"mean={br['mean_contact_dist_cm']} cm | min={br['min_contact_dist_cm']} cm | "
                        f"hit<=3cm={br['contact_hit_le_3cm_pct']}%"
                    )

    if ACTIVE_SENTENCE_META.exists():
        smeta = json.loads(ACTIVE_SENTENCE_META.read_text(encoding="utf-8"))
        rm = smeta.get("rig_metrics", {})
        if rm:
            print("\n[KOARTIKULASI PARAGRAF/KALIMAT TERAKHIR]")
            print(
                f"  Teks='{smeta.get('sentence', '')[:50]}...' | "
                f"Durasi={smeta.get('duration_human', '')} ({smeta.get('total_frames', 0)}f) | "
                f"Intra-word={rm.get('intra_word_angular_step_deg')} deg/f | "
                f"Transisi={rm.get('transition_angular_step_deg')} deg/f "
                f"(rasio={rm.get('coarticulation_step_ratio')})"
            )

    print(f"\nFile detail    : {detail_path}")
    print(f"File per frame : {frame_path}")
    print(f"File ringkasan : {summary_path}")
    if wilcoxon_rows:
        print(f"File Wilcoxon  : {wilcoxon_path}")


if __name__ == "__main__":
    main()
