from pathlib import Path
import csv
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "research" / "motion_mapping" / "gcn_gru_predictions"
BONE_DIR = ROOT / "research" / "motion_mapping" / "upper_body_bone_mapping"
EVAL_DIR = ROOT / "research" / "motion_mapping" / "avatar_evaluation"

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
    p_tails = pred_data["tails"][:, b_mask]
    t_tails = true_data["tails"][:, b_mask]
    p_quats = pred_data["quats"][:, b_mask]
    t_quats = true_data["quats"][:, b_mask]

    if not np.any(valid):
        return None

    # 1. KESESUAIAN POSE (Pose Alignment)
    # Cosine similarity vektor orientasi tulang: dot(p_dir, t_dir)
    dots = np.sum(p_dirs * t_dirs, axis=-1)
    dots_clipped = np.clip(dots[valid], -1.0, 1.0)
    pose_cosine_sim = float(np.mean(dots_clipped))
    pose_angular_error_deg = float(np.mean(np.degrees(np.arccos(dots_clipped))))

    # Error posisi ujung tulang (tail 3D Euclidean error di ruang avatar Blender)
    tail_pos_error = np.linalg.norm(p_tails - t_tails, axis=-1)
    mpjpe_blender = float(np.mean(tail_pos_error[valid]))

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
        "pose_tail_mpjpe_m": mpjpe_blender,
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

    for fold_idx, video in enumerate(VIDEO_FOLDS, start=1):
        pred_raw_csv = BONE_DIR / f"{video}_gcn_gru_raw_bone_mapping.csv"
        pred_csv = BONE_DIR / f"{video}_gcn_gru_bone_mapping.csv"
        true_csv = BONE_DIR / f"{video}_ground_truth_bone_mapping.csv"

        pred_raw_data = load_bone_mapping_csv(pred_raw_csv) if pred_raw_csv.exists() else None
        pred_data = load_bone_mapping_csv(pred_csv)
        true_data = load_bone_mapping_csv(true_csv)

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
                print(
                    f"  -> Kesesuaian Pose    : Cosine Sim = {metrics['pose_cosine_similarity']:.4f} | "
                    f"Sudut Error = {metrics['pose_angular_error_deg']:.2f} deg | "
                    f"MPJPE = {metrics['pose_tail_mpjpe_m']:.4f} m"
                )
                print(
                    f"  -> Arah Gerakan       : Kesesuaian Arah = {metrics['motion_dir_agreement_pct']:.2f}% | "
                    f"Velocity MAE = {metrics['velocity_magnitude_mae']:.5f}"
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
        "pose_tail_mpjpe_m",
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
            vals = [float(r[k]) for r in sub]
            item[k] = float(np.mean(vals))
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
                item[k] = float(np.mean([float(r[k]) for r in sub]))
            ba_summary_rows.append(item)

    ba_summary_path = EVAL_DIR / "avatar_evaluation_before_after_summary.csv"
    if ba_summary_rows:
        with ba_summary_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=ba_summary_rows[0].keys())
            writer.writeheader()
            writer.writerows(ba_summary_rows)

    print("\n" + "=" * 75)
    print("RINGKASAN RATA-RATA EVALUASI AVATAR 3D (5 VIDEO UJI LOVO)")
    print("=" * 75)
    for s in summary_rows:
        print(
            f"{s['bone_group']:7s} | Pose CosSim={s['pose_cosine_similarity']:.4f} "
            f"(Err={s['pose_angular_error_deg']:.2f} deg) | "
            f"Arah Sesuai={s['motion_dir_agreement_pct']:.1f}% | "
            f"Reduksi Jitter={s['angular_jitter_reduction_pct']:+.1f}% | "
            f"Reduksi Jerk={s['jerk_reduction_pct']:+.1f}%"
        )

    print(f"\nFile detail    : {detail_path}")
    print(f"File per frame : {frame_path}")
    print(f"File ringkasan : {summary_path}")


if __name__ == "__main__":
    main()
