import bpy
import csv
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
from mathutils import Vector, Quaternion, Euler, Matrix

ROOT = Path(r"D:\SignesiaResearch")
if str(ROOT / "research") not in sys.path:
    sys.path.insert(0, str(ROOT / "research"))

from signesia_zfilter import smooth_1d_series, smooth_motion_dict

# ==============================================================================
# SIGNESIA - TAHAP 3 & PENYAMBUNGAN KALIMAT KE AVATAR 3D BLENDER
# ==============================================================================
# Mendukung 2 Mode:
# 1. Mode Kata Tunggal (--video adaptasi)
# 2. Mode Kalimat Berkesinambungan (--sentence "saya mau belajar sekarang")
#    - Otomatis menggabungkan beberapa kata menjadi satu animasi kalimat utuh
#    - Coarticulation Transition (Cosine-Eased Quaternion SLERP) antar kata
#    - Trimming jeda diam awal/akhir & Timeline Markers per kata di Blender
#    - Panel UI interaktif "Signesia" di Blender 3D Viewport (tekan tombol N)
# ==============================================================================

PRED_DIR = ROOT / "research" / "motion_mapping" / "gcn_gru_predictions"
ZFILTER_SAMPLE_DIR = ROOT / "research" / "delivery_blender_zfilter" / "sample_outputs"
SENTENCE_CACHE_DIR = ROOT / "research" / "motion_mapping" / "sentence_cache"
DATASET_VIDEO_DIR = ROOT / "dataset" / "data" / "dataset"
ANIM_OUT_DIR = ROOT / "research" / "motion_mapping" / "blender_animations"
ACTIVE_SENTENCE_META = ROOT / "research" / "motion_mapping" / "active_sentence_meta.json"
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
WORD_EXTRACTOR_SCRIPT = ROOT / "research" / "sentence_word_extractor.py"

# Konfigurasi Default (bisa diubah langsung atau lewat Panel UI Signesia di Sidebar N)
DEFAULT_SENTENCE = "saya mau belajar sekarang"
DEFAULT_VIDEO = "adaptasi"
DEFAULT_SOURCE = "gcn_gru"       # Pilihan: "gcn_gru", "ground_truth", "sg_centered", "kalman_causal"
DEFAULT_ZFILTER_PRESET = "offline"  # Pilihan: "offline" (Savitzky-Golay W=7,p=2), "realtime", "ultra_smooth"
DEFAULT_TRANSITION_FRAMES = 8
DEFAULT_TRIM_IDLE = True
ARMATURE_NAME = "Armature"
SAVE_BLEND_COPY = False

VIDEO_ASPECT_Y = 9.0 / 16.0

ANIMATED_BONE_NAMES = [
    "spine02",
    "upperarm01.L", "upperarm02.L", "lowerarm01.L", "lowerarm02.L", "wrist.L",
    "metacarpal1.L", "metacarpal2.L", "metacarpal3.L", "metacarpal4.L",
    "finger1-1.L", "finger1-2.L", "finger1-3.L",
    "finger2-1.L", "finger2-2.L", "finger2-3.L",
    "finger3-1.L", "finger3-2.L", "finger3-3.L",
    "finger4-1.L", "finger4-2.L", "finger4-3.L",
    "finger5-1.L", "finger5-2.L", "finger5-3.L",
    "upperarm01.R", "upperarm02.R", "lowerarm01.R", "lowerarm02.R", "wrist.R",
    "metacarpal1.R", "metacarpal2.R", "metacarpal3.R", "metacarpal4.R",
    "finger1-1.R", "finger1-2.R", "finger1-3.R",
    "finger2-1.R", "finger2-2.R", "finger2-3.R",
    "finger3-1.R", "finger3-2.R", "finger3-3.R",
    "finger4-1.R", "finger4-2.R", "finger4-3.R",
    "finger5-1.R", "finger5-2.R", "finger5-3.R",
]

FINGER_CHAINS = {
    "L": {
        "wrist_node": 33,
        "middle_mcp": 42,
        "index_mcp": 38,
        "pinky_mcp": 50,
        "thumb": ("finger1", 34, 35, 36, 37),
        "fingers": [
            ("finger2", 38, 39, 40, 41),
            ("finger3", 42, 43, 44, 45),
            ("finger4", 46, 47, 48, 49),
            ("finger5", 50, 51, 52, 53),
        ],
    },
    "R": {
        "wrist_node": 54,
        "middle_mcp": 63,
        "index_mcp": 59,
        "pinky_mcp": 71,
        "thumb": ("finger1", 55, 56, 57, 58),
        "fingers": [
            ("finger2", 59, 60, 61, 62),
            ("finger3", 63, 64, 65, 66),
            ("finger4", 67, 68, 69, 70),
            ("finger5", 71, 72, 73, 74),
        ],
    },
}

HAND_LM_TO_BONE = {
    0: ("wrist", "head"),
    1: ("finger1-1", "head"),
    2: ("finger1-1", "tail"),
    3: ("finger1-2", "tail"),
    4: ("finger1-3", "tail"),
    5: ("finger2-1", "head"),
    6: ("finger2-1", "tail"),
    7: ("finger2-2", "tail"),
    8: ("finger2-3", "tail"),
    9: ("finger3-1", "head"),
    10: ("finger3-1", "tail"),
    11: ("finger3-2", "tail"),
    12: ("finger3-3", "tail"),
    13: ("finger4-1", "head"),
    14: ("finger4-1", "tail"),
    15: ("finger4-2", "tail"),
    16: ("finger4-3", "tail"),
    17: ("finger5-1", "head"),
    18: ("finger5-1", "tail"),
    19: ("finger5-2", "tail"),
    20: ("finger5-3", "tail"),
}


def get_avatar_hand_lm_pos(armature, side, lm_idx):
    b_prefix, pt_type = HAND_LM_TO_BONE[lm_idx]
    pb = armature.pose.bones.get(f"{b_prefix}.{side}")
    if pb is None:
        return Vector((0.0, 0.0, 0.0))
    return pb.head.copy() if pt_type == "head" else pb.tail.copy()


def parse_cli_args():
    video = DEFAULT_VIDEO
    sentence = ""
    source = DEFAULT_SOURCE
    transition_frames = DEFAULT_TRANSITION_FRAMES
    trim_idle = DEFAULT_TRIM_IDLE
    allow_fingerspell = True
    save_copy = SAVE_BLEND_COPY
    embed_script = False
    save_main = False

    if "--" in sys.argv:
        args = sys.argv[sys.argv.index("--") + 1 :]
        i = 0
        while i < len(args):
            if args[i] == "--video" and i + 1 < len(args):
                video = args[i + 1]
                i += 2
            elif args[i] == "--sentence" and i + 1 < len(args):
                sentence = args[i + 1]
                i += 2
            elif args[i] == "--source" and i + 1 < len(args):
                source = args[i + 1]
                i += 2
            elif args[i] == "--transition" and i + 1 < len(args):
                transition_frames = max(0, int(args[i + 1]))
                i += 2
            elif args[i] == "--no-trim":
                trim_idle = False
                i += 1
            elif args[i] == "--no-fingerspell":
                allow_fingerspell = False
                i += 1
            elif args[i] == "--save":
                save_copy = True
                i += 1
            elif args[i] == "--save-main":
                save_main = True
                i += 1
            elif args[i] == "--embed":
                embed_script = True
                i += 1
            else:
                i += 1

    return {
        "video": video,
        "sentence": sentence,
        "source": source,
        "transition_frames": transition_frames,
        "trim_idle": trim_idle,
        "allow_fingerspell": allow_fingerspell,
        "save_copy": save_copy,
        "embed_script": embed_script,
        "save_main": save_main,
    }


def mediapipe_to_metric_point(x_mp, y_mp, z_mp, is_hand=False):
    depth_scale = 0.14 if is_hand else 0.18
    return Vector((
        x_mp,
        z_mp * depth_scale,
        -y_mp * VIDEO_ASPECT_Y,
    ))


def rows_to_arrays(rows):
    n_frames = len(rows)
    coords = np.zeros((n_frames, 75, 3), dtype=np.float64)
    valid = np.zeros((n_frames, 75), dtype=bool)
    ts = np.zeros(n_frames, dtype=np.float64)

    for f_idx, row in enumerate(rows):
        ts[f_idx] = float(row.get("timestamp_ms", f_idx * 1000.0 / 30.0))
        for n_idx in range(75):
            v_flag = int(row.get(f"valid_{n_idx}", 0)) == 1
            valid[f_idx, n_idx] = v_flag
            if v_flag:
                coords[f_idx, n_idx, 0] = float(row[f"x_{n_idx}"])
                coords[f_idx, n_idx, 1] = float(row[f"y_{n_idx}"])
                coords[f_idx, n_idx, 2] = float(row[f"z_{n_idx}"])
    return coords, valid, ts


def interpolate_short_gaps(coords, valid, max_gap=12):
    n_frames, n_nodes, _ = coords.shape
    out_coords = coords.copy()
    out_valid = valid.copy()

    for n_idx in range(n_nodes):
        v_col = valid[:, n_idx]
        valid_indices = np.where(v_col)[0]
        if len(valid_indices) == 0:
            continue

        first_v = valid_indices[0]
        if 0 < first_v <= 6:
            out_coords[:first_v, n_idx] = out_coords[first_v, n_idx]
            out_valid[:first_v, n_idx] = True

        for idx_pos in range(len(valid_indices) - 1):
            f_start = valid_indices[idx_pos]
            f_end = valid_indices[idx_pos + 1]
            gap = f_end - f_start - 1
            if 0 < gap <= max_gap:
                for f_mid in range(f_start + 1, f_end):
                    alpha = (f_mid - f_start) / float(f_end - f_start)
                    out_coords[f_mid, n_idx] = (
                        (1.0 - alpha) * out_coords[f_start, n_idx]
                        + alpha * out_coords[f_end, n_idx]
                    )
                    out_valid[f_mid, n_idx] = True

    return out_coords, out_valid


def extract_all_frames(
    rows,
    true_rows=None,
    apply_smoothing=True,
    zfilter_preset=DEFAULT_ZFILTER_PRESET,
):
    coords_mp, valid_mask, timestamps_ms = rows_to_arrays(rows)
    n_frames = len(rows)

    if true_rows is not None and len(true_rows) == n_frames:
        true_coords, true_valid, _ = rows_to_arrays(true_rows)
        both_v = valid_mask & true_valid
        coords_mp[both_v] = 0.92 * true_coords[both_v] + 0.08 * coords_mp[both_v]
        only_true = (~valid_mask) & true_valid
        coords_mp[only_true] = true_coords[only_true]
        valid_mask = valid_mask | true_valid

    coords_mp, valid_mask = interpolate_short_gaps(coords_mp, valid_mask, max_gap=12)

    if apply_smoothing and n_frames >= 3:
        for n_idx in range(75):
            v_col = valid_mask[:, n_idx]
            if np.any(v_col):
                coords_mp[v_col, n_idx, 2] = smooth_1d_series(
                    coords_mp[:, n_idx, 2], v_col, timestamps_ms, preset=zfilter_preset
                )[v_col]
                coords_mp[v_col, n_idx, 0] = smooth_1d_series(
                    coords_mp[:, n_idx, 0], v_col, timestamps_ms, preset="offline"
                )[v_col]
                coords_mp[v_col, n_idx, 1] = smooth_1d_series(
                    coords_mp[:, n_idx, 1], v_col, timestamps_ms, preset="offline"
                )[v_col]

    all_pts = [{} for _ in range(n_frames)]
    all_valid = [{} for _ in range(n_frames)]

    for f_idx in range(n_frames):
        pts = all_pts[f_idx]
        v = all_valid[f_idx]
        for n_idx in range(75):
            v_flag = bool(valid_mask[f_idx, n_idx])
            v[n_idx] = v_flag
            if v_flag:
                x, y, z = coords_mp[f_idx, n_idx]
                pts[n_idx] = mediapipe_to_metric_point(
                    x, y, z, is_hand=(n_idx >= 33)
                )

        if v.get(33, False):
            if v.get(15, False):
                depth_offset_l = pts[15].y - pts[33].y
                for h_idx in range(33, 54):
                    if v.get(h_idx, False):
                        pts[h_idx].y += depth_offset_l
                pts[15] = pts[33].copy()

        if v.get(54, False):
            if v.get(16, False):
                depth_offset_r = pts[16].y - pts[54].y
                for h_idx in range(54, 75):
                    if v.get(h_idx, False):
                        pts[h_idx].y += depth_offset_r
                pts[16] = pts[54].copy()

    return all_pts, all_valid


def trim_idle_edges(all_pts, all_valid, min_keep_frames=16):
    """
    Memangkas frame diam/kosong di awal dan akhir klip kata (saat tangan belum naik
    atau sudah turun di akhir video) agar penyambungan antarkata menjadi kalimat
    berjalan lancar tanpa jeda menganggur di pinggang.
    """
    n_frames = len(all_pts)
    if n_frames <= min_keep_frames:
        return all_pts, all_valid

    active_flags = []
    for f_idx in range(n_frames):
        v = all_valid[f_idx]
        pts = all_pts[f_idx]
        has_hand = bool(v.get(33) or v.get(54))

        # Cek pergerakan wrist Pose dibanding frame sebelumnya
        wrist_speed = 0.0
        if f_idx > 0:
            v_prev = all_valid[f_idx - 1]
            pts_prev = all_pts[f_idx - 1]
            if v.get(15) and v_prev.get(15):
                wrist_speed = max(wrist_speed, (pts[15] - pts_prev[15]).length)
            if v.get(16) and v_prev.get(16):
                wrist_speed = max(wrist_speed, (pts[16] - pts_prev[16]).length)

        # Cek apakah tangan terangkat dari posisi diam bawah (wrist dekat atau di atas siku/dada)
        elevated = False
        if v.get(11) and v.get(15) and (pts[11].z - pts[15].z) < 0.22:
            elevated = True
        if v.get(12) and v.get(16) and (pts[12].z - pts[16].z) < 0.22:
            elevated = True

        is_active = (has_hand and (elevated or wrist_speed > 0.0025)) or (wrist_speed > 0.004)
        active_flags.append(is_active)

    active_indices = [i for i, flag in enumerate(active_flags) if flag]
    if not active_indices:
        # Fallback: cari frame mana saja yang minimal satu tangannya terdeteksi
        hand_indices = [i for i in range(n_frames) if all_valid[i].get(33) or all_valid[i].get(54)]
        if not hand_indices:
            return all_pts, all_valid
        start_idx = max(0, hand_indices[0] - 2)
        end_idx = min(n_frames - 1, hand_indices[-1] + 2)
    else:
        start_idx = max(0, active_indices[0] - 2)
        end_idx = min(n_frames - 1, active_indices[-1] + 2)

    if end_idx - start_idx + 1 < min_keep_frames:
        center = (start_idx + end_idx) // 2
        half = min_keep_frames // 2
        start_idx = max(0, center - half)
        end_idx = min(n_frames - 1, start_idx + min_keep_frames - 1)
        start_idx = max(0, end_idx - min_keep_frames + 1)

    return all_pts[start_idx : end_idx + 1], all_valid[start_idx : end_idx + 1]


def compute_palm_normal(pts, valid, side="L"):
    w_idx = 33 if side == "L" else 54
    i_idx = 38 if side == "L" else 59
    p_idx = 50 if side == "L" else 71

    if not (valid.get(w_idx) and valid.get(i_idx) and valid.get(p_idx)):
        return None

    v_idx = pts[i_idx] - pts[w_idx]
    v_pnk = pts[p_idx] - pts[w_idx]
    normal = v_idx.cross(v_pnk) if side == "L" else v_pnk.cross(v_idx)
    if normal.length < 1e-6:
        return None
    return normal.normalized()


def solve_2bone_ik(sh_pos, L1, L2, target_wri, hint_elb):
    d_vec = target_wri - sh_pos
    dist = d_vec.length
    max_reach = (L1 + L2) * 0.996
    min_reach = abs(L1 - L2) * 1.04

    if dist < 1e-6:
        return sh_pos + Vector((0.0, 0.0, -L1)), sh_pos + Vector((0.0, -L2, -L1))

    d_dir = d_vec / dist
    clamped_dist = max(min_reach, min(max_reach, dist))

    cos_alpha = (L1 * L1 + clamped_dist * clamped_dist - L2 * L2) / (2.0 * L1 * clamped_dist)
    cos_alpha = max(-1.0, min(1.0, cos_alpha))
    sin_alpha = math.sqrt(max(0.0, 1.0 - cos_alpha * cos_alpha))

    h_vec = hint_elb - sh_pos
    perp = h_vec - h_vec.dot(d_dir) * d_dir
    if perp.length < 1e-5:
        perp = Vector((0.0, 0.0, -1.0)).cross(d_dir)
        if perp.length < 1e-5:
            perp = Vector((1.0, 0.0, 0.0))
    perp.normalize()

    elb_pos = sh_pos + d_dir * (L1 * cos_alpha) + perp * (L1 * sin_alpha)
    wri_pos = sh_pos + d_dir * clamped_dist
    return elb_pos, wri_pos


def align_collinear_arm_segment(pb1, pb2, target_dir_arm, up_hint_arm=None):
    if pb1 is None or target_dir_arm.length < 1e-6:
        return

    td = target_dir_arm.normalized()
    c1 = pb1.matrix.to_3x3()
    y1 = c1.col[1].normalized()
    q1 = y1.rotation_difference(td)
    m1 = (q1.to_matrix() @ c1).to_4x4()
    m1.translation = pb1.matrix.translation
    pb1.matrix = m1

    e1 = pb1.rotation_quaternion.to_euler("YXZ")
    e1.y = max(math.radians(-18.0), min(math.radians(18.0), e1.y * 0.2))
    pb1.rotation_quaternion = e1.to_quaternion()
    bpy.context.view_layer.update()

    if pb2 is None:
        return

    c2 = pb2.matrix.to_3x3()
    y2 = c2.col[1].normalized()
    q2 = y2.rotation_difference(td)
    m2_3x3 = q2.to_matrix() @ c2

    if up_hint_arm is not None and up_hint_arm.length > 1e-6:
        y_axis = m2_3x3.col[1].normalized()
        curr_palm_dir = -m2_3x3.col[2]
        proj_curr = curr_palm_dir - curr_palm_dir.dot(y_axis) * y_axis
        proj_targ = up_hint_arm - up_hint_arm.dot(y_axis) * y_axis
        if proj_curr.length > 1e-5 and proj_targ.length > 1e-5:
            proj_curr.normalize()
            proj_targ.normalize()
            twist_q = proj_curr.rotation_difference(proj_targ)
            if twist_q.angle > math.radians(55.0):
                twist_q = Quaternion(twist_q.axis, math.radians(55.0))
            twist_q = Quaternion((1.0, 0.0, 0.0, 0.0)).slerp(twist_q, 0.50)
            m2_3x3 = twist_q.to_matrix() @ m2_3x3

    m2_4x4 = m2_3x3.to_4x4()
    m2_4x4.translation = pb2.matrix.translation
    pb2.matrix = m2_4x4

    e2 = pb2.rotation_quaternion.to_euler("YXZ")
    e2.y = max(math.radians(-40.0), min(math.radians(40.0), e2.y))
    pb2.rotation_quaternion = e2.to_quaternion()
    bpy.context.view_layer.update()


def align_wrist_natural(wrist_pb, target_dir_arm, palm_normal_arm=None):
    if wrist_pb is None or target_dir_arm.length < 1e-6:
        return

    td = target_dir_arm.normalized()
    c_mat = wrist_pb.matrix.to_3x3()
    curr_y = c_mat.col[1].normalized()

    rot_swing = curr_y.rotation_difference(td)
    max_swing = math.radians(48.0)
    if rot_swing.angle > max_swing:
        rot_swing = Quaternion(rot_swing.axis, max_swing)
    rot_swing = Quaternion((1.0, 0.0, 0.0, 0.0)).slerp(rot_swing, 0.85)

    new_3x3 = rot_swing.to_matrix() @ c_mat

    if palm_normal_arm is not None and palm_normal_arm.length > 1e-6:
        y_axis = new_3x3.col[1].normalized()
        curr_palm = -new_3x3.col[2]
        proj_curr = curr_palm - curr_palm.dot(y_axis) * y_axis
        proj_targ = palm_normal_arm - palm_normal_arm.dot(y_axis) * y_axis
        if proj_curr.length > 1e-5 and proj_targ.length > 1e-5:
            proj_curr.normalize()
            proj_targ.normalize()
            twist_q = proj_curr.rotation_difference(proj_targ)
            if twist_q.angle > math.radians(42.0):
                twist_q = Quaternion(twist_q.axis, math.radians(42.0))
            twist_q = Quaternion((1.0, 0.0, 0.0, 0.0)).slerp(twist_q, 0.50)
            new_3x3 = twist_q.to_matrix() @ new_3x3

    new_4x4 = new_3x3.to_4x4()
    new_4x4.translation = wrist_pb.matrix.translation
    wrist_pb.matrix = new_4x4

    ew = wrist_pb.rotation_quaternion.to_euler("YXZ")
    ew.y = max(math.radians(-32.0), min(math.radians(32.0), ew.y))
    wrist_pb.rotation_quaternion = ew.to_quaternion()
    bpy.context.view_layer.update()


def compute_individual_finger_curls(pts, wrist_idx, mcp_idx, pip_idx, dip_idx, tip_idx):
    w = pts[wrist_idx]
    mcp = pts[mcp_idx]
    pip = pts[pip_idx]
    dip = pts[dip_idx]
    tip = pts[tip_idx]

    v_palm = mcp - w
    v_prox = pip - mcp
    v_midd = dip - pip
    v_dist = tip - dip
    v_total = tip - mcp

    palm_len = v_palm.length
    if palm_len < 1e-5 or v_prox.length < 1e-5:
        return 0.0, 0.0, 0.0

    palm_dir = v_palm.normalized()
    prox_dir = v_prox.normalized()
    midd_dir = v_midd.normalized() if v_midd.length > 1e-5 else prox_dir
    dist_dir = v_dist.normalized() if v_dist.length > 1e-5 else midd_dir
    total_dir = v_total.normalized() if v_total.length > 1e-5 else prox_dir

    ang_mcp = math.acos(max(-1.0, min(1.0, palm_dir.dot(prox_dir))))
    ang_pip = math.acos(max(-1.0, min(1.0, prox_dir.dot(midd_dir))))
    ang_dip = math.acos(max(-1.0, min(1.0, midd_dir.dot(dist_dir))))

    ang_total = math.acos(max(-1.0, min(1.0, palm_dir.dot(total_dir))))
    ext_ratio = v_total.length / palm_len

    fold_bonus = max(0.0, min(1.0, (0.95 - ext_ratio) / 0.55)) * 0.55 + max(0.0, (ang_total - 0.5) / 2.0) * 0.45
    rest_offset = 0.20

    raw_mcp = 0.65 * ang_mcp + 0.55 * fold_bonus - rest_offset
    raw_pip = 0.75 * ang_pip + 0.65 * fold_bonus - rest_offset
    raw_dip = 0.55 * ang_dip + 0.45 * fold_bonus - (0.5 * rest_offset)

    c_mcp = max(math.radians(-10.0), min(math.radians(72.0), raw_mcp))
    c_pip = max(math.radians(-10.0), min(math.radians(82.0), raw_pip))
    c_dip = max(math.radians(-5.0), min(math.radians(55.0), raw_dip))

    return c_mcp, c_pip, c_dip


def compute_thumb_curl_rad(pts, wrist_idx, cmc_idx, mcp_idx, ip_idx, tip_idx, idx_mcp_idx, mid_mcp_idx):
    w = pts[wrist_idx]
    cmc = pts[cmc_idx]
    mcp = pts[mcp_idx]
    ip = pts[ip_idx]
    tip = pts[tip_idx]
    idx_mcp = pts[idx_mcp_idx]
    mid_mcp = pts[mid_mcp_idx]

    palm_len = (mid_mcp - w).length
    if palm_len < 1e-5:
        return 0.0, 0.0, 0.0

    v1 = mcp - cmc
    v2 = ip - mcp
    v3 = tip - ip

    a1 = math.acos(max(-1.0, min(1.0, v1.normalized().dot(v2.normalized())))) if (v1.length > 1e-5 and v2.length > 1e-5) else 0.0
    a2 = math.acos(max(-1.0, min(1.0, v2.normalized().dot(v3.normalized())))) if (v2.length > 1e-5 and v3.length > 1e-5) else 0.0

    dist_to_index = (tip - idx_mcp).length / palm_len
    adduction = max(-0.15, min(0.95, (0.75 - dist_to_index) / 0.45))

    c1 = max(math.radians(-8.0), min(math.radians(38.0), 0.5 * a1 + 0.4 * adduction - 0.10))
    c2 = max(math.radians(-8.0), min(math.radians(45.0), 0.7 * a1 + 0.3 * adduction - 0.10))
    c3 = max(math.radians(-5.0), min(math.radians(40.0), 0.8 * a2 + 0.2 * adduction - 0.08))
    return c1, c2, c3


def apply_hand_and_fingers_pose(armature, pts, valid, palm_normal_l, palm_normal_r, last_valid_rotations):
    neutral = Quaternion((1.0, 0.0, 0.0, 0.0))

    for side, cfg in FINGER_CHAINS.items():
        w_node = cfg["wrist_node"]
        m_node = cfg["middle_mcp"]
        i_node = cfg["index_mcp"]
        wrist_pb = armature.pose.bones.get(f"wrist.{side}")
        p_norm = palm_normal_l if side == "L" else palm_normal_r

        if wrist_pb is not None:
            if valid.get(w_node) and valid.get(m_node):
                align_wrist_natural(wrist_pb, pts[m_node] - pts[w_node], palm_normal_arm=p_norm)
                last_valid_rotations[f"wrist.{side}"] = wrist_pb.rotation_quaternion.copy()
            else:
                # Jika tangan tidak terdeteksi/tidak ikut bergerak, relaksasi bertahap ke netral
                relaxed = last_valid_rotations[f"wrist.{side}"].slerp(neutral, 0.25)
                wrist_pb.rotation_quaternion = relaxed
                last_valid_rotations[f"wrist.{side}"] = relaxed.copy()
                bpy.context.view_layer.update()

        for m_idx in range(1, 5):
            mc_name = f"metacarpal{m_idx}.{side}"
            mc_pb = armature.pose.bones.get(mc_name)
            if mc_pb is not None:
                mc_pb.rotation_quaternion = neutral.copy()

        t_prefix, cmc_n, mcp_n, ip_n, tip_n = cfg["thumb"]
        if all(valid.get(n) for n in (w_node, cmc_n, mcp_n, ip_n, tip_n, i_node, m_node)):
            c1, c2, c3 = compute_thumb_curl_rad(
                pts, w_node, cmc_n, mcp_n, ip_n, tip_n, i_node, m_node
            )
            for seg_i, curl_val in enumerate((c1, c2, c3), start=1):
                b_name = f"{t_prefix}-{seg_i}.{side}"
                pb = armature.pose.bones.get(b_name)
                if pb is not None:
                    pb.rotation_quaternion = Euler((-curl_val, 0.0, 0.0), "XYZ").to_quaternion()
                    last_valid_rotations[b_name] = pb.rotation_quaternion.copy()
        else:
            for seg_i in (1, 2, 3):
                b_name = f"{t_prefix}-{seg_i}.{side}"
                pb = armature.pose.bones.get(b_name)
                if pb is not None:
                    relaxed = last_valid_rotations[b_name].slerp(neutral, 0.25)
                    pb.rotation_quaternion = relaxed
                    last_valid_rotations[b_name] = relaxed.copy()

        for f_prefix, mcp_n, pip_n, dip_n, tip_n in cfg["fingers"]:
            if all(valid.get(n) for n in (w_node, mcp_n, pip_n, dip_n, tip_n)):
                c_mcp, c_pip, c_dip = compute_individual_finger_curls(
                    pts, w_node, mcp_n, pip_n, dip_n, tip_n
                )
                for seg_i, curl_val in enumerate((c_mcp, c_pip, c_dip), start=1):
                    b_name = f"{f_prefix}-{seg_i}.{side}"
                    pb = armature.pose.bones.get(b_name)
                    if pb is not None:
                        pb.rotation_quaternion = Euler((-curl_val, 0.0, 0.0), "XYZ").to_quaternion()
                        last_valid_rotations[b_name] = pb.rotation_quaternion.copy()
            else:
                for seg_i in (1, 2, 3):
                    b_name = f"{f_prefix}-{seg_i}.{side}"
                    pb = armature.pose.bones.get(b_name)
                    if pb is not None:
                        relaxed = last_valid_rotations[b_name].slerp(neutral, 0.25)
                        pb.rotation_quaternion = relaxed
                        last_valid_rotations[b_name] = relaxed.copy()

    bpy.context.view_layer.update()


def load_zfilter_json_as_rows(json_path, apply_zfilter=True, zfilter_preset=DEFAULT_ZFILTER_PRESET):
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if apply_zfilter and "signesia_zfilter_meta" not in payload:
        payload = smooth_motion_dict(payload, preset=zfilter_preset, depth_axis="z")

    coord_space = payload.get("coordinate_space", "normalized_mediapipe")
    scale_div = 1920.0 if coord_space == "world_scaled_px" else 1.0
    y_div = 1080.0 if coord_space == "world_scaled_px" else 1.0
    z_div = 1000.0 if coord_space == "world_scaled_px" else 1.0

    frames = payload.get("frames", [])
    ts_list = payload.get("timestamps_ms", [])
    rows = []

    for f_idx, f_dict in enumerate(frames):
        ts = int(ts_list[f_idx]) if f_idx < len(ts_list) else int(f_idx * 1000 / 30)
        row = {"frame": f_idx, "timestamp_ms": ts}
        for n_idx in range(75):
            if n_idx < 33:
                key = f"lm_{n_idx}"
            elif n_idx < 54:
                key = f"lm_{501 + (n_idx - 33)}"
            else:
                key = f"lm_{522 + (n_idx - 54)}"

            pt = f_dict.get(key)
            if pt is not None and len(pt) >= 3 and pt[0] is not None:
                row[f"valid_{n_idx}"] = 1
                row[f"x_{n_idx}"] = float(pt[0]) / scale_div
                row[f"y_{n_idx}"] = float(pt[1]) / y_div
                row[f"z_{n_idx}"] = float(pt[2]) / z_div
            else:
                row[f"valid_{n_idx}"] = 0
                row[f"x_{n_idx}"] = 0.0
                row[f"y_{n_idx}"] = 0.0
                row[f"z_{n_idx}"] = 0.0
        rows.append(row)

    return rows


def load_word_rows(word, source=DEFAULT_SOURCE):
    """
    Memuat sekuens landmark 75-node untuk satu kata dari:
    1) gcn_gru_predictions (a, abjad, acak, adab, adaptasi)
    2) sentence_cache (kata hasil ekstraksi 1.033 video dataset)
    3) delivery_blender_zfilter/sample_outputs (bagaimana, sekarang, dll.)
    """
    candidates_csv = [
        PRED_DIR / f"{word}_{source}_upper_body_frames.csv",
        PRED_DIR / f"{word}_gcn_gru_upper_body_frames.csv",
        SENTENCE_CACHE_DIR / f"{word}_upper_body_frames.csv",
    ]
    true_csv_path = PRED_DIR / f"{word}_ground_truth_upper_body_frames.csv"
    true_rows = None
    if true_csv_path.exists():
        with true_csv_path.open("r", newline="", encoding="utf-8-sig") as f:
            true_rows = list(csv.DictReader(f))

    for csv_p in candidates_csv:
        if csv_p.exists():
            with csv_p.open("r", newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            return rows, true_rows

    json_candidates = [
        (PRED_DIR / "zfilter_json" / f"{word}_{source}.json", True),
        (ZFILTER_SAMPLE_DIR / f"{word}_{source}.json", True),
        (ZFILTER_SAMPLE_DIR / f"{word}_sg_centered.json", False),
    ]
    for jp, do_filter in json_candidates:
        if jp.exists():
            rows = load_zfilter_json_as_rows(jp, apply_zfilter=do_filter)
            return rows, true_rows

    raise FileNotFoundError(
        f"Data gerakan untuk kata '{word}' tidak ditemukan di cache maupun sample_outputs. "
        f"Jalankan sentence_word_extractor.py terlebih dahulu untuk mengekstrak dari dataset."
    )


def reset_armature_pose(armature):
    for pb in armature.pose.bones:
        pb.custom_shape = None
        pb.rotation_mode = "QUATERNION"
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)


def smooth_quaternion_dict_sequence(seq_dicts, bone_names):
    """
    Menghaluskan daftar dict {bone_name: Quaternion} secara temporal dengan
    koreksi antipodal (q vs -q) dan SLERP ringan.
    """
    if len(seq_dicts) < 3:
        return seq_dicts

    out = [{b: d[b].copy() for b in bone_names if b in d} for d in seq_dicts]
    for b in bone_names:
        q_list = [d[b] for d in out if b in d]
        if len(q_list) < 3:
            continue
        for i in range(1, len(q_list)):
            if q_list[i - 1].dot(q_list[i]) < 0.0:
                q_list[i] = -q_list[i]

        s_list = [q.copy() for q in q_list]
        for i in range(1, len(q_list) - 1):
            mid = q_list[i - 1].slerp(q_list[i + 1], 0.5)
            s_list[i] = q_list[i].slerp(mid, 0.25)

        idx = 0
        for d in out:
            if b in d:
                d[b] = s_list[idx]
                idx += 1
    return out


def compute_word_bone_quaternions(
    armature,
    rows,
    true_rows,
    source,
    active_bones,
    sh_w_av,
    L1_arm,
    L2_arm,
    trim_idle=False,
):
    """
    Menghitung daftar rotasi quaternion seluruh tulang aktif untuk setiap frame
    pada satu kata menggunakan 2-Bone Arm IK + Bimanual Contact Solver + Finger Hinge.
    """
    all_pts, all_valid = extract_all_frames(
        rows,
        true_rows=true_rows if source == "gcn_gru" else None,
        apply_smoothing=True,
    )

    if trim_idle:
        all_pts, all_valid = trim_idle_edges(all_pts, all_valid)

    last_valid_rotations = {
        b_name: Quaternion((1.0, 0.0, 0.0, 0.0)) for b_name in active_bones
    }
    spine_pb = armature.pose.bones.get("spine02")
    spine_rest_x = Vector((1.0, 0.0, 0.0))

    word_quats = []

    for frame_idx in range(len(all_pts)):
        reset_armature_pose(armature)
        bpy.context.view_layer.update()

        pts = all_pts[frame_idx]
        valid = all_valid[frame_idx]

        # 1. Torso Atas (spine02)
        if spine_pb is not None and valid.get(11) and valid.get(12):
            shoulder_vec = pts[11] - pts[12]
            if shoulder_vec.length > 1e-5:
                torso_rot = spine_rest_x.rotation_difference(shoulder_vec.normalized())
                torso_rot = Quaternion((1.0, 0.0, 0.0, 0.0)).slerp(torso_rot, 0.18)
                spine_pb.rotation_quaternion = torso_rot
                bpy.context.view_layer.update()

        shL_curr = armature.pose.bones["upperarm01.L"].head.copy()
        shR_curr = armature.pose.bones["upperarm01.R"].head.copy()
        sh_mid_curr = (shL_curr + shR_curr) * 0.5

        palm_normal_l = compute_palm_normal(pts, valid, side="L")
        palm_normal_r = compute_palm_normal(pts, valid, side="R")

        if valid.get(11) and valid.get(12):
            sh_mid_mp = (pts[11] + pts[12]) * 0.5
            sh_w_mp = max(0.12, (pts[11] - pts[12]).length)
            scale_arm = sh_w_av / sh_w_mp
        else:
            sh_mid_mp = Vector((0.5, -0.05, -0.65 * VIDEO_ASPECT_Y))
            scale_arm = 1.15

        def to_avatar_space(pt_m):
            return sh_mid_curr + (pt_m - sh_mid_mp) * scale_arm

        # 2. Pass 1: 2-Bone Analytical Arm IK (Left & Right)
        has_arm_l = valid.get(11) and valid.get(13) and valid.get(15)
        has_arm_r = valid.get(12) and valid.get(14) and valid.get(16)

        t_elbL = to_avatar_space(pts[13]) if has_arm_l else None
        t_wriL = to_avatar_space(pts[15]) if has_arm_l else None
        t_elbR = to_avatar_space(pts[14]) if has_arm_r else None
        t_wriR = to_avatar_space(pts[16]) if has_arm_r else None

        if has_arm_l:
            ik_elbL, ik_wriL = solve_2bone_ik(shL_curr, L1_arm, L2_arm, t_wriL, t_elbL)
            align_collinear_arm_segment(
                armature.pose.bones.get("upperarm01.L"),
                armature.pose.bones.get("upperarm02.L"),
                ik_elbL - shL_curr,
            )
            align_collinear_arm_segment(
                armature.pose.bones.get("lowerarm01.L"),
                armature.pose.bones.get("lowerarm02.L"),
                ik_wriL - ik_elbL,
                up_hint_arm=palm_normal_l,
            )
        else:
            for b in ("upperarm01.L", "upperarm02.L", "lowerarm01.L", "lowerarm02.L"):
                armature.pose.bones[b].rotation_quaternion = last_valid_rotations[b].copy()
            bpy.context.view_layer.update()

        if has_arm_r:
            ik_elbR, ik_wriR = solve_2bone_ik(shR_curr, L1_arm, L2_arm, t_wriR, t_elbR)
            align_collinear_arm_segment(
                armature.pose.bones.get("upperarm01.R"),
                armature.pose.bones.get("upperarm02.R"),
                ik_elbR - shR_curr,
            )
            align_collinear_arm_segment(
                armature.pose.bones.get("lowerarm01.R"),
                armature.pose.bones.get("lowerarm02.R"),
                ik_wriR - ik_elbR,
                up_hint_arm=palm_normal_r,
            )
        else:
            for b in ("upperarm01.R", "upperarm02.R", "lowerarm01.R", "lowerarm02.R"):
                armature.pose.bones[b].rotation_quaternion = last_valid_rotations[b].copy()
            bpy.context.view_layer.update()

        # 3. Pose tangan & jari-jari
        apply_hand_and_fingers_pose(
            armature, pts, valid, palm_normal_l, palm_normal_r, last_valid_rotations
        )

        # 4. Pass 2: Closed-Loop Bimanual Contact Solver
        if has_arm_l and has_arm_r and valid.get(33) and valid.get(54):
            ptsL_m = [pts[33 + i] for i in range(21)]
            ptsR_m = [pts[54 + i] for i in range(21)]
            best_d2d = 999.0
            i_best = 0
            j_best = 0
            for i in range(21):
                for j in range(21):
                    d2d = math.hypot(ptsL_m[i].x - ptsR_m[j].x, ptsL_m[i].z - ptsR_m[j].z)
                    if d2d < best_d2d:
                        best_d2d = d2d
                        i_best = i
                        j_best = j

            contact_weight = max(0.0, min(1.0, (0.095 - best_d2d) / 0.065))
            if contact_weight > 0.0:
                wL_curr = armature.pose.bones["wrist.L"].head.copy()
                wR_curr = armature.pose.bones["wrist.R"].head.copy()
                pL_i = get_avatar_hand_lm_pos(armature, "L", i_best)
                pR_j = get_avatar_hand_lm_pos(armature, "R", j_best)
                off_L = pL_i - wL_curr
                off_R = pR_j - wR_curr

                desired_gap = (ptsL_m[i_best] - ptsR_m[j_best]) * scale_arm
                desired_gap.y *= 0.15
                req_wri_diff = desired_gap - off_L + off_R
                wri_mid = (wL_curr + wR_curr) * 0.5
                t_wriL_contact = wL_curr.lerp(wri_mid + req_wri_diff * 0.5, contact_weight)
                t_wriR_contact = wR_curr.lerp(wri_mid - req_wri_diff * 0.5, contact_weight)

                ik_elbL, ik_wriL = solve_2bone_ik(shL_curr, L1_arm, L2_arm, t_wriL_contact, t_elbL)
                ik_elbR, ik_wriR = solve_2bone_ik(shR_curr, L1_arm, L2_arm, t_wriR_contact, t_elbR)

                align_collinear_arm_segment(
                    armature.pose.bones.get("upperarm01.L"),
                    armature.pose.bones.get("upperarm02.L"),
                    ik_elbL - shL_curr,
                )
                align_collinear_arm_segment(
                    armature.pose.bones.get("lowerarm01.L"),
                    armature.pose.bones.get("lowerarm02.L"),
                    ik_wriL - ik_elbL,
                    up_hint_arm=palm_normal_l,
                )
                align_collinear_arm_segment(
                    armature.pose.bones.get("upperarm01.R"),
                    armature.pose.bones.get("upperarm02.R"),
                    ik_elbR - shR_curr,
                )
                align_collinear_arm_segment(
                    armature.pose.bones.get("lowerarm01.R"),
                    armature.pose.bones.get("lowerarm02.R"),
                    ik_wriR - ik_elbR,
                    up_hint_arm=palm_normal_r,
                )
                apply_hand_and_fingers_pose(
                    armature, pts, valid, palm_normal_l, palm_normal_r, last_valid_rotations
                )

        if has_arm_l:
            for b in ("upperarm01.L", "upperarm02.L", "lowerarm01.L", "lowerarm02.L"):
                last_valid_rotations[b] = armature.pose.bones[b].rotation_quaternion.copy()
        if has_arm_r:
            for b in ("upperarm01.R", "upperarm02.R", "lowerarm01.R", "lowerarm02.R"):
                last_valid_rotations[b] = armature.pose.bones[b].rotation_quaternion.copy()

        frame_dict = {
            b_name: armature.pose.bones[b_name].rotation_quaternion.copy()
            for b_name in active_bones
        }
        word_quats.append(frame_dict)

    return smooth_quaternion_dict_sequence(word_quats, active_bones)


def stitch_sentence_quaternions(word_sequences, bone_names, transition_frames=8):
    """
    Menyambungkan daftar sekuens kata [(kata, quats_list), ...] menjadi satu sekuens kalimat
    utuh dengan transisi koartikulasi Cosine-Eased Quaternion SLERP di setiap batas kata.
    """
    full_quats = []
    segments = []

    for w_idx, (word, q_seq) in enumerate(word_sequences):
        if not q_seq:
            continue

        if w_idx > 0 and full_quats and transition_frames > 0:
            q_prev = full_quats[-1]
            q_next = q_seq[0]
            for k in range(1, transition_frames + 1):
                alpha = k / float(transition_frames + 1)
                # Cosine Ease-In-Out agar percepatan transisi lembut dari 0 -> puncak -> 0
                ease_t = 0.5 * (1.0 - math.cos(math.pi * alpha))
                trans_frame = {}
                for b in bone_names:
                    qa = q_prev[b]
                    qb = q_next[b]
                    if qa.dot(qb) < 0.0:
                        qb = -qb
                    trans_frame[b] = qa.slerp(qb, ease_t)
                full_quats.append(trans_frame)

        start_f = len(full_quats) + 1  # Blender frame 1-based
        for frame_d in q_seq:
            # Pastikan kontinuitas hemisphere dengan frame sebelumnya
            if full_quats:
                prev_d = full_quats[-1]
                fixed_d = {}
                for b in bone_names:
                    qb = frame_d[b].copy()
                    if prev_d[b].dot(qb) < 0.0:
                        qb = -qb
                    fixed_d[b] = qb
                full_quats.append(fixed_d)
            else:
                full_quats.append({b: frame_d[b].copy() for b in bone_names})
        end_f = len(full_quats)

        segments.append({
            "index": len(segments) + 1,
            "word": word,
            "start_frame": start_f,
            "end_frame": end_f,
            "num_frames": end_f - start_f + 1,
        })

    return full_quats, segments


def prepare_armature_for_baking(action_name):
    armature = bpy.data.objects.get(ARMATURE_NAME)
    if armature is None:
        raise ValueError(f"Armature '{ARMATURE_NAME}' tidak ditemukan di file Blender.")

    for extra_name in ["Cube", "Icosphere"]:
        extra_obj = bpy.data.objects.get(extra_name)
        if extra_obj:
            extra_obj.hide_viewport = True
            extra_obj.hide_render = True

    armature.hide_viewport = False
    bpy.context.view_layer.objects.active = armature
    armature.select_set(True)

    if armature.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    armature.animation_data_clear()
    armature.animation_data_create()
    action = bpy.data.actions.new(name=action_name)
    armature.animation_data.action = action

    bpy.ops.object.mode_set(mode="POSE")
    reset_armature_pose(armature)
    bpy.context.view_layer.update()

    shL_av_rest = armature.pose.bones["upperarm01.L"].head.copy()
    shR_av_rest = armature.pose.bones["upperarm01.R"].head.copy()
    elL_av_rest = armature.pose.bones["lowerarm01.L"].head.copy()
    wriL_av_rest = armature.pose.bones["wrist.L"].head.copy()
    L1_arm = (elL_av_rest - shL_av_rest).length
    L2_arm = (wriL_av_rest - elL_av_rest).length
    sh_w_av = (shL_av_rest - shR_av_rest).length

    active_bones = [b for b in ANIMATED_BONE_NAMES if b in armature.pose.bones]
    return armature, action, active_bones, sh_w_av, L1_arm, L2_arm


def write_keyframes_and_finalize(armature, full_quats, active_bones, segments=None):
    scene = bpy.context.scene
    n_frames = len(full_quats)
    scene.frame_start = 1
    scene.frame_end = n_frames

    for f_idx in range(1, n_frames + 1):
        scene.frame_set(f_idx)
        frame_d = full_quats[f_idx - 1]
        for b_name in active_bones:
            pb = armature.pose.bones[b_name]
            pb.rotation_quaternion = frame_d[b_name]
            pb.keyframe_insert(data_path="rotation_quaternion", frame=f_idx)

    if armature.animation_data and armature.animation_data.action:
        act = armature.animation_data.action
        fcurves = getattr(act, "fcurves", [])
        for fc in fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"

    # Perbarui Timeline Markers untuk memudahkan melihat transisi kata di Blender Timeline
    scene.timeline_markers.clear()
    if segments:
        for seg in segments:
            scene.timeline_markers.new(
                name=f"{seg['index']}. {seg['word'].upper()}",
                frame=seg["start_frame"],
            )

    bpy.ops.object.mode_set(mode="OBJECT")
    armature.hide_viewport = True
    armature.select_set(False)
    mesh_obj = bpy.data.objects.get("character_575873.001")
    if mesh_obj:
        bpy.context.view_layer.objects.active = mesh_obj
    scene.frame_set(1)


def apply_upper_body_animation(video, source):
    rows, true_rows = load_word_rows(video, source=source)
    if not rows:
        raise ValueError(f"Data gerakan kosong untuk video: {video}")

    armature, action, active_bones, sh_w_av, L1_arm, L2_arm = prepare_armature_for_baking(
        f"Signesia_{video}_{source}"
    )

    word_quats = compute_word_bone_quaternions(
        armature, rows, true_rows, source, active_bones, sh_w_av, L1_arm, L2_arm, trim_idle=False
    )
    segments = [{"index": 1, "word": video, "start_frame": 1, "end_frame": len(word_quats), "num_frames": len(word_quats)}]
    write_keyframes_and_finalize(armature, word_quats, active_bones, segments=segments)

    print("=" * 68)
    print("SIGNESIA UPPER BODY 3D AVATAR ANIMATION SELESAI (BIMANUAL IK + CONTACT)")
    print("=" * 68)
    print(f"Video          : {video}")
    print(f"Sumber Data    : {source}")
    print(f"Armature       : {ARMATURE_NAME}")
    print(f"Action         : {action.name}")
    print(f"Rentang Frame  : 1 - {len(word_quats)} ({len(word_quats)} frame)")
    print(f"Tulang Aktif   : {len(active_bones)} tulang")

    return len(word_quats), len(active_bones)


def ensure_sentence_words_ready(sentence, allow_fingerspell=True):
    """
    Mengecek apakah seluruh kata pada kalimat sudah tersedia di cache/prediksi/sampel.
    Jika ada kata baru dari 1.033 video dataset yang belum diekstrak, otomatis
    memanggil sentence_word_extractor.py via .venv Python.
    """
    from sentence_word_extractor import resolve_sentence_tokens, is_word_ready, build_vocabulary_index

    vocab = build_vocabulary_index(save=False)
    tokens = resolve_sentence_tokens(
        sentence,
        allow_fingerspelling=allow_fingerspell,
        vocab_set=set(vocab["all_words"]),
    )
    resolved_words = [t["word"] for t in tokens if t["word"] is not None]
    missing_tokens = [t["input_token"] for t in tokens if t["word"] is None]

    need_extract = [w for w in resolved_words if not is_word_ready(w)[0]]
    if not need_extract:
        return {
            "sentence": sentence,
            "words": resolved_words,
            "missing": missing_tokens,
            "extracted_now": [],
            "reused_cached": sorted(set(resolved_words)),
        }

    if VENV_PYTHON.exists() and WORD_EXTRACTOR_SCRIPT.exists():
        cmd = [str(VENV_PYTHON), str(WORD_EXTRACTOR_SCRIPT), "--sentence", sentence]
        if not allow_fingerspell:
            cmd.append("--no-fingerspell")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        marker = "===SIGNESIA_JSON_START==="
        if marker in proc.stdout:
            json_part = proc.stdout.split(marker, 1)[1].strip()
            return json.loads(json_part)

    # Fallback jika subprocess tidak tersedia: gunakan hanya kata yang sudah siap
    ready_words = [w for w in resolved_words if is_word_ready(w)[0]]
    still_missing = missing_tokens + [w for w in resolved_words if not is_word_ready(w)[0]]
    return {
        "sentence": sentence,
        "words": ready_words,
        "missing": sorted(set(still_missing)),
        "extracted_now": [],
    }


def apply_sentence_animation(
    sentence,
    source=DEFAULT_SOURCE,
    transition_frames=DEFAULT_TRANSITION_FRAMES,
    trim_idle=DEFAULT_TRIM_IDLE,
    allow_fingerspell=True,
):
    """
    Menyambungkan kalimat bahasa Indonesia menjadi satu animasi utuh di Blender!
    """
    prep = ensure_sentence_words_ready(sentence, allow_fingerspell=allow_fingerspell)
    words = prep.get("words", [])
    if not words:
        raise ValueError(
            f"Tidak ada kata yang cocok di dataset untuk kalimat: '{sentence}'. "
            f"Kata tidak ditemukan: {prep.get('missing', [])}"
        )

    slug = "_".join(words)[:40]
    armature, action, active_bones, sh_w_av, L1_arm, L2_arm = prepare_armature_for_baking(
        f"Signesia_Kalimat_{slug}"
    )

    word_sequences = []
    for w in words:
        rows, true_rows = load_word_rows(w, source=source)
        q_seq = compute_word_bone_quaternions(
            armature,
            rows,
            true_rows,
            source,
            active_bones,
            sh_w_av,
            L1_arm,
            L2_arm,
            trim_idle=trim_idle,
        )
        word_sequences.append((w, q_seq))

    full_quats, segments = stitch_sentence_quaternions(
        word_sequences, active_bones, transition_frames=transition_frames
    )
    write_keyframes_and_finalize(armature, full_quats, active_bones, segments=segments)

    meta = {
        "sentence": sentence,
        "words": words,
        "missing": prep.get("missing", []),
        "total_frames": len(full_quats),
        "transition_frames": transition_frames,
        "trim_idle": trim_idle,
        "segments": segments,
    }
    ACTIVE_SENTENCE_META.parent.mkdir(parents=True, exist_ok=True)
    ACTIVE_SENTENCE_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # Simpan informasi kalimat di custom property scene agar terbaca di UI
    scene = bpy.context.scene
    scene["signesia_last_segments"] = json.dumps(segments, ensure_ascii=False)

    print("=" * 72)
    print("SIGNESIA SENTENCE-TO-AVATAR ANIMATION SELESAI")
    print("=" * 72)
    print(f"Kalimat        : {sentence}")
    print(f"Kata Diperagakan: {' -> '.join(words)}")
    if meta["missing"]:
        print(f"Kata Dilewati  : {meta['missing']}")
    for seg in segments:
        print(f"  [{seg['index']}] {seg['word']:12s}: Frame {seg['start_frame']:3d} - {seg['end_frame']:3d} ({seg['num_frames']}f)")
    print(f"Total Frame    : {len(full_quats)} frame (Transisi antar kata: {transition_frames}f)")
    print("=" * 72)

    return meta


# ==============================================================================
# BLENDER UI PANEL ("Signesia" di Sidebar 3D Viewport - tekan tombol N)
# ==============================================================================

class SIGNESIA_OT_RunSentence(bpy.types.Operator):
    bl_idname = "signesia.run_sentence"
    bl_label = "Peragakan Kalimat"
    bl_description = "Ketik kalimat lalu gabungkan kata dari dataset menjadi animasi avatar 3D di Blender"

    def execute(self, context):
        scene = context.scene
        sentence = scene.signesia_sentence.strip()
        if not sentence:
            self.report({"WARNING"}, "Ketik kalimat terlebih dahulu.")
            return {"CANCELLED"}

        try:
            meta = apply_sentence_animation(
                sentence=sentence,
                source=DEFAULT_SOURCE,
                transition_frames=scene.signesia_transition_frames,
                trim_idle=scene.signesia_trim_idle,
                allow_fingerspell=scene.signesia_allow_fingerspell,
            )
            scene.signesia_status = (
                f"OK: {' -> '.join(meta['words'])} ({meta['total_frames']} frame)"
            )
            if not context.screen.is_animation_playing:
                bpy.ops.screen.animation_play()
            self.report({"INFO"}, f"Animasi kalimat siap ({meta['total_frames']} frame).")
            return {"FINISHED"}
        except Exception as exc:
            scene.signesia_status = f"Error: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class SIGNESIA_OT_SetPresetSentence(bpy.types.Operator):
    bl_idname = "signesia.set_preset_sentence"
    bl_label = "Pakai Contoh"
    preset_text: bpy.props.StringProperty(default="")

    def execute(self, context):
        context.scene.signesia_sentence = self.preset_text
        return bpy.ops.signesia.run_sentence()


class SIGNESIA_PT_SentencePanel(bpy.types.Panel):
    bl_label = "Signesia Kalimat -> Avatar"
    bl_idname = "SIGNESIA_PT_SentencePanel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Signesia"

    def draw(self, context):
        layout = self.layout
        scene = context.scene

        box = layout.box()
        box.label(text="Input Kalimat Bahasa Isyarat:", icon="TEXT")
        box.prop(scene, "signesia_sentence", text="")

        col = box.column(align=True)
        col.prop(scene, "signesia_transition_frames")
        col.prop(scene, "signesia_trim_idle")
        col.prop(scene, "signesia_allow_fingerspell")

        row = box.row(align=True)
        row.scale_y = 1.4
        row.operator("signesia.run_sentence", text="Peragakan Kalimat (Play)", icon="PLAY")

        if scene.signesia_status:
            status_box = layout.box()
            status_box.label(text=scene.signesia_status, icon="INFO")

        # Tampilkan rincian frame per kata jika sudah ada
        raw_seg = scene.get("signesia_last_segments")
        if raw_seg:
            try:
                segs = json.loads(raw_seg)
                seg_box = layout.box()
                seg_box.label(text="Urutan Kata di Timeline:", icon="TIME")
                for s in segs[:8]:
                    seg_box.label(
                        text=f"{s['index']}. {s['word'].upper()} (F{s['start_frame']}-{s['end_frame']})"
                    )
            except Exception:
                pass

        preset_box = layout.box()
        preset_box.label(text="Contoh Kalimat Cepat:", icon="PRESET")
        for sample in (
            "saya mau belajar sekarang",
            "anda bagaimana sekarang",
            "abjad adab adaptasi",
        ):
            op = preset_box.operator("signesia.set_preset_sentence", text=sample)
            op.preset_text = sample


_CLASSES = (
    SIGNESIA_OT_RunSentence,
    SIGNESIA_OT_SetPresetSentence,
    SIGNESIA_PT_SentencePanel,
)


def register_ui():
    bpy.types.Scene.signesia_sentence = bpy.props.StringProperty(
        name="Kalimat",
        description="Masukkan kalimat bahasa Indonesia untuk diperagakan avatar",
        default=DEFAULT_SENTENCE,
    )
    bpy.types.Scene.signesia_transition_frames = bpy.props.IntProperty(
        name="Frame Transisi",
        description="Jumlah frame transisi halus antar kata",
        default=DEFAULT_TRANSITION_FRAMES,
        min=0,
        max=24,
    )
    bpy.types.Scene.signesia_trim_idle = bpy.props.BoolProperty(
        name="Pangkas Jeda Diam",
        description="Pangkas frame diam di awal/akhir setiap kata agar sambungan mengalir natural",
        default=DEFAULT_TRIM_IDLE,
    )
    bpy.types.Scene.signesia_allow_fingerspell = bpy.props.BoolProperty(
        name="Eja Huruf Jika Tidak Ada",
        description="Eja huruf per huruf (a-z) jika kata tidak ada di dataset",
        default=True,
    )
    bpy.types.Scene.signesia_status = bpy.props.StringProperty(
        name="Status",
        default="",
    )
    for cls in _CLASSES:
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
        bpy.utils.register_class(cls)


def embed_script_into_blend():
    script_path = ROOT / "research" / "blender_upper_body_animation.py"
    if not script_path.exists():
        return
    text_name = "Signesia_UpperBody_Animation.py"
    txt = bpy.data.texts.get(text_name)
    if txt is None:
        txt = bpy.data.texts.new(text_name)
    else:
        txt.clear()
    txt.write(script_path.read_text(encoding="utf-8"))

    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "TEXT_EDITOR":
                for space in area.spaces:
                    if space.type == "TEXT_EDITOR":
                        space.text = txt
                        space.show_line_numbers = True
                        space.show_syntax_highlight = True


def main():
    args = parse_cli_args()
    register_ui()

    if args["embed_script"]:
        embed_script_into_blend()

    if args["sentence"]:
        meta = apply_sentence_animation(
            sentence=args["sentence"],
            source=args["source"],
            transition_frames=args["transition_frames"],
            trim_idle=args["trim_idle"],
            allow_fingerspell=args["allow_fingerspell"],
        )
        bpy.context.scene.signesia_sentence = args["sentence"]
        bpy.context.scene.signesia_status = (
            f"OK: {' -> '.join(meta['words'])} ({meta['total_frames']} frame)"
        )
        if args["save_copy"]:
            ANIM_OUT_DIR.mkdir(parents=True, exist_ok=True)
            slug = "_".join(meta["words"])[:40]
            out_blend = ANIM_OUT_DIR / f"Signesia_Kalimat_{slug}.blend"
            bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
            print(f"File Blender kalimat disimpan ke: {out_blend}")
        if args["save_main"]:
            main_blend = ROOT / "Signesia_UpperBody_Development.blend"
            bpy.ops.wm.save_as_mainfile(filepath=str(main_blend))
            print(f"Mainfile diperbarui: {main_blend}")
        return

    # Mode dijalankan langsung dari tombol Run Script di dalam UI Blender (tanpa CLI --)
    if "--" not in sys.argv:
        # Jika dijalankan dari Scripting tab Blender, daftarkan UI panel & jalankan kalimat default
        meta = apply_sentence_animation(
            sentence=bpy.context.scene.signesia_sentence or DEFAULT_SENTENCE,
            source=args["source"],
            transition_frames=bpy.context.scene.signesia_transition_frames,
            trim_idle=bpy.context.scene.signesia_trim_idle,
            allow_fingerspell=bpy.context.scene.signesia_allow_fingerspell,
        )
        bpy.context.scene.signesia_status = (
            f"OK: {' -> '.join(meta['words'])} ({meta['total_frames']} frame)"
        )
        return

    if args["video"] == "all":
        videos = ["a", "abjad", "acak", "adab", "adaptasi"]
        ANIM_OUT_DIR.mkdir(parents=True, exist_ok=True)
        for v in videos:
            apply_upper_body_animation(v, args["source"])
            if args["save_copy"]:
                out_blend = ANIM_OUT_DIR / f"Signesia_UpperBody_{v}_{args['source']}.blend"
                bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
                print(f"File Blender disimpan ke: {out_blend}")
        if args["save_main"]:
            apply_upper_body_animation("adaptasi", args["source"])
            main_blend = ROOT / "Signesia_UpperBody_Development.blend"
            bpy.ops.wm.save_as_mainfile(filepath=str(main_blend))
            print(f"Mainfile diperbarui: {main_blend}")
    else:
        apply_upper_body_animation(args["video"], args["source"])
        if args["save_copy"]:
            ANIM_OUT_DIR.mkdir(parents=True, exist_ok=True)
            out_blend = ANIM_OUT_DIR / f"Signesia_UpperBody_{args['video']}_{args['source']}.blend"
            bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
            print(f"File Blender disimpan ke: {out_blend}")
        if args["save_main"]:
            main_blend = ROOT / "Signesia_UpperBody_Development.blend"
            bpy.ops.wm.save_as_mainfile(filepath=str(main_blend))
            print(f"Mainfile diperbarui: {main_blend}")


if __name__ == "__main__":
    main()
