"""
Signesia Sentence Word Extractor & Vocabulary Resolver
====================================================
Menyiapkan data landmark 75-node (Pose 0..32, Left Hand 33..53, Right Hand 54..74)
untuk setiap kata dalam kalimat bahasa Indonesia:
1. Prioritas sumber kata:
   - Prediksi GCN+GRU yang sudah diekspor (a, abjad, acak, adab, adaptasi)
   - Sampel Z-Filter tim Blender (bagaimana, kira, kursi, lewat, putar, rasa, sekarang, timur, u, usir)
   - Cache ekstraksi kalimat sebelumnya (research/motion_mapping/sentence_cache/)
   - Ekstraksi otomatis on-demand dari 1.033 video dataset (dataset/data/dataset/<kata>.mp4)
     menggunakan MediaPipe Pose + Hand + Model GCN+GRU + Signesia Z-Filter (Savitzky-Golay W=7, p=2)
2. Resolusi kata cerdas:
   - Pencocokan langsung (exact match)
   - Pencocokan kata dasar bahasa Indonesia (penghapusan imbuhan awalan/akhiran umum)
   - Opsional fingerspelling huruf (a..z) jika kata tidak ada di kamus video
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "research") not in sys.path:
    sys.path.insert(0, str(ROOT / "research"))

from signesia_zfilter import smooth_1d_series

DATASET_VIDEO_DIR = ROOT / "dataset" / "data" / "dataset"
PRED_DIR = ROOT / "research" / "motion_mapping" / "gcn_gru_predictions"
ZFILTER_SAMPLE_DIR = ROOT / "research" / "delivery_blender_zfilter" / "sample_outputs"
SENTENCE_CACHE_DIR = ROOT / "research" / "motion_mapping" / "sentence_cache"
VOCAB_INDEX_PATH = ROOT / "research" / "motion_mapping" / "sentence_vocabulary.json"

HAND_MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
POSE_MODEL_PATH = ROOT / "models" / "pose_landmarker_lite.task"
GCN_GRU_CKPT_PATH = ROOT / "research" / "gcn" / "upper_body_gcn_gru_lovo" / "fold_5_best.pt"

N_NODES = 75
POSE_OFFSET = 0
LEFT_HAND_OFFSET = 33
RIGHT_HAND_OFFSET = 54


def build_vocabulary_index(save=True) -> dict:
    """Membangun indeks seluruh kata yang tersedia dari prediksi, sampel, cache, dan 1.033 video."""
    gcn_words = sorted(
        p.name.replace("_gcn_gru_upper_body_frames.csv", "")
        for p in PRED_DIR.glob("*_gcn_gru_upper_body_frames.csv")
    )
    zfilter_words = sorted(
        p.name.replace("_sg_centered.json", "")
        for p in ZFILTER_SAMPLE_DIR.glob("*_sg_centered.json")
    )
    cached_words = sorted(
        p.name.replace("_upper_body_frames.csv", "")
        for p in SENTENCE_CACHE_DIR.glob("*_upper_body_frames.csv")
    ) if SENTENCE_CACHE_DIR.exists() else []
    video_words = sorted(p.stem.lower() for p in DATASET_VIDEO_DIR.glob("*.mp4"))

    all_words = sorted(set(gcn_words) | set(zfilter_words) | set(cached_words) | set(video_words))
    vocab = {
        "total_words": len(all_words),
        "gcn_gru_words": gcn_words,
        "zfilter_sample_words": zfilter_words,
        "cached_words": cached_words,
        "dataset_video_count": len(video_words),
        "all_words": all_words,
    }
    if save:
        VOCAB_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        VOCAB_INDEX_PATH.write_text(json.dumps(vocab, indent=2), encoding="utf-8")
    return vocab


def _candidate_indonesian_stems(word: str) -> list[str]:
    """Kandidat kata dasar bahasa Indonesia (didelegasikan ke signesia_lexicon)."""
    from signesia_lexicon import candidate_stems
    return candidate_stems(word)


def resolve_text_plan(
    text: str,
    allow_fingerspelling: bool = True,
    skip_function_words: bool = True,
    vocab_set: set[str] | None = None,
) -> dict:
    """
    Memetakan kata/kalimat/paragraf ke rencana peragaan glosa dataset
    (frasa, sinonim, kata ulang, imbuhan, angka, kata fungsi, ejaan jari).
    """
    from signesia_lexicon import resolve_text
    if vocab_set is None:
        vocab_set = set(build_vocabulary_index(save=False)["all_words"])
    return resolve_text(text, vocab_set, allow_fingerspelling, skip_function_words)


def resolve_sentence_tokens(
    sentence: str,
    allow_fingerspelling: bool = True,
    vocab_set: set[str] | None = None,
) -> list[dict]:
    """
    Kompatibilitas lama: daftar token datar (termasuk yang missing).
    """
    plan = resolve_text_plan(sentence, allow_fingerspelling, True, vocab_set)
    flat = []
    for s in plan["sentences"]:
        for t in s["tokens"]:
            if t["match_type"] == "function_word_skipped":
                continue
            flat.append({**t, "sentence_index": s["index"]})
    return flat


def is_word_ready(word: str) -> tuple[bool, str]:
    """Mengecek apakah data landmark untuk sebuah kata sudah siap tanpa ekstraksi video."""
    gcn_csv = PRED_DIR / f"{word}_gcn_gru_upper_body_frames.csv"
    if gcn_csv.exists():
        return True, str(gcn_csv)
    cache_csv = SENTENCE_CACHE_DIR / f"{word}_upper_body_frames.csv"
    if cache_csv.exists():
        return True, str(cache_csv)
    z_json = ZFILTER_SAMPLE_DIR / f"{word}_sg_centered.json"
    if z_json.exists():
        return True, str(z_json)
    return False, ""


def _refine_with_gcn_gru_if_available(coords: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """
    Opsional: menjalankan sliding-window GCN+GRU pada sequence yang baru diekstrak
    dan memadukan regularisasi temporalnya dengan lintasan MediaPipe.
    """
    if not GCN_GRU_CKPT_PATH.exists() or coords.shape[0] < 5:
        return coords

    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch_geometric.nn import GCNConv
    except ImportError:
        return coords

    POSE_EDGES = [
        (0, 1), (1, 2), (2, 3), (3, 7),
        (0, 4), (4, 5), (5, 6), (6, 8),
        (9, 10), (11, 12), (11, 13), (13, 15),
        (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
    ]
    HAND_EDGES = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
    ]

    class GCNGRU(nn.Module):
        def __init__(self, input_channels=8, hidden_channels=64):
            super().__init__()
            self.gcn1 = GCNConv(input_channels, hidden_channels)
            self.gcn2 = GCNConv(hidden_channels, hidden_channels)
            self.gru = nn.GRU(hidden_channels, hidden_channels, batch_first=True)
            self.decoder = nn.Linear(hidden_channels, 7)

        def forward(self, x, spatial_edges):
            frames = []
            for f_i in range(5):
                h = F.relu(self.gcn1(x[f_i], spatial_edges))
                h = F.relu(self.gcn2(h, spatial_edges))
                frames.append(h)
            seq = torch.stack(frames, dim=0).permute(1, 0, 2)
            seq, _ = self.gru(seq)
            return self.decoder(seq).permute(1, 0, 2)

    try:
        ckpt = torch.load(GCN_GRU_CKPT_PATH, map_location="cpu", weights_only=False)
        model = GCNGRU(
            input_channels=ckpt.get("input_channels", 8),
            hidden_channels=ckpt.get("hidden_channels", 64),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
    except Exception:
        return coords

    edge_pairs = []
    for s, t in POSE_EDGES:
        edge_pairs.extend([[s, t], [t, s]])
    for offset in (LEFT_HAND_OFFSET, RIGHT_HAND_OFFSET):
        for s, t in HAND_EDGES:
            edge_pairs.extend([[offset + s, offset + t], [offset + t, offset + s]])
    edge_pairs.extend([[15, 33], [33, 15], [16, 54], [54, 16]])
    spatial_edges = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()

    n_frames = coords.shape[0]
    deltas = np.zeros_like(coords)
    both = valid[1:] & valid[:-1]
    deltas[1:][both] = coords[1:][both] - coords[:-1][both]

    feats = np.zeros((n_frames, N_NODES, 8), dtype=np.float32)
    feats[:, :, :3] = np.nan_to_num(coords, nan=0.0)
    feats[:, :, 3:6] = np.nan_to_num(deltas, nan=0.0)
    feats[:, :, 6] = valid.astype(np.float32)
    feats[:, :, 7] = valid.astype(np.float32)

    pred_sum = np.zeros((n_frames, N_NODES, 3), dtype=np.float64)
    pred_cnt = np.zeros((n_frames, N_NODES, 1), dtype=np.float64)

    with torch.no_grad():
        for start in range(n_frames - 4):
            win_x = torch.from_numpy(feats[start : start + 5])
            out = model(win_x, spatial_edges)[:, :, :3].numpy()
            for off in range(5):
                fi = start + off
                m = valid[fi]
                pred_sum[fi, m] += out[off, m]
                pred_cnt[fi, m] += 1.0

    usable = pred_cnt[..., 0] > 0
    pred_avg = coords.copy()
    pred_avg[usable] = pred_sum[usable] / pred_cnt[usable]

    # Blend 92% lintasan akurat video sumber + 8% regularisasi temporal GCN+GRU
    blended = coords.copy()
    blended[usable] = 0.92 * coords[usable] + 0.08 * pred_avg[usable]
    return blended


def extract_word_from_video(word: str, use_gcn_gru: bool = True) -> Path:
    """
    Mengekstrak 75 landmark Upper Body dari dataset/data/dataset/<word>.mp4,
    menerapkan GCN+GRU + Signesia Z-Filter, dan menyimpannya ke sentence_cache/.
    """
    video_path = DATASET_VIDEO_DIR / f"{word}.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"Video untuk kata '{word}' tidak ditemukan: {video_path}")

    import cv2
    import mediapipe as mp

    BaseOptions = mp.tasks.BaseOptions
    VisionRunningMode = mp.tasks.vision.RunningMode
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0:
        fps = 30.0

    hand_opts = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.45,
        min_hand_presence_confidence=0.45,
        min_tracking_confidence=0.45,
    )
    pose_opts = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(POSE_MODEL_PATH)),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45,
        min_tracking_confidence=0.45,
    )

    coords_list = []
    valid_list = []
    timestamps_list = []

    frame_idx = 0
    try:
        with HandLandmarker.create_from_options(hand_opts) as hand_det, \
             PoseLandmarker.create_from_options(pose_opts) as pose_det:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int(frame_idx * 1000.0 / fps)

                f_coords = np.zeros((N_NODES, 3), dtype=np.float64)
                f_valid = np.zeros(N_NODES, dtype=bool)

                pose_res = pose_det.detect_for_video(mp_img, ts_ms)
                if pose_res.pose_landmarks:
                    for lm_i, lm in enumerate(pose_res.pose_landmarks[0][:33]):
                        f_coords[lm_i] = [lm.x, lm.y, lm.z]
                        f_valid[lm_i] = True

                hand_res = hand_det.detect_for_video(mp_img, ts_ms)
                if hand_res.hand_landmarks:
                    for h_i, landmarks in enumerate(hand_res.hand_landmarks):
                        label = "Unknown"
                        if hand_res.handedness and h_i < len(hand_res.handedness) and hand_res.handedness[h_i]:
                            label = hand_res.handedness[h_i][0].category_name
                        if label == "Left":
                            offset = LEFT_HAND_OFFSET
                        elif label == "Right":
                            offset = RIGHT_HAND_OFFSET
                        else:
                            # Fallback if handedness is Unknown: assign closest to pose wrist 15 vs 16
                            w_x = landmarks[0].x
                            d_l = abs(w_x - f_coords[15, 0]) if f_valid[15] else 999.0
                            d_r = abs(w_x - f_coords[16, 0]) if f_valid[16] else 999.0
                            offset = LEFT_HAND_OFFSET if d_l <= d_r else RIGHT_HAND_OFFSET

                        for lm_i, lm in enumerate(landmarks[:21]):
                            f_coords[offset + lm_i] = [lm.x, lm.y, lm.z]
                            f_valid[offset + lm_i] = True

                coords_list.append(f_coords)
                valid_list.append(f_valid)
                timestamps_list.append(ts_ms)
                frame_idx += 1
    finally:
        cap.release()

    if not coords_list:
        raise RuntimeError(f"Tidak ada frame yang berhasil dibaca dari {video_path}")

    coords = np.stack(coords_list, axis=0)
    valid = np.stack(valid_list, axis=0)
    ts_arr = np.array(timestamps_list, dtype=np.float64)

    # Samakan FPS ke 30 (FPS mayoritas dataset & FPS playback Blender) agar tempo
    # isyarat avatar identik dengan signer asli (contoh: video 50 fps di-resample).
    if abs(fps - 30.0) > 0.5 and coords.shape[0] >= 2:
        dur_ms = ts_arr[-1]
        new_ts = np.arange(0.0, dur_ms + 1e-6, 1000.0 / 30.0)
        src_pos = ts_arr / (1000.0 / fps)
        tgt_pos = new_ts / (1000.0 / fps)
        lo = np.clip(np.floor(tgt_pos).astype(int), 0, coords.shape[0] - 1)
        hi = np.clip(lo + 1, 0, coords.shape[0] - 1)
        a = (tgt_pos - lo)[:, None, None]
        coords = (1.0 - a) * coords[lo] + a * coords[hi]
        valid = valid[lo] & valid[hi]
        ts_arr = new_ts
        timestamps_list = [float(t) for t in new_ts]
        del src_pos

    if use_gcn_gru:
        coords = _refine_with_gcn_gru_if_available(coords, valid)

    # Terapkan Signesia Z-Filter (Savitzky-Golay Centered W=7, p=2) pada sumbu kedalaman Z
    for n_idx in range(N_NODES):
        v_col = valid[:, n_idx]
        if np.any(v_col):
            coords[v_col, n_idx, 2] = smooth_1d_series(
                coords[:, n_idx, 2], v_col, ts_arr, preset="offline"
            )[v_col]

    SENTENCE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = SENTENCE_CACHE_DIR / f"{word}_upper_body_frames.csv"

    fieldnames = ["video", "fold", "source", "frame", "timestamp_ms"]
    for n_idx in range(N_NODES):
        fieldnames.extend([f"x_{n_idx}", f"y_{n_idx}", f"z_{n_idx}", f"valid_{n_idx}"])

    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for f_i in range(coords.shape[0]):
            row = {
                "video": word,
                "fold": 0,
                "source": "MediaPipe+GCN_GRU+ZFilter",
                "frame": f_i,
                "timestamp_ms": int(timestamps_list[f_i]),
            }
            for n_idx in range(N_NODES):
                is_v = int(valid[f_i, n_idx])
                row[f"valid_{n_idx}"] = is_v
                if is_v:
                    row[f"x_{n_idx}"] = f"{coords[f_i, n_idx, 0]:.8f}"
                    row[f"y_{n_idx}"] = f"{coords[f_i, n_idx, 1]:.8f}"
                    row[f"z_{n_idx}"] = f"{coords[f_i, n_idx, 2]:.8f}"
                else:
                    row[f"x_{n_idx}"] = ""
                    row[f"y_{n_idx}"] = ""
                    row[f"z_{n_idx}"] = ""
            writer.writerow(row)

    return out_csv


def prepare_sentence_words(
    sentence: str,
    allow_fingerspelling: bool = True,
    use_gcn_gru: bool = True,
    skip_function_words: bool = True,
    progress: bool = False,
) -> dict:
    """
    Memastikan seluruh glosa pada kalimat/paragraf sudah terekstrak/siap untuk Blender.
    Mengembalikan rencana peragaan (plan) + daftar kata datar (kompatibel lama).
    """
    vocab = build_vocabulary_index(save=True)
    vocab_set = set(vocab["all_words"])
    plan = resolve_text_plan(sentence, allow_fingerspelling, skip_function_words, vocab_set)

    extracted, reused, failed = [], [], []
    unique_words = list(dict.fromkeys(item["word"] for item in plan["sequence"]))
    for n, w in enumerate(unique_words, start=1):
        ready, src_path = is_word_ready(w)
        if ready:
            reused.append(w)
            continue
        if progress:
            print(f"  [EKSTRAKSI {n}/{len(unique_words)}] {w}.mp4 -> MediaPipe + GCN+GRU + Z-Filter ...", flush=True)
        try:
            extract_word_from_video(w, use_gcn_gru=use_gcn_gru)
            extracted.append(w)
        except Exception as exc:  # video rusak / tidak terbaca
            failed.append(w)
            if progress:
                print(f"    -> gagal: {exc}")

    if failed:
        plan["sequence"] = [s for s in plan["sequence"] if s["word"] not in failed]
    for item in plan["sequence"]:
        item["data_path"] = is_word_ready(item["word"])[1]

    build_vocabulary_index(save=True)

    missing = []
    skipped = []
    for s in plan["sentences"]:
        for t in s["tokens"]:
            if t["match_type"] == "missing":
                missing.append(t["input_token"])
            elif t["match_type"] == "function_word_skipped":
                skipped.append(t["input_token"])

    return {
        "sentence": sentence,
        "plan": plan,
        "tokens": plan["sequence"],
        "words": [t["word"] for t in plan["sequence"]],
        "sentence_indices": [t["sentence_index"] for t in plan["sequence"]],
        "extracted_now": sorted(set(extracted)),
        "reused_cached": sorted(set(reused)),
        "failed": sorted(set(failed)),
        "missing": sorted(set(missing + failed)),
        "skipped_function_words": skipped,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Ekstrak & siapkan kata-kata dari kalimat untuk animasi avatar Blender."
    )
    parser.add_argument("--sentence", type=str, default="", help="Kalimat bahasa isyarat")
    parser.add_argument("--no-fingerspell", action="store_true", help="Matikan ejaan huruf untuk kata yang tidak ada")
    parser.add_argument("--no-gcn", action="store_true", help="Lewati regularisasi GCN+GRU")
    parser.add_argument("--build-vocab", action="store_true", help="Hanya perbarui file sentence_vocabulary.json")
    args = parser.parse_args()

    if args.build_vocab or not args.sentence.strip():
        vocab = build_vocabulary_index(save=True)
        print(f"[VOCAB] Total kata tersedia: {vocab['total_words']} -> {VOCAB_INDEX_PATH}")
        return

    res = prepare_sentence_words(
        args.sentence,
        allow_fingerspelling=not args.no_fingerspell,
        use_gcn_gru=not args.no_gcn,
    )
    print("===SIGNESIA_JSON_START===")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
