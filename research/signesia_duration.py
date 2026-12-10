"""
Signesia Duration Estimator - "Berapa lama avatar memperagakan teks ini?"
=========================================================================
Menghitung estimasi durasi peragaan avatar dari teks (kata / kalimat / paragraf)
berdasarkan DATA ASLI dataset Signesia (1.033 video glosa BISINDO):

    durasi_kata   = frame aktif gerakan kata (setelah jeda diam awal/akhir dipangkas)
                    -> diukur langsung dari landmark jika kata sudah diekstrak,
                    -> jika belum: frame_video_asli x rasio_aktif (dikalibrasi dari
                       kata-kata yang sudah diekstrak)
    durasi_total  = sum(durasi_kata)
                    + transisi_antar_kata x (jumlah sambungan kata dalam kalimat)
                    + (jeda_kalimat + transisi) x (jumlah pergantian kalimat)
    detik         = durasi_total / FPS (30 fps, sama dengan FPS video dataset)

Bagian estimasi (estimate_plan_duration) pure-Python agar bisa dipanggil di Blender.
Bagian build index (build_duration_index) butuh OpenCV + numpy (jalankan di .venv):

    .\\.venv\\Scripts\\python.exe research\\signesia_duration.py --build
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_VIDEO_DIR = ROOT / "dataset" / "data" / "dataset"
PRED_DIR = ROOT / "research" / "motion_mapping" / "gcn_gru_predictions"
SENTENCE_CACHE_DIR = ROOT / "research" / "motion_mapping" / "sentence_cache"
DURATION_INDEX_PATH = ROOT / "research" / "motion_mapping" / "dataset_word_durations.json"
DURATION_CSV_PATH = ROOT / "research" / "motion_mapping" / "dataset_word_durations.csv"

PLAYBACK_FPS = 30
DEFAULT_TRANSITION_FRAMES = 8
DEFAULT_SENTENCE_PAUSE_FRAMES = 12
FALLBACK_ACTIVE_RATIO = 0.62  # dipakai hanya jika belum ada satu pun kata terkalibrasi
VIDEO_ASPECT_Y = 9.0 / 16.0


# ------------------------------------------------------------------------------
# Format waktu
# ------------------------------------------------------------------------------
def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} detik"
    m = int(seconds // 60)
    s = seconds - 60 * m
    return f"{m} menit {s:.0f} detik"


# ------------------------------------------------------------------------------
# Hitung frame aktif dari CSV landmark (replikasi trim_idle_edges di Blender)
# ------------------------------------------------------------------------------
def active_frames_from_landmark_csv(csv_path: Path, min_keep_frames: int = 16) -> tuple[int, int]:
    """Mengembalikan (frame_total, frame_aktif) dari CSV 75-node."""
    import numpy as np

    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    if n == 0:
        return 0, 0

    def node(row, i):
        if int(row.get(f"valid_{i}", 0) or 0) != 1:
            return None
        x, y, z = float(row[f"x_{i}"]), float(row[f"y_{i}"]), float(row[f"z_{i}"])
        return np.array([x, z * 0.18, -y * VIDEO_ASPECT_Y])

    if n <= min_keep_frames:
        return n, n

    flags = []
    prev = {}
    for r in rows:
        cur = {i: node(r, i) for i in (11, 12, 15, 16)}
        has_hand = int(r.get("valid_33", 0) or 0) == 1 or int(r.get("valid_54", 0) or 0) == 1
        speed = 0.0
        for i in (15, 16):
            if cur[i] is not None and prev.get(i) is not None:
                speed = max(speed, float(np.linalg.norm(cur[i] - prev[i])))
        elevated = False
        if cur[11] is not None and cur[15] is not None and (cur[11][2] - cur[15][2]) < 0.22:
            elevated = True
        if cur[12] is not None and cur[16] is not None and (cur[12][2] - cur[16][2]) < 0.22:
            elevated = True
        flags.append((has_hand and (elevated or speed > 0.0025)) or speed > 0.004)
        prev = cur

    idx = [i for i, fl in enumerate(flags) if fl]
    if not idx:
        hand_idx = [i for i, r in enumerate(rows)
                    if int(r.get("valid_33", 0) or 0) == 1 or int(r.get("valid_54", 0) or 0) == 1]
        if not hand_idx:
            return n, n
        s, e = max(0, hand_idx[0] - 2), min(n - 1, hand_idx[-1] + 2)
    else:
        s, e = max(0, idx[0] - 2), min(n - 1, idx[-1] + 2)
    return n, max(min_keep_frames, e - s + 1)


def _landmark_csv_for(word: str) -> Path | None:
    for p in (PRED_DIR / f"{word}_ground_truth_upper_body_frames.csv",
              SENTENCE_CACHE_DIR / f"{word}_upper_body_frames.csv"):
        if p.exists():
            return p
    return None


# ------------------------------------------------------------------------------
# Bangun indeks durasi seluruh dataset (butuh OpenCV)
# ------------------------------------------------------------------------------
def build_duration_index(save: bool = True, verbose: bool = True) -> dict:
    import cv2

    words = {}
    for vp in sorted(DATASET_VIDEO_DIR.glob("*.mp4")):
        cap = cv2.VideoCapture(str(vp))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0) or 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        dur = n_frames / fps if fps > 0 else 0.0
        words[vp.stem.lower()] = {
            "fps": round(fps, 3),
            "raw_frames": n_frames,
            "raw_duration_s": round(dur, 4),
            "raw_frames_30fps": int(round(dur * PLAYBACK_FPS)),
            "active_frames": None,
            "active_source": None,
        }

    ratios = []
    for w, info in words.items():
        p = _landmark_csv_for(w)
        if p is None:
            continue
        total, active = active_frames_from_landmark_csv(p)
        if total <= 0:
            continue
        scale = PLAYBACK_FPS / info["fps"] if info["fps"] else 1.0
        info["active_frames"] = int(round(active * scale))
        info["active_source"] = p.name
        ratios.append(active / total)

    ratio = statistics.median(ratios) if ratios else FALLBACK_ACTIVE_RATIO
    raw_secs = [v["raw_duration_s"] for v in words.values()]
    index = {
        "playback_fps": PLAYBACK_FPS,
        "num_words": len(words),
        "num_calibrated_words": len(ratios),
        "active_ratio_median": round(ratio, 4),
        "active_ratio_min": round(min(ratios), 4) if ratios else None,
        "active_ratio_max": round(max(ratios), 4) if ratios else None,
        "raw_duration_mean_s": round(statistics.mean(raw_secs), 4) if raw_secs else 0.0,
        "raw_duration_median_s": round(statistics.median(raw_secs), 4) if raw_secs else 0.0,
        "raw_duration_total_s": round(sum(raw_secs), 2),
        "words": words,
    }
    if save:
        DURATION_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        DURATION_INDEX_PATH.write_text(json.dumps(index, indent=1), encoding="utf-8")
        with DURATION_CSV_PATH.open("w", newline="", encoding="utf-8-sig") as f:
            wr = csv.writer(f)
            wr.writerow(["word", "fps", "raw_frames", "raw_duration_s", "active_frames",
                         "estimated_active_frames", "estimated_active_s", "active_source"])
            for w, v in words.items():
                est = v["active_frames"] or int(round(v["raw_frames_30fps"] * ratio))
                wr.writerow([w, v["fps"], v["raw_frames"], v["raw_duration_s"], v["active_frames"] or "",
                             est, round(est / PLAYBACK_FPS, 3), v["active_source"] or "ratio_estimate"])
    if verbose:
        print(f"[DURASI] {len(words)} video | terkalibrasi landmark: {len(ratios)} kata | "
              f"rasio gerak aktif median = {ratio:.3f}")
        print(f"[DURASI] Rata-rata durasi video asli = {index['raw_duration_mean_s']:.2f} s "
              f"(median {index['raw_duration_median_s']:.2f} s)")
    return index


def load_duration_index() -> dict | None:
    if DURATION_INDEX_PATH.exists():
        return json.loads(DURATION_INDEX_PATH.read_text(encoding="utf-8"))
    return None


def refresh_word_active_frames(index: dict, words: list[str]) -> dict:
    """Perbarui frame aktif kata yang baru saja diekstrak (tanpa OpenCV)."""
    changed = False
    for w in set(words):
        info = index["words"].get(w)
        if info is None or info.get("active_frames"):
            continue
        p = _landmark_csv_for(w)
        if p is None:
            continue
        total, active = active_frames_from_landmark_csv(p)
        if total > 0:
            scale = PLAYBACK_FPS / info["fps"] if info.get("fps") else 1.0
            info["active_frames"] = int(round(active * scale))
            info["active_source"] = p.name
            changed = True
    if changed:
        DURATION_INDEX_PATH.write_text(json.dumps(index, indent=1), encoding="utf-8")
    return index


# ------------------------------------------------------------------------------
# Estimasi durasi rencana peragaan (pure Python)
# ------------------------------------------------------------------------------
def word_frames(word: str, index: dict | None, trim_idle: bool = True) -> tuple[int, str]:
    if index is None or word not in index.get("words", {}):
        return int(round(2.566 * PLAYBACK_FPS * FALLBACK_ACTIVE_RATIO)), "default"
    info = index["words"][word]
    if not trim_idle:
        return info["raw_frames_30fps"], "video_asli"
    if info.get("active_frames"):
        return int(info["active_frames"]), "landmark_terukur"
    return int(round(info["raw_frames_30fps"] * index["active_ratio_median"])), "estimasi_rasio"


def estimate_plan_duration(
    plan: dict,
    index: dict | None = None,
    transition_frames: int = DEFAULT_TRANSITION_FRAMES,
    sentence_pause_frames: int = DEFAULT_SENTENCE_PAUSE_FRAMES,
    trim_idle: bool = True,
    fps: int = PLAYBACK_FPS,
) -> dict:
    """plan = output signesia_lexicon.resolve_text (punya kunci 'sequence')."""
    if index is None:
        index = load_duration_index()

    seq = plan.get("sequence", [])
    per_word = []
    sign_frames = 0
    measured = 0
    for item in seq:
        fr, src = word_frames(item["word"], index, trim_idle)
        sign_frames += fr
        measured += src == "landmark_terukur"
        per_word.append({"word": item["word"], "sentence_index": item["sentence_index"],
                         "frames": fr, "seconds": round(fr / fps, 3), "source": src})

    word_joins = 0
    sentence_joins = 0
    for a, b in zip(seq, seq[1:]):
        if a["sentence_index"] == b["sentence_index"]:
            word_joins += 1
        else:
            sentence_joins += 1
    trans_total = word_joins * transition_frames + sentence_joins * (transition_frames + sentence_pause_frames)
    total_frames = sign_frames + trans_total
    total_s = total_frames / fps if fps else 0.0

    per_sentence = []
    for s in plan.get("sentences", []):
        ws = [w for w in per_word if w["sentence_index"] == s["index"]]
        fr = sum(w["frames"] for w in ws) + max(0, len(ws) - 1) * transition_frames
        per_sentence.append({"index": s["index"], "text": s["text"], "num_signs": len(ws),
                             "frames": fr, "seconds": round(fr / fps, 2)})

    n_signs = len(seq)
    return {
        "fps": fps,
        "num_sentences": plan.get("num_sentences", len(per_sentence)),
        "num_input_words": plan.get("num_input_words", 0),
        "num_signs": n_signs,
        "num_signs_measured": measured,
        "sign_frames": sign_frames,
        "transition_frames_total": trans_total,
        "total_frames": total_frames,
        "total_seconds": round(total_s, 2),
        "total_human": format_duration(total_s),
        "signs_per_minute": round(n_signs / (total_s / 60.0), 1) if total_s > 0 else 0.0,
        "per_sentence": per_sentence,
        "per_word": per_word,
        "active_ratio_median": index.get("active_ratio_median") if index else None,
        "num_calibrated_words": index.get("num_calibrated_words") if index else 0,
    }


def format_estimate_notice(est: dict) -> str:
    """Pesan pemberitahuan singkat untuk ditampilkan ke pengguna."""
    conf = (f"{est['num_signs_measured']}/{est['num_signs']} isyarat terukur langsung dari landmark, "
            f"sisanya diestimasi dari durasi video dataset x rasio gerak aktif "
            f"{est['active_ratio_median']}")
    return (f"Estimasi durasi peragaan: {est['total_human']} ({est['total_frames']} frame @ {est['fps']} fps) "
            f"untuk {est['num_sentences']} kalimat, {est['num_input_words']} kata input -> "
            f"{est['num_signs']} isyarat (~{est['signs_per_minute']} isyarat/menit). [{conf}]")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Bangun indeks durasi kata dari dataset Signesia.")
    ap.add_argument("--build", action="store_true", help="Pindai seluruh video dataset (butuh OpenCV)")
    args = ap.parse_args()
    if args.build or load_duration_index() is None:
        build_duration_index(save=True)
    else:
        idx = load_duration_index()
        print(json.dumps({k: v for k, v in idx.items() if k != "words"}, indent=2))
