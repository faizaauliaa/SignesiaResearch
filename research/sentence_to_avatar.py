r"""
Signesia Paragraph & Sentence-to-Avatar Interactive Launcher
============================================================
Menyambungkan kata, kalimat, atau paragraf bahasa Indonesia menjadi animasi
Avatar 3D di Blender (Signesia_UpperBody_Development.blend) lengkap dengan:
- Perluasan kosakata otomatis (frasa, sinonim/informal, kata ulang, imbuhan, angka, ejaan jari)
- Pemberitahuan estimasi durasi peragaan (detik / menit) berbasis dataset 1.033 video
- Pemecahan paragraf menjadi kalimat dengan jeda antar kalimat & transisi SLERP

Cara Pakai:
1. Mode Interaktif (Ketik paragraf di terminal):
   .\.venv\Scripts\python.exe research\sentence_to_avatar.py

2. Mode Langsung (CLI):
   .\.venv\Scripts\python.exe research\sentence_to_avatar.py --text "Aku mau belajar bahasa isyarat hari ini. Besok kita diskusi di kampus." --open
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "research") not in sys.path:
    sys.path.insert(0, str(ROOT / "research"))

from sentence_word_extractor import (
    build_vocabulary_index,
    prepare_sentence_words,
    resolve_text_plan,
)
from signesia_duration import (
    DEFAULT_SENTENCE_PAUSE_FRAMES,
    DEFAULT_TRANSITION_FRAMES,
    PLAYBACK_FPS,
    build_duration_index,
    estimate_plan_duration,
    format_duration,
    format_estimate_notice,
    load_duration_index,
    refresh_word_active_frames,
)
from signesia_lexicon import coverage_report

MAIN_BLEND = ROOT / "Signesia_UpperBody_Development.blend"
BLENDER_SCRIPT = ROOT / "research" / "blender_upper_body_animation.py"
META_PATH = ROOT / "research" / "motion_mapping" / "active_sentence_meta.json"

BLENDER_CANDIDATES = [
    Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"),
    Path(r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe"),
    Path(r"C:\Program Files\Blender Foundation\Blender 4.1\blender.exe"),
    Path(r"C:\Program Files\Blender Foundation\Blender 4.0\blender.exe"),
]


def find_blender_exe() -> Path:
    for p in BLENDER_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        "blender.exe tidak ditemukan di C:\\Program Files\\Blender Foundation\\."
    )


def _get_duration_index() -> dict:
    idx = load_duration_index()
    if idx is None:
        idx = build_duration_index(save=True, verbose=False)
    return idx


def print_text_breakdown(plan: dict, est: dict):
    print("\n--- Rincian Pemetaan Kalimat & Estimasi Durasi (Dataset 1.033 Video) ---")
    per_sent = {s["index"]: s for s in est["per_sentence"]}
    for s in plan["sentences"]:
        s_est = per_sent.get(s["index"], {})
        glosa = [t["word"] for t in s["tokens"] if t["word"] is not None]
        mapped_notes = [
            f"{t['input_token']}->{t['word']}({t['match_type']})"
            for t in s["tokens"]
            if t["word"] is not None and t["match_type"] not in ("exact", "fingerspell")
        ]
        skipped = [t["input_token"] for t in s["tokens"] if t["match_type"] == "function_word_skipped"]
        print(f"  Kalimat {s['index']}: \"{s['text']}\"")
        print(f"    Glosa  : {' -> '.join(glosa) if glosa else '(kosong)'} "
              f"[~{s_est.get('seconds', 0):.1f}s / {s_est.get('frames', 0)}f]")
        if mapped_notes:
            print(f"    Padanan: {', '.join(mapped_notes)}")
        if skipped:
            print(f"    Kata fungsi (tidak diperagakan): {', '.join(skipped)}")

    print("\n" + "=" * 72)
    print("PEMBERITAHUAN ESTIMASI DURASI PERAGAAN AVATAR")
    print("=" * 72)
    print(format_estimate_notice(est))
    print(f"Rincian : Gerak isyarat = {est['sign_frames']}f | "
          f"Transisi & jeda kalimat = {est['transition_frames_total']}f | "
          f"Total = {est['total_human']}")
    print("=" * 72)


def run_sentence_pipeline(
    sentence: str,
    transition_frames: int = DEFAULT_TRANSITION_FRAMES,
    sentence_pause_frames: int = DEFAULT_SENTENCE_PAUSE_FRAMES,
    trim_idle: bool = True,
    allow_fingerspell: bool = True,
    estimate_only: bool = False,
    save_copy: bool = True,
    save_main: bool = True,
    open_blender: bool = False,
) -> dict:
    print("=" * 72)
    print("SIGNESIA PARAGRAPH/SENTENCE-TO-AVATAR (TEKS -> AVATAR 3D BLENDER)")
    print("=" * 72)
    print(f"Teks input    : {sentence}")

    vocab = build_vocabulary_index(save=False)
    vocab_set = set(vocab["all_words"])
    dur_idx = _get_duration_index()

    # Estimasi awal SEBELUM ekstraksi video agar user langsung tahu estimasi waktunya
    pre_plan = resolve_text_plan(
        sentence,
        allow_fingerspelling=allow_fingerspell,
        skip_function_words=True,
        vocab_set=vocab_set,
    )
    if not pre_plan["sequence"]:
        raise ValueError(f"Tidak ada kata valid yang dapat dipetakan untuk teks '{sentence}'.")

    pre_est = estimate_plan_duration(
        pre_plan,
        index=dur_idx,
        transition_frames=transition_frames,
        sentence_pause_frames=sentence_pause_frames,
        trim_idle=trim_idle,
    )
    print_text_breakdown(pre_plan, pre_est)

    if estimate_only:
        return {"plan": pre_plan, "estimate": pre_est}

    # 1. Pastikan seluruh glosa tersedia di cache (ekstrak MediaPipe + GCN+GRU + Z-Filter on-demand)
    print("\nMenyiapkan landmark gerakan kata dari dataset...")
    prep = prepare_sentence_words(
        sentence=sentence,
        allow_fingerspelling=allow_fingerspell,
        use_gcn_gru=True,
        progress=True,
    )
    words = prep["words"]
    if not words:
        raise ValueError(f"Tidak ada kata valid yang berhasil diekstrak untuk '{sentence}'.")

    dur_idx = refresh_word_active_frames(dur_idx, words)
    if prep["extracted_now"]:
        print(f"Baru diekstrak: {', '.join(prep['extracted_now'])}")
    if prep["reused_cached"]:
        print(f"Dari cache    : {', '.join(prep['reused_cached'])}")
    if prep["missing"]:
        print(f"Tidak ketemu  : {', '.join(prep['missing'])}")

    # 2. Jalankan Blender headless untuk merangkai animasi paragraf
    blender_exe = find_blender_exe()
    cmd = [
        str(blender_exe),
        "-b",
        str(MAIN_BLEND),
        "-P",
        str(BLENDER_SCRIPT),
        "--",
        "--sentence",
        sentence,
        "--transition",
        str(transition_frames),
        "--pause",
        str(sentence_pause_frames),
        "--embed",
    ]
    if not trim_idle:
        cmd.append("--no-trim")
    if not allow_fingerspell:
        cmd.append("--no-fingerspell")
    if save_copy:
        cmd.append("--save")
    if save_main:
        cmd.append("--save-main")

    print("\nMenjalankan Blender untuk merangkai animasi paragraf...")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise RuntimeError(f"Blender gagal dengan exit code {proc.returncode}")

    for line in proc.stdout.splitlines():
        if any(
            k in line
            for k in (
                "SIGNESIA ",
                "Teks input",
                "Jumlah Kalimat",
                "Kata Diperagakan",
                "Kata Fungsi",
                "Kata Tidak Ada",
                "[K",
                "Durasi Total",
                "Koartikulasi",
                "Kontak 2 Tangan",
                "File Blender",
                "Mainfile",
            )
        ):
            print(line)

    meta = {}
    if META_PATH.exists():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        err_s = abs(meta.get("duration_seconds", 0) - pre_est["total_seconds"])
        print(f"\n[RINGKASAN DURASI] Estimasi awal: {pre_est['total_human']} | "
              f"Realisasi akhir Blender: {meta.get('duration_human')} "
              f"(selisih {err_s:.2f} detik)")

    if open_blender:
        print("\nMembuka Blender...")
        subprocess.Popen([str(blender_exe), str(MAIN_BLEND)])

    return meta


def main():
    parser = argparse.ArgumentParser(
        description="Sambungkan kata/kalimat/paragraf bahasa Indonesia menjadi animasi Avatar 3D di Blender."
    )
    parser.add_argument("--sentence", "--text", dest="text", type=str, default="",
                        help="Kalimat atau paragraf yang ingin diperagakan")
    parser.add_argument("--file", type=str, default="", help="Baca teks/paragraf dari file .txt")
    parser.add_argument("--transition", type=int, default=DEFAULT_TRANSITION_FRAMES,
                        help="Jumlah frame transisi antar kata (default: 8)")
    parser.add_argument("--pause", type=int, default=DEFAULT_SENTENCE_PAUSE_FRAMES,
                        help="Frame jeda antar kalimat pada paragraf (default: 12)")
    parser.add_argument("--no-trim", action="store_true", help="Jangan pangkas jeda diam awal/akhir tiap kata")
    parser.add_argument("--no-fingerspell", action="store_true", help="Jangan eja huruf jika kata tidak ada")
    parser.add_argument("--estimate-only", action="store_true",
                        help="Hanya tampilkan pemetaan kata & estimasi durasi tanpa render Blender")
    parser.add_argument("--no-save-copy", action="store_true", help="Tidak usah simpan salinan file .blend")
    parser.add_argument("--open", action="store_true", help="Otomatis buka aplikasi Blender setelah selesai")
    parser.add_argument("--list-words", type=str, default="", help="Cari kata yang tersedia di kamus 1.033 video")
    parser.add_argument("--lexicon-info", action="store_true", help="Tampilkan ringkasan cakupan kamus & sinonim")
    args = parser.parse_args()

    if args.list_words or args.lexicon_info:
        vocab = build_vocabulary_index(save=False)
        rep = coverage_report(set(vocab["all_words"]))
        print(f"Kamus dasar: {rep['dataset_glosses']} glosa video | "
              f"+{rep['synonym_entries_valid']} padanan/sinonim/informal | "
              f"+{rep['phrase_entries_valid']} frasa | "
              f"huruf abjad: {len(rep['letters_available'])}/26 | "
              f"angka: {len(rep['digits_available'])}/10")
        if args.list_words:
            q = args.list_words.lower()
            matches = [w for w in vocab["all_words"] if q in w]
            print(f"Kata mengandung '{q}' ({len(matches)} ditemukan):")
            print(", ".join(matches[:100]))
        return

    text = Path(args.file).read_text(encoding="utf-8").strip() if args.file else args.text.strip()
    if not text:
        vocab = build_vocabulary_index(save=False)
        rep = coverage_report(set(vocab["all_words"]))
        print(f"Kamus Signesia aktif: {rep['dataset_glosses']} glosa video "
              f"(+{rep['synonym_entries_valid']} padanan/sinonim & imbuhan otomatis).")
        print("Ketik kalimat atau paragraf (boleh multi-kalimat):")
        lines = []
        while True:
            ln = input("> " if not lines else "  ")
            if not ln.strip():
                break
            lines.append(ln.strip())
            if len(lines) == 1 and ln.strip():
                break
        text = " ".join(lines).strip()

    if not text:
        print("Teks kosong, dibatalkan.")
        return

    run_sentence_pipeline(
        sentence=text,
        transition_frames=args.transition,
        sentence_pause_frames=args.pause,
        trim_idle=not args.no_trim,
        allow_fingerspell=not args.no_fingerspell,
        estimate_only=args.estimate_only,
        save_copy=not args.no_save_copy,
        save_main=True,
        open_blender=args.open,
    )


if __name__ == "__main__":
    main()
