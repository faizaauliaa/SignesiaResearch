r"""
Signesia Sentence-to-Avatar Interactive Launcher
================================================
Menyambungkan kata bahasa Indonesia menjadi kalimat utuh dan menerapkannya
ke Avatar 3D di Blender (Signesia_UpperBody_Development.blend).

Cara Pakai:
1. Mode Interaktif (Ketik langsung di terminal):
   .\.venv\Scripts\python.exe research\sentence_to_avatar.py

2. Mode Langsung (CLI):
   .\.venv\Scripts\python.exe research\sentence_to_avatar.py --sentence "saya mau belajar sekarang" --open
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

from sentence_word_extractor import prepare_sentence_words, build_vocabulary_index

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


def run_sentence_pipeline(
    sentence: str,
    transition_frames: int = 8,
    trim_idle: bool = True,
    allow_fingerspell: bool = True,
    save_copy: bool = True,
    save_main: bool = True,
    open_blender: bool = False,
) -> dict:
    print("=" * 70)
    print("SIGNESIA SENTENCE-TO-AVATAR (KALIMAT -> AVATAR 3D BLENDER)")
    print("=" * 70)
    print(f"Kalimat input : {sentence}")

    # 1. Pastikan seluruh kata tersedia (ekstrak otomatis dari 1.033 video jika belum ada di cache)
    prep = prepare_sentence_words(
        sentence=sentence,
        allow_fingerspelling=allow_fingerspell,
        use_gcn_gru=True,
    )
    words = prep["words"]
    if not words:
        raise ValueError(
            f"Tidak ada kata valid yang ditemukan untuk kalimat '{sentence}'."
        )

    print(f"Kata tersusun : {' -> '.join(words)}")
    if prep["extracted_now"]:
        print(f"Baru diekstrak: {', '.join(prep['extracted_now'])}")
    if prep["reused_cached"]:
        print(f"Dari cache    : {', '.join(prep['reused_cached'])}")
    if prep["missing"]:
        print(f"Tidak ketemu  : {', '.join(prep['missing'])}")

    # 2. Jalankan Blender headless untuk merangkai animasi dengan Coarticulation SLERP + 2-Bone IK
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

    print("\nMenjalankan Blender untuk merangkai animasi kalimat...")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise RuntimeError(f"Blender gagal dengan exit code {proc.returncode}")

    for line in proc.stdout.splitlines():
        if any(
            k in line
            for k in (
                "SIGNESIA SENTENCE",
                "Kalimat",
                "Kata ",
                "Total Frame",
                "File Blender",
                "Mainfile",
                "Frame ",
            )
        ):
            print(line)

    meta = {}
    if META_PATH.exists():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))

    # 3. Opsional buka jendela Blender GUI agar user langsung melihat animasinya
    if open_blender:
        print("\nMembuka Blender...")
        subprocess.Popen([str(blender_exe), str(MAIN_BLEND)])

    return meta


def main():
    parser = argparse.ArgumentParser(
        description="Sambungkan kata bahasa Indonesia menjadi kalimat animasi Avatar 3D di Blender."
    )
    parser.add_argument("--sentence", type=str, default="", help="Kalimat yang ingin diperagakan")
    parser.add_argument("--transition", type=int, default=8, help="Jumlah frame transisi antar kata (default: 8)")
    parser.add_argument("--no-trim", action="store_true", help="Jangan pangkas jeda diam awal/akhir tiap kata")
    parser.add_argument("--no-fingerspell", action="store_true", help="Jangan eja huruf jika kata tidak ada")
    parser.add_argument("--no-save-copy", action="store_true", help="Tidak usah simpan salinan file .blend per kalimat")
    parser.add_argument("--open", action="store_true", help="Otomatis buka aplikasi Blender setelah selesai")
    parser.add_argument("--list-words", type=str, default="", help="Cari kata yang tersedia di kamus 1.033 video")
    args = parser.parse_args()

    if args.list_words:
        vocab = build_vocabulary_index(save=False)
        q = args.list_words.lower()
        matches = [w for w in vocab["all_words"] if q in w]
        print(f"Kata mengandung '{q}' ({len(matches)} ditemukan):")
        print(", ".join(matches[:80]))
        return

    sentence = args.sentence.strip()
    if not sentence:
        vocab = build_vocabulary_index(save=False)
        print(f"Kamus Signesia aktif: {vocab['total_words']} kata tersedia.")
        print("Contoh kalimat: 'saya mau belajar sekarang', 'anda bagaimana sekarang', 'abjad adab adaptasi'")
        sentence = input("\nKetik kalimat yang ingin diperagakan avatar: ").strip()

    if not sentence:
        print("Kalimat kosong, dibatalkan.")
        return

    run_sentence_pipeline(
        sentence=sentence,
        transition_frames=args.transition,
        trim_idle=not args.no_trim,
        allow_fingerspell=not args.no_fingerspell,
        save_copy=not args.no_save_copy,
        save_main=True,
        open_blender=args.open,
    )


if __name__ == "__main__":
    main()
