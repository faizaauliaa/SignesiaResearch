"""
Signesia Lexicon - Perluasan Kosakata Teks -> Glosa Dataset BISINDO
===================================================================
Modul pure-Python (tanpa numpy) agar bisa dipakai di .venv maupun di Python Blender.

Tujuan:
    Dataset hanya punya 1.033 video glosa (1 video = 1 kata dasar). Kalimat/paragraf
    yang diketik pengguna sering memakai kata yang TIDAK persis ada di dataset
    (kata berimbuhan, kata informal, sinonim, angka, frasa dua kata, kata ulang).
    Modul ini memetakan setiap kata input ke glosa yang ADA di dataset.

Urutan resolusi per token (berhenti di tahap pertama yang cocok):
    1. Frasa multi-kata      : "rumah sakit" -> rumahsakit, "terima kasih" -> terima + kasih
    2. Exact match           : kata ada langsung di dataset
    3. Sinonim / informal    : aku -> saya, gimana -> bagaimana, nggak -> tidak
    4. Kata ulang            : anak-anak -> anak, laki-laki -> laki
    5. Kata dasar (stemming) : membaca -> baca, pelajaran -> ajar, bekerja -> kerja
       (+ sinonim dari kata dasar: kangennya -> kangen -> rindu)
    6. Angka                 : 7 -> tujuh, 2025 -> dua nol dua lima
    7. Kata fungsi           : yang/di/ke/dari/ini/itu dilewati (BISINDO umumnya tidak
                               memperagakan kata tugas & imbuhan)
    8. Ejaan jari (abjad)    : huruf a..z dari video abjad di dataset
"""

from __future__ import annotations

import re

# ------------------------------------------------------------------------------
# 1. FRASA MULTI-KATA (dicek paling awal, greedy terpanjang dulu)
# ------------------------------------------------------------------------------
PHRASES: dict[str, list[str]] = {
    "rumah sakit": ["rumahsakit"],
    "pusat kesehatan": ["pusatkesehatan"],
    "puskesmas": ["pusatkesehatan"],
    "kerja sama": ["kerjasama"],
    "bekerja sama": ["kerjasama"],
    "di mana": ["dimana"],
    "dimana mana": ["dimana"],
    "beri tahu": ["beritahu"],
    "kasih tahu": ["beritahu"],
    "memberi tahu": ["beritahu"],
    "memberitahu": ["beritahu"],
    "saat ini": ["sekarang"],
    "hari ini": ["sekarang"],
    "masa kini": ["sekarang"],
    "terima kasih": ["terima", "kasih"],
    "sepeda motor": ["motor"],
    "telepon genggam": ["hp"],
    "laki laki": ["laki"],
    "orang tua": ["bapak", "ibu"],
    "tanda tangan": ["tanda", "tangan"],
    "jam berapa": ["jam", "berapa"],
    "tidak apa apa": ["tidak", "apa"],
    "nol koma": ["nol"],
}

# ------------------------------------------------------------------------------
# 2. SINONIM, KATA INFORMAL, & SINGKATAN -> GLOSA DATASET
#    (semua nilai di kanan WAJIB ada di dataset; divalidasi saat runtime)
# ------------------------------------------------------------------------------
SYNONYMS: dict[str, str | list[str]] = {
    # Kata ganti
    "aku": "saya", "gue": "saya", "gw": "saya", "gua": "saya", "ane": "saya",
    "daku": "saya", "sy": "saya", "sya": "saya",
    "kamu": "anda", "kau": "anda", "engkau": "anda", "lu": "anda", "lo": "anda",
    "elo": "anda", "loe": "anda", "dikau": "anda", "kalian": "anda", "km": "anda",
    "kami": "kita", "kt": "kita",
    "dia": "mereka", "beliau": "mereka", "ia": "mereka",
    # Negasi & aspek
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "enggak": "tidak", "ngga": "tidak",
    "engga": "tidak", "tak": "tidak", "tdk": "tidak", "gk": "tidak", "kagak": "tidak",
    "udah": "sudah", "udh": "sudah", "sdh": "sudah", "telah": "sudah", "dah": "sudah",
    "blm": "belum", "blom": "belum",
    "jgn": "jangan",
    # Kata tanya
    "gimana": "bagaimana", "bgmn": "bagaimana", "gmn": "bagaimana",
    "mengapa": "kenapa", "knp": "kenapa", "napa": "kenapa",
    "mana": "dimana", "dmn": "dimana",
    "brp": "berapa", "kpn": "kapan", "sp": "siapa",
    "apakah": "apa",
    # Kata kerja modal
    "bisa": "mampu", "dapat": "mampu", "sanggup": "mampu", "bs": "mampu",
    "harus": "wajib", "mesti": "wajib", "hrs": "wajib",
    "boleh": "izin", "ijin": "izin",
    "pengen": "ingin", "pingin": "ingin", "pengin": "ingin", "hendak": "ingin",
    "mo": "mau", "mw": "mau",
    # Keluarga & orang
    "ayah": "bapak", "papa": "bapak", "papah": "bapak", "bokap": "bapak", "abah": "bapak",
    "pak": "bapak", "bpk": "bapak",
    "mama": "ibu", "mamah": "ibu", "bunda": "ibu", "emak": "ibu", "nyokap": "ibu",
    "umi": "ibu", "bu": "ibu",
    "kak": "kakak", "abang": "kakak", "mas": "kakak", "mbak": "kakak", "teteh": "kakak",
    "dek": "adik", "adek": "adik",
    "kawan": "teman", "rekan": "teman", "temen": "teman", "konco": "teman",
    "wanita": "perempuan", "cewek": "perempuan", "cewe": "perempuan", "putri": "perempuan",
    "pria": "laki", "cowok": "laki", "cowo": "laki", "lelaki": "laki", "putra": "laki",
    "murid": "siswa", "pelajar": "siswa",
    "mhs": "mahasiswa",
    "pacarku": "pacar",
    # Perasaan & sifat
    "senang": "bahagia", "gembira": "bahagia", "girang": "bahagia", "seneng": "bahagia",
    "lelah": "capek", "cape": "capek", "letih": "capek", "penat": "capek",
    "mengerti": "paham", "ngerti": "paham", "faham": "paham",
    "pandai": "pintar", "cerdas": "pintar", "pinter": "pintar",
    "gede": "besar", "raksasa": "besar",
    "mungil": "kecil",
    "cepet": "cepat", "lekas": "cepat", "kilat": "cepat",
    "lamban": "lambat",
    "betul": "benar", "bener": "benar",
    "keliru": "salah",
    "oke": "setuju", "ok": "setuju", "okay": "setuju", "sip": "setuju",
    "mantap": "hebat", "mantul": "hebat",
    "sayang": "cinta",
    "kangen": "rindu",
    "enak": "nikmat", "lezat": "nikmat",
    "takut": "cemas", "gelisah": "cemas",
    "kuatir": "khawatir", "kawatir": "khawatir",
    "ramai": "ramai", "rame": "ramai",
    "sepi": "sepi",
    "ganteng": "keren", "cakep": "cantik", "indah": "cantik",
    "jelek": "jelek",
    "gampang": "mudah",
    "susah": "sulit", "sukar": "sulit",
    "pinter": "pintar",
    # Kata kerja umum
    "tolong": "bantu",
    "nonton": "tonton", "menonton": "tonton",
    "liat": "lihat", "tengok": "lihat",
    "ngomong": "bicara", "omong": "bicara", "berbicara": "bicara",
    "denger": "dengar",
    "dateng": "datang", "tiba": "datang",
    "bertemu": "temu",
    "mulai": "awal", "memulai": "awal",
    "kelar": "selesai", "rampung": "selesai",
    "ngajar": "ajar", "mengajar": "ajar",
    "tidur": "istirahat", "rehat": "istirahat",
    "nyari": "cari",
    "kasih": "kasih",
    "makasih": ["terima", "kasih"], "makasi": ["terima", "kasih"],
    "thanks": ["terima", "kasih"], "trims": ["terima", "kasih"], "tq": ["terima", "kasih"],
    # Benda & tempat
    "duit": "uang", "fulus": "uang",
    "handphone": "hp", "ponsel": "hp", "gawai": "hp", "smartphone": "hp", "henpon": "hp",
    "rs": "rumahsakit",
    "kampus": "kuliah",
    "film": "film",
    "isyarat": "gestur",
    # Waktu
    "kini": "sekarang", "skrg": "sekarang", "skrng": "sekarang",
    "kemaren": "kemarin", "kmrn": "kemarin", "kmarin": "kemarin",
    "esok": "besok", "bsk": "besok",
    "nanti": "kemudian", "ntar": "kemudian", "entar": "kemudian",
    "bentar": "sebentar",
    "thn": "tahun",
    "karena": "sebab", "krn": "sebab", "soalnya": "sebab",
    "orang": "manusia", "insan": "manusia",
    "utk": "untuk", "buat": "untuk",
    "dgn": "dengan", "sama2": "sama",
}

# ------------------------------------------------------------------------------
# 3. KATA FUNGSI (tidak diperagakan; BISINDO umumnya menghilangkan kata tugas)
# ------------------------------------------------------------------------------
FUNCTION_WORDS: set[str] = {
    "yang", "di", "ke", "dari", "pada", "ini", "itu", "adalah", "ialah", "merupakan",
    "akan", "para", "si", "sang", "oleh", "pun", "lah", "kah", "nya", "dan", "serta",
    "juga", "saja", "aja", "sih", "dong", "deh", "kok", "kan", "ya", "yah", "nih",
    "tuh", "loh", "lho", "kah", "pula", "agar", "supaya", "sedang", "lagi", "masih",
    "sangat", "banget", "amat", "sekali", "begitu", "tetapi", "tapi", "namun",
}

# ------------------------------------------------------------------------------
# 4. ANGKA -> GLOSA (digit per digit; 10 = sepuluh)
# ------------------------------------------------------------------------------
DIGIT_WORDS = {
    "0": "nol", "1": "satu", "2": "dua", "3": "tiga", "4": "empat",
    "5": "lima", "6": "enam", "7": "tujuh", "8": "delapan", "9": "sembilan",
}

PREFIXES = (
    "memper", "diper", "meng", "meny", "men", "mem", "me",
    "peng", "peny", "pen", "pem", "pe", "per",
    "ber", "be", "bel", "pel", "ter", "te", "di", "ke", "se", "nge", "ng",
)
SUFFIXES = ("nya", "lah", "kah", "kan", "an", "in", "i", "ku", "mu")


def candidate_stems(word: str) -> list[str]:
    """Kandidat kata dasar bahasa Indonesia (berurutan dari yang paling mungkin)."""
    cands = [word]
    for suf in SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            cands.append(word[: -len(suf)])
    # sufiks ganda (contoh: pelajarannya -> pelajaran -> pelajar)
    for c in list(cands[1:]):
        for suf in SUFFIXES:
            if c.endswith(suf) and len(c) - len(suf) >= 3:
                cands.append(c[: -len(suf)])

    base = list(cands)
    for w in base:
        for pre in PREFIXES:
            if not (w.startswith(pre) and len(w) - len(pre) >= 3):
                continue
            rest = w[len(pre):]
            cands.append(rest)
            # Peluluhan konsonan awal (menulis->tulis, membaca->baca, memakai->pakai,
            # menyapu->sapu, mengirim->kirim, mengajar->ajar)
            if pre in ("men", "pen"):
                cands.append("t" + rest)
            elif pre in ("mem", "pem"):
                cands.append("p" + rest)
            elif pre in ("meny", "peny"):
                cands.append("s" + rest)
            elif pre in ("meng", "peng", "nge", "ng"):
                cands.append("k" + rest)
            # Prefiks ganda (diperbaiki -> perbaiki, berkebutuhan -> kebutuhan)
            for pre2 in ("per", "ke", "ber", "pe"):
                if rest.startswith(pre2) and len(rest) - len(pre2) >= 3:
                    cands.append(rest[len(pre2):])

    seen, uniq = set(), []
    for c in cands:
        if c and c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def split_paragraph(text: str) -> list[str]:
    """Memecah paragraf menjadi kalimat berdasarkan tanda baca akhir & baris baru."""
    text = text.replace("\r", "\n")
    parts = re.split(r"(?<=[.!?;])\s+|\n+", text)
    return [p.strip() for p in parts if p and re.search(r"[A-Za-z0-9]", p)]


def tokenize(sentence: str) -> list[str]:
    """Token huruf/angka; kata ulang ber-tanda hubung tetap satu token (anak-anak)."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", sentence.lower())


def _lookup(word: str, vocab: set[str]) -> tuple[list[str] | None, str]:
    """Exact -> sinonim. Mengembalikan (daftar glosa, tipe)."""
    if word in vocab:
        return [word], "exact"
    syn = SYNONYMS.get(word)
    if syn is not None:
        targets = syn if isinstance(syn, list) else [syn]
        if all(t in vocab for t in targets):
            return targets, "synonym"
    return None, ""


def resolve_token(token: str, vocab: set[str], allow_fingerspelling: bool = True,
                  skip_function_words: bool = True) -> list[dict]:
    """Memetakan satu token input ke satu/lebih glosa dataset."""
    def item(word, mtype, note=""):
        return {"input_token": token, "word": word, "match_type": mtype, "note": note}

    # Kata ulang: anak-anak -> anak ; bermain-main -> main
    if "-" in token:
        parts = token.split("-")
        joined = "".join(parts)
        for cand in (joined, parts[0], parts[-1]):
            got, mtype = _lookup(cand, vocab)
            if got:
                return [item(g, "reduplication", f"{token} -> {cand}") for g in got]
        token_core = parts[0]
    else:
        token_core = token

    got, mtype = _lookup(token_core, vocab)
    if got:
        return [item(g, mtype) for g in got]

    # Angka
    if token_core.isdigit():
        if token_core == "10":
            return [item("sepuluh", "number")]
        words = [DIGIT_WORDS[d] for d in token_core if DIGIT_WORDS[d] in vocab]
        return [item(w, "number", token_core) for w in words]

    if skip_function_words and token_core in FUNCTION_WORDS:
        return [item(None, "function_word_skipped")]

    # Stemming: pass 1 = kata dasar yang ADA di dataset (prioritas),
    #           pass 2 = sinonim dari kata dasar (contoh: kangennya -> kangen -> rindu)
    stems = candidate_stems(token_core)[1:]
    for cand in stems:
        if cand in vocab:
            return [item(cand, "stem", f"{token_core} -> {cand}")]
    for cand in stems:
        got, mtype = _lookup(cand, vocab)
        if got:
            return [item(g, "stem+synonym", f"{token_core} -> {cand}") for g in got]

    if allow_fingerspelling:
        letters = [ch for ch in token_core if ch.isalpha() and ch in vocab]
        if letters:
            return [item(ch, "fingerspell", token_core) for ch in letters]

    return [item(None, "missing")]


def resolve_text(text: str, vocab: set[str], allow_fingerspelling: bool = True,
                 skip_function_words: bool = True) -> dict:
    """
    Mengubah paragraf/kalimat menjadi rencana peragaan (plan):
    {
      "text": ..., "sentences": [{"index", "text", "tokens": [...]}, ...],
      "sequence": [{"word", "sentence_index", "match_type", "input_token"}, ...],
      "stats": {...}
    }
    """
    sentences = []
    sequence = []
    stats: dict[str, int] = {}

    for s_idx, sent in enumerate(split_paragraph(text), start=1):
        toks = tokenize(sent)
        resolved = []
        i = 0
        while i < len(toks):
            matched = False
            # Frasa terpanjang dulu (3 kata, lalu 2 kata). Kata ulang dinormalisasi spasi.
            for n in (3, 2):
                if i + n <= len(toks):
                    phrase = " ".join(t.replace("-", " ") for t in toks[i:i + n])
                    if phrase in PHRASES and all(g in vocab for g in PHRASES[phrase]):
                        for g in PHRASES[phrase]:
                            resolved.append({"input_token": phrase, "word": g,
                                             "match_type": "phrase", "note": ""})
                        i += n
                        matched = True
                        break
            if matched:
                continue
            one = toks[i].replace("-", " ")
            if one in PHRASES and all(g in vocab for g in PHRASES[one]):
                for g in PHRASES[one]:
                    resolved.append({"input_token": toks[i], "word": g,
                                     "match_type": "phrase", "note": ""})
            else:
                resolved.extend(resolve_token(toks[i], vocab, allow_fingerspelling,
                                              skip_function_words))
            i += 1

        # Hapus glosa identik berurutan (contoh: "anak anak" diketik terpisah)
        dedup = []
        for r in resolved:
            if (r["word"] is not None and dedup and dedup[-1]["word"] == r["word"]
                    and r["match_type"] != "fingerspell" and r["match_type"] != "number"):
                continue
            dedup.append(r)

        for r in dedup:
            stats[r["match_type"]] = stats.get(r["match_type"], 0) + 1
            if r["word"] is not None:
                sequence.append({**r, "sentence_index": s_idx})
        sentences.append({"index": s_idx, "text": sent, "tokens": dedup})

    input_words = sum(len(tokenize(s["text"])) for s in sentences)
    return {
        "text": text,
        "num_sentences": len(sentences),
        "num_input_words": input_words,
        "sentences": sentences,
        "sequence": sequence,
        "stats": stats,
    }


def coverage_report(vocab: set[str]) -> dict:
    """Ringkasan berapa banyak kata tambahan yang kini bisa dipetakan ke dataset."""
    syn_ok = [k for k, v in SYNONYMS.items()
              if all(t in vocab for t in (v if isinstance(v, list) else [v])) and k not in vocab]
    phr_ok = [k for k, v in PHRASES.items() if all(t in vocab for t in v)]
    return {
        "dataset_glosses": len(vocab),
        "synonym_entries_valid": len(syn_ok),
        "phrase_entries_valid": len(phr_ok),
        "letters_available": sorted(ch for ch in "abcdefghijklmnopqrstuvwxyz" if ch in vocab),
        "digits_available": sorted(d for d, w in DIGIT_WORDS.items() if w in vocab),
    }
