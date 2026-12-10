# SignesiaResearch

Penelitian optimasi representasi spatio-temporal landmark MediaPipe menggunakan **GCN+GRU** untuk preservasi gerakan tubuh atas, lengan, dan jari tangan pada animasi **Avatar 3D Bahasa Isyarat Indonesia (BISINDO)** di Blender — mencakup kata tunggal hingga **kalimat & paragraf utuh** dengan estimasi durasi berbasis dataset.

## Judul Penelitian

**Optimasi Representasi Spatio-Temporal Landmark MediaPipe untuk Preservasi Gerakan Tangan pada Avatar 3D Bahasa Isyarat**

## Overview

Penelitian ini mengolah video bahasa isyarat menjadi landmark 75-node (pose tubuh atas + kedua tangan), merepresentasikan dinamika spasial dan temporal menggunakan **GCN+GRU** (validasi **5-Fold LOVO**), mengintegrasikan **Z-Filter** (Savitzky-Golay Centered $W=7, p=2$), lalu memetakannya ke armature tubuh atas 3D di **Blender 5.2**.

Pada tahap animasi avatar, sistem dilengkapi **Analytical 2-Bone IK + Closed-Loop Bimanual Contact Solver**, perluasan kamus bahasa Indonesia (`signesia_lexicon.py`), penyambungan kalimat/paragraf otomatis dengan transisi **Cosine-Eased Quaternion SLERP**, serta **pemberitahuan estimasi durasi peragaan** (detik/menit @ 30 fps) yang dihitung langsung dari 1.033 video dataset.

## Research Pipeline

```text
Teks / Kalimat / Paragraf Bahasa Indonesia
        ↓
Signesia Lexicon (1.033 glosa + 207 sinonim + 23 frasa + imbuhan + angka + abjad)
        ↓
Duration Estimator (estimasi detik/menit berbasis dataset 1.033 video @ 30 fps)
        ↓
MediaPipe Landmark Extraction (75 node: Pose 0–32, LHand 33–53, RHand 54–74)
        ↓
Spatio-Temporal Representation (GCN + GRU, validasi 5-Fold LOVO)
        ↓
Z-Filter (Savitzky-Golay Centered W=7, p=2)
        ↓
Upper-Body Bone Mapping (75 node → 48 tulang aktif)
        ↓
Blender 3D Avatar (Analytical 2-Bone IK + Closed-Loop Bimanual Contact Solver)
        ↓
Paragraph / Sentence Coarticulation (Cosine-Eased SLERP + jeda antar kalimat)
        ↓
Complete Motion Preservation & Statistical Evaluation
```

## Fitur Utama

- **GCN+GRU Spatio-Temporal Model** dengan skema validasi **5-Fold Leave-One-Video-Out (LOVO)**
- **Integrasi Z-Filter** untuk meredam getaran mikro (*jitter/jerk*) pada sumbu kedalaman Z
- **Upper-Body Rigging & Kinematika** di Blender (lengan, pronasi/supinasi telapak tangan, dan fleksi jari anatomis)
- **Analytical 2-Bone IK + Closed-Loop Bimanual Contact Solver** agar kedua tangan benar-benar bersentuhan pada isyarat dua tangan (contoh: `abjad`, `adab`, `adaptasi`)
- **Paragraph & Sentence-to-Avatar** (`sentence_to_avatar.py`): menerima kata, kalimat, hingga paragraf bertanda baca dengan **pemberitahuan estimasi durasi (detik/menit)**, pemangkasan jeda diam, transisi 8-frame Cosine-Eased SLERP antar kata, dan jeda 12-frame antar kalimat
- **Perluasan Kosakata Dataset** (`signesia_lexicon.py`): integrasi 1.033 video glosa dengan sinonim/kata informal, frasa multi-kata, pemecahan imbuhan bahasa Indonesia, kata ulang, angka, penghapusan kata fungsi BISINDO, dan ejaan jari (`a–z`)
- **Panel UI Interaktif di Blender** (3D Viewport $\to$ tekan `N` $\to$ tab `Signesia`) berisi input kalimat/paragraf, tombol **Cek Durasi**, dan kontrol transisi/jeda kalimat

## Struktur Folder Utama

```text
research/
├── gcn/                              # Training & evaluasi model GCN / GCN+GRU (5-Fold LOVO)
├── delivery_blender_zfilter/         # Modul Z-Filter dari tim
├── motion_mapping/
│   ├── gcn_gru_predictions/          # Ekspor landmark prediksi GCN+GRU + Ground Truth
│   ├── upper_body_bone_mapping/      # Hasil bone mapping Before & After Z-Filter
│   ├── sentence_cache/               # Cache landmark kata hasil ekstraksi otomatis
│   ├── avatar_evaluation/            # CSV hasil evaluasi lengkap & uji Wilcoxon
│   ├── dataset_word_durations.csv    # Indeks durasi asli & frame aktif 1.033 video dataset
│   ├── sentence_vocabulary.json      # Indeks kosakata yang siap diperagakan
│   └── active_sentence_meta.json     # Metadata & metrik kalimat/paragraf aktif di Blender
├── signesia_lexicon.py               # Padanan kata, frasa, imbuhan, sinonim, angka, ejaan jari
├── signesia_duration.py              # Kalkulator estimasi durasi paragraf berbasis dataset
├── sentence_word_extractor.py        # Ekstraksi landmark otomatis MediaPipe + GCN+GRU + Z-Filter
├── sentence_to_avatar.py             # CLI interaktif kalimat/paragraf -> avatar Blender
├── blender_upper_body_animation.py   # Animasi Blender, 2-Bone IK, Contact Solver, Coarticulation, & UI
├── export_gcn_gru_predictions.py     # Ekspor prediksi 5-Fold LOVO GCN+GRU
├── upper_body_bone_mapping.py        # Mapping 75 landmark -> tulang Blender
└── evaluate_avatar_animation.py      # Evaluasi akurasi pose, palm normal, CV, DTW, Wilcoxon, & kontak
Signesia_UpperBody_Development.blend  # File avatar 3D Blender utama
```

## Metode Evaluasi & Hasil Terbaru

### 1. Evaluasi Model `GCN+GRU` (5-Fold LOVO)
- Coordinate MAE (`X, Y, Z`) & Temporal Delta MAE (`dX, dY, dZ`)
- Motion Magnitude MAE, Pearson & Spearman Correlation, MSE Loss

### 2. Evaluasi Akurasi Pose, Orientasi Telapak, & Kelancaran Avatar 3D (5 Video Uji LOVO)

| Kelompok Tulang | Pose CosSim | Joint-Angle MAE | Palm-Normal Err | MPJPE | DTW Dist | Bone-Length CV | Arah Gerak Sesuai | Reduksi Jitter Sudut | Reduksi Jerk Posisi |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL** | `0.9915` | `4.92°` | `1.89°` | `0.0264 m` | `0.0254 m` | `18.79%` | `89.35%` | `+29.56%` | `+75.98%` |
| **Arm_L** | `0.9986` | `2.87°` | — | `0.0231 m` | `0.0224 m` | `10.60%` | `87.74%` | `+31.98%` | `+78.35%` |
| **Arm_R** | `0.9985` | `2.84°` | — | `0.0236 m` | `0.0227 m` | `11.34%` | `87.47%` | `+29.67%` | `+78.76%` |
| **Hand_L** | `0.9883` | `6.06°` | `1.95°` | `0.0254 m` | `0.0244 m` | `19.21%` | `89.09%` | `+29.68%` | `+75.96%` |
| **Hand_R** | `0.9917` | `4.71°` | `1.86°` | `0.0288 m` | `0.0275 m` | `21.51%` | `90.39%` | `+29.71%` | `+75.62%` |

*(Catatan: `ARKit Blendshape Pearson r` tidak digunakan karena riset berfokus pada tubuh atas, lengan, dan jari tangan.)*

### 3. Uji Signifikansi Wilcoxon Signed-Rank (*Before vs After Z-Filter*, Gabungan 5 Video)
- **Positional Jerk** ($N = 350$ frame): `0.03808 -> 0.01233`, $W = 60898.0$, **$p = 1.805 \times 10^{-57}$** (signifikan, $p < 0.05$)
- **Angular Jitter** ($N = 355$ frame): `7.39893° -> 4.59339°`, $W = 51635.0$, **$p = 1.947 \times 10^{-25}$** (signifikan, $p < 0.05$)

### 4. Presisi Kontak Dua Tangan (*Bimanual Hand-to-Hand Contact Solver* di Armature Blender)

| Video | Target Frame | Jarak Rata-Rata Before IK-Contact | Jarak Rata-Rata After IK-Contact | Akurasi Sentuh $\le 3\text{ cm}$ (Before $\to$ After) |
|---|---:|---:|---:|---:|
| `abjad` | 44 frame | `7.221 cm` | **`2.791 cm`** (min `0.23 cm`) | `20.45% -> 75.00%` |
| `adaptasi` | 50 frame | `4.626 cm` | **`2.008 cm`** (min `0.252 cm`) | `62.00% -> 74.00%` |
| `adab` | 12 frame | `4.482 cm` | **`1.952 cm`** (min `0.472 cm`) | `41.67% -> 75.00%` |
| `acak` | 41 frame | `8.055 cm` | **`3.172 cm`** (min `0.36 cm`) | `29.27% -> 60.98%` |
| `a` | 10 frame | `12.174 cm` | **`4.085 cm`** (min `0.649 cm`) | `10.00% -> 30.00%` |

### 5. Evaluasi Koartikulasi & Estimasi Durasi Paragraf
- **Uji paragraf:** `"Aku mau belajar sekarang. Bagaimana adaptasi abjad?"` (2 kalimat $\to$ 7 isyarat)
- **Estimasi awal vs Realisasi Blender:** `21.6 detik` vs **`21.6 detik`** (`647 frame @ 30 fps`, selisih `0.00 detik`)
- **Kehalusan transisi antar kata:** Intra-word angular step `2.2003°/frame`, Transition angular step `1.2603°/frame` (rasio `0.5728` — tidak ada lonjakan sudut di batas kata)

## Cara Menjalankan

```powershell
# 1. Cek estimasi durasi & pemetaan kata paragraf tanpa render Blender
.\.venv\Scripts\python.exe research\sentence_to_avatar.py --text "Aku mau belajar sekarang. Bagaimana adaptasi abjad?" --estimate-only

# 2. Jalankan teks/paragraf menjadi animasi 3D & buka Blender
.\.venv\Scripts\python.exe research\sentence_to_avatar.py --text "Aku mau belajar sekarang. Bagaimana adaptasi abjad?" --open

# 3. Cari kata yang tersedia di kamus 1.033 video (+ sinonim/frasa)
.\.venv\Scripts\python.exe research\sentence_to_avatar.py --list-words belajar

# 4. Bangun ulang indeks durasi dataset (jika ada video baru)
.\.venv\Scripts\python.exe research\signesia_duration.py --build

# 5. Evaluasi kontak bimanual di Blender + seluruh matriks evaluasi Python
& "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -b Signesia_UpperBody_Development.blend -P research\blender_upper_body_animation.py -- --eval-bimanual
.\.venv\Scripts\python.exe research\evaluate_avatar_animation.py
```

## Tools

Python, MediaPipe, PyTorch, PyTorch Geometric, NumPy, SciPy, OpenCV, Blender 5.2
