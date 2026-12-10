# SignesiaResearch

Penelitian optimasi representasi spatio-temporal landmark MediaPipe untuk preservasi gerakan tangan pada avatar 3D Bahasa Isyarat (BISINDO).

## Judul Penelitian

**Optimasi Representasi Spatio-Temporal Landmark MediaPipe untuk Preservasi Gerakan Tangan pada Avatar 3D Bahasa Isyarat**

## Overview

Penelitian ini mengolah video bahasa isyarat menjadi landmark MediaPipe (tubuh atas, lengan, dan jari tangan). Landmark tersebut direpresentasikan secara spatial dan temporal dengan model **GCN+GRU**, dihaluskan dengan **Z-Filter**, lalu dipetakan ke **avatar 3D tubuh atas di Blender**.

Sistem ini juga bisa **merangkai beberapa kata menjadi satu kalimat** yang diperagakan avatar secara bersambung.

## Research Pipeline

```text
Video Bahasa Isyarat
        ↓
MediaPipe Landmark Extraction (75 node: pose + 2 tangan)
        ↓
Spatio-Temporal Representation (GCN + GRU, validasi 5-Fold LOVO)
        ↓
Z-Filter (penghalusan sumbu Z)
        ↓
Upper-Body Bone Mapping (75 node → 48 tulang)
        ↓
Blender 3D Avatar (2-Bone IK + Bimanual Contact Solver)
        ↓
Sentence Concatenation (kata → kalimat)
        ↓
Motion Preservation Evaluation
```

## Fitur Utama

- **GCN+GRU Spatio-Temporal Model** dengan validasi 5-Fold Leave-One-Video-Out (LOVO)
- **Integrasi Z-Filter** untuk meredam getaran pada sumbu Z
- **Upper-Body Avatar Animation** di Blender (lengan + jari, termasuk rotasi telapak tangan)
- **Analytical 2-Bone IK + Bimanual Contact Solver** supaya kedua tangan benar-benar bersentuhan pada isyarat dua tangan
- **Sentence-to-Avatar**: mengetik kalimat lalu avatar memperagakannya dengan transisi halus antar kata (Cosine-Eased SLERP)
- **Panel UI Blender** (sidebar `N` → tab `Signesia`)

## Struktur Folder

```text
research/
├── gcn/                              # Training & evaluasi GCN / GCN+GRU (LOVO)
├── delivery_blender_zfilter/         # Modul Z-Filter dari tim
├── motion_mapping/                   # Hasil prediksi, bone mapping, evaluasi avatar
├── export_gcn_gru_predictions.py     # Ekspor prediksi GCN+GRU + Z-Filter
├── upper_body_bone_mapping.py        # Mapping 75 landmark → 48 tulang
├── blender_upper_body_animation.py   # Animasi avatar di Blender
├── sentence_word_extractor.py        # Ekstraksi cache kata
├── sentence_to_avatar.py             # Kalimat → animasi avatar
└── evaluate_avatar_animation.py      # Evaluasi akurasi avatar
Signesia_UpperBody_Development.blend  # File avatar Blender
```

## Metode Evaluasi

**Model GCN+GRU (5-Fold LOVO):** Coordinate MAE (X, Y, Z), Temporal Delta MAE, Motion Magnitude MAE, Pearson & Spearman Correlation, MSE Loss.

**Avatar 3D:** MPJPE, Pose Cosine Similarity, Joint-Angle MAE, Motion Direction Agreement (%), Velocity Magnitude MAE, Positional & Angular Jerk Reduction (%).

**Hasil (semua bone group):**

| Metrik | Nilai |
|---|---|
| Pose Cosine Similarity | 0.9915 |
| Pose Angular Error | 4.92° |
| MPJPE | 2.64 cm |
| Motion Direction Agreement | 89.35% |
| Angular Jitter Reduction | 29.56% |
| Positional Jerk Reduction | 75.98% |

**Rencana (penyelarasan tim):** Palm-Normal Angular Error, Bone-Length CV, Wilcoxon Signed-Rank Test, DTW Distance, Bimanual Contact Distance, Visual Side-by-Side Audit.

## Cara Menjalankan

```bash
# 1. Ekspor prediksi GCN+GRU
python research/export_gcn_gru_predictions.py

# 2. Bone mapping
python research/upper_body_bone_mapping.py

# 3. Evaluasi avatar
python research/evaluate_avatar_animation.py

# 4. Kalimat → avatar (via Blender)
blender Signesia_UpperBody_Development.blend --python research/sentence_to_avatar.py
```

## Tools

Python, MediaPipe, PyTorch, NumPy, SciPy, Blender 5.2