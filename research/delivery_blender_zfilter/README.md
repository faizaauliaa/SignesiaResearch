# Signesia Plug-and-Play Z-Filter untuk Tim Blender 3D

Paket mandiri (*zero external dependency* selain `numpy` yang sudah terpasang bawaan di Python Blender) untuk menghilangkan getaran (*jitter*) sumbu kedalaman $Z$ pada data gerakan skeleton 3D BISINDO.

---

## 1. Cara Pakai Tercepat (Terminal / CLI)

Nama file input dan output **bebas ditentukan sendiri** untuk kata isyarat apa pun:

**Satu file JSON → JSON terfilter:**
```bash
python signesia_zfilter.py motion_raw.json motion_filtered.json
```

**Satu folder JSON sekaligus (batch banyak kata):**
```bash
python signesia_zfilter.py input_json_dir/ output_filtered_dir/ --preset offline
```

**Jika JSON sudah memakai konvensi sumbu Blender `[x, depth_y, up_z]`:**
```bash
python signesia_zfilter.py blender_raw.json blender_filtered.json --depth-axis y
```

---

## 2. Cara Pakai Langsung di Blender Scripting Tab (`bpy`)

Salin file `signesia_zfilter.py` ke folder proyek Blender, lalu cukup 2 baris kode:

```python
from signesia_zfilter import smooth_motion_json, smooth_motion_dict

# Opsi A: Langsung file -> file (nama file bebas)
smooth_motion_json("bagaimana_raw.json", "bagaimana_filtered.json", preset="offline")

# Opsi B: Langsung di memori Python (dict -> dict)
filtered_motion = smooth_motion_dict(raw_motion_dict, preset="offline", depth_axis="z")
```

---

## 3. Pilihan Preset Resmi (Tervalidasi pada 761 Klip BISINDO)

| Preset | Algoritma | Kapan Dipakai? | Performa Terukur ($N=761$) |
| :--- | :--- | :--- | :--- |
| **`offline`** *(Default)* | Savitzky–Golay Centered ($W=7, p=2$) | **Kamus isyarat / animasi Blender pre-rendered** | Jerk `-94.8%`, DTW `8.56` (terendah!), Amplitudo `91.3%`, Lag `0` frame |
| **`realtime`** | Kalman 2D Constant-Velocity Causal ($q=10^6, R=100$) | **Live streaming webcam → avatar langsung** | Jerk `-93.2%`, Amplitudo `92.5%`, Lag `0.65` frame |
| **`ultra_smooth`** | Kalman 2D RTS Smoother ($q=10^7, R=100$) | **Animasi sinematik super-halus (offline)** | Jerk `-99.85%`, Lag `0` frame |

---

## 4. Format JSON yang Otomatis Didukung

`signesia_zfilter.py` otomatis mengenali **4 struktur JSON** tanpa perlu mengubah skema:
1. **Frame list of landmarks:** `{"fps": 30, "frames": [[[x, y, z], ...], ...]}` atau `{"frames": [{"landmarks": [[x,y,z], ...]}]}`
2. **Named joint dicts per frame:** `{"fps": 30, "frames": [{"right_wrist": {"x": 1, "y": 2, "z": -700}, ...}]}`
3. **Per-joint time series:** `{"fps": 30, "joints": {"right_wrist": [[x, y, z], ...], ...}}`
4. **Bare list of frames:** `[[[x, y, z], ...], ...]`

> **Jaminan Keamanan Data:** Sumbu non-kedalaman (`X` dan `Y` pada mode default) **tidak disentuh sama sekali**, dan frame kosong (`null` / `NaN`) dipertahankan utuh tanpa interpolasi paksa.

---

## 5. Paket Sampel & File Siap-Render Blender di Folder Ini
- `sample_outputs/`: 10 klip Tahap 3 (5 representatif + 5 kasus sulit) dalam format JSON (`*_raw.json`, `*_sg_centered.json`, `*_kalman_causal.json`).
- `blender_npz/`: 10 klip yang sama dalam format `.npz` + `proportions.json` yang **100% kompatibel** dengan `scripts/blender_character.py`:
  ```bash
  blender -b -P scripts/blender_character.py -- delivery_blender_zfilter/blender_npz/ out_renders/
  ```
