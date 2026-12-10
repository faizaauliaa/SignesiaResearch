r"""
Generator file PowerPoint (.pptx) lengkap dengan TABEL DATA NYATA (OpenXML <a:tbl>)
di setiap slide sehingga slide penuh, informatif, dan siap dipresentasikan.
Menghasilkan file: D:\SignesiaResearch\Presentasi_Signesia_Avatar_3D_Evolution.pptx
"""

from pathlib import Path
import zipfile
from xml.sax.saxutils import escape

OUT_PPTX = Path(r"D:\SignesiaResearch\Presentasi_Signesia_Avatar_3D_Evolution.pptx")

SLIDE_W = 12192000  # 13.333 inch (16:9 Widescreen)
SLIDE_H = 6858000   # 7.5 inch

SLIDES_DATA = [
    {
        "tag": "SLIDE 1 — RINGKASAN EKSEKUTIF & TARGET PENELITIAN",
        "title": "Optimasi Gerakan Avatar 3D Bahasa Isyarat (Signesia)",
        "subtitle": "Dari Hasil Evaluasi GCN+GRU & Avatar Kaku Menuju Animasi 3D Anatomis, Halus, & Presisi Kontak Tangan di Blender",
        "left_title": "4 Tahapan Utama Penelitian Minggu Ini",
        "left_bullets": [
            "1. Penyiapan Sekuens Landmark GCN+GRU: Rekonstruksi 5 video uji LOVO (365 total frame, 345 sliding windows) ke CSV & JSON.",
            "2. Pemetaan 75 Node MediaPipe ke Armature 3D: Transformasi koordinat ke 49 tulang Upper Body (Torso, Lengan, Pergelangan, 30 Ruas Jari).",
            "3. Perbaikan Animasi Avatar di Blender: Menghilangkan Icosphere, Anatomical Finger Flexion (-X), Z-Filter Savitzky-Golay, & 2-Bone Arm IK.",
            "4. Evaluasi Kuantitatif 3 Aspek: Kesesuaian Pose (Cosine Sim & MPJPE), Arah Gerakan, serta Kelancaran Animasi (Jitter & Jerk).",
        ],
        "table_title": "Data Ringkasan Lompatan Performa (Awal vs Akhir)",
        "table_headers": ["Metrik Evaluasi Utama", "Awal (Kaku/Raw)", "Sebelum IK", "Sekarang (Final)"],
        "table_rows": [
            ["Pose Cosine Similarity", "0.5711", "0.6704", "0.9915 (+73.6%)"],
            ["Rata-rata Sudut Error", "51.27 deg", "41.23 deg", "4.92 deg (-90.4%)"],
            ["Error Posisi Ujung Tulang (MPJPE)", "0.1800 m", "0.1598 m", "0.0264 m (-85.3%)"],
            ["Kesesuaian Arah Gerak (%)", "93.85 %", "83.66 %", "89.35 % (Akurat)"],
            ["Positional Jerk (m/frame^3)", "0.0505 (Kasar)", "0.0333", "0.0116 (-76.0%)"],
            ["Reduksi Angular Jitter Sendi", "0.0 % (Baseline)", "+25.48 %", "+29.56 % (Halus)"],
            ["Celah Saat Tangan Menempel", "22.6 cm (Lepas)", "21.9 cm", "0.2 - 1.5 cm (Nempel)"],
        ],
    },
    {
        "tag": "SLIDE 2 — TAHAP 1: DATA SEKUENS PREDIKSI GCN+GRU (LOVO 5-FOLD)",
        "title": "Rekonstruksi Koordinat Landmark GCN+GRU & Urutan Frame",
        "subtitle": "Hasil Rekonstruksi Overlap-Averaging Sliding Window (W=5) pada 5 Video Uji (prediction_sequence_summary.csv)",
        "left_title": "Proses Penyiapan Sekuens (export_gcn_gru_predictions.py)",
        "left_bullets": [
            "• Setiap graph temporal berukuran [5 frame x 75 node x 8 fitur] diprediksi oleh checkpoint terbaik per Fold (fold_1_best.pt s.d. fold_5_best.pt).",
            "• Frame yang tumpang tindih pada sliding window digabungkan dengan rata-rata terboboti pada node valid (window_overlap_count = 1 s.d. 5).",
            "• Menghasilkan 25.968 observasi node valid di sepanjang 365 frame video.",
            "• Otomatis diekspor ke CSV Wide-Frame, CSV Long-Node, serta JSON standar signesia_zfilter (raw, sg_centered, kalman_causal).",
        ],
        "table_title": "Tabel Data Hasil Ekspor Sekuens Prediksi GCN+GRU per Video (Fold 1 - 5)",
        "table_headers": ["Fold", "Video Kata", "Frame (Window)", "Frame Aktif (Pose/L/R)", "MAE (X, Y, Z)", "Delta MAE (dX, dY, dZ)"],
        "table_rows": [
            ["Fold 1", "a", "35 f (31 w)", "35 / 34 / 32 f", "0.0135, 0.0295, 0.0424", "0.0014, 0.0028, 0.0042"],
            ["Fold 2", "abjad", "78 f (74 w)", "78 / 67 / 65 f", "0.0155, 0.0299, 0.0482", "0.0024, 0.0039, 0.0082"],
            ["Fold 3", "acak", "47 f (43 w)", "47 / 46 / 44 f", "0.0139, 0.0397, 0.0594", "0.0018, 0.0042, 0.0105"],
            ["Fold 4", "adab", "84 f (80 w)", "84 / 77 / 81 f", "0.0115, 0.0311, 0.0910", "0.0010, 0.0021, 0.0071"],
            ["Fold 5", "adaptasi", "121 f (117 w)", "121 / 106 / 111 f", "0.0182, 0.0246, 0.0451", "0.0018, 0.0038, 0.0064"],
            ["TOTAL", "5 Video", "365 f (345 w)", "365 / 330 / 333 f", "0.0145, 0.0310, 0.0572", "0.0017, 0.0034, 0.0073"],
        ],
    },
    {
        "tag": "SLIDE 3 — TAHAP 2: PEMETAAN 75 NODE MEDIAPIPE KE 49 TULANG ARMATURE",
        "title": "Struktur Pemetaan Landmark ke Armature Avatar 3D Upper Body",
        "subtitle": "Referensi Pemetaan Tulang & Jumlah Observasi Valid pada Signesia_UpperBody_Development.blend",
        "left_title": "Konvensi Transformasi Ruang & Anchoring",
        "left_bullets": [
            "• Kalibrasi Rasio Layar 16:9 (1920x1080): Mengoreksi skala vertikal Y dengan faktor 9/16 (0.5625) dan menormalisasi terhadap lebar bahu Avatar (0.3366 m).",
            "• Panjang Lengan Avatar: Lengan Atas (L1) = 0.2734 m, Lengan Bawah (L2) = 0.2416 m, Panjang Tangan = 0.1906 m.",
            "• Depth-Sync Wrist Anchoring: Posisi X,Z tangan diambil presisi dari Hand Detector (node 33 & 54), sedangkan kedalaman Y disinkronkan dengan Pose Wrist (node 15 & 16).",
            "• Total 16.180 observasi bone-frame valid dipetakan ke 49 tulang aktif.",
        ],
        "table_title": "Tabel Referensi Pemetaan 75 Node MediaPipe -> 49 Tulang Armature",
        "table_headers": ["Kelompok", "Nama Tulang Blender", "Jml Tulang", "Pasangan Node MediaPipe", "Peran Kinematika pada Avatar"],
        "table_rows": [
            ["Torso", "spine02", "1 tulang", "Pose 12 -> Pose 11", "Kemiringan bahu & tubuh atas"],
            ["Arm_L", "upperarm01/02.L, lowerarm01/02.L", "4 tulang", "Pose 11 -> 13 -> 15", "2-Bone IK Lengan Kiri + Pronasi"],
            ["Arm_R", "upperarm01/02.R, lowerarm01/02.R", "4 tulang", "Pose 12 -> 14 -> 16", "2-Bone IK Lengan Kanan + Pronasi"],
            ["Wrist & Palm", "wrist.L/R, metacarpal1..4.L/R", "10 tulang", "Node 33->42 (L), 54->63 (R)", "Arah & putaran bidang telapak"],
            ["Thumb L/R", "finger1-1..3.L & finger1-1..3.R", "6 tulang", "Node 34..37 (L), 55..58 (R)", "Fleksi & aduksi 3 ruas ibu jari"],
            ["Fingers L", "finger2..5-1..3.L (4 jari kiri)", "12 tulang", "Node 38..53 (Index-Pinky L)", "Engsel fleksi -X individual (MCP/PIP/DIP)"],
            ["Fingers R", "finger2..5-1..3.R (4 jari kanan)", "12 tulang", "Node 59..74 (Index-Pinky R)", "Engsel fleksi -X individual (MCP/PIP/DIP)"],
        ],
    },
    {
        "tag": "SLIDE 4 — TAHAP 3A: DIAGNOSIS 5 MASALAH AVATAR KAKU & SOLUSI ANATOMIS",
        "title": "Dari Avatar Kaku/Melengkung Aneh Menuju Gerakan Anatomis",
        "subtitle": "Perbandingan Gejala Awal, Akar Masalah Teknis di Blender, dan Solusi Kode yang Diterapkan",
        "left_title": "Perbaikan Visual & Anatomi Jari/Pergelangan",
        "left_bullets": [
            "1. Penghapusan Icosphere: Menghapus custom_shape pada seluruh pose.bones dan menyembunyikan objek Armature di Viewport.",
            "2. Perbaikan Jari Melengkung ke Belakang: Pada rig ini, sumbu menekuk ke telapak adalah -X lokal. Rotasi 3D bebas diganti menjadi Euler((-curl, 0, 0)) per ruas.",
            "3. Fleksi Jari Individual + Kompensasi Rest-Pose (-11.5°): Pada kata 'A', telunjuk lurus (curl = 0.6°) sedangkan jari tengah/manis/kelingking mengepal penuh (curl = 72°-82°).",
            "4. Distribusi Twist Telapak: Putaran membalik telapak (Palm Normal) dibagi 50% di lowerarm02 dan 50% di wrist agar pergelangan tidak patah.",
        ],
        "table_title": "Tabel Diagnosis 5 Masalah Utama & Hasil Perbaikannya di Blender",
        "table_headers": ["No", "Masalah Visual Awal", "Penyebab Teknis (Before)", "Solusi Algoritma (After)", "Hasil Terukur"],
        "table_rows": [
            ["1", "Bulatan oranye menutupi wajah/jari", "Custom shape 'Icosphere' aktif", "pb.custom_shape = None & hide rig", "Avatar 100% bersih"],
            ["2", "Pergelangan patah & terpelintir", "Rotasi >67° & twist penuh di wrist", "Wrist clamp 48° + split twist 50:50", "Mesh wrist mulus"],
            ["3", "Ujung jari patah ke belakang", "Z-noise membalik vektor +128°", "Hinge Flexion sumbu lokal -X", "0° hyperextension"],
            ["4", "Semua jari menekuk seragam", "Rumus rasio tunggal tanpa offset", "Individual MCP/PIP/DIP - 0.20 rad", "Jari lurus vs kepal tegas"],
            ["5", "Lengan tertahan kaku di samping", "Hanya tulang 01 aktif, tulang 02=0°", "Collinear 01+02 + 2-Bone Arm IK", "Cosine Sim Arm 0.9986"],
        ],
    },
    {
        "tag": "SLIDE 5 — TAHAP 3B: INTEGRASI SIGNESIA Z-FILTER (BEFORE vs AFTER)",
        "title": "Integrasi Modul signesia_zfilter.py & Penghalusan Temporal",
        "subtitle": "Data Perbandingan Sebelum vs Sesudah Integrasi Savitzky-Golay Centered (W=7, p=2) & Quaternion SLERP",
        "left_title": "Cara Kerja Integrasi Z-Filter di Pipeline",
        "left_bullets": [
            "• Mengintegrasikan modul signesia_zfilter.py (tervalidasi pada 761 klip BISINDO) langsung ke tahap ekspor, bone mapping, dan script Blender.",
            "• Preset 'offline' (Savitzky-Golay W=7, p=2) meredam getaran kedalaman Z tanpa jeda waktu (0 frame lag).",
            "• Ditambah Short-Gap Linear Interpolation (celah <= 12 frame) dan Quaternion SLERP Post-Smoothing (koreksi antipodal q vs -q).",
            "• Kini mendukung 15 kata di Blender: 5 kata GCN+GRU + 10 kata sampel JSON Z-Filter (bagaimana, kira, kursi, lewat, putar, rasa, sekarang, timur, u, usir).",
        ],
        "table_title": "Tabel Data Before vs After Z-Filter & SLERP (avatar_evaluation_summary.csv)",
        "table_headers": ["Kelompok Tulang", "Jitter Before (deg/f^2)", "Jitter After (deg/f^2)", "Reduksi Jitter (%)", "Jerk Before (m/f^3)", "Jerk After (Reduksi %)"],
        "table_rows": [
            ["ALL (48 Tulang)", "6.5434", "4.5314", "+29.56 %", "0.0505", "0.0116 (+75.98 %)"],
            ["Arm_L (Lengan Kiri)", "2.9797", "2.0653", "+31.98 %", "0.0392", "0.0084 (+78.35 %)"],
            ["Arm_R (Lengan Kanan)", "2.5237", "1.8234", "+29.67 %", "0.0401", "0.0079 (+78.76 %)"],
            ["Hand_L (Tangan Kiri)", "7.5133", "5.3001", "+29.68 %", "0.0525", "0.0125 (+75.96 %)"],
            ["Hand_R (Tangan Kanan)", "7.3969", "4.9908", "+29.71 %", "0.0541", "0.0124 (+75.62 %)"],
        ],
    },
    {
        "tag": "SLIDE 6 — TAHAP 3C: ANALYTICAL 2-BONE IK & BIMANUAL CONTACT SOLVER",
        "title": "Presisi Gerakan Sebenarnya & Kontak Dua Tangan Menempel",
        "subtitle": "Bukti Pengukuran Jarak 3D di Blender Saat Tangan Bersentuhan (Before FK vs After 2-Bone IK + Contact Solver)",
        "left_title": "Mengapa Sekarang Tangan Bisa Menempel Presisi?",
        "left_bullets": [
            "1. Analytical 2-Bone Arm IK (solve_2bone_ik): Menghitung sudut segitiga Bahu (L1=0.273m) dan Siku (L2=0.242m) dengan Hukum Cosinus sehingga posisi wrist 3D di Blender tepat mencapai koordinat target (error < 0.2 mm).",
            "2. Closed-Loop Bimanual Contact Solver: Mendeteksi pasangan titik jari/tangan kiri (0..20) & kanan (0..20) terdekat di setiap frame video.",
            "3. Ketika jarak di video < 9.5 cm, solver membaca posisi 3D aktual jari tersebut di Armature Blender (get_avatar_hand_lm_pos) lalu mengoreksi target IK kedua pergelangan tangan agar titik kontak benar-benar bertemu!",
        ],
        "table_title": "Data Pengukuran Jarak Celah Tangan di Blender pada Frame Kontak",
        "table_headers": ["Video & Frame Kontak", "Titik Kontak Jari (L <-> R)", "Jarak Asli di Video", "Celah Lama (FK Kaku)", "Celah Baru (IK + Contact)", "Status Visual"],
        "table_rows": [
            ["abjad — Frame 10", "Ujung Tengah L_12 <-> R_13", "0.4 cm", "19.8 cm (Lepas)", "0.7 cm (0.007 m)", "Menempel Presisi"],
            ["abjad — Frame 40", "Ibu Jari L_4 <-> Ibu Jari R_4", "1.4 cm", "22.9 cm (Lepas)", "1.5 cm (0.015 m)", "Menempel Presisi"],
            ["abjad — Frame 46", "Ibu Jari L_4 <-> Kelingking R_20", "1.2 cm", "22.6 cm (Lepas)", "1.4 cm (0.014 m)", "Menempel Presisi"],
            ["abjad — Frame 49", "Telunjuk L_8 <-> Telunjuk R_8", "1.8 cm", "22.7 cm (Lepas)", "0.7 cm (0.007 m)", "Menempel Presisi"],
            ["abjad — Frame 64", "Kelingking L_20 <-> Ibu Jari R_4", "0.5 cm", "22.4 cm (Lepas)", "0.8 cm (0.008 m)", "Menempel Presisi"],
            ["abjad — Frame 73", "Jari Manis L_16 <-> Ibu Jari R_3", "0.2 cm", "14.3 cm (Lepas)", "0.2 cm (0.002 m)", "Menempel Presisi"],
            ["adaptasi — Frame 76", "Jari Manis L_14 <-> Manis R_16", "1.6 cm", "18.5 cm (Lepas)", "0.9 cm (0.009 m)", "Menempel Presisi"],
        ],
    },
    {
        "tag": "SLIDE 7 — TAHAP 4: HASIL EVALUASI LENGKAP PER VIDEO & KELOMPOK TULANG",
        "title": "Hasil Akhir Evaluasi Kesesuaian Pose, Arah, & Kelancaran Animasi",
        "subtitle": "Rekapitulasi Lengkap 5 Video Uji LOVO (avatar_evaluation_by_video_and_group.csv & avatar_evaluation_summary.csv)",
        "left_title": "Kesimpulan Evaluasi Akhir",
        "left_bullets": [
            "• Kesesuaian Pose Sangat Tinggi: Rata-rata Cosine Similarity mencapai 0.9915 di seluruh 5 video (tertinggi pada video 'acak' = 0.9938 dan 'abjad' = 0.9923) dengan rata-rata sudut error hanya 4.92 derajat.",
            "• Akurasi Posisi 3D (MPJPE): Rata-rata deviasi posisi ujung tulang di ruang 3D Blender hanya 2.64 cm (0.0264 m).",
            "• Konsistensi Arah Gerak: Mencapai rata-rata 89.35% (dan 90.39% pada tangan kanan).",
            "• Kelancaran Animasi (Smoothness): Reduksi Positional Jerk mencapai +75.98% dan reduksi Angular Jitter +29.56%.",
        ],
        "table_title": "Tabel Data Evaluasi Lengkap per Video Uji (Fold 1 - 5) & Kelompok Tulang",
        "table_headers": ["Video / Kelompok", "Bone-Frames", "Pose Cosine Sim", "Sudut Error (deg)", "MPJPE (m)", "Arah Sesuai (%)", "Reduksi Jerk (%)"],
        "table_rows": [
            ["Fold 1 — a", "1.600", "0.9919", "4.45 deg", "0.0288 m", "90.41 %", "+72.35 %"],
            ["Fold 2 — abjad", "3.264", "0.9923", "4.39 deg", "0.0295 m", "88.43 %", "+79.25 %"],
            ["Fold 3 — acak", "2.176", "0.9938", "4.29 deg", "0.0232 m", "93.47 %", "+76.17 %"],
            ["Fold 4 — adab", "3.832", "0.9912", "5.73 deg", "0.0202 m", "86.17 %", "+73.09 %"],
            ["Fold 5 — adaptasi", "5.308", "0.9885", "5.74 deg", "0.0304 m", "88.24 %", "+79.06 %"],
            ["Arm_L & Arm_R", "1.460 / sisi", "0.9986", "2.85 deg", "0.0233 m", "87.60 %", "+78.56 %"],
            ["Hand_L & Hand_R", "6.630 / sisi", "0.9900", "5.38 deg", "0.0271 m", "89.74 %", "+75.79 %"],
            ["RATA-RATA (ALL)", "16.180 total", "0.9915", "4.92 deg", "0.0264 m", "89.35 %", "+75.98 %"],
        ],
    },
]


def make_text_run(text, size_pt=12, bold=False, color_hex="1E293B"):
    sz = int(size_pt * 100)
    b_attr = ' b="1"' if bold else ""
    return (
        f"<a:r>"
        f'<a:rPr lang="id-ID" sz="{sz}"{b_attr} dirty="0">'
        f'<a:solidFill><a:srgbClr val="{color_hex}"/></a:solidFill>'
        f'<a:latin typeface="Segoe UI"/>'
        f"</a:rPr>"
        f"<a:t>{escape(str(text))}</a:t>"
        f"</a:r>"
    )


def make_rect_shape(
    shape_id,
    name,
    x,
    y,
    cx,
    cy,
    fill_hex,
    paragraphs,
    border_hex=None,
    round_radius=None,
):
    geom = "roundRect" if round_radius else "rect"
    av_lst = f'<a:avLst><a:gd name="adj" fmla="val {round_radius}"/></a:avLst>' if round_radius else "<a:avLst/>"
    ln_xml = (
        f'<a:ln w="12700"><a:solidFill><a:srgbClr val="{border_hex}"/></a:solidFill></a:ln>'
        if border_hex
        else "<a:ln/>"
    )
    p_xml_list = []
    for p_text, sz, is_bold, col, space_before in paragraphs:
        spc = f'<a:spcBef><a:spcPts val="{int(space_before*100)}"/></a:spcBef>' if space_before > 0 else ""
        p_xml_list.append(
            f"<a:p>"
            f'<a:pPr algn="l">{spc}<a:lnSpc><a:spcPct val="112000"/></a:lnSpc></a:pPr>'
            f"{make_text_run(p_text, size_pt=sz, bold=is_bold, color_hex=col)}"
            f"</a:p>"
        )
    tx_body = (
        "<p:txBody>"
        '<a:bodyPr wrap="square" lIns="140000" tIns="110000" rIns="140000" bIns="110000" anchor="t"/>'
        "<a:lstStyle/>"
        + "".join(p_xml_list)
        + "</p:txBody>"
    )
    return (
        "<p:sp>"
        "<p:nvSpPr>"
        f'<p:cNvPr id="{shape_id}" name="{escape(name)}"/>'
        "<p:cNvSpPr/>"
        "<p:nvPr/>"
        "</p:nvSpPr>"
        "<p:spPr>"
        f'<a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        f'<a:prstGeom prst="{geom}">{av_lst}</a:prstGeom>'
        f'<a:solidFill><a:srgbClr val="{fill_hex}"/></a:solidFill>'
        f"{ln_xml}"
        "</p:spPr>"
        f"{tx_body}"
        "</p:sp>"
    )


def make_table_graphic_frame(shape_id, name, x, y, cx, cy, headers, rows):
    n_cols = len(headers)
    # Proporsi lebar kolom: kolom pertama sedikit lebih lebar jika 4-7 kolom
    col_w = cx // n_cols
    grid_cols = "".join(f'<a:gridCol w="{col_w}"/>' for _ in range(n_cols))

    total_rows = len(rows) + 1
    row_h = max(320000, cy // max(1, total_rows))

    def build_cell(text, is_header=False, is_last_row=False, col_idx=0):
        if is_header:
            bg = "0F172A"
            fg = "FFFFFF"
            bold = True
            sz = 10.5
        elif is_last_row and ("TOTAL" in str(rows[-1][0]) or "RATA" in str(rows[-1][0])):
            bg = "E0F2FE"
            fg = "0369A1"
            bold = True
            sz = 10.5
        else:
            bg = "F8FAFC" if (col_idx == 0) else "FFFFFF"
            fg = "0F172A" if (col_idx == 0) else "1E293B"
            bold = (col_idx == 0) or (col_idx == n_cols - 1)
            if col_idx == n_cols - 1:
                fg = "0D9488"
            sz = 10.0

        algn = "l" if col_idx <= 1 else "ctr"
        return (
            "<a:tc>"
            "<a:txBody>"
            '<a:bodyPr wrap="square" lIns="65000" tIns="45000" rIns="65000" bIns="45000" anchor="ctr"/>'
            "<a:lstStyle/>"
            f'<a:p><a:pPr algn="{algn}"/>{make_text_run(text, size_pt=sz, bold=bold, color_hex=fg)}</a:p>'
            "</a:txBody>"
            "<a:tcPr marL=\"65000\" marR=\"65000\" marT=\"45000\" marB=\"45000\" anchor=\"ctr\">"
            '<a:lnL w="9525"><a:solidFill><a:srgbClr val="CBD5E1"/></a:solidFill></a:lnL>'
            '<a:lnR w="9525"><a:solidFill><a:srgbClr val="CBD5E1"/></a:solidFill></a:lnR>'
            '<a:lnT w="9525"><a:solidFill><a:srgbClr val="CBD5E1"/></a:solidFill></a:lnT>'
            '<a:lnB w="9525"><a:solidFill><a:srgbClr val="CBD5E1"/></a:solidFill></a:lnB>'
            f'<a:solidFill><a:srgbClr val="{bg}"/></a:solidFill>'
            "</a:tcPr>"
            "</a:tc>"
        )

    tr_list = []
    # Header row
    tr_list.append(
        f'<a:tr h="{row_h}">'
        + "".join(build_cell(h, is_header=True, col_idx=ci) for ci, h in enumerate(headers))
        + "</a:tr>"
    )
    # Data rows
    for ri, r_vals in enumerate(rows):
        is_last = ri == len(rows) - 1
        tr_list.append(
            f'<a:tr h="{row_h}">'
            + "".join(
                build_cell(v, is_header=False, is_last_row=is_last, col_idx=ci)
                for ci, v in enumerate(r_vals)
            )
            + "</a:tr>"
        )

    return (
        "<p:graphicFrame>"
        "<p:nvGraphicFramePr>"
        f'<p:cNvPr id="{shape_id}" name="{escape(name)}"/>'
        '<p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr>'
        "<p:nvPr/>"
        "</p:nvGraphicFramePr>"
        f'<p:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></p:xfrm>'
        "<a:graphic>"
        '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
        "<a:tbl>"
        "<a:tblPr firstRow=\"1\" bandRow=\"1\"/>"
        f"<a:tblGrid>{grid_cols}</a:tblGrid>"
        + "".join(tr_list)
        + "</a:tbl>"
        "</a:graphicData>"
        "</a:graphic>"
        "</p:graphicFrame>"
    )


def build_slide_xml(slide_idx, data):
    shapes = []
    # 1. Background
    shapes.append(
        make_rect_shape(
            2,
            "Background",
            0,
            0,
            SLIDE_W,
            SLIDE_H,
            "F1F5F9",
            [("", 10, False, "F1F5F9", 0)],
        )
    )
    # 2. Header Banner Navy
    shapes.append(
        make_rect_shape(
            3,
            "HeaderBanner",
            0,
            0,
            SLIDE_W,
            1520000,
            "0F172A",
            [
                (data["tag"], 10.5, True, "38BDF8", 0),
                (data["title"], 21, True, "FFFFFF", 3),
                (data["subtitle"], 12, False, "CBD5E1", 3),
            ],
        )
    )

    # 3. Left Card (Penjelasan Teknis & Algoritma)
    left_x = 320000
    card_y = 1700000
    left_w = 4350000
    card_h = 4750000

    left_paragraphs = [(data["left_title"], 14.5, True, "0284C7", 0)]
    for b_line in data["left_bullets"]:
        left_paragraphs.append((b_line, 11.8, False, "1E293B", 8))

    shapes.append(
        make_rect_shape(
            4,
            "LeftExplanationCard",
            left_x,
            card_y,
            left_w,
            card_h,
            "FFFFFF",
            left_paragraphs,
            border_hex="CBD5E1",
            round_radius=3500,
        )
    )

    # 4. Right Table Title Banner + Native PowerPoint Data Table
    right_x = 4850000
    right_w = 7020000

    shapes.append(
        make_rect_shape(
            5,
            "TableTitleBox",
            right_x,
            card_y,
            right_w,
            450000,
            "0D9488",
            [(data["table_title"], 13, True, "FFFFFF", 0)],
            round_radius=3000,
        )
    )

    shapes.append(
        make_table_graphic_frame(
            6,
            "DataTable",
            right_x,
            card_y + 490000,
            right_w,
            card_h - 490000,
            data["table_headers"],
            data["table_rows"],
        )
    )

    # 5. Footer
    shapes.append(
        make_rect_shape(
            10,
            "Footer",
            320000,
            6520000,
            11550000,
            260000,
            "F1F5F9",
            [
                (
                    f"Signesia Research — Optimasi Spatio-Temporal Landmark MediaPipe ke Avatar 3D Blender   |   Data Riil Eksperimen LOVO 5-Fold   |   Slide {slide_idx} / {len(SLIDES_DATA)}",
                    9.5,
                    False,
                    "475569",
                    0,
                )
            ],
        )
    )

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        "<p:cSld>"
        "<p:spTree>"
        "<p:nvGrpSpPr>"
        '<p:cNvPr id="1" name=""/>'
        "<p:cNvGrpSpPr/>"
        "<p:nvPr/>"
        "</p:nvGrpSpPr>"
        "<p:grpSpPr>"
        '<a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm>'
        "</p:grpSpPr>"
        + "".join(shapes)
        + "</p:spTree>"
        "</p:cSld>"
        "<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>"
        "</p:sld>"
    )


def create_pptx(output_path):
    n_slides = len(SLIDES_DATA)

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>'
        '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>'
        '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'
        '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.drawingml.theme+xml"/>'
        + "".join(
            f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
            for i in range(1, n_slides + 1)
        )
        + "</Types>"
    )

    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
        "</Relationships>"
    )

    pres_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/>'
        + "".join(
            f'<Relationship Id="rId{i+2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
            for i in range(1, n_slides + 1)
        )
        + "</Relationships>"
    )

    pres_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
        "<p:sldIdLst>"
        + "".join(
            f'<p:sldId id="{255+i}" r:id="rId{i+2}"/>' for i in range(1, n_slides + 1)
        )
        + "</p:sldIdLst>"
        f'<p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}" type="screen16x9"/>'
        f'<p:notesSz cx="{SLIDE_H}" cy="{SLIDE_W}"/>'
        "</p:presentation>"
    )

    slide_master_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        "<p:cSld><p:spTree>"
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        "</p:spTree></p:cSld>"
        '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
        '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>'
        "</p:sldMaster>"
    )

    slide_master_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>'
        "</Relationships>"
    )

    slide_layout_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1">'
        "<p:cSld name=\"Blank\"><p:spTree>"
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        "</p:spTree></p:cSld>"
        "<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>"
        "</p:sldLayout>"
    )

    slide_layout_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>'
        "</Relationships>"
    )

    slide_rel_template = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        "</Relationships>"
    )

    theme_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="SignesiaTheme">'
        "<a:themeElements>"
        '<a:clrScheme name="Signesia">'
        '<a:dk1><a:srgbClr val="0F172A"/></a:dk1>'
        '<a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>'
        '<a:dk2><a:srgbClr val="1E293B"/></a:dk2>'
        '<a:lt2><a:srgbClr val="F8FAFC"/></a:lt2>'
        '<a:accent1><a:srgbClr val="0284C7"/></a:accent1>'
        '<a:accent2><a:srgbClr val="0D9488"/></a:accent2>'
        '<a:accent3><a:srgbClr val="38BDF8"/></a:accent3>'
        '<a:accent4><a:srgbClr val="6366F1"/></a:accent4>'
        '<a:accent5><a:srgbClr val="F59E0B"/></a:accent5>'
        '<a:accent6><a:srgbClr val="10B981"/></a:accent6>'
        '<a:hlink><a:srgbClr val="0284C7"/></a:hlink>'
        '<a:folHlink><a:srgbClr val="6366F1"/></a:folHlink>'
        "</a:clrScheme>"
        '<a:fontScheme name="SignesiaFonts">'
        '<a:majorFont><a:latin typeface="Segoe UI"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont>'
        '<a:minorFont><a:latin typeface="Segoe UI"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont>'
        "</a:fontScheme>"
        '<a:fmtScheme name="SignesiaFmt">'
        "<a:fillStyleLst><a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill><a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill><a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill></a:fillStyleLst>"
        "<a:lnStyleLst><a:ln w=\"9525\"><a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill></a:ln><a:ln w=\"9525\"><a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill></a:ln><a:ln w=\"9525\"><a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill></a:ln></a:lnStyleLst>"
        "<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>"
        "<a:bgFillStyleLst><a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill><a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill><a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill></a:bgFillStyleLst>"
        "</a:fmtScheme>"
        "</a:themeElements>"
        "</a:theme>"
    )

    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("ppt/presentation.xml", pres_xml)
        zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels)
        zf.writestr("ppt/slideMasters/slideMaster1.xml", slide_master_xml)
        zf.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", slide_master_rels)
        zf.writestr("ppt/slideLayouts/slideLayout1.xml", slide_layout_xml)
        zf.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", slide_layout_rels)
        zf.writestr("ppt/theme/theme1.xml", theme_xml)

        for idx, s_data in enumerate(SLIDES_DATA, start=1):
            zf.writestr(f"ppt/slides/slide{idx}.xml", build_slide_xml(idx, s_data))
            zf.writestr(f"ppt/slides/_rels/slide{idx}.xml.rels", slide_rel_template)

    print(f"File PowerPoint lengkap dengan tabel data berhasil dibuat: {output_path} ({len(SLIDES_DATA)} slide)")


if __name__ == "__main__":
    create_pptx(OUT_PPTX)
