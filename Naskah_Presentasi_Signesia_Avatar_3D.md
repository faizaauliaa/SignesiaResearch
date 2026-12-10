# Naskah Presentasi Lengkap — Optimasi Gerakan Avatar 3D Bahasa Isyarat (Signesia)

**Panduan Bicara Slide demi Slide (Slide 1 s.d. Slide 7) Beserta Tabel Data Lengkap**

---

## SLIDE 1 — RINGKASAN EKSEKUTIF & TARGET PENELITIAN: Optimasi Gerakan Avatar 3D Bahasa Isyarat (Signesia)

### Naskah yang Dibacakan ke Dosen:

Selamat pagi/siang/sore Bapak/Ibu dosen. Pada presentasi progres minggu ini, saya akan memaparkan kelanjutan penelitian Signesia, yaitu dari hasil evaluasi model spatio-temporal GCN+GRU menuju penerapan gerakan pada Avatar 3D Upper Body di Blender, termasuk seluruh proses perbaikan dari kondisi avatar yang awalnya kaku dan belum menyatu hingga kini bergerak mulus, anatomis, dan presisi saat kedua tangan bersentuhan.

Secara keseluruhan, pengerjaan minggu ini mencakup empat tahapan utama:

1. Pertama, menyiapkan koordinat landmark hasil prediksi GCN+GRU beserta urutan frame-nya pada 5 video uji Leave-One-Video-Out (LOVO), dengan total 365 frame dari 345 sliding windows.

2. Kedua, memetakan 75 landmark MediaPipe (Pose tubuh atas serta jari tangan kiri dan kanan) ke 49 tulang Armature Avatar 3D di Blender.

3. Ketiga, memperbaiki kualitas animasi di Blender—mulai dari pembersihan visual, perbaikan anatomi jari dan pergelangan, integrasi modul Signesia Z-Filter, hingga penerapan Analytical 2-Bone Inverse Kinematics dan Bimanual Contact Solver.

4. Keempat, mengevaluasi kesesuaian pose, arah gerakan, dan kelancaran animasi terhadap video sumber.

Seperti terlihat pada Tabel Ringkasan di Slide 1, rangkaian perbaikan ini menghasilkan lompatan performa yang sangat signifikan: Pose Cosine Similarity meningkat dari kondisi awal 0.5711 menjadi 0.9915 (error sudut turun dari 51.27 derajat menjadi hanya 4.92 derajat), error posisi ujung tulang (MPJPE) turun dari 18 cm menjadi 2.64 cm, Positional Jerk berkurang sebesar 76%, dan celah saat kedua tangan bersentuhan yang tadinya masih renggang 22.6 cm kini sudah menempel presisi dengan jarak 0.2 sampai 1.5 cm.

### Tabel Data pada Slide:

| Metrik Evaluasi Utama | Awal (Kaku/Raw) | Sebelum IK | Sekarang (Final) |
| --- | --- | --- | --- |
| Pose Cosine Similarity | 0.5711 | 0.6704 | 0.9915 (+73.6%) |
| Rata-rata Sudut Error | 51.27 deg | 41.23 deg | 4.92 deg (-90.4%) |
| Error Posisi Ujung Tulang (MPJPE) | 0.1800 m | 0.1598 m | 0.0264 m (-85.3%) |
| Kesesuaian Arah Gerak (%) | 93.85 % | 83.66 % | 89.35 % (Akurat) |
| Positional Jerk (m/frame^3) | 0.0505 (Kasar) | 0.0333 | 0.0116 (-76.0%) |
| Reduksi Angular Jitter Sendi | 0.0 % (Baseline) | +25.48 % | +29.56 % (Halus) |
| Celah Saat Tangan Menempel | 22.6 cm (Lepas) | 21.9 cm | 0.2 - 1.5 cm (Nempel) |


---

## SLIDE 2 — TAHAP 1: DATA SEKUENS PREDIKSI GCN+GRU (LOVO 5-FOLD): Rekonstruksi Koordinat Landmark GCN+GRU & Urutan Frame

### Naskah yang Dibacakan ke Dosen:

Masuk ke Tahap Pertama pada Slide ke-2, yaitu penyiapan sekuens koordinat dari model GCN+GRU.

Karena model GCN+GRU memproses data dalam bentuk sliding window berukuran 5 frame ([5 x 75 node x 8 fitur]), setiap frame pada video diprediksi oleh hingga 5 window yang saling tumpang tindih. Oleh karena itu, saya membuat skrip export_gcn_gru_predictions.py yang melakukan Overlap Averaging khusus pada node yang berstatus valid, sehingga menghasilkan urutan frame utuh dari frame ke-0 sampai frame terakhir tanpa duplikasi maupun lompatan indeks.

Pada Tabel Data di Slide 2, terlihat rincian kelima fold LOVO: Fold 1 (kata 'a') memiliki 35 frame dari 31 window dengan MAE (0.0135, 0.0295, 0.0424); Fold 2 (kata 'abjad') 78 frame dari 74 window; Fold 3 (kata 'acak') 47 frame dari 43 window; Fold 4 (kata 'adab') 84 frame dari 80 window; dan Fold 5 (kata 'adaptasi') 121 frame dari 117 window.

Total terdapat 25.968 observasi node valid yang diekspor ke dalam format CSV per-frame, CSV per-node, serta format JSON standar yang langsung terhubung dengan modul Z-Filter.

### Tabel Data pada Slide:

| Fold | Video Kata | Frame (Window) | Frame Aktif (Pose/L/R) | MAE (X, Y, Z) | Delta MAE (dX, dY, dZ) |
| --- | --- | --- | --- | --- | --- |
| Fold 1 | a | 35 f (31 w) | 35 / 34 / 32 f | 0.0135, 0.0295, 0.0424 | 0.0014, 0.0028, 0.0042 |
| Fold 2 | abjad | 78 f (74 w) | 78 / 67 / 65 f | 0.0155, 0.0299, 0.0482 | 0.0024, 0.0039, 0.0082 |
| Fold 3 | acak | 47 f (43 w) | 47 / 46 / 44 f | 0.0139, 0.0397, 0.0594 | 0.0018, 0.0042, 0.0105 |
| Fold 4 | adab | 84 f (80 w) | 84 / 77 / 81 f | 0.0115, 0.0311, 0.0910 | 0.0010, 0.0021, 0.0071 |
| Fold 5 | adaptasi | 121 f (117 w) | 121 / 106 / 111 f | 0.0182, 0.0246, 0.0451 | 0.0018, 0.0038, 0.0064 |
| TOTAL | 5 Video | 365 f (345 w) | 365 / 330 / 333 f | 0.0145, 0.0310, 0.0572 | 0.0017, 0.0034, 0.0073 |


---

## SLIDE 3 — TAHAP 2: PEMETAAN 75 NODE MEDIAPIPE KE 49 TULANG ARMATURE: Struktur Pemetaan Landmark ke Armature Avatar 3D Upper Body

### Naskah yang Dibacakan ke Dosen:

Selanjutnya pada Slide ke-3 (Tahap Kedua), saya memetakan ke-75 titik landmark MediaPipe tersebut ke 49 tulang aktif pada Armature di file Signesia_UpperBody_Development.blend.

Di tahap ini, ada dua kalibrasi penting yang kami terapkan:

1. Pertama adalah Kalibrasi Rasio Layar 16:9 dan Lebar Bahu. Video sumber memiliki resolusi widescreen 1920 x 1080 (rasio 16:9), sedangkan koordinat MediaPipe ternormalisasi di [0, 1]. Kami mengoreksi sumbu vertikal dengan faktor 9/16 (0.5625) dan menyelaraskan skalanya terhadap lebar bahu asli Avatar 3D di Blender yaitu 0.3366 meter.

2. Kedua adalah Depth-Sync Wrist Anchoring. Karena MediaPipe Pose dan MediaPipe Hand memiliki titik nol kedalaman Z yang berbeda, kami mengambil posisi layar (X, Z) tangan langsung dari Hand Detector (node 33 dan 54) yang jauh lebih akurat, lalu menyinkronkan kedalaman Y-nya dengan titik pergelangan Pose (node 15 dan 16).

Pada Tabel di Slide 3, terlihat pembagian ke-49 tulang tersebut: mulai dari spine02 untuk kemiringan bahu, 4 tulang lengan kiri (upperarm01/02.L, lowerarm01/02.L), 4 tulang lengan kanan, 10 tulang pergelangan dan telapak (wrist & metacarpal), 6 tulang ibu jari, hingga 24 tulang untuk keempat jari tangan kiri dan kanan.

### Tabel Data pada Slide:

| Kelompok | Nama Tulang Blender | Jml Tulang | Pasangan Node MediaPipe | Peran Kinematika pada Avatar |
| --- | --- | --- | --- | --- |
| Torso | spine02 | 1 tulang | Pose 12 -> Pose 11 | Kemiringan bahu & tubuh atas |
| Arm_L | upperarm01/02.L, lowerarm01/02.L | 4 tulang | Pose 11 -> 13 -> 15 | 2-Bone IK Lengan Kiri + Pronasi |
| Arm_R | upperarm01/02.R, lowerarm01/02.R | 4 tulang | Pose 12 -> 14 -> 16 | 2-Bone IK Lengan Kanan + Pronasi |
| Wrist & Palm | wrist.L/R, metacarpal1..4.L/R | 10 tulang | Node 33->42 (L), 54->63 (R) | Arah & putaran bidang telapak |
| Thumb L/R | finger1-1..3.L & finger1-1..3.R | 6 tulang | Node 34..37 (L), 55..58 (R) | Fleksi & aduksi 3 ruas ibu jari |
| Fingers L | finger2..5-1..3.L (4 jari kiri) | 12 tulang | Node 38..53 (Index-Pinky L) | Engsel fleksi -X individual (MCP/PIP/DIP) |
| Fingers R | finger2..5-1..3.R (4 jari kanan) | 12 tulang | Node 59..74 (Index-Pinky R) | Engsel fleksi -X individual (MCP/PIP/DIP) |


---

## SLIDE 4 — TAHAP 3A: DIAGNOSIS 5 MASALAH AVATAR KAKU & SOLUSI ANATOMIS: Dari Avatar Kaku/Melengkung Aneh Menuju Gerakan Anatomis

### Naskah yang Dibacakan ke Dosen:

Masuk ke Slide ke-4, di sinilah kami mendiagnosis mengapa pada percobaan awal di Blender, tampilan dan gerakan avatar terlihat kaku serta jari-jarinya melengkung tidak wajar.

Seperti terangkum pada Tabel Diagnosis di Slide 4, kami menemukan 5 akar masalah teknis beserta solusinya:

1. Masalah pertama: Munculnya bulatan-bulatan oranye yang menutupi wajah dan jari avatar. Ternyata itu adalah objek Custom Bone Shape 'Icosphere' bawaan rig. Solusinya, kami menghapus atribut custom_shape pada seluruh pose.bones dan menyembunyikan kerangka Armature di Viewport sehingga karakter terlihat 100% bersih.

2. Masalah kedua: Pergelangan tangan yang terlihat gepeng atau patah. Ini terjadi karena rotasi bebas memutar tulang wrist lebih dari 67 derajat disertai puntiran (twist) penuh di satu titik. Solusinya, kami membatasi sudut ayun wrist maksimal 48 derajat dan membagi putaran membalik telapak tangan (Pronasi-Supinasi dari Palm Normal Vector) secara merata: 50% di lengan bawah (lowerarm02) dan 50% di pergelangan (wrist), sesuai anatomi tulang hasta-pengumpil manusia.

3. Masalah ketiga: Ujung jari yang patah melengkung ke arah punggung tangan (hyperextension hingga +128 derajat). Karena ruas jari sangat pendek (~2 cm), sedikit noise pada kedalaman Z langsung membalikkan arah vektor 3D. Setelah kami periksa sumbu lokal rig-nya, ternyata arah menekuk jari ke dalam telapak pada model ini adalah sumbu lokal -X. Maka, rotasi bebas kami ganti menjadi Anatomical Hinge Flexion murni pada sumbu -X (Euler(-curl, 0, 0)), sehingga 0% kemungkinan jari patah ke belakang.

4. Masalah keempat: Semua jari menekuk secara seragam. Solusinya, kami menghitung sudut tekukan tiap ruas (MCP, PIP, DIP) secara individual untuk masing-masing jari dan menambahkan kompensasi rest-pose sebesar -0.20 radian (-11.5 derajat). Hasilnya sangat tegas: misalnya pada kata 'A', jari telunjuk berdiri lurus sempurna sementara jari tengah, manis, dan kelingking mengepal rapat.

5. Masalah kelima: Lengan yang tertahan kaku di samping badan. Sebelumnya hanya tulang upperarm01 dan lowerarm01 yang diputar, sementara 02-nya bernilai nol. Sekarang kedua segmen (01 + 02) disejajarkan secara kolinear dan digerakkan dengan Inverse Kinematics.

### Tabel Data pada Slide:

| No | Masalah Visual Awal | Penyebab Teknis (Before) | Solusi Algoritma (After) | Hasil Terukur |
| --- | --- | --- | --- | --- |
| 1 | Bulatan oranye menutupi wajah/jari | Custom shape 'Icosphere' aktif | pb.custom_shape = None & hide rig | Avatar 100% bersih |
| 2 | Pergelangan patah & terpelintir | Rotasi >67 deg & twist penuh di wrist | Wrist clamp 48 deg + split twist 50:50 | Mesh wrist mulus |
| 3 | Ujung jari patah ke belakang | Z-noise membalik vektor +128 deg | Hinge Flexion sumbu lokal -X | 0 deg hyperextension |
| 4 | Semua jari menekuk seragam | Rumus rasio tunggal tanpa offset | Individual MCP/PIP/DIP - 0.20 rad | Jari lurus vs kepal tegas |
| 5 | Lengan tertahan kaku di samping | Hanya tulang 01 aktif, tulang 02=0 deg | Collinear 01+02 + 2-Bone Arm IK | Cosine Sim Arm 0.9986 |


---

## SLIDE 5 — TAHAP 3B: INTEGRASI SIGNESIA Z-FILTER (BEFORE vs AFTER): Integrasi Modul signesia_zfilter.py & Penghalusan Temporal

### Naskah yang Dibacakan ke Dosen:

Pada Slide ke-5, untuk mengatasi getaran (jitter) pada sumbu kedalaman Z dan menghaluskan transisi gerak antar-frame, kami mengintegrasikan modul signesia_zfilter.py hasil riset rekan satu tim Signesia ke dalam pipeline kami.

Kami menggunakan preset pemenang evaluasi 761 klip BISINDO, yaitu Savitzky-Golay Centered (W=7, p=2), yang menghaluskan lintasan koordinat tanpa menimbulkan keterlambatan waktu (0 frame lag).

Selain itu, kami menambahkan Short-Gap Linear Interpolation untuk mengisi celah ketika tangan sempat hilang deteksi beberapa frame (<= 12 frame) akibat gerakan cepat, serta Quaternion SLERP Post-Smoothing dengan koreksi tanda antipodal (q vs -q) pada seluruh 49 tulang.

Berkat integrasi ini, skrip Blender kami sekarang juga dapat langsung memutar 15 kata bahasa isyarat (5 kata dari model GCN+GRU kami ditambah 10 kata sampel JSON dari paket Z-Filter).

Pada Tabel Data Before vs After di Slide 5, terlihat bahwa integrasi Z-Filter dan SLERP menurunkan Jitter Percepatan Sudut dari 6.54 menjadi 4.53 derajat/frame^2 (+29.56%), dan menurunkan Positional Jerk secara drastis dari 0.0505 menjadi 0.0116 (reduksi +75.98% secara keseluruhan, dan hingga +78.76% pada lengan).

### Tabel Data pada Slide:

| Kelompok Tulang | Jitter Before (deg/f^2) | Jitter After (deg/f^2) | Reduksi Jitter (%) | Jerk Before (m/f^3) | Jerk After (Reduksi %) |
| --- | --- | --- | --- | --- | --- |
| ALL (48 Tulang) | 6.5434 | 4.5314 | +29.56 % | 0.0505 | 0.0116 (+75.98 %) |
| Arm_L (Lengan Kiri) | 2.9797 | 2.0653 | +31.98 % | 0.0392 | 0.0084 (+78.35 %) |
| Arm_R (Lengan Kanan) | 2.5237 | 1.8234 | +29.67 % | 0.0401 | 0.0079 (+78.76 %) |
| Hand_L (Tangan Kiri) | 7.5133 | 5.3001 | +29.68 % | 0.0525 | 0.0125 (+75.96 %) |
| Hand_R (Tangan Kanan) | 7.3969 | 4.9908 | +29.71 % | 0.0541 | 0.0124 (+75.62 %) |


---

## SLIDE 6 — TAHAP 3C: ANALYTICAL 2-BONE IK & BIMANUAL CONTACT SOLVER: Presisi Gerakan Sebenarnya & Kontak Dua Tangan Menempel

### Naskah yang Dibacakan ke Dosen:

Selanjutnya pada Slide ke-6, kami menyelesaikan masalah krusial terakhir: mengapa ketika di video asli kedua tangan peraga saling menempel, di avatar Blender sebelumnya kedua tangan masih terpisah sejauh ~22 cm?

Setelah dianalisis secara geometris, pendekatan Forward Kinematics (FK) yang hanya menyalin sudut bahu dan siku sangat dipengaruhi oleh perbedaan proporsi lebar bahu dan panjang lengan antara manusia asli dengan model 3D, sehingga posisi ujung lengan bawah meleset saat menyilang di depan dada.

Untuk mengatasinya, kami mengimplementasikan dua algoritma baru di blender_upper_body_animation.py:

1. Pertama, Analytical 2-Bone Arm Inverse Kinematics (solve_2bone_ik): Menggunakan Hukum Cosinus Segitiga pada panjang lengan atas avatar (L1 = 0.2734 m) dan lengan bawah (L2 = 0.2416 m), kami menghitung posisi siku dan pergelangan secara analitik sehingga posisi 3D pergelangan tangan di Blender dijamin tepat mencapai koordinat target dengan selisih kurang dari 0.2 milimeter.

2. Kedua, Closed-Loop Bimanual Contact Solver: Pada setiap frame, algoritma mencari pasangan titik jari/tangan kiri (0..20) dan kanan (0..20) yang paling berdekatan di video. Ketika kedua tangan berdekatan atau bersentuhan di video, solver membaca posisi 3D aktual jari tersebut pada Armature Blender (get_avatar_hand_lm_pos), lalu mengoreksi target IK kedua pergelangan tangan secara closed-loop agar kedua titik jari tersebut benar-benar bertemu di ruang 3D Blender.

Buktinya dapat dilihat pada Tabel Pengukuran di Slide 6: pada video 'abjad' Frame 10, 40, 46, 49, 64, hingga 73 serta video 'adaptasi' Frame 76, celah yang tadinya 14 hingga 22.9 cm kini seluruhnya rapat menempel di kisaran 0.2 cm sampai 1.5 cm.

### Tabel Data pada Slide:

| Video & Frame Kontak | Titik Kontak Jari (L <-> R) | Jarak Asli di Video | Celah Lama (FK Kaku) | Celah Baru (IK + Contact) | Status Visual |
| --- | --- | --- | --- | --- | --- |
| abjad — Frame 10 | Ujung Tengah L_12 <-> R_13 | 0.4 cm | 19.8 cm (Lepas) | 0.7 cm (0.007 m) | Menempel Presisi |
| abjad — Frame 40 | Ibu Jari L_4 <-> Ibu Jari R_4 | 1.4 cm | 22.9 cm (Lepas) | 1.5 cm (0.015 m) | Menempel Presisi |
| abjad — Frame 46 | Ibu Jari L_4 <-> Kelingking R_20 | 1.2 cm | 22.6 cm (Lepas) | 1.4 cm (0.014 m) | Menempel Presisi |
| abjad — Frame 49 | Telunjuk L_8 <-> Telunjuk R_8 | 1.8 cm | 22.7 cm (Lepas) | 0.7 cm (0.007 m) | Menempel Presisi |
| abjad — Frame 64 | Kelingking L_20 <-> Ibu Jari R_4 | 0.5 cm | 22.4 cm (Lepas) | 0.8 cm (0.008 m) | Menempel Presisi |
| abjad — Frame 73 | Jari Manis L_16 <-> Ibu Jari R_3 | 0.2 cm | 14.3 cm (Lepas) | 0.2 cm (0.002 m) | Menempel Presisi |
| adaptasi — Frame 76 | Jari Manis L_14 <-> Manis R_16 | 1.6 cm | 18.5 cm (Lepas) | 0.9 cm (0.009 m) | Menempel Presisi |


---

## SLIDE 7 — TAHAP 4: HASIL EVALUASI LENGKAP PER VIDEO & PENUTUP: Hasil Akhir Evaluasi Kesesuaian Pose, Arah, & Kelancaran Animasi

### Naskah yang Dibacakan ke Dosen:

Terakhir, pada Slide ke-7 (Tahap Keempat) adalah rekapitulasi evaluasi kuantitatif akhir di seluruh 5 video uji LOVO (16.180 total bone-frames) yang diambil dari file avatar_evaluation_by_video_and_group.csv:

• Pada Fold 1 (video 'a'): Pose Cosine Similarity mencapai 0.9919, sudut error 4.45 derajat, kesesuaian arah gerak 90.41%, dan reduksi Jerk +72.35%.

• Pada Fold 2 (video 'abjad'): Pose Cosine Similarity 0.9923, sudut error 4.39 derajat, kesesuaian arah 88.43%, dan reduksi Jerk +79.25%.

• Pada Fold 3 (video 'acak'): Pose Cosine Similarity tertinggi sebesar 0.9938, sudut error 4.29 derajat, kesesuaian arah 93.47%, dan reduksi Jerk +76.17%.

• Pada Fold 4 (video 'adab'): Pose Cosine Similarity 0.9912, MPJPE terbaik 0.0202 m (2.02 cm), dan reduksi Jerk +73.09%.

• Pada Fold 5 (video 'adaptasi'): Pose Cosine Similarity 0.9885, kesesuaian arah 88.24%, dan reduksi Jerk +79.06%.

Secara rata-rata keseluruhan (baris RATA-RATA ALL), sistem pemetaan dan animasi 3D yang telah diperbaiki ini mencapai Pose Cosine Similarity 0.9915, rata-rata sudut error 4.92 derajat, error posisi 3D (MPJPE) 2.64 cm, kesesuaian arah gerak 89.35%, dan peningkatan kelancaran animasi (reduksi Jerk) sebesar +75.98%.

Selanjutnya izin saya menampilkan demo langsung animasinya di aplikasi Blender. Terima kasih, Bapak/Ibu.

### Tabel Data pada Slide:

| Video / Kelompok | Bone-Frames | Pose Cosine Sim | Sudut Error (deg) | MPJPE (m) | Arah Sesuai (%) | Reduksi Jerk (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Fold 1 — a | 1.600 | 0.9919 | 4.45 deg | 0.0288 m | 90.41 % | +72.35 % |
| Fold 2 — abjad | 3.264 | 0.9923 | 4.39 deg | 0.0295 m | 88.43 % | +79.25 % |
| Fold 3 — acak | 2.176 | 0.9938 | 4.29 deg | 0.0232 m | 93.47 % | +76.17 % |
| Fold 4 — adab | 3.832 | 0.9912 | 5.73 deg | 0.0202 m | 86.17 % | +73.09 % |
| Fold 5 — adaptasi | 5.308 | 0.9885 | 5.74 deg | 0.0304 m | 88.24 % | +79.06 % |
| Arm_L & Arm_R | 1.460 / sisi | 0.9986 | 2.85 deg | 0.0233 m | 87.60 % | +78.56 % |
| Hand_L & Hand_R | 6.630 / sisi | 0.9900 | 5.38 deg | 0.0271 m | 89.74 % | +75.79 % |
| RATA-RATA (ALL) | 16.180 total | 0.9915 | 4.92 deg | 0.0264 m | 89.35 % | +75.98 % |


---

## Panduan Singkat Saat Demo Langsung di Blender (Setelah Slide 7)

1. Buka **Blender** yang sudah menampilkan `Signesia_UpperBody_Development.blend` (kata **ADAPTASI**), lalu tekan **Spacebar** untuk memperlihatkan gerakan lengan yang membalik dan kedua tangan yang menempel di akhir kata.
2. Buka tab **Scripting** di bagian atas Blender (`Signesia_UpperBody_Animation.py` sudah otomatis tampil di layar), ubah baris ke-38 `DEFAULT_VIDEO = "adaptasi"` menjadi `"abjad"` atau `"a"`, lalu klik tombol **Run Script (▶)** dan tekan **Spacebar** untuk memperlihatkan jari kedua tangan yang menempel presisi pada kata **ABJAD** serta jari telunjuk lurus vs jari mengepal pada kata **A**.
