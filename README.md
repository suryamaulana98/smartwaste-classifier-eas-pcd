# SmartWaste Classifier — Proyek Evaluasi Akhir Semester (EAS) Pengolahan Citra Digital

Sistem klasifikasi citra sampah rumah tangga 5 kelas (**Kaca, Kertas, Logam, Organik, Plastik**) berbasis integrasi **Metode Hybrid Modul 1–5** dan antarmuka interaktif **GUI MATLAB**.

## Identitas Kelompok

| Nama Mahasiswa | NIM | Peran Utama |
| :--- | :--- | :--- |
| **Surya Maulana Akhmad** | `240411100160` | Arsitek Pipeline MATLAB, Evaluasi Model, GUI, Laporan Utama & Repository |
| **Reno Syaelendra** | `240411100020` | Pengujian Sistem, Skrip & Produksi Video Demonstrasi YouTube, Verifikasi Laporan |

- **Mata Kuliah / Kelas:** Pengolahan Citra Digital / Pengolahan Citra B
- **Dosen Pengampu:** Fifin Ayu Mufarroha, S.Kom., M.Kom. (NIP. `198411042008122003`)
- **Program Studi:** Teknik Informatika, Fakultas Teknik, Universitas Trunojoyo Madura (2026)

---

## Arsitektur Pipeline Hybrid (Modul 1–5 Terintegrasi)

1. **Tahap 1 — Hybrid Image Enhancement & Restoration (`matlab/smartwaste_enhance_hybrid.m`)**
   - Median Filter `3x3` (RGB) -> Konversi `RGB -> CIELAB` (kanal `L*`) -> Adaptive Wiener Filter `3x3` -> CLAHE (`ClipLimit = 0.015`, `NumTiles = [8 8]`, Rayleigh) -> Unsharp Masking (`Radius = 1.2`, `Amount = 0.75`, `Threshold = 0.02`).
   - Hasil pada 200 citra: Entropi `+7,79%` (`6,8810 -> 7,4168`), Std Dev `+15,12%` (`47,51 -> 54,69`), Gradien Sobel `+73,38%` (`45,77 -> 79,36`), serta restorasi derau campuran (Gaussian + Salt & Pepper) **PSNR `20,05 -> 31,38 dB` (`+11,33 dB`)** dan **SSIM `0,2748 -> 0,7906`**.
2. **Tahap 2 — Hybrid Image Segmentation & Morfologi (`matlab/smartwaste_segment_hybrid.m`)**
   - Gaussian (`sigma = 1.0`) -> Fitur piksel gabungan CIE `L*a*b*` (`0.65*L*`, `wc = 1.4`) + Gabor Multi-Skala (`wavelength = [4 8]`, 4 orientasi, `wt = 0.4`) + Spasial (`ws = 0.25`) -> K-Means (`k = 2`) + Border-Prior (8 px) -> Morfologi M4 (`imopen(4) -> imclose(7) -> imfill -> bwareafilt(1) -> imopen(2)`) + Boundary & Skeleton.
   - Hasil pada 200 citra: Area FG `23,40%`, Separabilitas warna `Delta-E = 32,25`, Edge Alignment `77,21%`, reduksi komponen terhubung dari `95,51` (Otsu mentah) menjadi **`1,12` objek tunggal bersih**.
3. **Tahap 3 — Ekstraksi Fitur Multi-Domain Berbasis ROI 57-D (`matlab/smartwaste_extract_features.m`)**
   - 21 Fitur Warna ROI (Lab Mean/Std/Skew/Q25/Q75 + HSV sirkular Hue/S/V) + 24 Fitur Tekstur ROI (GLCM 4 orientasi + Mean + Range) + 12 Fitur Wilayah/Morfologi/Skeleton.
4. **Tahap 4 — Klasifikasi & Evaluasi Performa Pertemuan 15 (`matlab/smartwaste_train_evaluate.m`)**
   - Perbandingan 3 model (Stratified Holdout 70:30 = 140 Train / 60 Test + 5-Fold Stratified CV + Uji-15 + Studi Ablasi 8 Skenario + ROC-AUC + Matriks Biaya 5x5):

| Model Klasifikasi (Pipeline Hybrid) | Train Acc | Test Acc (60) | 5-Fold CV | Macro F1 | Macro AUC | Total Cost | Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Multiclass SVM (ECOC RBF)** | 98,57% | **66,67%** | **60,50% +/- 7,79%** | **66,00%** | **0,8774** | **54** | **Terbaik** |
| k-Nearest Neighbor (`k=5`, Cosine) | 100,00% | 50,00% | 57,50% +/- 6,12% | 48,02% | 0,8293 | 93 | Overfitting |
| Neural Network (MLP `[64 32]`, ReLU) | 58,57% | 46,67% | 51,00% +/- 2,24% | 39,28% | 0,7931 | 107 | Underfitting |

5. **Tahap 5 — Aplikasi GUI Interaktif MATLAB (`matlab/SmartWaste_GUI.m`)**
   - Kompatibel penuh dengan **MATLAB Desktop** maupun **MATLAB Online** (tanpa dependensi `.fig` GUIDE).

---

## Struktur Repository

```text
smartwaste-classifier-eas-pcd/
├── README.md
├── matlab/
│   ├── smartwaste_enhance_hybrid.m    # Tahap 1: Hybrid Enhancement & Restoration
│   ├── smartwaste_segment_hybrid.m    # Tahap 2: Hybrid Segmentation & Morfologi M4
│   ├── smartwaste_extract_features.m  # Tahap 3: Ekstraksi 57 Fitur ROI
│   ├── smartwaste_train_evaluate.m    # Tahap 4: Training, Evaluasi 3 Model & Ablasi
│   ├── render_eas_figures.m           # Generator 6 grafik ilmiah laporan
│   ├── SmartWaste_GUI.m               # Tahap 5: Aplikasi GUI MATLAB Interaktif
│   ├── capture_gui_screenshot.m       # Utilitas uji & tangkapan layar GUI
│   ├── smartwaste_eas_model.mat       # Model terlatih siap pakai untuk GUI
│   ├── eas_log.txt                    # Log lengkap hasil eksekusi MATLAB Online
│   └── eas_report_data.json           # Data metrik terstruktur untuk laporan
├── smartwaste_dataset/
│   └── dataset_original/              # 200 citra 5 kelas x 40 (TrashNet + RealWaste)
├── figures/                           # Flowchart, grafik evaluasi, screenshot GUI & CW
└── docs/                              # Laporan Akhir EAS (.pdf dan .docx, A4 4-4-3-3)
```

---

## Cara Menjalankan Program di MATLAB (Desktop / Online)

1. Clone atau unduh repository ini, lalu buka folder `matlab/` sebagai **Current Folder** di MATLAB (atau tambahkan ke path dengan `addpath('matlab')`).
2. **Menjalankan GUI secara langsung (menggunakan model terlatih `smartwaste_eas_model.mat`):**
   ```matlab
   SmartWaste_GUI
   ```
   - Pilih sampel uji pada *Pop-up Menu Sampel* (atau klik **Muat Citra Baru** untuk mencoba gambar lain).
   - Pilih mode **Hybrid Lengkap (M1-M4)** atau **Original (Otsu)** pada *Radio Button*.
   - Pilih classifier **SVM (ECOC RBF)**, **k-NN**, atau **MLP**.
   - Klik **Step 1 -> Step 4** secara bertahap atau klik **Jalankan End-to-End** untuk melihat seluruh visualisasi, distribusi probabilitas, dan rekomendasi warna tong sampah.
   - Klik **Lihat CM & ROC** untuk membuka jendela evaluasi performa model.
3. **Menjalankan ulang pelatihan penuh & regenerasi grafik (opsional, ~2 menit):**
   ```matlab
   smartwaste_train_evaluate
   render_eas_figures
   ```

---

## Panduan Singkat Alur Video Demonstrasi YouTube (Maks. 15 Menit)

Sesuai ketentuan Bagian III.B soal EAS (durasi maks. 15 menit, kedua anggota aktif tampil, diunggah Public/Unlisted ke YouTube):

| Segmen | Durasi | Pembicara | Materi & Tampilan Layar |
| :--- | :---: | :---: | :--- |
| 1. Pendahuluan | 1,5 mnt | Surya & Reno | Perkenalan, judul proyek, latar belakang, tujuan, dan dataset 200 citra 5 kelas |
| 2. Image Enhancement | 2,0 mnt | Surya | Metode hybrid Modul 1–2, parameter, perbandingan sebelum/sesudah (`figures/eas_fig1` & `eas_fig2`) |
| 3. Image Segmentation | 2,0 mnt | Surya | K-Means Lab+Gabor+Spasial + Border-Prior + Morfologi M4 (reduksi 95,51 -> 1,12 CC) |
| 4. Image Description | 2,0 mnt | Reno | Ekstraksi 57 fitur ROI (21 Warna + 24 GLCM 4 arah + 12 Bentuk/Skeleton) |
| 5. Classification & Ablasi | 2,5 mnt | Reno | SVM vs k-NN (overfit) vs MLP (underfit), CM, ROC-AUC, Cost Matrix, dan temuan Ablasi 8 skenario |
| 6. Demonstrasi Live GUI | 3,0 mnt | Surya & Reno | Demo langsung `SmartWaste_GUI` di MATLAB (Step 1–4, toggle Hybrid/Original, ganti model, CM & ROC) |
| 7. Kesimpulan & Saran | 1,0 mnt | Reno & Surya | Ringkasan hasil, kelebihan, keterbatasan, saran pengembangan (*adaptive gating*), penutup |

> **Catatan Pengumpulan:** Setelah video diunggah ke YouTube, tambahkan tautan YouTube ke **Lampiran D** laporan akhir (`docs/`) lalu ekspor ulang PDF sebelum submit di LMS SPADA.
