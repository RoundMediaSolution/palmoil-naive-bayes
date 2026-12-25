# 🫒 PalmOil AI — Deteksi Kualitas Minyak Goreng Sawit

Aplikasi web berbasis **Machine Learning (Gaussian Naive Bayes)** untuk mendeteksi tingkat kelayakan minyak goreng sawit berdasarkan **frekuensi pemakaian** dan **ekstraksi warna rata-rata RGB dari 3 titik sampel foto**.

Dikembangkan menggunakan ekosistem **Kaggle** (eksplorasi & pelatihan model) dan **Streamlit** (aplikasi web responsif untuk HP maupun laptop).

---

## ✨ Fitur Utama

- **Validasi Urutan Input:** Pengguna wajib mengisi berapa kali minyak goreng telah digunakan sebelum kamera atau unggah foto dibuka.
- **Deteksi Lingkungan Otomatis (Dual-Dataset):** Secara otomatis membedakan foto **Wadah Latar Putih** dan foto langsung di **Wajan / Penggorengan (terang maupun teflon gelap)** lalu mengganti dataset & model yang sesuai secara otomatis (tersedia juga pilihan manual).
- **Koreksi Rotasi EXIF Kamera HP:** Otomatis meluruskan orientasi foto *portrait* dari kamera *smartphone* sebelum dianalisis.
- **Penempatan Titik Otomatis & Anti Gelembung/Remah:** Menempatkan titik **T1 (Atas)**, **T2 (Tengah)**, dan **T3 (Bawah)** langsung pada area cairan minyak yang halus dan bebas dari gelembung udara, remah gorengan, serta pantulan silau.
- **Drag & Drop + Kaca Pembesar (Magnifier 2.5x):** Ketiga titik sampel (dan titik `WB`) dapat digeser bebas lewat layar sentuh HP maupun mouse dengan kaca pembesar *real-time* 2.5x.
- **Kalibrasi Pencahayaan Fleksibel:**
  - **Preset Kalibrasi Cepat:** *Normal 5000K*, *Lampu Putih LED*, *Lampu Kuning*, *Ruangan Redup*, dan *Wajan Gelap / Teflon Hitam*.
  - **Kalibrasi Latar Putih (WB Reference) Opsional:** Titik ungu (`WB`) untuk menetralkan bias warna lampu menggunakan latar kertas/piring putih.
- **Prediksi Naive Bayes Presisi Desimal & Estimasi Sisa Pakai:** Mengklasifikasikan minyak ke dalam 3 kelas (**Layak**, **Kurang Layak**, **Tidak Layak**), menampilkan probabilitas tiap kelas, peringatan pemakaian `> 5x`, dan estimasi sisa pemakaian aman.
- **Export Laporan ke PDF:** Mengunduh laporan hasil pengecekan dalam format `.pdf` lengkap dengan foto sampel bertanda titik `T1–T3`.
- **Simpan & Download Data Uji:** Menyimpan data RGB hasil uji lapangan lengkap dengan `ID_Data` lanjutan dan mengunduhnya sebagai `.csv` untuk memperkaya dataset Kaggle.
- **Visualisasi 3D Interaktif:** Membandingkan posisi RGB foto pengguna terhadap peta sebaran data **Wadah Putih** maupun **Wajan** menggunakan grafik 3D Plotly.

---

## 🧠 Dataset & Pemodelan Machine Learning

Aplikasi mendukung dua dataset dengan skema kolom yang seragam (`ID_Data, ID_Sampel, Pemanasan_Ke, R, G, B, Kualitas`):

1. **`Simulasi Dataset Naive Bayes - Minyak Goreng Sawit RGB - Dataset_Training.csv`** — Dataset standar untuk sampel minyak pada wadah bening/latar putih.
2. **`Dataset_Wajan.csv`** — Dataset khusus untuk foto minyak langsung di dalam wajan/penggorengan.

- **Fitur Input (`X`):** `Pemanasan_Ke`, `R`, `G`, `B` (presisi desimal)
- **Target Kelas (`y`):** `Layak`, `Kurang Layak`, `Tidak Layak`
- **Pipeline Model:** `StandardScaler()` + `GaussianNB(var_smoothing=0.2)`
- **Validasi Kaggle:** Menggunakan `GroupShuffleSplit` dan `GroupKFold` berdasarkan `ID_Sampel` untuk mencegah kebocoran data (*data leakage*) antar batch minyak.

---

## 📁 Struktur Repositori

```text
├── .streamlit/
│   └── config.toml                                                              # Konfigurasi tema warna UI
├── app.py                                                                       # Aplikasi Streamlit & komponen drag-drop + magnifier
├── Simulasi Dataset Naive Bayes - Minyak Goreng Sawit RGB - Dataset_Training.csv # Dataset 1 (Wadah Putih)
├── Dataset_Wajan.csv                                                            # Dataset 2 (Wajan / Penggorengan)
├── model_nb_minyak.joblib                                                       # (Opsional) Model Kaggle Wadah Putih
├── model_nb_wajan.joblib                                                        # (Opsional) Model Kaggle Wajan
├── requirements.txt                                                             # Daftar dependensi Python
└── README.md                                                                    # Dokumentasi proyek
