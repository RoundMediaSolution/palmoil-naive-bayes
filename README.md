# 🫒 PalmOil AI — Deteksi Kualitas Minyak Goreng Sawit

Aplikasi web berbasis **Machine Learning (Gaussian Naive Bayes)** untuk mendeteksi kelayakan minyak goreng sawit berdasarkan **frekuensi pemakaian** dan **ekstraksi warna rata-rata RGB dari 3 titik sampel foto**.

Dibangun menggunakan ekosistem **Kaggle** (eksplorasi & pelatihan model) dan **Streamlit** (antarmuka web responsif untuk HP maupun laptop).

---

## ✨ Fitur Utama

- **Validasi Urutan Input:** Pengguna wajib mengisi berapa kali minyak goreng telah digunakan sebelum fitur kamera atau unggah foto terbuka.
- **Kamera Langsung & Upload Foto:** Mendukung pengambilan foto langsung dari kamera HP/webcam maupun unggah gambar dari galeri (`JPG`/`PNG`).
- **Drag & Drop 3 Titik Sampel Warna:** Titik **T1 (Atas)**, **T2 (Tengah)**, dan **T3 (Bawah)** dapat digeser bebas menggunakan sentuhan jari (HP) atau mouse (laptop) tepat ke area cairan minyak.
- **Ekstraksi Rata-rata RGB Real-Time:** Menghitung nilai `R`, `G`, `B` dari masing-masing titik serta rata-rata ketiganya lengkap dengan pratinjau warna (*color swatch*).
- **Prediksi & Probabilitas Naive Bayes:** Mengklasifikasikan minyak ke dalam 3 kategori (**Layak**, **Kurang Layak**, **Tidak Layak**) beserta tingkat keyakinan model (%) dan peringatan khusus jika pemakaian sudah melebihi 5x.
- **Visualisasi 3D Interaktif:** Membandingkan posisi warna RGB foto pengguna terhadap sebaran dataset training Kaggle menggunakan grafik 3D Plotly.
- **UI Modern & Responsif:** Nyaman diakses dari layar *smartphone* maupun *desktop*.

---

## 🧠 Dataset & Model Machine Learning

- **Sumber Data:** `Simulasi Dataset Naive Bayes - Minyak Goreng Sawit RGB - Dataset_Training.csv`
- **Jumlah Data:** 225 baris (15 batch sampel `S01`–`S15`, masing-masing 15 siklus pemanasan)
- **Fitur Input (`X`):**
  - `Pemanasan_Ke` : Frekuensi penggunaan/pemanasan minyak
  - `R`, `G`, `B` : Nilai rata-rata warna Merah, Hijau, dan Biru (0–255)
- **Target Kelas (`y`):** `Layak`, `Kurang Layak`, `Tidak Layak`
- **Arsitektur Model:** `Pipeline(StandardScaler() + GaussianNB(var_smoothing=0.2))` yang divalidasi menggunakan `GroupShuffleSplit` dan `GroupKFold` berdasarkan `ID_Sampel` untuk mencegah kebocoran data (*data leakage*).

---

## 📁 Struktur Repositori

```text
├── .streamlit/
│   └── config.toml                                                       # Konfigurasi tema warna UI
├── app.py                                                                # Kode utama aplikasi Streamlit & komponen drag-drop
├── model_nb_minyak.joblib                                                # Model Naive Bayes hasil training Kaggle
├── Simulasi Dataset Naive Bayes - Minyak Goreng Sawit RGB - Dataset_Training.csv  # Dataset training
├── requirements.txt                                                      # Daftar library Python
└── README.md                                                             # Dokumentasi proyek
