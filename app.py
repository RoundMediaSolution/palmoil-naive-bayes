import streamlit as st
import pandas as pd
import numpy as np
import joblib
from PIL import Image, ImageDraw
import plotly.express as px

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="PalmOil AI | Cek Kualitas Minyak Goreng",
    page_icon="🫒",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- CUSTOM CSS (RESPONSIF HP & LAPTOP) ---
st.markdown("""
<style>
    /* Batasi lebar maksimal di desktop agar rapi & tetap pas di HP */
    .block-container {
        max-width: 1080px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    /* Hero Header */
    .hero-banner {
        background: linear-gradient(135deg, #F59E0B 0%, #B45309 100%);
        padding: 1.8rem 1.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px -5px rgba(217, 119, 6, 0.25);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: clamp(1.4rem, 3vw, 2.1rem);
        font-weight: 700;
        color: white;
    }
    .hero-banner p {
        margin: 0.4rem 0 0 0;
        font-size: clamp(0.88rem, 1.5vw, 1rem);
        opacity: 0.92;
        color: #FEF3C7;
    }

    /* Card Wrapper */
    .ui-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .step-badge {
        display: inline-block;
        background: #FEF3C7;
        color: #B45309;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.5rem;
        letter-spacing: 0.03em;
    }

    /* Swatch Warna Grid (Responsif 2 kolom di HP, 4 kolom di Desktop) */
    .swatch-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
        gap: 10px;
        margin-top: 0.8rem;
        margin-bottom: 1rem;
    }
    .swatch-item {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.75rem;
        display: flex;
        flex-direction: column;
        align-items: center;
        text-align: center;
    }
    .swatch-item.highlight {
        background: #FFFBEB;
        border: 1.5px solid #F59E0B;
    }
    .swatch-circle {
        width: 42px;
        height: 42px;
        border-radius: 50%;
        border: 2px solid #FFFFFF;
        box-shadow: 0 2px 6px rgba(0,0,0,0.18);
        margin-bottom: 0.45rem;
    }
    .swatch-title {
        font-size: 0.78rem;
        font-weight: 700;
        color: #334155;
    }
    .swatch-rgb {
        font-size: 0.72rem;
        color: #64748B;
        font-family: monospace;
    }

    /* Kartu Hasil Prediksi */
    .result-card {
        border-radius: 14px;
        padding: 1.3rem;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
        border-left: 6px solid;
    }
    .result-layak {
        background-color: #ECFDF5;
        border-color: #10B981;
        color: #065F46;
    }
    .result-kurang {
        background-color: #FFFBEB;
        border-color: #F59E0B;
        color: #92400E;
    }
    .result-tidak {
        background-color: #FEF2F2;
        border-color: #EF4444;
        color: #991B1B;
    }
    .result-status {
        font-size: 1.35rem;
        font-weight: 800;
        margin: 0.2rem 0 0.4rem 0;
    }
    .result-desc {
        font-size: 0.92rem;
        margin: 0;
        line-height: 1.45;
    }

    /* Rapikan Tab Streamlit */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 8px 16px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD MODEL & DATASET KAGGLE ---
@st.cache_resource
def load_model():
    return joblib.load("model_nb_minyak.joblib")

@st.cache_data
def load_dataset():
    return pd.read_csv("Simulasi Dataset Naive Bayes - Minyak Goreng Sawit RGB - Dataset_Training.csv")

try:
    model = load_model()
    df_train = load_dataset()
except Exception as e:
    st.error(f"Gagal memuat model atau dataset: {e}")
    st.info("Pastikan 'model_nb_minyak.joblib' dan file CSV berada satu folder dengan app.py.")
    st.stop()

# --- FUNGSI BANTU ---
def get_rgb_at_point(img_array, x_pct, y_pct, radius=4):
    h, w, _ = img_array.shape
    cx = int((x_pct / 100.0) * (w - 1))
    cy = int((y_pct / 100.0) * (h - 1))
    x1, x2 = max(0, cx - radius), min(w, cx + radius + 1)
    y1, y2 = max(0, cy - radius), min(h, cy + radius + 1)
    patch = img_array[y1:y2, x1:x2]
    r, g, b = np.mean(patch, axis=(0, 1))
    return int(round(r)), int(round(g)), int(round(b)), cx, cy

def draw_sample_points(pil_img, points_xy):
    img_copy = pil_img.copy()
    draw = ImageDraw.Draw(img_copy)
    r_marker = max(8, int(min(img_copy.size) * 0.025))
    colors = ["#EF4444", "#10B981", "#3B82F6"]  # Merah, Hijau, Biru
    
    for idx, (cx, cy) in enumerate(points_xy):
        # Lingkaran luar putih agar kontras di gambar gelap/terang
        draw.ellipse(
            (cx - r_marker - 2, cy - r_marker - 2, cx + r_marker + 2, cy + r_marker + 2),
            outline="#FFFFFF", width=3
        )
        draw.ellipse(
            (cx - r_marker, cy - r_marker, cx + r_marker, cy + r_marker),
            outline=colors[idx], width=3
        )
        # Titik tengah kecil
        draw.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill="#FFFFFF")
        draw.text((cx + r_marker + 6, cy - r_marker), f"T{idx+1}", fill="#FFFFFF")
    return img_copy

# --- HERO HEADER ---
st.markdown("""
<div class="hero-banner">
    <h1>🫒 PalmOil AI — Deteksi Kualitas Minyak Goreng</h1>
    <p>Analisis kelayakan minyak goreng sawit berbasis warna RGB (3 titik sampel) & frekuensi pemakaian menggunakan Machine Learning Naive Bayes.</p>
</div>
""", unsafe_allow_html=True)

# --- NAVIGASI TAB ---
tab_cek, tab_data, tab_panduan = st.tabs([
    "🔍 Cek Kualitas Minyak",
    "📊 Analisis Data Kaggle",
    "📖 Panduan Foto"
])

# ==========================================
# TAB 1: CEK KUALITAS MINYAK (UTAMA)
# ==========================================
with tab_cek:
    col_input, col_hasil = st.columns([1, 1.1], gap="large")

    with col_input:
        # Langkah 1: Frekuensi Pemakaian
        st.markdown('<span class="step-badge">LANGKAH 1 • PEMAKAIAN</span>', unsafe_allow_html=True)
        pemanasan_ke = st.number_input(
            "Berapa kali minyak goreng sudah digunakan?",
            min_value=1,
            max_value=50,
            value=1,
            step=1,
            help="Isi angka berapa kali minyak ini telah dipakai untuk menggoreng/dipanaskan."
        )

        st.markdown("---")

        # Langkah 2: Ambil Gambar
        st.markdown('<span class="step-badge">LANGKAH 2 • FOTO MINYAK</span>', unsafe_allow_html=True)
        sumber_foto = st.radio(
            "Pilih sumber gambar:",
            ["🖼️ Upload dari Galeri / File", "📷 Kamera Langsung (HP / Webcam)"],
            horizontal=True,
            label_visibility="collapsed"
        )

        uploaded_file = None
        if "Kamera" in sumber_foto:
            uploaded_file = st.camera_input("Arahkan sampel minyak ke tengah frame")
        else:
            uploaded_file = st.file_uploader(
                "Pilih foto minyak goreng (JPG/PNG)",
                type=["jpg", "jpeg", "png"]
            )

        # Pengaturan Posisi 3 Titik (Tersembunyi rapi agar UI tetap bersih di HP)
        with st.expander("🎯 Sesuaikan Posisi 3 Titik Sampel (Opsional)"):
            st.caption("Secara default, 3 titik mengambil warna di area tengah foto. Geser jika wadah minyak tidak berada di tengah.")
            c1, c2, c3 = st.columns(3)
            with c1:
                t1_x = st.slider("T1 X%", 5, 95, 38)
                t1_y = st.slider("T1 Y%", 5, 95, 50)
            with c2:
                t2_x = st.slider("T2 X%", 5, 95, 50)
                t2_y = st.slider("T2 Y%", 5, 95, 50)
            with c3:
                t3_x = st.slider("T3 X%", 5, 95, 62)
                t3_y = st.slider("T3 Y%", 5, 95, 50)

    with col_hasil:
        st.markdown('<span class="step-badge">LANGKAH 3 • HASIL ANALISIS AI</span>', unsafe_allow_html=True)

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            img_array = np.array(image)

            # Ekstraksi 3 titik RGB
            r1, g1, b1, x1, y1 = get_rgb_at_point(img_array, t1_x, t1_y)
            r2, g2, b2, x2, y2 = get_rgb_at_point(img_array, t2_x, t2_y)
            r3, g3, b3, x3, y3 = get_rgb_at_point(img_array, t3_x, t3_y)

            # Rata-rata RGB
            r_avg = round((r1 + r2 + r3) / 3)
            g_avg = round((g1 + g2 + g3) / 3)
            b_avg = round((b1 + b2 + b3) / 3)

            # Simpan ke session state agar bisa dilihat di tab Grafik Kaggle
            st.session_state["last_sample"] = {"R": r_avg, "G": g_avg, "B": b_avg, "Pemanasan": pemanasan_ke}

            # Preview gambar dengan marker 3 titik
            img_preview = draw_sample_points(image, [(x1, y1), (x2, y2), (x3, y3)])
            st.image(img_preview, caption="Titik Pengambilan Sampel Warna (T1, T2, T3)", use_container_width=True)

            # Kartu Swatch RGB Responsif
            st.markdown(f"""
            <div class="swatch-grid">
                <div class="swatch-item">
                    <div class="swatch-circle" style="background:rgb({r1},{g1},{b1});"></div>
                    <div class="swatch-title">Titik 1</div>
                    <div class="swatch-rgb">{r1}, {g1}, {b1}</div>
                </div>
                <div class="swatch-item">
                    <div class="swatch-circle" style="background:rgb({r2},{g2},{b2});"></div>
                    <div class="swatch-title">Titik 2</div>
                    <div class="swatch-rgb">{r2}, {g2}, {b2}</div>
                </div>
                <div class="swatch-item">
                    <div class="swatch-circle" style="background:rgb({r3},{g3},{b3});"></div>
                    <div class="swatch-title">Titik 3</div>
                    <div class="swatch-rgb">{r3}, {g3}, {b3}</div>
                </div>
                <div class="swatch-item highlight">
                    <div class="swatch-circle" style="background:rgb({r_avg},{g_avg},{b_avg});"></div>
                    <div class="swatch-title">Rata-rata RGB</div>
                    <div class="swatch-rgb"><b>{r_avg}, {g_avg}, {b_avg}</b></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Prediksi Naive Bayes
            input_df = pd.DataFrame([{
                "Pemanasan_Ke": pemanasan_ke,
                "R": r_avg,
                "G": g_avg,
                "B": b_avg
            }])
            prediksi = model.predict(input_df)[0]
            probabilitas = model.predict_proba(input_df)[0]
            kelas_model = model.classes_

            # Tampilkan Result Hero Card sesuai kelas
            if prediksi == "Layak":
                css_cls, icon, pesan = (
                    "result-layak", "✅",
                    "Warna dan frekuensi pemakaian menunjukkan minyak masih jernih dan aman untuk menggoreng."
                )
            elif prediksi == "Kurang Layak":
                css_cls, icon, pesan = (
                    "result-kurang", "⚠️",
                    "Minyak mulai teroksidasi dan mengalami penurunan mutu. Gunakan maksimal 1-2 kali lagi atau segera ganti."
                )
            else:
                css_cls, icon, pesan = (
                    "result-tidak", "🚫",
                    "Minyak sudah rusak (minyak jelantah) dan berisiko bagi kesehatan. Harap segera diganti dengan minyak baru."
                )

            st.markdown(f"""
            <div class="result-card {css_cls}">
                <div style="font-size:0.8rem; font-weight:700; opacity:0.8;">HASIL PREDIKSI NAIVE BAYES</div>
                <div class="result-status">{icon} Kualitas: {prediksi}</div>
                <p class="result-desc">{pesan}</p>
            </div>
            """, unsafe_allow_html=True)

            # Progress bar Probabilitas (lebih rapi di HP daripada tabel)
            st.markdown("**Tingkat Keyakinan Model:**")
            urutan = np.argsort(probabilitas)[::-1]
            for idx in urutan:
                nama_kls = kelas_model[idx]
                nilai_prob = float(probabilitas[idx])
                col_p1, col_p2 = st.columns([3, 1])
                with col_p1:
                    st.progress(nilai_prob, text=f"{nama_kls}")
                with col_p2:
                    st.markdown(f"**{nilai_prob*100:.1f}%**")

        else:
            st.markdown("""
            <div class="ui-card" style="text-align:center; padding: 2.5rem 1rem; border-style:dashed; border-color:#CBD5E1;">
                <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">📸</div>
                <div style="font-weight: 700; color: #334155; font-size: 1.05rem;">Belum Ada Foto Minyak</div>
                <div style="color: #64748B; font-size: 0.9rem; margin-top: 0.3rem;">
                    Isi jumlah pemakaian dan unggah/ambil foto minyak goreng untuk melihat hasil analisis RGB dan prediksi Naive Bayes.
                </div>
            </div>
            """, unsafe_allow_html=True)

# ==========================================
# TAB 2: ANALISIS & DATASET KAGGLE
# ==========================================
with tab_data:
    st.subheader("📊 Perbandingan dengan Dataset Training Kaggle")
    
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Data Training", f"{len(df_train)} Baris")
    m2.metric("Jumlah Batch Sampel", f"{df_train['ID_Sampel'].nunique()} Sampel")
    m3.metric("Algoritma ML", "Gaussian Naive Bayes")

    fig = px.scatter_3d(
        df_train, x="R", y="G", z="B",
        color="Kualitas",
        color_discrete_map={"Layak": "#10B981", "Kurang Layak": "#F59E0B", "Tidak Layak": "#EF4444"},
        opacity=0.65,
        hover_data=["Pemanasan_Ke", "ID_Sampel"],
        title="Peta Sebaran Warna RGB Dataset Kaggle"
    )

    # Jika user sudah scan foto, tampilkan titiknya di grafik 3D!
    if "last_sample" in st.session_state:
        s = st.session_state["last_sample"]
        fig.add_scatter3d(
            x=[s["R"]], y=[s["G"]], z=[s["B"]],
            mode="markers",
            marker=dict(size=9, color="#2563EB", symbol="diamond", line=dict(width=2, color="white")),
            name="Sampel Foto Anda"
        )

    fig.update_layout(margin=dict(l=0, r=0, b=0, t=40), height=480)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Lihat Sampel Tabel Dataset Training"):
        st.dataframe(df_train.head(30), use_container_width=True)

# ==========================================
# TAB 3: PANDUAN PENGAMBILAN FOTO
# ==========================================
with tab_panduan:
    st.subheader("📖 Tips Foto Agar Pembacaan RGB Akurat")
    
    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown("""
        <div class="ui-card">
            <h4>1. Wadah Netral / Putih</h4>
            <p style="font-size:0.9rem; color:#475569;">Tuangkan minyak ke sendok/wadah bening di atas alas berwarna putih (misal kertas HVS atau piring putih) agar warna tidak terdistorsi background.</p>
        </div>
        """, unsafe_allow_html=True)
    with p2:
        st.markdown("""
        <div class="ui-card">
            <h4>2. Cahaya Terang Merata</h4>
            <p style="font-size:0.9rem; color:#475569;">Ambil foto di ruangan bercahaya terang. Hindari bayangan tangan/HP menutupi minyak dan hindari pantulan langsung lampu (silau putih).</p>
        </div>
        """, unsafe_allow_html=True)
    with p3:
        st.markdown("""
        <div class="ui-card">
            <h4>3. Pastikan Titik Pas</h4>
            <p style="font-size:0.9rem; color:#475569;">Pastikan lingkaran target <b>T1, T2, dan T3</b> tepat berada di atas cairan minyak, bukan mengenai pinggiran wajan atau meja. Gunakan menu <i>Sesuaikan Posisi</i> jika perlu.</p>
        </div>
        """, unsafe_allow_html=True)