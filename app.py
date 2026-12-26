import os
import io
import base64
import tempfile
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, ImageOps
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from fpdf import FPDF
    HAS_FPDF = True
except ImportError:
    HAS_FPDF = False

# ==========================================
# 1. KONFIGURASI HALAMAN & NAMA FILE DATASET
# ==========================================
st.set_page_config(
    page_title="PalmOil AI | Cek Kualitas Minyak Goreng",
    page_icon="🫒",
    layout="wide",
    initial_sidebar_state="collapsed"
)

STANDAR_CSV_FILENAME = "Simulasi Dataset Naive Bayes - Minyak Goreng Sawit RGB - Dataset_Training.csv"
STANDAR_MODEL_FILENAME = "model_nb_minyak.joblib"

WAJAN_CSV_FILENAME = "Dataset_Wajan.csv"
WAJAN_MODEL_FILENAME = "model_nb_wajan.joblib"

DEFAULT_POINTS = [[50.0, 25.0], [50.0, 50.0], [50.0, 75.0]]
DEFAULT_WB_POINT = [15.0, 15.0]

LIGHTING_PRESETS = {
    "☀️ Normal / Cahaya Siang (5000K)": (1.00, 1.00, 1.00),
    "💡 Lampu Putih LED (Kurangi Bias Biru)": (1.03, 1.00, 0.86),
    "🕯️ Lampu Kuning / Hangat": (0.92, 0.98, 1.15),
    "🌙 Ruangan Agak Redup": (1.12, 1.12, 1.10),
    "🍳 Wajan Gelap / Teflon Hitam": (1.22, 1.20, 1.12),
}

# ==========================================
# 2. KOMPONEN DRAG & DROP + MAGNIFIER ZOOM 2.5x
# ==========================================
DRAGGABLE_HTML = r"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: transparent;
    overflow: hidden;
  }
  .wrapper {
    position: relative;
    width: 100%;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #E2E8F0;
    background: #0F172A;
  }
  canvas {
    display: block;
    width: 100%;
    height: auto;
    touch-action: none;
    user-select: none;
    -webkit-user-select: none;
    cursor: grab;
  }
  canvas.dragging {
    cursor: grabbing;
  }
  .hint {
    background: #F8FAFC;
    color: #475569;
    font-size: 12px;
    text-align: center;
    padding: 7px 10px;
    border-top: 1px solid #E2E8F0;
    line-height: 1.4;
  }
</style>
</head>
<body>
  <div class="wrapper">
    <canvas id="canvas"></canvas>
    <div class="hint" id="hintText">
      🔍 Titik otomatis terpasang — geser <b>T1–T3</b> jika perlu (Kaca Pembesar aktif saat digeser)
    </div>
  </div>

<script>
  const canvas = document.getElementById("canvas");
  const ctx = canvas.getContext("2d");
  const hintText = document.getElementById("hintText");

  let img = new Image();
  let imgLoaded = false;
  let lastImgB64 = "";
  let lastInitToken = "";
  let points = [[50, 25], [50, 50], [50, 75]];
  let draggingIdx = -1;
  let activePointerId = null;

  const COLORS = ["#EF4444", "#10B981", "#3B82F6", "#A855F7"];
  const LABELS = ["T1", "T2", "T3", "WB"];

  function sendMessage(type, data = {}) {
    window.parent.postMessage({ isStreamlitMessage: true, type, ...data }, "*");
  }

  function updateFrameHeight() {
    const h = document.body.scrollHeight;
    if (h > 0) sendMessage("streamlit:setFrameHeight", { height: h + 4 });
  }

  function drawRoundedRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
  }

  function drawMagnifier(px, py, idx) {
    const rMag = Math.max(42, Math.min(canvas.width, canvas.height) * 0.17);
    const margin = Math.max(12, canvas.width * 0.025);
    const mx = (px < canvas.width * 0.5) ? (canvas.width - rMag - margin) : (rMag + margin);
    const my = rMag + margin;
    const zoom = 2.5;
    const srcHalf = rMag / zoom;

    const sx0 = Math.max(0, px - srcHalf);
    const sy0 = Math.max(0, py - srcHalf);
    const sx1 = Math.min(canvas.width, px + srcHalf);
    const sy1 = Math.min(canvas.height, py + srcHalf);
    const sw = sx1 - sx0;
    const sh = sy1 - sy0;

    ctx.save();
    ctx.shadowColor = "rgba(0, 0, 0, 0.45)";
    ctx.shadowBlur = 12;
    ctx.beginPath();
    ctx.arc(mx, my, rMag, 0, Math.PI * 2);
    ctx.fillStyle = "#0F172A";
    ctx.fill();
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.arc(mx, my, rMag, 0, Math.PI * 2);
    ctx.clip();
    ctx.fillStyle = "#0F172A";
    ctx.fillRect(mx - rMag, my - rMag, rMag * 2, rMag * 2);

    if (sw > 1 && sh > 1) {
      const dx = mx + (sx0 - px) * zoom;
      const dy = my + (sy0 - py) * zoom;
      ctx.drawImage(img, sx0, sy0, sw, sh, dx, dy, sw * zoom, sh * zoom);
    }

    const crossColor = COLORS[idx] || "#F59E0B";
    ctx.strokeStyle = "#FFFFFF";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(mx - 12, my); ctx.lineTo(mx + 12, my);
    ctx.moveTo(mx, my - 12); ctx.lineTo(mx, my + 12);
    ctx.stroke();

    ctx.strokeStyle = crossColor;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(mx - 12, my); ctx.lineTo(mx + 12, my);
    ctx.moveTo(mx, my - 12); ctx.lineTo(mx, my + 12);
    ctx.stroke();
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.arc(mx, my, rMag, 0, Math.PI * 2);
    ctx.lineWidth = 4;
    ctx.strokeStyle = "#FFFFFF";
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(mx, my, rMag - 2, 0, Math.PI * 2);
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = crossColor;
    ctx.stroke();

    const tag = `${LABELS[idx]} • 2.5x`;
    const fs = Math.max(11, Math.round(canvas.width * 0.025));
    ctx.font = `bold ${fs}px sans-serif`;
    const tw = ctx.measureText(tag).width;
    ctx.fillStyle = crossColor;
    drawRoundedRect(ctx, mx - tw / 2 - 6, my + rMag - fs - 4, tw + 12, fs + 6, 5);
    ctx.fill();
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText(tag, mx - tw / 2, my + rMag - 1);
    ctx.restore();
  }

  function draw() {
    if (!imgLoaded) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
    ctx.lineWidth = Math.max(1.5, canvas.width * 0.003);
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    const oilCount = Math.min(3, points.length);
    for (let i = 0; i < oilCount; i++) {
      const px = (points[i][0] / 100) * canvas.width;
      const py = (points[i][1] / 100) * canvas.height;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();

    const r = Math.max(12, canvas.width * 0.032);
    const fontSize = Math.max(12, Math.round(canvas.width * 0.03));

    points.forEach((pt, idx) => {
      const px = (pt[0] / 100) * canvas.width;
      const py = (pt[1] / 100) * canvas.height;
      const isActive = idx === draggingIdx;
      const color = COLORS[idx] || "#F59E0B";
      const label = LABELS[idx] || `P${idx + 1}`;

      ctx.beginPath();
      ctx.arc(px, py, isActive ? r * 1.25 : r, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255, 255, 255, 0.22)";
      ctx.fill();
      ctx.lineWidth = Math.max(3, canvas.width * 0.007);
      ctx.strokeStyle = "#FFFFFF";
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(px, py, isActive ? r * 1.05 : r * 0.82, 0, Math.PI * 2);
      ctx.lineWidth = Math.max(2.5, canvas.width * 0.006);
      ctx.strokeStyle = color;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(px, py, Math.max(2.5, r * 0.18), 0, Math.PI * 2);
      ctx.fillStyle = "#FFFFFF";
      ctx.fill();

      ctx.font = `bold ${fontSize}px sans-serif`;
      const padX = 6, padY = 3;
      const textW = ctx.measureText(label).width;
      const bx = Math.min(canvas.width - textW - padX * 2 - 4, px + r + 5);
      const by = Math.max(fontSize + 4, py - r * 0.2);

      ctx.fillStyle = color;
      drawRoundedRect(ctx, bx, by - fontSize, textW + padX * 2, fontSize + padY * 2, 5);
      ctx.fill();

      ctx.fillStyle = "#FFFFFF";
      ctx.fillText(label, bx + padX, by + padY - 2);
    });

    if (draggingIdx !== -1 && points[draggingIdx]) {
      const apx = (points[draggingIdx][0] / 100) * canvas.width;
      const apy = (points[draggingIdx][1] / 100) * canvas.height;
      drawMagnifier(apx, apy, draggingIdx);
    }
  }

  canvas.addEventListener("pointerdown", (e) => {
    if (!imgLoaded || activePointerId !== null) return;
    const rect = canvas.getBoundingClientRect();
    const clickX = e.clientX - rect.left;
    const clickY = e.clientY - rect.top;

    let closest = -1;
    let minDist = 36;
    points.forEach((pt, idx) => {
      const px = (pt[0] / 100) * rect.width;
      const py = (pt[1] / 100) * rect.height;
      const dist = Math.hypot(clickX - px, clickY - py);
      if (dist < minDist) {
        minDist = dist;
        closest = idx;
      }
    });

    if (closest !== -1) {
      draggingIdx = closest;
      activePointerId = e.pointerId;
      canvas.setPointerCapture(e.pointerId);
      canvas.classList.add("dragging");
      e.preventDefault();
      draw();
    }
  });

  canvas.addEventListener("pointermove", (e) => {
    if (draggingIdx === -1 || e.pointerId !== activePointerId) return;
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();

    let xPct = ((e.clientX - rect.left) / rect.width) * 100;
    let yPct = ((e.clientY - rect.top) / rect.height) * 100;

    xPct = Math.max(2, Math.min(98, xPct));
    yPct = Math.max(2, Math.min(98, yPct));

    points[draggingIdx] = [Math.round(xPct * 10) / 10, Math.round(yPct * 10) / 10];
    draw();
  });

  function finishPointerDrag(e) {
    if (draggingIdx === -1 || e.pointerId !== activePointerId) return;
    try {
      canvas.releasePointerCapture(e.pointerId);
    } catch (_) {}
    draggingIdx = -1;
    activePointerId = null;
    canvas.classList.remove("dragging");
    draw();
    const snapshot = points.map((p) => [p[0], p[1]]);
    sendMessage("streamlit:setComponentValue", { value: snapshot, dataType: "json" });
  }

  canvas.addEventListener("pointerup", finishPointerDrag);
  canvas.addEventListener("pointercancel", finishPointerDrag);
  window.addEventListener("resize", updateFrameHeight);

  window.addEventListener("message", (event) => {
    if (event.data && event.data.type === "streamlit:render") {
      const args = event.data.args || {};

      if (args.init_token && args.init_token !== lastInitToken) {
        lastInitToken = args.init_token;
        if (args.init_points) {
          points = args.init_points.map((p) => [p[0], p[1]]);
        }
      }

      if (points.length === 4) {
        hintText.innerHTML = "🔍 Geser <b>T1, T2, T3</b> ke minyak &amp; <b>WB</b> ke latar putih (Kaca Pembesar aktif saat digeser)";
      } else {
        hintText.innerHTML = "🔍 Titik otomatis terpasang — geser <b>T1–T3</b> jika perlu (Kaca Pembesar aktif saat digeser)";
      }

      if (args.image_b64 && args.image_b64 !== lastImgB64) {
        lastImgB64 = args.image_b64;
        imgLoaded = false;
        img.onload = () => {
          canvas.width = img.width;
          canvas.height = img.height;
          imgLoaded = true;
          draw();
          setTimeout(updateFrameHeight, 50);
        };
        img.src = "data:image/jpeg;base64," + args.image_b64;
      } else if (imgLoaded) {
        draw();
        updateFrameHeight();
      }
    }
  });

  sendMessage("streamlit:componentReady", { apiVersion: 1 });
</script>
</body>
</html>
"""

@st.cache_resource
def init_draggable_component():
    comp_dir = os.path.join(tempfile.gettempdir(), "palmoil_draggable_points_v9")
    os.makedirs(comp_dir, exist_ok=True)
    html_path = os.path.join(comp_dir, "index.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(DRAGGABLE_HTML)
    return components.declare_component("draggable_points_v9", path=comp_dir)

draggable_points = init_draggable_component()

# ==========================================
# 3. CUSTOM CSS (RESPONSIF HP & LAPTOP)
# ==========================================
st.markdown("""
<style>
    .block-container {
        max-width: 1080px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #F59E0B 0%, #B45309 100%);
        padding: 1.6rem 1.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px -5px rgba(217, 119, 6, 0.25);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: clamp(1.35rem, 3vw, 2rem);
        font-weight: 700;
        color: white;
    }
    .hero-banner p {
        margin: 0.4rem 0 0 0;
        font-size: clamp(0.86rem, 1.5vw, 0.98rem);
        color: #FEF3C7;
    }
    .ui-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .cam-preset-box {
        background-color: #FFFBEB;
        border: 1px solid #FDE68A;
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        font-size: 0.84rem;
        color: #78350F;
        margin-bottom: 0.75rem;
        line-height: 1.5;
    }
    .scene-badge {
        background-color: #EFF6FF;
        border: 1px solid #BFDBFE;
        color: #1E40AF;
        border-radius: 10px;
        padding: 0.6rem 0.85rem;
        font-size: 0.86rem;
        margin-bottom: 0.75rem;
    }
    .lock-card {
        background-color: #F8FAFC;
        border: 1.5px dashed #CBD5E1;
        border-radius: 12px;
        padding: 1.25rem 1rem;
        text-align: center;
        color: #475569;
        margin-top: 0.3rem;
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
    }
    .swatch-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(115px, 1fr));
        gap: 10px;
        margin-top: 0.5rem;
        margin-bottom: 0.9rem;
    }
    .swatch-item {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.7rem;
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
        width: 40px;
        height: 40px;
        border-radius: 50%;
        border: 2px solid #FFFFFF;
        box-shadow: 0 2px 6px rgba(0,0,0,0.18);
        margin-bottom: 0.4rem;
    }
    .swatch-title {
        font-size: 0.78rem;
        font-weight: 700;
        color: #334155;
    }
    .swatch-rgb {
        font-size: 0.71rem;
        color: #64748B;
        font-family: monospace;
    }
    .lab-card {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.9rem;
    }
    .lab-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(105px, 1fr));
        gap: 8px;
        margin-top: 0.5rem;
    }
    .lab-metric {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 9px;
        padding: 0.55rem 0.6rem;
        text-align: center;
    }
    .lab-label {
        font-size: 0.72rem;
        color: #64748B;
        font-weight: 600;
    }
    .lab-val {
        font-size: 0.98rem;
        font-weight: 800;
        color: #0F172A;
        font-family: monospace;
    }
    .result-card {
        border-radius: 14px;
        padding: 1.2rem;
        margin-top: 0.4rem;
        margin-bottom: 0.8rem;
        border-left: 6px solid;
    }
    .result-layak { background-color: #ECFDF5; border-color: #10B981; color: #065F46; }
    .result-kurang { background-color: #FFFBEB; border-color: #F59E0B; color: #92400E; }
    .result-tidak { background-color: #FEF2F2; border-color: #EF4444; color: #991B1B; }
    .result-status { font-size: 1.3rem; font-weight: 800; margin: 0.2rem 0 0.4rem 0; }
    .result-desc { font-size: 0.9rem; margin: 0; line-height: 1.45; }
    .est-box {
        background-color: #F1F5F9;
        border: 1px solid #CBD5E1;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 1rem;
        font-size: 0.9rem;
        color: #1E293B;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. FUNGSI KOLORIMETRI CIELAB (D65 / 2°)
# ==========================================
def rgb_to_cielab_array(rgb_arr):
    """Mengonversi array sRGB shape (..., 3) [0..255] menjadi CIELAB (L*, a*, b*) standar D65."""
    srgb = np.clip(np.asarray(rgb_arr, dtype=np.float64) / 255.0, 0.0, 1.0)
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)

    # Matriks konversi sRGB linear -> CIE XYZ (D65)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = lin @ M.T

    # Referensi putih D65
    xn, yn, zn = 0.95047, 1.00000, 1.08883
    xyz_n = xyz / np.array([xn, yn, zn])

    eps = 216.0 / 24389.0  # (6/29)^3
    f = np.where(xyz_n > eps, np.cbrt(xyz_n), (7.787037 * xyz_n) + (16.0 / 116.0))

    L = (116.0 * f[..., 1]) - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)

def rgb_to_cielab(r, g, b):
    lab = rgb_to_cielab_array(np.array([r, g, b], dtype=np.float64))
    return float(lab[0]), float(lab[1]), float(lab[2])

def compute_delta_e76(lab1, lab2):
    return float(np.linalg.norm(np.array(lab1) - np.array(lab2)))

def interpret_delta_e(delta_e):
    if delta_e < 5.0:
        return "Perubahan warna minimal (sangat dekat dengan minyak baru)"
    if delta_e < 15.0:
        return "Perubahan warna ringan-sedang"
    if delta_e < 35.0:
        return "Degradasi warna nyata (indikasi oksidasi menengah)"
    return "Degradasi warna berat / penggelapan ekstrem"

# ==========================================
# 5. LOAD DUAL DATASET & DUAL MODEL (ANTI-CACHE MACET & SCAN SUBFOLDER)
# ==========================================
def train_pipeline_from_df(df):
    X = df[["Pemanasan_Ke", "R", "G", "B"]]
    y = df["Kualitas"]
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("nb", GaussianNB(var_smoothing=0.2))
    ])
    pipe.fit(X, y)
    return pipe

def scan_csv_files(base_dir):
    found = []
    for root, _, filenames in os.walk(base_dir):
        if ".git" in root:
            continue
        for fn in filenames:
            if fn.lower().endswith(".csv"):
                full_path = os.path.join(root, fn)
                rel_path = os.path.relpath(full_path, base_dir)
                found.append((rel_path, full_path, os.path.getmtime(full_path)))
    return tuple(sorted(found))

@st.cache_resource
def load_all_datasets_and_models(csv_signature):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    resources = {}

    def enrich_df_with_lab(df):
        df = df.copy()
        lab_vals = rgb_to_cielab_array(df[["R", "G", "B"]].values)
        df["L_star"] = np.round(lab_vals[:, 0], 2)
        df["a_star"] = np.round(lab_vals[:, 1], 2)
        df["b_star"] = np.round(lab_vals[:, 2], 2)
        return df

    # 1. Dataset & Model Standar (Wadah Putih)
    std_csv_path = os.path.join(base_dir, STANDAR_CSV_FILENAME)
    if not os.path.exists(std_csv_path):
        for rel_p, full_p, _ in csv_signature:
            if os.path.basename(full_p).strip().lower() == STANDAR_CSV_FILENAME.lower():
                std_csv_path = full_p
                break

    std_df = enrich_df_with_lab(pd.read_csv(std_csv_path))
    std_model_path = os.path.join(base_dir, STANDAR_MODEL_FILENAME)
    if os.path.exists(std_model_path):
        loaded_std = joblib.load(std_model_path)
        std_model = loaded_std if isinstance(loaded_std, Pipeline) else train_pipeline_from_df(std_df)
    else:
        std_model = train_pipeline_from_df(std_df)
    resources["Wadah Putih"] = {"df": std_df, "model": std_model, "csv_name": os.path.basename(std_csv_path)}

    # 2. Cari Dataset Wajan di folder utama maupun subfolder
    wajan_csv_path = None
    other_csvs = [
        (rel_p, full_p) for rel_p, full_p, _ in csv_signature
        if os.path.abspath(full_p) != os.path.abspath(std_csv_path)
    ]

    for rel_p, full_p in other_csvs:
        if os.path.basename(full_p).strip().lower() == WAJAN_CSV_FILENAME.lower():
            wajan_csv_path = full_p
            break
    if wajan_csv_path is None:
        for rel_p, full_p in other_csvs:
            if "wajan" in os.path.basename(full_p).lower():
                wajan_csv_path = full_p
                break
    if wajan_csv_path is None and len(other_csvs) == 1:
        wajan_csv_path = other_csvs[0][1]

    if wajan_csv_path is not None:
        wajan_df = enrich_df_with_lab(pd.read_csv(wajan_csv_path))
        wajan_model_path = os.path.join(base_dir, WAJAN_MODEL_FILENAME)
        if os.path.exists(wajan_model_path):
            loaded_wajan = joblib.load(wajan_model_path)
            wajan_model = loaded_wajan if isinstance(loaded_wajan, Pipeline) else train_pipeline_from_df(wajan_df)
        else:
            wajan_model = train_pipeline_from_df(wajan_df)
        resources["Wajan"] = {"df": wajan_df, "model": wajan_model, "csv_name": os.path.basename(wajan_csv_path)}

    return resources

try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    CSV_SIGNATURE = scan_csv_files(BASE_DIR)
    RESOURCES = load_all_datasets_and_models(CSV_SIGNATURE)
except Exception as e:
    st.error(f"Gagal memuat dataset atau model: {e}")
    st.stop()

# ==========================================
# 6. DETEKTOR SCENE, EKSTRAKSI CITRA, PREDIKSI & PDF
# ==========================================
def detect_photo_scene(pil_img):
    small = pil_img.copy()
    small.thumbnail((160, 160))
    arr = np.array(small, dtype=np.float32)
    h, w, _ = arr.shape
    if h < 20 or w < 20:
        return "Wadah Putih"

    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)

    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:int(h * 0.20), :] = True
    border_mask[int(h * 0.85):, :] = True
    border_mask[:, :int(w * 0.15)] = True
    border_mask[:, int(w * 0.85):] = True

    b_lum = lum[border_mask]
    b_sat = sat[border_mask]

    bright_white_ratio = float(np.mean((b_lum > 195.0) & (b_sat < 24.0)))
    dark_border_ratio = float(np.mean(b_lum < 125.0))
    metal_gray_ratio = float(np.mean((b_lum >= 115.0) & (b_lum <= 205.0) & (b_sat < 20.0)))

    oil_mask = (r > b + 6.0) & (r > b * 1.15) & (r >= g - 5.0) & (lum > 12.0) & (lum < 235.0)
    oil_coverage = float(np.mean(oil_mask))

    wok_score = 0
    if bright_white_ratio < 0.35:
        wok_score += 2
    if dark_border_ratio > 0.18:
        wok_score += 2
    if metal_gray_ratio > 0.22:
        wok_score += 2
    if oil_coverage > 0.35:
        wok_score += 1

    return "Wajan" if wok_score >= 3 else "Wadah Putih"

def image_to_base64_preview(pil_img, max_width=640):
    w, h = pil_img.size
    if w > max_width:
        new_h = int(h * (max_width / w))
        pil_img = pil_img.resize((max_width, new_h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def check_patch_bubble_or_crumb(patch):
    patch_f = patch.astype(np.float32)
    patch_std = float(np.mean(np.std(patch_f, axis=(0, 1))))
    ptp_max = float(np.max(np.ptp(patch_f, axis=(0, 1))))
    if patch_f.shape[0] > 1 and patch_f.shape[1] > 1:
        edge_x = float(np.mean(np.abs(np.diff(patch_f, axis=1))))
        edge_y = float(np.mean(np.abs(np.diff(patch_f, axis=0))))
        edge_energy = edge_x + edge_y
    else:
        edge_energy = 0.0
    is_clean = (patch_std < 14.0) and (ptp_max < 45.0) and (edge_energy < 12.0)
    return is_clean, patch_std, edge_energy

def auto_detect_oil_points(pil_img):
    small = pil_img.copy()
    small.thumbnail((160, 160))
    arr = np.array(small, dtype=np.float32)
    h, w, _ = arr.shape
    if h < 20 or w < 20:
        return [p[:] for p in DEFAULT_POINTS]

    raw_candidates = []
    rad = max(2, min(h, w) // 40)

    for y_pct in range(18, 83, 4):
        for x_pct in range(24, 77, 4):
            cx = int((x_pct / 100.0) * (w - 1))
            cy = int((y_pct / 100.0) * (h - 1))
            x1, x2 = max(0, cx - rad), min(w, cx + rad + 1)
            y1, y2 = max(0, cy - rad), min(h, cy + rad + 1)
            patch = arr[y1:y2, x1:x2]

            mean_rgb = np.mean(patch, axis=(0, 1))
            r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
            lum = 0.299 * r + 0.587 * g + 0.114 * b

            is_clean, patch_std, edge_energy = check_patch_bubble_or_crumb(patch)
            is_warm_oil = (
                (r > b + 6.0)
                and (r > b * 1.15)
                and (r >= g - 5.0)
                and (12.0 < lum < 238.0)
                and (max(r, g, b) < 248.0)
            )

            if is_warm_oil and is_clean:
                raw_candidates.append({
                    "x": float(x_pct),
                    "y": float(y_pct),
                    "rgb": np.array([r, g, b]),
                    "lum": lum,
                    "std": patch_std,
                    "edge": edge_energy,
                })

    if len(raw_candidates) < 3:
        return [p[:] for p in DEFAULT_POINTS]

    med_lum = float(np.median([c["lum"] for c in raw_candidates]))
    candidates = [
        c for c in raw_candidates
        if (0.65 * med_lum <= c["lum"] <= 1.32 * med_lum)
    ]
    if len(candidates) < 3:
        candidates = raw_candidates

    med_rgb = np.median(np.array([c["rgb"] for c in candidates]), axis=0)
    for c in candidates:
        color_dist = float(np.linalg.norm(c["rgb"] - med_rgb))
        center_bias = 0.15 * abs(c["x"] - 50.0)
        c["score"] = color_dist + (1.2 * c["std"]) + (1.0 * c["edge"]) + center_bias

    zones = [
        [c for c in candidates if c["y"] <= 39.0],
        [c for c in candidates if 40.0 <= c["y"] <= 60.0],
        [c for c in candidates if c["y"] >= 61.0],
    ]

    chosen = []
    used_coords = set()
    for z in zones:
        if z:
            best = min(z, key=lambda c: c["score"])
            chosen.append(best)
            used_coords.add((best["x"], best["y"]))
        else:
            chosen.append(None)

    remaining = sorted(
        [c for c in candidates if (c["x"], c["y"]) not in used_coords],
        key=lambda c: c["score"]
    )
    for i in range(3):
        if chosen[i] is None:
            if remaining:
                chosen[i] = remaining.pop(0)
            else:
                chosen[i] = {"x": DEFAULT_POINTS[i][0], "y": DEFAULT_POINTS[i][1]}

    chosen_sorted = sorted(chosen, key=lambda c: c["y"])
    return [[round(c["x"], 1), round(c["y"], 1)] for c in chosen_sorted]

def auto_detect_wb_point(pil_img):
    small = pil_img.copy()
    small.thumbnail((160, 160))
    arr = np.array(small, dtype=np.float32)
    h, w, _ = arr.shape
    if h < 20 or w < 20:
        return DEFAULT_WB_POINT[:]

    rad = max(2, min(h, w) // 40)
    best_pt = None
    best_score = -1e9

    for y_pct in range(8, 93, 6):
        for x_pct in range(8, 93, 6):
            if 25 <= x_pct <= 75 and 22 <= y_pct <= 78:
                continue
            cx = int((x_pct / 100.0) * (w - 1))
            cy = int((y_pct / 100.0) * (h - 1))
            x1, x2 = max(0, cx - rad), min(w, cx + rad + 1)
            y1, y2 = max(0, cy - rad), min(h, cy + rad + 1)
            patch = arr[y1:y2, x1:x2]

            mean_rgb = np.mean(patch, axis=(0, 1))
            r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
            sat = max(r, g, b) - min(r, g, b)
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            patch_std = float(np.mean(np.std(patch, axis=(0, 1))))

            if lum > 150.0 and sat < 30.0 and patch_std < 15.0:
                score = lum - (2.0 * sat) - (2.0 * patch_std)
                if score > best_score:
                    best_score = score
                    best_pt = [float(x_pct), float(y_pct)]

    return best_pt if best_pt is not None else DEFAULT_WB_POINT[:]

def extract_point_data(img_array, x_pct, y_pct, radius=5):
    h, w, _ = img_array.shape
    cx = int((x_pct / 100.0) * (w - 1))
    cy = int((y_pct / 100.0) * (h - 1))
    x1, x2 = max(0, cx - radius), min(w, cx + radius + 1)
    y1, y2 = max(0, cy - radius), min(h, cy + radius + 1)
    patch = img_array[y1:y2, x1:x2]
    r, g, b = np.mean(patch, axis=(0, 1))
    is_clean, _, _ = check_patch_bubble_or_crumb(patch)
    return (float(r), float(g), float(b)), is_clean

def apply_white_balance(rgb_tuple, wb_rgb):
    r, g, b = rgb_tuple
    rw, gw, bw = wb_rgb
    return (
        min(255.0, max(0.0, r * (255.0 / max(rw, 1.0)))),
        min(255.0, max(0.0, g * (255.0 / max(gw, 1.0)))),
        min(255.0, max(0.0, b * (255.0 / max(bw, 1.0)))),
    )

def apply_preset_calibration(rgb_tuple, multipliers):
    r, g, b = rgb_tuple
    mr, mg, mb = multipliers
    return (
        min(255.0, max(0.0, r * mr)),
        min(255.0, max(0.0, g * mg)),
        min(255.0, max(0.0, b * mb)),
    )

def predict_weighted_naive_bayes(pipe_model, input_df):
    scaler = pipe_model.named_steps["scaler"]
    nb = pipe_model.named_steps["nb"]

    X_scaled = scaler.transform(input_df)
    ll_per_feature = -0.5 * (
        np.log(2.0 * np.pi * nb.var_) + ((X_scaled - nb.theta_) ** 2) / nb.var_
    )

    weights = np.array([2.4, 1.6 / 3.0, 1.6 / 3.0, 1.6 / 3.0])
    weighted_jll = np.log(nb.class_prior_) + np.sum(ll_per_feature * weights, axis=1)

    exp_jll = np.exp(weighted_jll - np.max(weighted_jll))
    probs = exp_jll / np.sum(exp_jll)
    pred_class = nb.classes_[int(np.argmax(probs))]
    return pred_class, probs, nb.classes_

def estimate_remaining_uses(prediksi, pemanasan_ke):
    if prediksi == "Tidak Layak":
        return "0 kali lagi (Sudah tidak layak pakai, wajib segera diganti dengan minyak baru)."
    if pemanasan_ke > 5:
        if prediksi == "Layak":
            return "0 kali lagi (Batas ideal pemakaian 5x sudah terlewati, disarankan segera diganti)."
        sisa_kritis = max(0, 10 - int(pemanasan_ke))
        if sisa_kritis > 0:
            return f"Maksimal +/- {sisa_kritis} kali lagi dengan pengawasan ketat (sebaiknya segera diganti)."
        return "0 kali lagi (Sudah mendekati fase minyak jelantah, segera ganti)."
    if prediksi == "Kurang Layak":
        return "+/- 1-2 kali lagi (Mutu warna mulai menurun, pantau sebelum menggoreng berikutnya)."
    sisa_aman = max(1, 5 - int(pemanasan_ke))
    return f"+/- {sisa_aman} kali lagi dalam batas pemakaian sehat (target maksimal 5x pakai)."

def create_annotated_image_bytes(pil_img, pts):
    img_copy = pil_img.copy()
    img_copy.thumbnail((700, 700))
    draw = ImageDraw.Draw(img_copy)
    w, h = img_copy.size
    r_m = max(8, int(min(w, h) * 0.03))
    colors = ["#EF4444", "#10B981", "#3B82F6"]
    for idx, pt in enumerate(pts[:3]):
        cx = int((pt[0] / 100.0) * (w - 1))
        cy = int((pt[1] / 100.0) * (h - 1))
        draw.ellipse((cx - r_m - 2, cy - r_m - 2, cx + r_m + 2, cy + r_m + 2), outline="#FFFFFF", width=3)
        draw.ellipse((cx - r_m, cy - r_m, cx + r_m, cy + r_m), outline=colors[idx], width=3)
        draw.text((cx + r_m + 4, cy - r_m), f"T{idx+1}", fill="#FFFFFF")
    buf = io.BytesIO()
    img_copy.save(buf, format="JPEG", quality=85)
    buf.seek(0)
    return buf

def pdf_safe(text):
    replacements = {
        "–": "-",
        "—": "-",
        "±": "+/-",
        "•": "-",
        "→": "->",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
    }
    s = str(text)
    for k, v in replacements.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "ignore").decode("latin-1")

def build_pdf_report(
    pil_img, pts, pemanasan_ke, scene_label, kalibrasi_label,
    p1, p2, p3, r_avg, g_avg, b_avg,
    l_val, a_val, b_lab_val, delta_e, rg_ratio, cv_pct,
    prediksi, pesan, estimasi_sisa, prob_pairs
):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.set_fill_color(217, 119, 6)
    pdf.rect(0, 0, 210, 28, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_xy(12, 7)
    pdf.cell(0, 8, pdf_safe("PalmOil AI - Laporan Kualitas Minyak Goreng"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(12)
    pdf.cell(0, 6, pdf_safe(f"Tanggal Cetak: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}"), new_x="LMARGIN", new_y="NEXT")

    pdf.set_text_color(15, 23, 42)
    pdf.ln(10)

    img_buf = create_annotated_image_bytes(pil_img, pts)
    y_img_start = pdf.get_y()
    pdf.image(img_buf, x=14, y=y_img_start, w=72)

    pdf.set_xy(94, y_img_start)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, pdf_safe("Ringkasan Pengukuran"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9.5)

    rows_info = [
        f"Mode Dataset        : {scene_label}",
        f"Frekuensi Pemakaian : {pemanasan_ke} kali",
        f"Kalibrasi Warna     : {kalibrasi_label}",
        f"Titik 1 (Atas)      : R={p1[0]:.1f}, G={p1[1]:.1f}, B={p1[2]:.1f}",
        f"Titik 2 (Tengah)    : R={p2[0]:.1f}, G={p2[1]:.1f}, B={p2[2]:.1f}",
        f"Titik 3 (Bawah)     : R={p3[0]:.1f}, G={p3[1]:.1f}, B={p3[2]:.1f}",
        f"Rata-rata RGB       : R={r_avg:.2f}, G={g_avg:.2f}, B={b_avg:.2f}",
        f"CIELAB (D65)        : L*={l_val:.2f}, a*={a_val:.2f}, b*={b_lab_val:.2f}",
        f"Delta E (vs Baru)   : {delta_e:.2f} | Rasio R/G: {rg_ratio:.2f} | CV: {cv_pct:.2f}%",
    ]
    for line in rows_info:
        pdf.set_x(94)
        pdf.cell(0, 5.8, pdf_safe(line), new_x="LMARGIN", new_y="NEXT")

    pdf.set_y(max(pdf.get_y() + 8, y_img_start + 68))

    if prediksi == "Layak" and pemanasan_ke <= 5:
        pdf.set_fill_color(236, 253, 245)
        pdf.set_draw_color(16, 185, 129)
    elif prediksi == "Tidak Layak":
        pdf.set_fill_color(254, 242, 242)
        pdf.set_draw_color(239, 68, 68)
    else:
        pdf.set_fill_color(255, 251, 235)
        pdf.set_draw_color(245, 158, 11)

    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 9, pdf_safe(f"  Hasil Klasifikasi Naive Bayes: {prediksi.upper()}"), border=1, new_x="LMARGIN", new_y="NEXT", fill=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(0, 6.5, pdf_safe(f"Keterangan: {pesan}"))
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(0, 6.5, pdf_safe(f"Estimasi Sisa Pemakaian: {estimasi_sisa}"))
    pdf.ln(4)

    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, pdf_safe("Tingkat Keyakinan Model:"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for kls, prb in prob_pairs:
        pdf.set_x(pdf.l_margin)
        pdf.cell(60, 7, pdf_safe(f"  {kls}"), border=1)
        pdf.cell(40, 7, pdf_safe(f"  {prb * 100:.2f}%"), border=1, new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())

# ==========================================
# 7. SESSION STATE
# ==========================================
if "points" not in st.session_state:
    st.session_state["points"] = [p[:] for p in DEFAULT_POINTS]
if "wb_point" not in st.session_state:
    st.session_state["wb_point"] = DEFAULT_WB_POINT[:]
if "reset_seq" not in st.session_state:
    st.session_state["reset_seq"] = 0
if "last_file_id" not in st.session_state:
    st.session_state["last_file_id"] = None
if "detected_scene" not in st.session_state:
    st.session_state["detected_scene"] = "Wadah Putih"
if "saved_test_data" not in st.session_state:
    st.session_state["saved_test_data"] = []

# ==========================================
# 8. ANTARMUKA PENGGUNA (UI)
# ==========================================
st.markdown("""
<div class="hero-banner">
    <h1>🫒 PalmOil AI — Deteksi Kualitas Minyak Goreng</h1>
    <p>Deteksi otomatis wajan vs wadah putih, kolorimetri RGB &amp; CIELAB (L*a*b*, ΔE), &amp; Naive Bayes presisi desimal.</p>
</div>
""", unsafe_allow_html=True)

tab_cek, tab_data, tab_panduan = st.tabs([
    "🔍 Cek Kualitas Minyak",
    "📊 Analisis Data Kaggle (RGB & CIELAB)",
    "📖 Panduan & Setelan Kamera"
])

# ------------------------------------------
# TAB 1: CEK KUALITAS MINYAK
# ------------------------------------------
with tab_cek:
    col_input, col_hasil = st.columns([1, 1.15], gap="large")

    with col_input:
        st.markdown('<span class="step-badge">LANGKAH 1 • WAJIB DIISI</span>', unsafe_allow_html=True)
        pemanasan_ke = st.number_input(
            "Berapa kali minyak goreng sudah digunakan?",
            min_value=1,
            max_value=50,
            value=None,
            step=1,
            placeholder="Contoh: 1, 3, 7... (lalu tekan Enter)",
            help="Wajib diisi terlebih dahulu untuk membuka fitur upload / kamera."
        )

        st.markdown("---")
        st.markdown('<span class="step-badge">LANGKAH 2 • FOTO MINYAK</span>', unsafe_allow_html=True)

        uploaded_file = None
        use_wb = False
        selected_preset = list(LIGHTING_PRESETS.keys())[0]
        active_scene = "Wadah Putih"

        if pemanasan_ke is None:
            st.markdown("""
            <div class="lock-card">
                <div style="font-size: 1.6rem; margin-bottom: 0.3rem;">🔒</div>
                <b>Upload &amp; Kamera Masih Terkunci</b><br/>
                <span style="font-size: 0.85rem;">
                    Isi <b>Berapa kali minyak goreng sudah digunakan</b> pada Langkah 1 di atas (tekan Enter atau ketuk luar kolom) untuk membuka pilihan kamera &amp; upload foto.
                </span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="cam-preset-box">
                <b>📷 Setelan Kamera HP (Mode Pro/Manual Disarankan):</b><br/>
                • Matikan <b>AI Scene &amp; HDR</b><br/>
                • Kunci <b>White Balance di 5000K</b><br/>
                • Kunci <b>ISO di 200</b> &amp; <b>Shutter Speed di 1/200</b><br/>
                <span style="font-size:0.78rem; opacity:0.85;">(Gunakan Upload Galeri jika memotret lewat aplikasi Kamera Pro HP)</span>
            </div>
            """, unsafe_allow_html=True)

            sumber_foto = st.radio(
                "Pilih sumber gambar:",
                ["🖼️ Upload dari Galeri / File", "📷 Kamera Langsung (Browser)"],
                horizontal=True,
                label_visibility="collapsed"
            )

            if "Kamera" in sumber_foto:
                uploaded_file = st.camera_input("Arahkan sampel minyak ke tengah kamera")
            else:
                uploaded_file = st.file_uploader("Pilih foto minyak goreng (JPG/PNG)", type=["jpg", "jpeg", "png"])

            if uploaded_file is not None:
                raw_pil = Image.open(uploaded_file)
                image = ImageOps.exif_transpose(raw_pil).convert("RGB")
                img_b64 = image_to_base64_preview(image)

                file_id = getattr(uploaded_file, "file_id", f"{uploaded_file.name}_{uploaded_file.size}")
                if st.session_state["last_file_id"] != file_id:
                    st.session_state["last_file_id"] = file_id
                    st.session_state["points"] = auto_detect_oil_points(image)
                    st.session_state["wb_point"] = auto_detect_wb_point(image)
                    st.session_state["detected_scene"] = detect_photo_scene(image)

                st.markdown("---")
                st.markdown('<span class="step-badge">LANGKAH 3 • MODE DATASET & KALIBRASI</span>', unsafe_allow_html=True)

                detected = st.session_state["detected_scene"]
                mode_pilihan = st.selectbox(
                    "📂 Pemilihan Dataset:",
                    [
                        f"🤖 Otomatis (Terdeteksi: {detected})",
                        "🥣 Dataset Wadah Putih (Standar)",
                        "🍳 Dataset Wajan / Penggorengan"
                    ],
                    help="Secara otomatis mendeteksi foto wajan atau wadah putih, dan mengganti dataset yang dipakai."
                )

                if "Wajan" in mode_pilihan and "Otomatis" not in mode_pilihan:
                    active_scene = "Wajan"
                elif "Wadah Putih" in mode_pilihan and "Otomatis" not in mode_pilihan:
                    active_scene = "Wadah Putih"
                else:
                    active_scene = detected

                if active_scene == "Wajan" and "Wajan" not in RESOURCES:
                    daftar_csv = [rel_p for rel_p, _, _ in CSV_SIGNATURE]
                    st.warning(
                        f"⚠️ Terdeteksi foto **Wajan**, tetapi CSV wajan belum terbaca. "
                        f"File `.csv` yang ditemukan di server: `{daftar_csv}`"
                    )
                    active_scene = "Wadah Putih"

                use_wb = st.checkbox(
                    "🎯 Aktifkan Kalibrasi Latar Putih (White Balance Reference)",
                    value=False,
                    help="Menambahkan titik ungu (WB) pada latar putih untuk menetralkan warna lampu."
                )

                selected_preset = st.selectbox(
                    "🎛️ Preset Kalibrasi Cepat Kondisi Ruangan / Wajan:",
                    list(LIGHTING_PRESETS.keys()),
                    disabled=use_wb
                )

                init_pts = st.session_state["points"] + ([st.session_state["wb_point"]] if use_wb else [])
                init_token = f"{file_id}_{st.session_state['reset_seq']}_{int(use_wb)}"
                expected_len = 4 if use_wb else 3

                returned_pts = draggable_points(
                    image_b64=img_b64,
                    init_points=init_pts,
                    init_token=init_token,
                    default=init_pts,
                    key=f"dp_{file_id}_{st.session_state['reset_seq']}_{int(use_wb)}"
                )

                if returned_pts is not None and len(returned_pts) == expected_len:
                    st.session_state["points"] = returned_pts[:3]
                    if use_wb:
                        st.session_state["wb_point"] = returned_pts[3]

                if st.button("🔄 Deteksi Ulang Otomatis (Atas • Tengah • Bawah)", use_container_width=True):
                    st.session_state["points"] = auto_detect_oil_points(image)
                    st.session_state["wb_point"] = auto_detect_wb_point(image)
                    st.session_state["detected_scene"] = detect_photo_scene(image)
                    st.session_state["reset_seq"] += 1
                    st.rerun()
            else:
                st.session_state["last_file_id"] = None

    with col_hasil:
        st.markdown('<span class="step-badge">HASIL ANALISIS RGB, CIELAB & AI</span>', unsafe_allow_html=True)

        if pemanasan_ke is not None and uploaded_file is not None:
            active_res = RESOURCES[active_scene]
            df_active = active_res["df"]
            model_active = active_res["model"]
            csv_active_name = active_res["csv_name"]

            ikon_scene = "🍳" if active_scene == "Wajan" else "🥣"
            st.markdown(f"""
            <div class="scene-badge">
                {ikon_scene} <b>Dataset Aktif:</b> {active_scene} &nbsp;|&nbsp; <span style="font-size:0.8em;">({len(df_active)} data training • {csv_active_name})</span>
            </div>
            """, unsafe_allow_html=True)

            img_array = np.array(image)
            pts = st.session_state["points"]

            raw_1, clean_1 = extract_point_data(img_array, pts[0][0], pts[0][1])
            raw_2, clean_2 = extract_point_data(img_array, pts[1][0], pts[1][1])
            raw_3, clean_3 = extract_point_data(img_array, pts[2][0], pts[2][1])

            dirty_pts = [name for name, ok in [("T1", clean_1), ("T2", clean_2), ("T3", clean_3)] if not ok]
            if dirty_pts:
                st.warning(
                    f"🫧 Terdeteksi kemungkinan gelembung atau remah makanan pada titik **{', '.join(dirty_pts)}**. "
                    f"Geser titik tersebut ke area cairan yang lebih polos jika diperlukan."
                )
            else:
                st.caption("✅ Deteksi Permukaan: Ketiga titik bebas dari gelembung & remah makanan.")

            if use_wb:
                wb_pt = st.session_state["wb_point"]
                wb_rgb, _ = extract_point_data(img_array, wb_pt[0], wb_pt[1], radius=5)
                p1 = apply_white_balance(raw_1, wb_rgb)
                p2 = apply_white_balance(raw_2, wb_rgb)
                p3 = apply_white_balance(raw_3, wb_rgb)
                kalibrasi_label = f"WB Latar Putih ({wb_rgb[0]:.0f}, {wb_rgb[1]:.0f}, {wb_rgb[2]:.0f})"
                st.caption(f"🎯 Kalibrasi WB aktif — Referensi Putih: R={wb_rgb[0]:.1f}, G={wb_rgb[1]:.1f}, B={wb_rgb[2]:.1f}")
            else:
                mult = LIGHTING_PRESETS[selected_preset]
                p1 = apply_preset_calibration(raw_1, mult)
                p2 = apply_preset_calibration(raw_2, mult)
                p3 = apply_preset_calibration(raw_3, mult)
                kalibrasi_label = selected_preset.split(" ", 1)[1]

            r_avg = float(np.mean([p1[0], p2[0], p3[0]]))
            g_avg = float(np.mean([p1[1], p2[1], p3[1]]))
            b_avg = float(np.mean([p1[2], p2[2], p3[2]]))

            # Hitung CIELAB (D65), Delta E vs minyak baru dataset, Rasio R/G, dan CV% antar 3 titik
            l_val, a_val, b_lab_val = rgb_to_cielab(r_avg, g_avg, b_avg)
            min_p = df_active["Pemanasan_Ke"].min()
            baseline_df = df_active[df_active["Pemanasan_Ke"] == min_p]
            base_lab = (
                float(baseline_df["L_star"].mean()),
                float(baseline_df["a_star"].mean()),
                float(baseline_df["b_star"].mean()),
            )
            delta_e = compute_delta_e76((l_val, a_val, b_lab_val), base_lab)
            delta_e_desc = interpret_delta_e(delta_e)

            rg_ratio = r_avg / max(g_avg, 1.0)
            l_pts = [
                0.299 * p1[0] + 0.587 * p1[1] + 0.114 * p1[2],
                0.299 * p2[0] + 0.587 * p2[1] + 0.114 * p2[2],
                0.299 * p3[0] + 0.587 * p3[1] + 0.114 * p3[2],
            ]
            cv_pct = (float(np.std(l_pts)) / max(float(np.mean(l_pts)), 1.0)) * 100.0

            st.session_state["last_sample"] = {
                "R": r_avg,
                "G": g_avg,
                "B": b_avg,
                "L_star": l_val,
                "a_star": a_val,
                "b_star": b_lab_val,
                "Pemanasan": pemanasan_ke,
                "Scene": active_scene
            }

            st.markdown(f"""
            <div class="swatch-grid">
                <div class="swatch-item">
                    <div class="swatch-circle" style="background:rgb({int(round(p1[0]))},{int(round(p1[1]))},{int(round(p1[2]))});"></div>
                    <div class="swatch-title">T1 (Atas)</div>
                    <div class="swatch-rgb">{p1[0]:.1f}, {p1[1]:.1f}, {p1[2]:.1f}</div>
                </div>
                <div class="swatch-item">
                    <div class="swatch-circle" style="background:rgb({int(round(p2[0]))},{int(round(p2[1]))},{int(round(p2[2]))});"></div>
                    <div class="swatch-title">T2 (Tengah)</div>
                    <div class="swatch-rgb">{p2[0]:.1f}, {p2[1]:.1f}, {p2[2]:.1f}</div>
                </div>
                <div class="swatch-item">
                    <div class="swatch-circle" style="background:rgb({int(round(p3[0]))},{int(round(p3[1]))},{int(round(p3[2]))});"></div>
                    <div class="swatch-title">T3 (Bawah)</div>
                    <div class="swatch-rgb">{p3[0]:.1f}, {p3[1]:.1f}, {p3[2]:.1f}</div>
                </div>
                <div class="swatch-item highlight">
                    <div class="swatch-circle" style="background:rgb({int(round(r_avg))},{int(round(g_avg))},{int(round(b_avg))});"></div>
                    <div class="swatch-title">Rata-rata RGB</div>
                    <div class="swatch-rgb"><b>{r_avg:.2f}, {g_avg:.2f}, {b_avg:.2f}</b></div>
                </div>
            </div>

            <div class="lab-card">
                <div style="font-size:0.8rem; font-weight:700; color:#334155;">🔬 Analisis Kolorimetri CIELAB (D65) &amp; Indeks Optik</div>
                <div class="lab-grid">
                    <div class="lab-metric">
                        <div class="lab-label">L* (Kecerahan)</div>
                        <div class="lab-val">{l_val:.2f}</div>
                    </div>
                    <div class="lab-metric">
                        <div class="lab-label">a* (Hijau-Merah)</div>
                        <div class="lab-val">{a_val:+.2f}</div>
                    </div>
                    <div class="lab-metric">
                        <div class="lab-label">b* (Biru-Kuning)</div>
                        <div class="lab-val">{b_lab_val:+.2f}</div>
                    </div>
                    <div class="lab-metric">
                        <div class="lab-label">ΔE (vs Baru)</div>
                        <div class="lab-val">{delta_e:.2f}</div>
                    </div>
                    <div class="lab-metric">
                        <div class="lab-label">Rasio R/G</div>
                        <div class="lab-val">{rg_ratio:.2f}</div>
                    </div>
                    <div class="lab-metric">
                        <div class="lab-label">Presisi (CV%)</div>
                        <div class="lab-val">{cv_pct:.2f}%</div>
                    </div>
                </div>
                <div style="font-size:0.78rem; color:#475569; margin-top:0.55rem;">
                    <b>Interpretasi ΔE:</b> {delta_e_desc}
                </div>
            </div>
            """, unsafe_allow_html=True)

            p_clip = float(np.clip(pemanasan_ke, df_active["Pemanasan_Ke"].min(), df_active["Pemanasan_Ke"].max()))
            r_clip = float(np.clip(r_avg, df_active["R"].min(), df_active["R"].max()))
            g_clip = float(np.clip(g_avg, df_active["G"].min(), df_active["G"].max()))
            b_clip = float(np.clip(b_avg, df_active["B"].min(), df_active["B"].max()))

            input_df = pd.DataFrame([{
                "Pemanasan_Ke": p_clip,
                "R": r_clip,
                "G": g_clip,
                "B": b_clip
            }])

            prediksi, probabilitas, kelas_model = predict_weighted_naive_bayes(model_active, input_df)

            if prediksi == "Layak":
                if pemanasan_ke > 5:
                    css_cls, icon, pesan = (
                        "result-kurang", "⚠️",
                        "Warna masih jernih, namun dari segi penggunaan sudah kurang layak digunakan."
                    )
                else:
                    css_cls, icon, pesan = (
                        "result-layak", "✅",
                        "Warna dan frekuensi pemakaian menunjukkan minyak masih jernih dan layak digunakan."
                    )
            elif prediksi == "Kurang Layak":
                css_cls, icon, pesan = (
                    "result-kurang", "⚠️",
                    "Minyak mulai mengalami penurunan mutu/oksidasi. Sebaiknya segera diganti."
                )
            else:
                css_cls, icon, pesan = (
                    "result-tidak", "🚫",
                    "Minyak sudah tidak layak pakai (jelantah) dan berisiko bagi kesehatan. Harap segera diganti!"
                )

            estimasi_sisa = estimate_remaining_uses(prediksi, pemanasan_ke)

            st.markdown(f"""
            <div class="result-card {css_cls}">
                <div style="font-size:0.78rem; font-weight:700; opacity:0.8;">PREDIKSI NAIVE BAYES ({active_scene.upper()})</div>
                <div class="result-status">{icon} Kualitas: {prediksi}</div>
                <p class="result-desc">{pesan}</p>
            </div>
            <div class="est-box">
                <b>⏳ Estimasi Sisa Pemakaian:</b> {estimasi_sisa}
            </div>
            """, unsafe_allow_html=True)

            st.markdown("**Tingkat Keyakinan Model:**")
            urutan = np.argsort(probabilitas)[::-1]
            prob_pairs = []
            for idx in urutan:
                nama_kls = kelas_model[idx]
                nilai_prob = float(probabilitas[idx])
                prob_pairs.append((nama_kls, nilai_prob))
                c_p1, c_p2 = st.columns([3, 1])
                with c_p1:
                    st.progress(nilai_prob, text=f"{nama_kls}")
                with c_p2:
                    st.markdown(f"**{nilai_prob*100:.2f}%**")

            st.markdown("---")

            if HAS_FPDF:
                pdf_bytes = build_pdf_report(
                    image, pts, pemanasan_ke, active_scene, kalibrasi_label,
                    p1, p2, p3, r_avg, g_avg, b_avg,
                    l_val, a_val, b_lab_val, delta_e, rg_ratio, cv_pct,
                    prediksi, pesan, estimasi_sisa, prob_pairs
                )
                st.download_button(
                    label="📄 Export Laporan Hasil ke PDF",
                    data=pdf_bytes,
                    file_name=f"Laporan_Minyak_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )

            with st.expander("💾 Laporkan / Simpan Data Uji (Siap Tambah ke CSV)"):
                st.caption(f"Data akan diberi nomor ID_Data lanjutan dari `{csv_active_name}`.")
                c_u1, c_u2 = st.columns(2)
                with c_u1:
                    prefix = "W" if active_scene == "Wajan" else "U"
                    id_uji = st.text_input("ID Sampel Uji", value=f"{prefix}{len(st.session_state['saved_test_data']) + 1:02d}")
                with c_u2:
                    opsi_kualitas = ["Layak", "Kurang Layak", "Tidak Layak"]
                    idx_def = opsi_kualitas.index(prediksi) if prediksi in opsi_kualitas else 0
                    label_asli = st.selectbox("Kondisi Sebenarnya (Label):", opsi_kualitas, index=idx_def)

                if st.button("➕ Simpan Data Uji ke Daftar", use_container_width=True):
                    next_id_data = int(df_active["ID_Data"].max()) + len(st.session_state["saved_test_data"]) + 1
                    st.session_state["saved_test_data"].append({
                        "ID_Data": next_id_data,
                        "ID_Sampel": id_uji.strip() or prefix,
                        "Pemanasan_Ke": int(pemanasan_ke),
                        "R": round(r_avg, 2),
                        "G": round(g_avg, 2),
                        "B": round(b_avg, 2),
                        "Kualitas": label_asli,
                        "Dataset_Tujuan": active_scene
                    })
                    st.success(f"Data uji '{id_uji}' (ID_Data={next_id_data}) berhasil disimpan!")

                if st.session_state["saved_test_data"]:
                    df_saved = pd.DataFrame(st.session_state["saved_test_data"])
                    st.dataframe(df_saved, hide_index=True, use_container_width=True)

                    df_csv_ready = df_saved[["ID_Data", "ID_Sampel", "Pemanasan_Ke", "R", "G", "B", "Kualitas"]]
                    csv_bytes = df_csv_ready.to_csv(index=False).encode("utf-8")

                    c_dl1, c_dl2 = st.columns(2)
                    with c_dl1:
                        st.download_button(
                            label="⬇️ Download CSV Data Uji",
                            data=csv_bytes,
                            file_name="data_uji_minyak_baru.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
                    with c_dl2:
                        if st.button("🗑️ Kosongkan Daftar", use_container_width=True):
                            st.session_state["saved_test_data"] = []
                            st.rerun()

        else:
            st.markdown("""
            <div class="ui-card" style="text-align:center; padding: 2.5rem 1rem; border-style:dashed; border-color:#CBD5E1;">
                <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">📸</div>
                <div style="font-weight: 700; color: #334155;">Menunggu Input Data</div>
                <div style="color: #64748B; font-size: 0.9rem; margin-top: 0.3rem;">
                    1. Isi berapa kali minyak sudah digunakan.<br/>
                    2. Ambil atau unggah foto minyak goreng.<br/>
                    3. Sistem akan menghitung RGB, CIELAB (L*a*b*, ΔE), dan klasifikasi Naive Bayes.
                </div>
            </div>
            """, unsafe_allow_html=True)

# ------------------------------------------
# TAB 2: ANALISIS & DATASET KAGGLE (RGB & CIELAB)
# ------------------------------------------
with tab_data:
    st.subheader("📊 Perbandingan Dataset Training (RGB & CIELAB)")
    c_tab1, c_tab2 = st.columns(2)
    with c_tab1:
        pilihan_view = st.radio(
            "Pilih Dataset:",
            list(RESOURCES.keys()),
            horizontal=True
        )
    with c_tab2:
        ruang_warna = st.radio(
            "Ruang Warna Grafik 3D:",
            ["CIELAB (L*, a*, b*)", "RGB (R, G, B)"],
            horizontal=True
        )

    df_view = RESOURCES[pilihan_view]["df"]

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Data Training", f"{len(df_view)} Baris")
    m2.metric("Jumlah Batch Sampel", f"{df_view['ID_Sampel'].nunique()} Sampel")
    m3.metric("File Aktif", pilihan_view)

    if "CIELAB" in ruang_warna:
        fig = px.scatter_3d(
            df_view, x="a_star", y="b_star", z="L_star",
            color="Kualitas",
            color_discrete_map={"Layak": "#10B981", "Kurang Layak": "#F59E0B", "Tidak Layak": "#EF4444"},
            opacity=0.65,
            labels={"a_star": "a* (Hijau-Merah)", "b_star": "b* (Biru-Kuning)", "L_star": "L* (Kecerahan)"},
            hover_data=["Pemanasan_Ke", "ID_Sampel", "R", "G", "B"],
            title=f"Peta Sebaran CIELAB (L*a*b*) — Dataset {pilihan_view}"
        )
        if "last_sample" in st.session_state:
            s = st.session_state["last_sample"]
            fig.add_scatter3d(
                x=[s["a_star"]], y=[s["b_star"]], z=[s["L_star"]],
                mode="markers",
                marker=dict(size=9, color="#2563EB", symbol="diamond", line=dict(width=2, color="white")),
                name="Sampel Foto Anda"
            )
    else:
        fig = px.scatter_3d(
            df_view, x="R", y="G", z="B",
            color="Kualitas",
            color_discrete_map={"Layak": "#10B981", "Kurang Layak": "#F59E0B", "Tidak Layak": "#EF4444"},
            opacity=0.65,
            hover_data=["Pemanasan_Ke", "ID_Sampel", "L_star", "a_star", "b_star"],
            title=f"Peta Sebaran RGB — Dataset {pilihan_view}"
        )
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

    with st.expander("Lihat Sampel Tabel Dataset Training (Termasuk Kolom CIELAB)"):
        st.dataframe(df_view.head(30), use_container_width=True)

# ------------------------------------------
# TAB 3: PANDUAN & SETELAN KAMERA
# ------------------------------------------
with tab_panduan:
    st.subheader("📖 Panduan Kamera Standar & Kolorimetri CIELAB")
    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown("""
        <div class="ui-card">
            <h4>1. Setelan Kamera Manual (Pro)</h4>
            <p style="font-size:0.88rem; color:#475569;">
                • <b>Matikan AI &amp; HDR</b> agar warna tidak dipoles otomatis.<br/>
                • <b>Kunci White Balance di 5000K</b>.<br/>
                • <b>Kunci ISO 200 &amp; Shutter Speed 1/200</b>.<br/>
                Lalu unggah foto lewat menu <i>Upload dari Galeri</i>.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with p2:
        st.markdown("""
        <div class="ui-card">
            <h4>2. Makna CIELAB (L*a*b* &amp; ΔE)</h4>
            <p style="font-size:0.88rem; color:#475569;">
                • <b>L*</b>: Kecerahan (0 gelap - 100 terang).<br/>
                • <b>a*</b>: Hijau (-) ke Merah (+).<br/>
                • <b>b*</b>: Biru (-) ke Kuning (+).<br/>
                • <b>ΔE</b>: Besarnya pergeseran warna dibanding minyak baru.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with p3:
        st.markdown("""
        <div class="ui-card">
            <h4>3. Titik Otomatis &amp; Kaca Pembesar</h4>
            <p style="font-size:0.88rem; color:#475569;">
                Aplikasi otomatis menghindari gelembung &amp; remah gorengan. Untuk wajan teflon hitam, pilih preset <b>🍳 Wajan Gelap / Teflon Hitam</b> di Langkah 3.
            </p>
        </div>
        """, unsafe_allow_html=True)
