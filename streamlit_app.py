import os
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

# common.py dan model.py ada di folder utama repo
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import ela, open_upload  # noqa: E402
from model import build_model, predict  # noqa: E402

# GANTI USERNAME dengan username GitHub kamu
MODEL_URL = "https://github.com/USERNAME/pixelguard/releases/download/v1.0/best_model.pth"
MAX_MB = 10
MAX_PIXELS = 4_000_000  # dibatasi karena server memakai CPU

st.set_page_config(page_title="PixelGuard", layout="wide")


@st.cache_resource(show_spinner="Memuat model (pertama kali agak lama)...")
def load_model():
    path = Path(tempfile.gettempdir()) / "pixelguard_v1.pth"
    if not path.exists():
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, part)
        os.replace(part, path)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(pretrained=False)
    model.load_state_dict(ckpt.pop("model"))
    model.eval()
    return model, ckpt, threading.Lock()


st.title("PixelGuard")
st.caption("Pemeriksaan indikasi manipulasi gambar")

try:
    model, info, lock = load_model()
except Exception as e:
    st.error(f"Model gagal dimuat. Cek MODEL_URL dan GitHub Release. Detail: {e}")
    st.stop()

left, right = st.columns(2, gap="large")

with left:
    file = st.file_uploader("Upload gambar", type=["jpg", "jpeg", "png", "tif", "tiff", "bmp"])
    st.caption(f"Maksimal {MAX_MB} MB dan {MAX_PIXELS // 1_000_000} megapiksel.")
    img = None
    if file:
        if file.size > MAX_MB * 1024 * 1024:
            st.error(f"Ukuran file lebih dari {MAX_MB} MB.")
        else:
            try:
                img = open_upload(file, max_pixels=MAX_PIXELS)
                st.image(img, use_container_width=True)
            except (ValueError, OSError, Image.DecompressionBombError):
                st.error("Gambar tidak bisa dibuka atau lebih dari 4 megapiksel.")
    run = st.button("Analisis", type="primary", disabled=img is None,
                    use_container_width=True)

with right:
    if run:
        with st.spinner("Menganalisis..."), lock:
            prob, score = predict(model, img, "cpu")
        threshold = info["image_threshold"]
        suspicious = score > threshold
        mask = prob > info["pixel_threshold"]
        if not suspicious:
            mask = np.zeros_like(mask)
        overlay = img.copy()
        overlay[mask] = (0.5 * img[mask] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)

        if suspicious:
            st.error("Terindikasi dimanipulasi")
            if not mask.any():
                st.write("Area spesifik tidak berhasil dilokalisasi.")
        else:
            st.info("Tidak ditemukan indikasi kuat")
        st.progress(float(min(max(score, 0.0), 1.0)))
        st.write(f"Skor model: **{score:.2f}** | Batas keputusan: **{threshold:.2f}**")
        st.caption("Skor ini bukan probabilitas terkalibrasi. "
                   "Hasil bisa salah dan bukan bukti forensik.")

        tab1, tab2, tab3 = st.tabs(["Area dicurigai", "Mask", "ELA"])
        tab1.image(overlay, use_container_width=True)
        tab2.image((mask * 255).astype(np.uint8), use_container_width=True)
        tab3.image(ela(img), use_container_width=True)
        tab3.caption("ELA hanya visual pendukung dan tidak dipakai model.")
    else:
        st.write("Upload gambar, lalu klik **Analisis**.")
