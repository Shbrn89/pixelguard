import os
import gdown
import streamlit as st
import torch

FILE_ID = "TEMPEL_FILE_ID_GOOGLE_DRIVE_DI_SINI"
MODEL_PATH = "models/best_model.pth"

@st.cache_resource
def load_inference_model():
    os.makedirs("models", exist_ok=True)
    if not os.path.exists(MODEL_PATH):
        url = f"https://drive.google.com/uc?id={FILE_ID}"
        gdown.download(url, MODEL_PATH, quiet=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    m = build_model(pretrained=False).to(device)
    m.load_state_dict(ckpt["model"])
    m.eval()
    return m, device
