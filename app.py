import gradio as gr
import numpy as np
import torch

from common import ela, open_upload
from model import build_model, predict

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load("models/best_model.pth", map_location=device, weights_only=True)
model = build_model(pretrained=False).to(device)
model.load_state_dict(ckpt["model"])

CSS = """
:root, .dark, .gradio-container {
  --body-background-fill: #111315; --background-fill-primary: #111315;
  --background-fill-secondary: #181b1e; --block-background-fill: #181b1e;
  --block-border-color: #2a2e33; --border-color-primary: #2a2e33;
  --body-text-color: #e8e6e1; --body-text-color-subdued: #9a9da1;
  --block-label-background-fill: #181b1e; --block-label-text-color: #c9c7c2;
  --block-label-border-color: #2a2e33; --input-background-fill: #181b1e;
  --color-accent: #d9a441;
  --button-primary-background-fill: #d9a441;
  --button-primary-background-fill-hover: #e8b655;
  --button-primary-text-color: #15130e; --button-primary-border-color: #d9a441;
  --button-secondary-background-fill: transparent;
  --button-secondary-background-fill-hover: #22262a;
  --button-secondary-text-color: #e8e6e1; --button-secondary-border-color: #3a3f45;
  --block-radius: 6px; --button-large-radius: 6px; --container-radius: 6px;
}
body, gradio-app {background: #111315 !important;}
.gradio-container {max-width: 1100px !important; margin: 0 auto !important;}
footer {display: none !important;}
#head {display: flex; align-items: baseline; justify-content: space-between;
       flex-wrap: wrap; gap: 8px; padding: 12px 0 16px; border-bottom: 1px solid #2a2e33;}
#head h1 {margin: 0; font-size: 1.5rem; font-weight: 600; color: #e8e6e1;}
#head h1 span {color: #d9a441;}
#head p {margin: 0; font-size: 0.9rem; color: #9a9da1;}
.card {padding: 16px 18px; background: #181b1e; border: 1px solid #2a2e33;
       border-left: 4px solid #6b7075; border-radius: 6px; color: #e8e6e1;}
.card.warn {border-left-color: #e0604c;}
.card.calm {border-left-color: #6f9fc4;}
.card.idle {color: #9a9da1;}
.card h3 {margin: 0 0 14px; font-size: 1.05rem; font-weight: 600; color: #e8e6e1;}
.card p {margin: 10px 0 0; color: #e8e6e1;}
.bar {position: relative; height: 6px; background: #2a2e33;}
.fill {height: 100%;}
.warn .fill {background: #e0604c;}
.calm .fill {background: #6f9fc4;}
.mark {position: absolute; top: -4px; width: 2px; height: 14px; background: #e8e6e1;}
.card .note {font-size: 0.82rem; color: #9a9da1;}
"""

IDLE = '<div class="card idle">Upload gambar, lalu klik <b>Analisis</b>.</div>'


def result_card(score, threshold, suspicious, located):
    kind = "warn" if suspicious else "calm"
    title = "Terindikasi dimanipulasi" if suspicious else "Tidak ditemukan indikasi kuat"
    extra = ""
    if suspicious and not located:
        extra = "<p>Area spesifik tidak berhasil dilokalisasi.</p>"
    return f"""<div class="card {kind}">
<h3>{title}</h3>
<div class="bar"><div class="fill" style="width:{score * 100:.1f}%"></div>
<div class="mark" style="left:{threshold * 100:.1f}%"></div></div>
<p>Skor model: <b>{score:.2f}</b> &nbsp;|&nbsp; Batas keputusan: <b>{threshold:.2f}</b></p>
{extra}
<p class="note">Skor ini bukan probabilitas terkalibrasi. Hasil bisa salah dan bukan bukti forensik.</p>
</div>"""


def analyze(path):
    if not path:
        raise gr.Error("Upload gambar dulu.")
    try:
        img = open_upload(path)
    except (ValueError, OSError) as e:
        raise gr.Error(str(e))
    prob, score = predict(model, img, device)
    suspicious = score > ckpt["image_threshold"]
    mask = prob > ckpt["pixel_threshold"]
    if not suspicious:
        mask = np.zeros_like(mask)
    overlay = img.copy()
    overlay[mask] = (0.5 * img[mask] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    card = result_card(score, ckpt["image_threshold"], suspicious, mask.any())
    return card, overlay, (mask * 255).astype(np.uint8), ela(img)


def reset():
    return None, IDLE, None, None, None


# Gradio 6 menerima theme/css di launch(), versi sebelumnya di Blocks()
font = [gr.themes.GoogleFont("IBM Plex Sans"), "sans-serif"]
style = {"theme": gr.themes.Base(font=font), "css": CSS}
is_new = int(gr.__version__.split(".")[0]) >= 6

with gr.Blocks(title="PixelGuard", **({} if is_new else style)) as demo:
    gr.HTML('<div id="head"><h1>Pixel<span>Guard</span></h1>'
            "<p>Pemeriksaan indikasi manipulasi gambar</p></div>")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="filepath", label="Upload gambar",
                           sources=["upload", "clipboard"], height=360)
            with gr.Row():
                clear = gr.Button("Reset")
                btn = gr.Button("Analisis", variant="primary")
            result = gr.HTML(IDLE)
        with gr.Column(scale=1):
            with gr.Tabs():
                with gr.Tab("Area dicurigai"):
                    out_overlay = gr.Image(show_label=False, height=420)
                with gr.Tab("Mask"):
                    out_mask = gr.Image(show_label=False, height=420)
                with gr.Tab("ELA"):
                    out_ela = gr.Image(show_label=False, height=420)
                    gr.Markdown("ELA hanya visual pendukung. Model tidak memakainya, "
                                "dan area terang belum tentu hasil manipulasi.")
    with gr.Accordion("Cara kerja dan keterbatasan", open=False):
        gr.Markdown(
            "- Model: U-Net dengan encoder ResNet34, dilatih dengan CASIA v2.\n"
            "- Area merah adalah perkiraan model dan bisa meleset.\n"
            "- Performa bisa turun pada gambar dari sumber lain, kompresi berat, "
            "atau hasil editing AI.\n"
            "- Batas upload: 15 MB dan 12 megapiksel.")

    btn.click(analyze, inp, [result, out_overlay, out_mask, out_ela])
    outputs = [inp, result, out_overlay, out_mask, out_ela]
    clear.click(reset, None, outputs)

if __name__ == "__main__":
    demo.launch(max_file_size="15mb", **(style if is_new else {}))
