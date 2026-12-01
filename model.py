import numpy as np
import segmentation_models_pytorch as smp
import torch

from common import SIZE, pad, positions

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def build_model(pretrained=True):
    return smp.Unet("resnet34", encoder_weights="imagenet" if pretrained else None,
                    in_channels=3, classes=1, aux_params={"classes": 1})


def to_tensor(img):
    x = (img.astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


@torch.inference_mode()
def predict(model, img, device):
    """Inferensi per patch. Skor gambar = skor patch tertinggi."""
    model.eval()
    h, w = img.shape[:2]
    full = pad(img)
    total = np.zeros(full.shape[:2], np.float32)
    count = np.zeros_like(total)
    score = 0.0
    for y in positions(full.shape[0]):
        for x in positions(full.shape[1]):
            tile = to_tensor(full[y:y + SIZE, x:x + SIZE])[None].to(device)
            mask_logit, cls_logit = model(tile)
            total[y:y + SIZE, x:x + SIZE] += torch.sigmoid(mask_logit)[0, 0].cpu().numpy()
            count[y:y + SIZE, x:x + SIZE] += 1
            score = max(score, torch.sigmoid(cls_logit).item())
    return (total / count)[:h, :w], score
