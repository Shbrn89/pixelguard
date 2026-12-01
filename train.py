import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from common import augment, find_samples, load_pair, pad, split_by_source, SIZE
from model import build_model, predict, to_tensor


class ForgeryDataset(Dataset):
    def __init__(self, samples, train=True):
        self.samples, self.train = samples, train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        img, mask = load_pair(*self.samples[i])
        if self.train:
            img, mask = augment(img, mask)
        else:  # mode overfit: crop tetap, di sekitar area manipulasi
            img, mask = pad(img), pad(mask)
            ys, xs = np.nonzero(mask)
            cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (0, 0)
            y = min(max(cy - SIZE // 2, 0), mask.shape[0] - SIZE)
            x = min(max(cx - SIZE // 2, 0), mask.shape[1] - SIZE)
            img, mask = img[y:y + SIZE, x:x + SIZE], mask[y:y + SIZE, x:x + SIZE]
        # label mengikuti isi crop
        label = torch.tensor([float(mask.any())])
        return to_tensor(img), torch.from_numpy(mask.copy())[None].float(), label


def loss_fn(mask_logit, cls_logit, mask, label):
    mask_logit, cls_logit = mask_logit.float(), cls_logit.float()
    bce = F.binary_cross_entropy_with_logits(mask_logit, mask)
    p = torch.sigmoid(mask_logit)
    inter = (p * mask).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + mask.sum((1, 2, 3)) + 1)
    has = (label[:, 0] > 0).float()
    dice = (dice * has).sum() / has.sum().clamp(min=1)
    return bce + dice + F.binary_cross_entropy_with_logits(cls_logit, label)


def validate(model, samples, device):
    """Pixel F1 (gambar manipulasi) dan skor gambar pada gambar utuh."""
    thresholds = np.arange(0.1, 0.91, 0.1)
    f1s, scores, labels = [], [], []
    for img_path, mask_path in samples:
        img, mask = load_pair(img_path, mask_path)
        prob, score = predict(model, img, device)
        scores.append(score)
        labels.append(mask_path is not None)
        if mask_path is not None:
            row = []
            for t in thresholds:
                pred = prob > t
                row.append(2 * (pred & (mask > 0)).sum() / max(pred.sum() + mask.sum(), 1))
            f1s.append(row)
    mean_f1 = np.mean(f1s, axis=0)
    best = int(mean_f1.argmax())
    scores, labels = np.array(scores), np.array(labels)
    # threshold gambar dipilih dari balanced accuracy
    cands = np.arange(0.05, 0.96, 0.05)
    bal = [((scores[labels] > t).mean() + (scores[~labels] <= t).mean()) / 2 for t in cands]
    j = int(np.argmax(bal))
    return {"pixel_f1": float(mean_f1[best]), "pixel_threshold": float(thresholds[best]),
            "balanced_acc": float(bal[j]), "image_threshold": float(cands[j]),
            "false_positive_rate": float((scores[~labels] > cands[j]).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/CASIA2")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overfit", type=int, default=0, help="tes pipeline dengan N gambar")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA tidak terdeteksi. Cek instalasi PyTorch di README.")
    device = "cuda"
    print("GPU:", torch.cuda.get_device_name(0))

    train_s, val_s = split_by_source(find_samples(args.data), seed=args.seed)
    if args.overfit:
        fake = [s for s in train_s if s[1] is not None]
        real = [s for s in train_s if s[1] is None]
        half = args.overfit // 2
        train_s = fake[:half] + real[:half]
    n_fake = sum(m is not None for _, m in train_s)
    weights = [0.5 / n_fake if m is not None else 0.5 / (len(train_s) - n_fake)
               for _, m in train_s]
    sampler = WeightedRandomSampler(weights, 200 if args.overfit else len(train_s))
    loader = DataLoader(ForgeryDataset(train_s, train=not args.overfit),
                        batch_size=args.batch, sampler=sampler,
                        num_workers=args.workers, pin_memory=True, drop_last=True)

    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    Path("models").mkdir(exist_ok=True)
    best, stale = -1.0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for step, (x, mask, label) in enumerate(loader, 1):
            x, mask, label = x.to(device), mask.to(device), label.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                mask_logit, cls_logit = model(x)
            loss = loss_fn(mask_logit, cls_logit, mask, label)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
            if step % 50 == 0:
                print(f"  step {step}/{len(loader)} loss {total / step:.4f}")
        print(f"Epoch {epoch}: loss {total / len(loader):.4f}")
        if args.overfit:
            continue

        m = validate(model, val_s, device)
        print("  val:", {k: round(v, 3) for k, v in m.items()})
        quality = (m["pixel_f1"] + m["balanced_acc"]) / 2
        if quality > best:
            best, stale = quality, 0
            torch.save({"model": model.state_dict(), **m}, "models/best_model.pth")
            print("  model terbaik disimpan")
        else:
            stale += 1
            if stale >= 6:
                print("Early stopping.")
                break


if __name__ == "__main__":
    main()
