"""Fungsi data dan gambar (tanpa PyTorch)."""
import io
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageOps

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
SIZE = 512


def list_images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise SystemExit(f"Folder tidak ditemukan: {folder}")
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)


def find_samples(root):
    """Struktur: root/Au (asli), root/Tp (manipulasi), root/mask (<nama_Tp>_gt.png)."""
    root = Path(root)
    masks = {p.stem.lower(): p for p in list_images(root / "mask")}
    samples = [(p, None) for p in list_images(root / "Au")]
    skipped = 0
    for p in list_images(root / "Tp"):
        m = masks.get(p.stem.lower() + "_gt")
        if m is None:
            skipped += 1
            continue
        with Image.open(p) as a, Image.open(m) as b:
            if a.size != b.size:
                skipped += 1
                continue
        samples.append((p, m))
    n_fake = sum(m is not None for _, m in samples)
    print(f"Asli: {len(samples) - n_fake} | Manipulasi: {n_fake} | Dilewati: {skipped}")
    if n_fake == 0 or n_fake == len(samples):
        raise SystemExit("Butuh gambar asli DAN manipulasi. Cek nama folder dan mask.")
    return samples


def source_ids(path):
    """ID gambar sumber dari nama file CASIA v2."""
    name = path.stem.lower()
    if name.startswith("au_"):
        parts = name.split("_")
        return ["".join(parts[1:3])]
    ids = re.findall(r"(?<![a-z])[a-z]{3}\d{5}(?!\d)", name)
    return ids or [name]


def split_by_source(samples, val_ratio=0.15, seed=42):
    """Gambar yang berbagi sumber selalu masuk ke split yang sama."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for img, _ in samples:
        ids = source_ids(img)
        for other in ids:
            parent[find(other)] = find(ids[0])
    groups = {}
    for s in samples:
        groups.setdefault(find(source_ids(s[0])[0]), []).append(s)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    train, val = [], []
    target = len(samples) * val_ratio
    for k in keys:
        g = groups[k]
        # grup yang terlalu besar tetap di train
        (val if len(val) + len(g) <= target else train).extend(g)
    print(f"Grup sumber: {len(groups)} | Train: {len(train)} | Val: {len(val)}")
    for name, part in (("Train", train), ("Val", val)):
        if len({m is None for _, m in part}) < 2:
            raise SystemExit(f"{name} tidak berisi dua kelas. Periksa data / --seed.")
    return train, val


def load_rgb(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def load_pair(img_path, mask_path):
    img = load_rgb(img_path)
    if mask_path is None:
        return img, np.zeros(img.shape[:2], np.uint8)
    with Image.open(mask_path) as m:
        mask = (np.array(m.convert("L")) > 127).astype(np.uint8)
    return img, mask


def pad(arr, size=SIZE):
    h, w = arr.shape[:2]
    widths = [(0, max(size - h, 0)), (0, max(size - w, 0))] + [(0, 0)] * (arr.ndim - 2)
    return np.pad(arr, widths)


def jpeg(img, quality):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"))


def augment(img, mask):
    # kompresi ulang untuk mengurangi bias perbedaan format asli vs manipulasi
    if random.random() < 0.5:
        img = jpeg(img, random.randint(60, 95))
    img, mask = pad(img), pad(mask)
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(ys) and random.random() < 0.8:
        i = random.randrange(len(ys))
        y = min(max(ys[i] - random.randrange(SIZE), 0), h - SIZE)
        x = min(max(xs[i] - random.randrange(SIZE), 0), w - SIZE)
    else:
        y, x = random.randint(0, h - SIZE), random.randint(0, w - SIZE)
    img, mask = img[y:y + SIZE, x:x + SIZE], mask[y:y + SIZE, x:x + SIZE]
    if random.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    k = random.randrange(4)
    return np.rot90(img, k).copy(), np.rot90(mask, k).copy()


def positions(length, size=SIZE, stride=384):
    if length <= size:
        return [0]
    return sorted(set(range(0, length - size, stride)) | {length - size})


def ela(img, quality=90):
    diff = ImageChops.difference(Image.fromarray(img), Image.fromarray(jpeg(img, quality)))
    peak = max(hi for _, hi in diff.getextrema()) or 1
    return np.array(diff.point(lambda v: min(255, int(v * 255 / peak))))


def open_upload(path, max_pixels=12_000_000):
    with Image.open(path) as im:
        if im.width * im.height > max_pixels:
            raise ValueError("Gambar terlalu besar (maksimal 12 megapiksel).")
        return np.array(ImageOps.exif_transpose(im).convert("RGB"))
