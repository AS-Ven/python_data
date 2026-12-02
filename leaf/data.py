"""
Leaf dataset (Hugging Face: yusuf802/plant-images -> 66,874 photos, 44 classes
of healthy / diseased leaves, 6.4 GB in 14 parquet files).

To keep it light we use a BALANCED SUBSET:
  - the first N_TRAIN_FILES of the 12 train files (the files are shuffled, so
    every class is present in each of them),
  - per class, at most MAX_PER_CLASS images, split 85% train / 15% val (stratified),
  - test = the first N_TEST_FILES of the 2 official test files (untouched, so it
    keeps the real class distribution).
Grow the subset with --train-files / --max-per-class (the extra files are downloaded).

Images are decoded once (JPEG draft mode = fast for the 4000px photos), resized
(shorter side 144, center crop 144x144) and cached as uint8. Everything then
lives on the GPU:
  - train : random resized crop 128 + horizontal flip (vectorized on the GPU)
  - val / test : center crop 128
"""

import io
import json
import os
import urllib.request

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image

HF_REPO = "yusuf802/plant-images"
TRAIN_FILES = [
    "train-00000-of-00012-ea755d0a18c36438", "train-00001-of-00012-db16162524a5b9d8",
    "train-00002-of-00012-bf595a6309ab7c1d", "train-00003-of-00012-ad6e82ab0deb6b80",
    "train-00004-of-00012-b4e65b69efad94d1", "train-00005-of-00012-11f593a3685bef55",
    "train-00006-of-00012-8e99d7e42b1a8484", "train-00007-of-00012-1168c106f3198274",
    "train-00008-of-00012-06deccf1acc772f7", "train-00009-of-00012-03cadc9d7315b296",
    "train-00010-of-00012-d0cb7170abd3e704", "train-00011-of-00012-d254289ffdb1e729",
]
TEST_FILES = ["test-00000-of-00002-2b14d07ea9e80f9e", "test-00001-of-00002-153fe93b6864862f"]
CACHE_SIZE = 144   # images stored as 144x144
CROP_SIZE = 128    # network input
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _download(data_dir, hf_name):
    """data/parquet/train-00000.parquet  <-  data/train-00000-of-00012-<hash>.parquet"""
    folder = os.path.join(data_dir, "parquet")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, hf_name.split("-of-")[0] + ".parquet")
    if not os.path.exists(path):
        url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/data/{hf_name}.parquet"
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


def _class_names(parquet_path):
    meta = pq.read_schema(parquet_path).metadata[b"huggingface"]
    return json.loads(meta)["info"]["features"]["label"]["names"]


def _decode(img_bytes, size=CACHE_SIZE):
    img = Image.open(io.BytesIO(img_bytes))
    img.draft("RGB", (size, size))          # JPEG: decode directly at reduced size (fast)
    img = img.convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    img = img.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return np.asarray(img.crop((left, top, left + size, top + size)))


def _load_file(path):
    """One parquet file -> uint8 (N,3,S,S), labels (N,). Cached next to the parquet file."""
    cache = path.replace(".parquet", f"_uint8_{CACHE_SIZE}.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    print(f"Decoding {os.path.basename(path)} (one time only)...", flush=True)
    table = pq.read_table(path).to_pydict()
    x = torch.from_numpy(np.stack([_decode(im["bytes"]) for im in table["image"]]))
    x = x.permute(0, 3, 1, 2).contiguous()
    y = torch.tensor(table["label"], dtype=torch.long)
    torch.save((x, y), cache)
    return x, y


def _load_files(data_dir, names):
    parts = [_load_file(_download(data_dir, n)) for n in names]
    path = _download(data_dir, names[0])
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts]), _class_names(path)


def balanced_split(y, max_per_class, val_frac=0.15, seed=42):
    """Per class: shuffle, keep at most max_per_class, then 85% train / 15% val."""
    g = torch.Generator().manual_seed(seed)
    train_idx, val_idx = [], []
    for c in y.unique():
        idx = (y == c).nonzero().squeeze(1)
        idx = idx[torch.randperm(len(idx), generator=g)][:max_per_class]
        n_val = max(1, round(len(idx) * val_frac))
        val_idx.append(idx[:n_val])
        train_idx.append(idx[n_val:])
    return torch.cat(train_idx), torch.cat(val_idx)


class GPULoader:
    """Whole split on the GPU, augmentation done on the GPU (one call per batch)."""

    def __init__(self, x, y, batch_size, device, train=False):
        self.x, self.y = x.to(device), y.to(device)
        self.batch_size, self.train, self.device = batch_size, train, device
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def __len__(self):
        return (len(self.x) + self.batch_size - 1) // self.batch_size

    def _random_resized_crop(self, xb):
        """Random crop (40-100% of the area, aspect 3/4..4/3) + random flip, resized to
        128x128. Done for the whole batch at once with an affine sampling grid."""
        n, dev = len(xb), xb.device
        area = torch.empty(n, device=dev).uniform_(0.4, 1.0)
        log_r = torch.empty(n, device=dev).uniform_(np.log(3 / 4), np.log(4 / 3))
        sw = (area * log_r.exp()).sqrt().clamp(max=1.0)        # crop width  (fraction)
        sh = (area / log_r.exp()).sqrt().clamp(max=1.0)        # crop height (fraction)
        cx = (torch.rand(n, device=dev) * 2 - 1) * (1 - sw)    # crop center in [-1, 1]
        cy = (torch.rand(n, device=dev) * 2 - 1) * (1 - sh)
        flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
        theta = torch.zeros(n, 2, 3, device=dev)
        theta[:, 0, 0], theta[:, 0, 2] = sw * flip, cx
        theta[:, 1, 1], theta[:, 1, 2] = sh, cy
        grid = F.affine_grid(theta, (n, 3, CROP_SIZE, CROP_SIZE), align_corners=False)
        return F.grid_sample(xb, grid, mode="bilinear", align_corners=False)

    def _center_crop(self, xb):
        o = (xb.shape[-1] - CROP_SIZE) // 2
        return xb[:, :, o:o + CROP_SIZE, o:o + CROP_SIZE]

    def __iter__(self):
        n = len(self.x)
        idx = torch.randperm(n, device=self.device) if self.train else torch.arange(n, device=self.device)
        for i in range(0, n, self.batch_size):
            b = idx[i:i + self.batch_size]
            xb = self.x[b].float() / 255.0
            xb = self._random_resized_crop(xb) if self.train else self._center_crop(xb)
            yield (xb - self.mean) / self.std, self.y[b]


def get_dataloaders(batch_size, device, data_dir="./data", seed=42,
                    train_files=3, test_files=1, max_per_class=300):
    x, y, classes = _load_files(data_dir, TRAIN_FILES[:train_files])
    x_test, y_test, _ = _load_files(data_dir, TEST_FILES[:test_files])
    tr, va = balanced_split(y, max_per_class, seed=seed)

    x_tr, y_tr = x[tr].to(device), y[tr].to(device)  # shared by both train loaders
    loaders = {
        "train": GPULoader(x_tr, y_tr, batch_size, device, train=True),
        "train_eval": GPULoader(x_tr, y_tr, batch_size, device),  # no augmentation
        "val": GPULoader(x[va], y[va], batch_size, device),
        "test": GPULoader(x_test, y_test, batch_size, device),
    }
    counts = torch.bincount(y[tr], minlength=len(classes))
    print(f"{len(classes)} classes | train {len(tr)} | val {len(va)} | test {len(x_test)} "
          f"| train images per class: min {counts.min().item()}, max {counts.max().item()}")
    return loaders, classes
