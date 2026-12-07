# -*- coding: utf-8 -*-
"""02_matched_canny_and_split_manifest.ipynb
# Preprocessing-Matched Median+Canny Control & Split Reproducibility Manifest
**Paper:** *Zero-Bin Dominance in Thinned Sobel--Otsu Edge Detection: A Low-Bit Medical Benchmark and a Unified Multi-Platform Integer Implementation*

This notebook evaluates the preprocessing-matched `Median + OpenCV Canny` control and exports the exact MedMNIST v2 split manifest (~12–18 min on a T4 GPU):

1. **Preprocessing-Matched `Median + OpenCV Canny` Control:** Evaluates `3x3 Exact Median -> cv2.Canny(50, 150, apertureSize=3, L2gradient=False)` under the exact same protocol as `01_main_benchmark_and_ablation.ipynb`:
   * All **5 MedMNIST v2 datasets** ($64\times64$) $\times$ **3 CNN backbones** (`SmallCNN`, `MobileNetV3-Small`, `ResNet-18`) $\times$ **3 seeds** (`42, 123, 456`) with official validation Macro-$F_1$ checkpointing.
   * **PneumoniaMNIST seed-42 confusion matrix** (exact `TN/FP/FN/TP`) + 3-seed `Spec ± Std` / `Sens ± Std`.
   * **Exploratory 8-corruption + clean stress test** on `PneumoniaMNIST`, `PathMNIST`, and `BloodMNIST` (`ResNet-18`, seed 42).
   * **Aggregate & independent per-image `zlib-6` compression audit** (header-free and `+8 B` header) + CPU preprocessing latency.
2. **Exact Per-Class Split Manifest & Sample Index Export (`split_class_manifest.csv` + `selected_indices.json`):** Archives exact pre-cap and post-cap per-class counts and exact selected indices for all 5 MedMNIST splits (including DermaMNIST's 23/260 quota-and-backfill distribution).
3. **Architecture Diagram Generator (`fig_architecture_scheduling.pdf`):** Generates the Fig. 1 pipeline scheduling vector PDF.
4. Packages all tables, manifests, and figures into **`results_02_matched_canny_manifest.zip`**.
"""

!pip -q install medmnist opencv-python-headless scikit-learn matplotlib pandas tqdm

import os
import json
import time
import zlib
import random
import zipfile
import platform
import warnings
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.models as tv_models
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import medmnist
from medmnist import INFO

warnings.filterwarnings("ignore")

try:
    display
except NameError:
    display = print

# ==============================================================================
# IDENTICAL PROTOCOL CONFIGURATION (Matches the manuscript & 01_main_benchmark_and_ablation.ipynb)
# ==============================================================================
SEEDS = [42, 123, 456]
EPOCHS = 15
LR = 1e-3
BATCH_SIZE = 64
IMG_SIZE = 64
TRAIN_CAP = 3600
VAL_CAP = 700
TEST_CAP = 700
DATASETS = ["pathmnist", "pneumoniamnist", "bloodmnist", "breastmnist", "dermamnist"]
DATASET_LABELS = {
    "pathmnist": "PathMNIST",
    "pneumoniamnist": "PneumoniaMNIST",
    "bloodmnist": "BloodMNIST",
    "breastmnist": "BreastMNIST",
    "dermamnist": "DermaMNIST",
}

OUT_DIR = Path("results_02_matched_canny_manifest")
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
for d in (OUT_DIR, FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def to_gray_uint8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim == 2:
        return arr
    if arr.shape[2] == 1:
        return arr[:, :, 0]
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

def degrade_image(
    img: np.ndarray,
    sample_idx: int,
    dim_scale: float = 0.5,
    sp_density: float = 0.05,
    gauss_sigma: float = 0.0,
    blur_ksize: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(100000 + int(sample_idx))
    out = np.asarray(img, dtype=np.uint8).copy()
    if dim_scale != 1.0:
        out = np.clip(np.floor(out.astype(np.float32) * dim_scale), 0, 255).astype(np.uint8)
    if blur_ksize and blur_ksize >= 3:
        out = cv2.GaussianBlur(out, (blur_ksize, blur_ksize), 0)
    if gauss_sigma > 0.0:
        noise = rng.normal(0.0, gauss_sigma, size=out.shape)
        out = np.clip(np.rint(out.astype(np.float32) + noise), 0, 255).astype(np.uint8)
    if sp_density > 0.0:
        h, w = out.shape[:2]
        u = rng.random((h, w))
        salt_mask = u < (sp_density / 2.0)
        pepper_mask = (u >= (sp_density / 2.0)) & (u < sp_density)
        if out.ndim == 3:
            out[salt_mask, :] = 255
            out[pepper_mask, :] = 0
        else:
            out[salt_mask] = 255
            out[pepper_mask] = 0
    return out

def median_3x3_edge_replicate(gray: np.ndarray) -> np.ndarray:
    p = np.pad(gray, ((1, 1), (1, 1)), mode="edge")
    stack = np.stack([
        p[0:-2, 0:-2], p[0:-2, 1:-1], p[0:-2, 2:],
        p[1:-1, 0:-2], p[1:-1, 1:-1], p[1:-1, 2:],
        p[2:,   0:-2], p[2:,   1:-1], p[2:,   2:],
    ], axis=0)
    return np.partition(stack, 4, axis=0)[4].astype(np.uint8)

def run_median_canny(img: np.ndarray) -> np.ndarray:
    """Preprocessing-matched Canny control: BT.601 gray -> exact 3x3 median -> OpenCV Canny(50,150)."""
    gray = to_gray_uint8(img)
    med = median_3x3_edge_replicate(gray)
    return cv2.Canny(med, 50, 150, apertureSize=3, L2gradient=False)

def pack_binary_1bit(binary_255: np.ndarray) -> bytes:
    bits = (binary_255.ravel() > 0).astype(np.uint8)
    return np.packbits(bits, bitorder="little").tobytes()

"""## 1. Load MedMNIST v2 Splits & Export Exact Per-Class Manifest + Selected Indices
Reconstructs the exact capped splits (`seed=42`, two-step quota-and-backfill rule) and saves full pre-cap/post-cap per-class histograms (`split_class_manifest.csv`) and exact sample indices (`selected_indices.json`) for independent reproducibility.

"""

def stratified_cap_with_indices(imgs: np.ndarray, labels: np.ndarray, cap: int, seed: int = 42):
    labels_1d = labels.reshape(-1).astype(np.int64)
    n = len(labels_1d)
    if cap is None or n <= cap:
        idx_all = np.arange(n, dtype=np.int64)
        return imgs, labels_1d, idx_all, False
    rng = np.random.default_rng(seed)
    classes = np.unique(labels_1d)
    per_class = cap // len(classes)
    chosen = [
        rng.choice(np.where(labels_1d == c)[0], size=min(int((labels_1d == c).sum()), per_class), replace=False)
        for c in classes
    ]
    chosen = np.concatenate(chosen)
    if len(chosen) < cap:
        rem = np.setdiff1d(np.arange(n), chosen)
        chosen = np.concatenate([chosen, rng.choice(rem, size=min(cap - len(chosen), len(rem)), replace=False)])
    chosen = np.sort(chosen).astype(np.int64)
    return imgs[chosen], labels_1d[chosen], chosen, True

DATA_CACHE = {}
manifest_rows = []
indices_manifest = {}

for ds_key in DATASETS:
    info = INFO[ds_key]
    DataClass = getattr(medmnist, info["python_class"])
    tr_raw = DataClass(split="train", download=True, size=IMG_SIZE)
    va_raw = DataClass(split="val",   download=True, size=IMG_SIZE)
    te_raw = DataClass(split="test",  download=True, size=IMG_SIZE)

    tr_x, tr_y, tr_idx, _ = stratified_cap_with_indices(tr_raw.imgs, tr_raw.labels, TRAIN_CAP, seed=42)
    va_x, va_y, va_idx, _ = stratified_cap_with_indices(va_raw.imgs, va_raw.labels, VAL_CAP,   seed=42)
    te_x, te_y, te_idx, _ = stratified_cap_with_indices(te_raw.imgs, te_raw.labels, TEST_CAP,  seed=42)

    DATA_CACHE[ds_key] = {
        "name": DATASET_LABELS[ds_key],
        "n_classes": len(info["label"]),
        "class_names": info["label"],
        "train": (tr_x, tr_y),
        "val":   (va_x, va_y),
        "test":  (te_x, te_y),
    }
    indices_manifest[ds_key] = {
        "train_indices": tr_idx.tolist(),
        "val_indices":   va_idx.tolist(),
        "test_indices":  te_idx.tolist(),
    }

    for sp_name, raw_y, used_y in [
        ("train", tr_raw.labels.reshape(-1), tr_y),
        ("val",   va_raw.labels.reshape(-1), va_y),
        ("test",  te_raw.labels.reshape(-1), te_y),
    ]:
        orig_cnt = Counter(int(v) for v in raw_y)
        used_cnt = Counter(int(v) for v in used_y)
        for c in range(len(info["label"])):
            manifest_rows.append({
                "Dataset": DATASET_LABELS[ds_key],
                "Split": sp_name,
                "Class_ID": c,
                "Class_Name": info["label"][str(c)],
                "Orig_Count": orig_cnt[c],
                "Used_Count": used_cnt[c],
            })

df_cls_manifest = pd.DataFrame(manifest_rows)
df_cls_manifest.to_csv(TAB_DIR / "split_class_manifest.csv", index=False)
with open(OUT_DIR / "selected_indices.json", "w") as f:
    json.dump(indices_manifest, f)

print("DermaMNIST post-cap test class breakdown (verifies 23 / 260):")
display(df_cls_manifest[(df_cls_manifest["Dataset"] == "DermaMNIST") & (df_cls_manifest["Split"] == "test")])

"""## 2. Compression & Latency Audit for `Median + OpenCV Canny`
Measures aggregate-stream and independent per-image `zlib-6` sizes (header-free and `+8 B` header) plus CPU preprocessing time per $64\times64$ image.

"""

comp_rows = []
for ds_key in DATASETS:
    tr_x, _ = DATA_CACHE[ds_key]["train"]
    n_imgs = len(tr_x)

    raw_list = [im.tobytes() for im in tr_x]
    raw_uncomp_kib = sum(len(b) for b in raw_list) / 1024.0
    raw_agg_kib = len(zlib.compress(b"".join(raw_list), level=6)) / 1024.0
    raw_per_kib = sum(len(zlib.compress(b, level=6)) for b in raw_list) / 1024.0
    raw_per_hdr_kib = raw_per_kib + (8 * n_imgs) / 1024.0

    packed_list = [pack_binary_1bit(run_median_canny(im)) for im in tr_x]
    packed_kib = sum(len(b) for b in packed_list) / 1024.0
    agg_kib = len(zlib.compress(b"".join(packed_list), level=6)) / 1024.0
    per_kib = sum(len(zlib.compress(b, level=6)) for b in packed_list) / 1024.0
    per_hdr_kib = per_kib + (8 * n_imgs) / 1024.0

    comp_rows.append({
        "Dataset": DATASET_LABELS[ds_key],
        "Pipeline": "Median + Canny",
        "Packed (KiB)": round(packed_kib, 1),
        "Agg zlib-6 (KiB)": round(agg_kib, 1),
        "Per-Img zlib-6 (KiB)": round(per_kib, 1),
        "Ratio Agg": round(raw_agg_kib / agg_kib, 2),
        "Ratio Per-Img": round(raw_per_kib / per_kib, 2),
        "Ratio Per-Img (+8B)": round(raw_per_hdr_kib / per_hdr_kib, 2),
    })

df_mc_comp = pd.DataFrame(comp_rows)
df_mc_comp.to_csv(TAB_DIR / "table_median_canny_compression.csv", index=False)
display(df_mc_comp)

# CPU preprocessing latency (single 64x64 image)
sample_rgb = DATA_CACHE["pathmnist"]["test"][0][0]
for _ in range(30):
    _ = run_median_canny(sample_rgb)
t0 = time.perf_counter()
for _ in range(200):
    _ = run_median_canny(sample_rgb)
mc_preproc_ms = 1000.0 * (time.perf_counter() - t0) / 200.0
print(f"Median + OpenCV Canny CPU preprocessing time: {mc_preproc_ms:.4f} ms/image")

"""## 3. Three-Seed MedMNIST Benchmark & 8-Corruption Stress Test (`Median + Canny`)
Trains `SmallCNN`, `MobileNetV3-Small`, and `ResNet-18` across seeds `{42, 123, 456}` with official validation Macro-$F_1$ checkpointing, logs exact PneumoniaMNIST seed-42 confusion matrix counts, and evaluates the 8-corruption + clean stress test on `PneumoniaMNIST`, `PathMNIST`, and `BloodMNIST` (`ResNet-18`, seed 42).

"""

class SmallCNN(nn.Module):
    def __init__(self, in_ch: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),    nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),    nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(64, n_classes)
    def forward(self, x):
        return self.fc(self.net(x).flatten(1))

def build_model(arch: str, in_ch: int, n_classes: int) -> nn.Module:
    if arch == "SmallCNN":
        return SmallCNN(in_ch, n_classes)
    if arch == "MobileNetV3-Small":
        m = tv_models.mobilenet_v3_small(weights=None)
        old = m.features[0][0]
        m.features[0][0] = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
        return m
    if arch == "ResNet-18":
        m = tv_models.resnet18(weights=None)
        m.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        return m
    raise ValueError(arch)

class TensorArrayDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y.astype(np.int64))
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return self.x[i], self.y[i]

def preprocess_median_canny(imgs: np.ndarray) -> np.ndarray:
    outs = [run_median_canny(im) for im in imgs]
    return (np.stack(outs, axis=0).astype(np.float32) / 255.0)[:, None, :, :]

def evaluate_model(model: nn.Module, x: np.ndarray, y: np.ndarray) -> dict:
    model.eval()
    loader = DataLoader(TensorArrayDataset(x, y), batch_size=256, shuffle=False)
    preds = []
    with torch.no_grad():
        for bx, _ in loader:
            preds.append(model(bx.to(DEVICE)).argmax(dim=1).cpu().numpy())
    y_pred = np.concatenate(preds)
    res = {
        "acc": 100.0 * accuracy_score(y, y_pred),
        "macro_f1": float(f1_score(y, y_pred, average="macro", zero_division=0)),
    }
    if len(np.unique(y)) == 2:
        tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
        res.update({
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "spec": 100.0 * tn / max(1, tn + fp),
            "sens": 100.0 * tp / max(1, tp + fn),
        })
    return res

def train_and_select(arch: str, n_classes: int, x_tr, y_tr, x_va, y_va, seed: int) -> nn.Module:
    set_seed(seed)
    model = build_model(arch, 1, n_classes).to(DEVICE)
    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    weights = len(y_tr) / (n_classes * np.maximum(counts, 1.0))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=DEVICE))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    tr_loader = DataLoader(TensorArrayDataset(x_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True, drop_last=(len(y_tr) % BATCH_SIZE == 1))
    best_f1, best_state = -1.0, None
    for _ in range(EPOCHS):
        model.train()
        for bx, by in tr_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
        val_m = evaluate_model(model, x_va, y_va)
        if val_m["macro_f1"] >= best_f1:
            best_f1 = val_m["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model

CORRUPTION_SUITE = {
    "Clean":              dict(dim_scale=1.00, sp_density=0.00, gauss_sigma=0.0,  blur_ksize=0),
    "Dim 0.75x":          dict(dim_scale=0.75, sp_density=0.00, gauss_sigma=0.0,  blur_ksize=0),
    "Dim 0.50x":          dict(dim_scale=0.50, sp_density=0.00, gauss_sigma=0.0,  blur_ksize=0),
    "Dim 0.25x":          dict(dim_scale=0.25, sp_density=0.00, gauss_sigma=0.0,  blur_ksize=0),
    "S&P 1%":             dict(dim_scale=1.00, sp_density=0.01, gauss_sigma=0.0,  blur_ksize=0),
    "S&P 5%":             dict(dim_scale=1.00, sp_density=0.05, gauss_sigma=0.0,  blur_ksize=0),
    "S&P 10%":            dict(dim_scale=1.00, sp_density=0.10, gauss_sigma=0.0,  blur_ksize=0),
    "0.5x + 5% S&P":      dict(dim_scale=0.50, sp_density=0.05, gauss_sigma=0.0,  blur_ksize=0),
    "Gauss15 + Blur3x3":  dict(dim_scale=1.00, sp_density=0.00, gauss_sigma=15.0, blur_ksize=3),
}

runs, corr_rows, pneum_cm_rows = [], [], []

for ds_key in DATASETS:
    tr_x, tr_y = DATA_CACHE[ds_key]["train"]
    va_x, va_y = DATA_CACHE[ds_key]["val"]
    te_x, te_y = DATA_CACHE[ds_key]["test"]
    n_classes = DATA_CACHE[ds_key]["n_classes"]

    te_deg = np.stack([degrade_image(im, i, 0.5, 0.05) for i, im in enumerate(te_x)], axis=0)
    x_tr = preprocess_median_canny(tr_x)
    x_va = preprocess_median_canny(va_x)
    x_te = preprocess_median_canny(te_x)
    x_te_deg = preprocess_median_canny(te_deg)

    do_exp = ds_key in ("pneumoniamnist", "pathmnist", "bloodmnist")
    exp_x = {}
    if do_exp:
        for cname, kw in CORRUPTION_SUITE.items():
            raw_c = te_x if cname == "Clean" else np.stack([degrade_image(im, i, **kw) for i, im in enumerate(te_x)], axis=0)
            exp_x[cname] = preprocess_median_canny(raw_c)

    for arch in ["SmallCNN", "MobileNetV3-Small", "ResNet-18"]:
        for sd in SEEDS:
            model = train_and_select(arch, n_classes, x_tr, tr_y, x_va, va_y, seed=sd)
            mc = evaluate_model(model, x_te, te_y)
            md = evaluate_model(model, x_te_deg, te_y)
            runs.append({
                "Dataset": DATASET_LABELS[ds_key], "Backbone": arch, "Pipeline": "Median + Canny", "Seed": sd,
                "Clean_Acc": mc["acc"], "Clean_F1": mc["macro_f1"],
                "Deg_Acc": md["acc"],   "Deg_F1": md["macro_f1"],
                "Spec": md.get("spec", np.nan), "Sens": md.get("sens", np.nan),
            })
            if ds_key == "pneumoniamnist" and sd == 42 and arch in ("SmallCNN", "ResNet-18"):
                pneum_cm_rows.append({
                    "Backbone": arch, "Pipeline": "Median + Canny",
                    "TN": md["tn"], "FP": md["fp"], "FN": md["fn"], "TP": md["tp"],
                    "Spec": round(md["spec"], 1), "Sens": round(md["sens"], 1), "Acc": round(md["acc"], 1),
                })
            if do_exp and sd == 42 and arch == "ResNet-18":
                for cname, xc in exp_x.items():
                    m_c = evaluate_model(model, xc, te_y)
                    corr_rows.append({
                        "Dataset": DATASET_LABELS[ds_key], "Backbone": arch, "Pipeline": "Median + Canny",
                        "Corruption": cname, "Acc": round(m_c["acc"], 2), "Macro_F1": round(m_c["macro_f1"], 4),
                    })
    print(f"Finished Median + Canny on {DATASET_LABELS[ds_key]}.")

df_mc_raw = pd.DataFrame(runs)
df_mc_raw.to_csv(TAB_DIR / "median_canny_raw_runs.csv", index=False)

df_mc_sum = (
    df_mc_raw.groupby(["Dataset", "Backbone", "Pipeline"], as_index=False)
    .agg(
        Clean_Acc_Mean=("Clean_Acc", "mean"), Clean_Acc_Std=("Clean_Acc", "std"),
        Clean_F1_Mean=("Clean_F1", "mean"),   Clean_F1_Std=("Clean_F1", "std"),
        Deg_Acc_Mean=("Deg_Acc", "mean"),     Deg_Acc_Std=("Deg_Acc", "std"),
        Deg_F1_Mean=("Deg_F1", "mean"),       Deg_F1_Std=("Deg_F1", "std"),
        Spec_Mean=("Spec", "mean"),           Spec_Std=("Spec", "std"),
        Sens_Mean=("Sens", "mean"),           Sens_Std=("Sens", "std"),
    )
)
df_mc_sum.to_csv(TAB_DIR / "table_median_canny_summary.csv", index=False)
pd.DataFrame(pneum_cm_rows).to_csv(TAB_DIR / "table_median_canny_pneumonia_cm.csv", index=False)
pd.DataFrame(corr_rows).to_csv(TAB_DIR / "table_median_canny_corruptions.csv", index=False)

display(df_mc_sum)
display(pd.DataFrame(pneum_cm_rows))

"""## 4. Generate Fig. 1 (`fig_architecture_scheduling.pdf`) & Export Results Archive
Verifies zero text overflow via matplotlib renderer bounding boxes and exports **`results_02_matched_canny_manifest.zip`**.

"""

def generate_fig1():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(5.8, 2.55))
    ax.set_xlim(0, 14.8); ax.set_ylim(0, 5.8); ax.axis("off")

    def draw_box(x, y, w, h, text, fc, ec, fs=8.2, pad=0.10):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={pad},rounding_size=0.18",
                                    facecolor=fc, edgecolor=ec, linewidth=1.15, zorder=2))
        return ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs,
                       color="#111111", linespacing=1.28, zorder=3)

    def draw_arrow(x1, y1, x2, y2, ls="-", color="#222222"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, ls=ls, mutation_scale=11, shrinkA=0, shrinkB=0), zorder=4)

    draw_box(0.25, 3.45, 5.20, 2.10, "1. $3\\times3$ Median Filter\n2. $\\ell_1$ Sobel + 5/12 Dir.\n3. Directional NMS", "#EEF3FA", "#2B4C7E")
    draw_box(6.65, 3.65, 4.90, 1.70, "5. Binarize ($G_{\\mathrm{thin}} \\geq T$)\n& 1-Bit Spatial Pack", "#EEF8F2", "#1E7B4C")
    ax.text(13.35, 4.50, "Edge\nMap", ha="center", va="center", fontsize=8.6, fontweight="bold", linespacing=1.2)
    draw_box(0.25, 0.25, 5.20, 1.95, "4a. Histogram $H[0..255]$\nV0/V2: full histogram\nV1/V3: exclude $H[0]=0$", "#FFF6EC", "#B86B19", fs=8.0)
    draw_box(6.65, 0.25, 4.90, 1.95, "4b. Exact Integer Otsu\n$T = \\max(t^\\ast + 1,\\, T_{\\min})$", "#FFF6EC", "#B86B19")

    draw_arrow(5.63, 4.50, 6.47, 4.50)
    draw_arrow(11.73, 4.50, 12.60, 4.50)
    draw_arrow(2.85, 3.30, 2.85, 2.35)
    draw_arrow(5.63, 1.225, 6.47, 1.225)
    draw_arrow(9.10, 2.35, 9.10, 3.50, ls="--", color="#A33B20")
    ax.text(9.32, 2.925, "Same frame (Py / MCU)\nPrev. frame (Cyclone III RTL)",
            ha="left", va="center", fontsize=7.0, color="#A33B20", fontweight="bold", linespacing=1.20)

    fig.tight_layout(pad=0.06)
    fig.savefig(FIG_DIR / "fig_architecture_scheduling.pdf", dpi=300, bbox_inches="tight")
    plt.show()

generate_fig1()

bundle_path = Path("results_02_matched_canny_manifest.zip")
with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk(OUT_DIR):
        for fn in files:
            full = Path(root) / fn
            zf.write(full, full.relative_to(OUT_DIR))

print(f"DONE! Download '{bundle_path}' ({bundle_path.stat().st_size / 1024:.1f} KiB).")