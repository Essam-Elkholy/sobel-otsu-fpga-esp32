# -*- coding: utf-8 -*-
"""01_main_benchmark_and_ablation.ipynb
# Main Medical Benchmark, Zero-Bin Ablation & Hardware Vector Suite
**Paper:** *Zero-Bin Dominance in Thinned Sobel--Otsu Edge Detection: A Low-Bit Medical Benchmark and a Unified Multi-Platform Integer Implementation*

### Implementation & Verification Highlights
1. **Complete 4-Curve Corruption Sweep (`ResNet-18` & `SmallCNN`):** Trains `ResNet-18` on `V0` for the 3 expanded-corruption datasets (`PneumoniaMNIST`, `PathMNIST`, `BloodMNIST`) and exports BOTH `fig_corruption_sweep.pdf` (`ResNet-18`) and `fig_corruption_sweep_smallcnn.pdf` (`SmallCNN`).
2. **Exact RGB/Grayscale Visualization:** Strictly checks `ndim == 3 and shape[2] == 3` for RGB; otherwise squeezes to 2D with `cmap="gray", vmin=0, vmax=255`.
3. **Exact Compression Savings Calculation:** Computes percentage savings from exact unrounded byte counts before rounding table cells.
4. **Zero-dependency IEEE LaTeX exporter:** Replaces `DataFrame.to_latex()` (which fails if `jinja2` is missing) with a clean `booktabs` LaTeX generator with proper escaping (`%`, `_`, `&`, `#`).
5. **Full Binary Recall Statistics:** Records `Spec_Mean ± Spec_Std` and `Sens_Mean ± Sens_Std` for both imbalanced binary datasets (`PneumoniaMNIST`, `BreastMNIST`).
6. **Complete Cyclone III ModelSim Vectors:** Exports `in_{case}.hex`, `gold_edge_{case}.hex` (`sw_mode=1`), and `gold_thinned_{case}.hex` (`sw_mode=0`) with the exact 6-pixel zero border and `0xFF` reserved for UART SOF.

### Complete Experiment Suite
1. **Unified 5-Stage Integer Core + Unit Tests** ($D_{45}/D_{135}$ geometry, RTL bit-width bounds, 64-bit-limb 128-bit ESP32 emulation, Table II ablation).
2. **Exact MedMNIST v2 Split Manifest** (`table_dataset_splits.csv/.tex`).
3. **Real-Image Zero-Bin Dominance Proof** (`table_zero_bin_statistics.csv/.tex` + `fig_real_histogram_evidence.pdf`) + NMS tie-policy audit.
4. **Two-Stage Compression Audit** (`table_compression_audit.csv/.tex`): Aggregate-stream vs. independent per-image (+8 B header) `zlib-6` + CPU encode/decode latency.
5. **Validation-Split Threshold Floor Sweep** ($T_{\min} \in \{0, 5, 10, 15, 20, 30\}$, `table_floor_sensitivity.csv/.tex` + `fig_floor_sensitivity.pdf`).
6. **Multi-Seed CNN Benchmark (Mean $\pm$ Std) & 9-Regime Corruption Matrix** (`SmallCNN`, `MobileNetV3-Small`, `ResNet-18`).
7. **Batch-1 & Batch-64 Latency Breakdown** (CPU preproc vs. H2D transfer vs. GPU forward pass with `torch.cuda.synchronize()`).
8. **All Publication-Grade IEEE Figures** (zero legend overlap, enlarged confusion matrices, non-truncated class labels).
9. **Hardware Parity Suite & Results Zip Archive Export** (`results_01_main_benchmark.zip`).
"""

!pip -q install medmnist opencv-python-headless scikit-learn matplotlib pandas tqdm

import os
import sys
import time
import json
import zlib
import math
import zipfile
import random
import platform
import warnings
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.models as tv_models
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import medmnist
from medmnist import INFO

warnings.filterwarnings("ignore")

# Portable display helper (works in Colab/Jupyter AND standalone Python)
try:
    display
except NameError:
    display = print

# ==============================================================================
# GLOBAL CONFIGURATION
# ==============================================================================
# FAST_MODE = False -> Full 3-seed sweep across all 5 datasets, 3 backbones, 7 pipelines (~65-80 min on T4).
# FAST_MODE = True  -> 3 seeds on core pipelines (Raw, V0, V3), 1 seed on Fixed Sobel/Canny/V1/V2 (~25-30 min on T4).
FAST_MODE = False
SEEDS = [42, 123, 456]     # Expand to [42, 123, 456, 789, 1024] for 5-seed journal runs
EPOCHS = 15
LR = 1e-3
BATCH_SIZE = 64
IMG_SIZE = 64
TRAIN_CAP = 3600
VAL_CAP = 700
TEST_CAP = 700
DEFAULT_FLOOR = 10
DATASETS = ["pathmnist", "pneumoniamnist", "bloodmnist", "breastmnist", "dermamnist"]
DATASET_LABELS = {
    "pathmnist": "PathMNIST",
    "pneumoniamnist": "PneumoniaMNIST",
    "bloodmnist": "BloodMNIST",
    "breastmnist": "BreastMNIST",
    "dermamnist": "DermaMNIST",
}
PIPELINES_ALL = ["Raw", "Fixed Sobel", "OpenCV Canny", "V0", "V1", "V2", "V3"]

OUT_DIR = Path("results_01_main_benchmark")
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
HW_DIR  = OUT_DIR / "hw_vectors"
for d in (OUT_DIR, FIG_DIR, TAB_DIR, HW_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# IEEE publication Matplotlib styling
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def latex_escape(val) -> str:
    if pd.isna(val):
        return "--"
    s = str(val)
    for old, new in [("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#")]:
        s = s.replace(old, new)
    return s

def df_to_ieee_latex(df: pd.DataFrame, caption: str, label: str, wide: bool = True) -> str:
    """Zero-dependency IEEEtran booktabs LaTeX table generator (no jinja2 needed)."""
    env = "table*" if wide else "table"
    align = "l" * min(2, len(df.columns)) + "r" * max(0, len(df.columns) - 2)
    lines = [
        f"\\begin{{{env}}}[!t]",
        "\\centering",
        "\\scriptsize",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(latex_escape(c) for c in df.columns) + " \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(latex_escape(row[c]) for c in df.columns) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        f"\\end{{{env}}}",
    ]
    return "\n".join(lines) + "\n"

manifest = {
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "medmnist": medmnist.__version__,
    "opencv": cv2.__version__,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "device": str(DEVICE),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "fast_mode": FAST_MODE,
    "seeds": SEEDS,
    "epochs": EPOCHS,
    "lr": LR,
    "batch_size": BATCH_SIZE,
    "img_size": IMG_SIZE,
    "caps": {"train": TRAIN_CAP, "val": VAL_CAP, "test": TEST_CAP},
    "rgb_to_gray": "cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) [BT.601 integer luminance]",
    "primary_corruption": "0.5x uint8 floor scaling followed by 5% total salt-and-pepper (2.5% salt=255, 2.5% pepper=0), channel-shared mask seeded by sample index",
    "floor_Tmin": DEFAULT_FLOOR,
}
with open(OUT_DIR / "environment_manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)

print("Environment Manifest:")
print(json.dumps(manifest, indent=2))

"""## 1. Unified 5-Stage Integer Core & Mathematical Unit Tests
Verifies:
1. $y$-downward Sobel + $5/12$ direction quantization + $D_{45}/D_{135}$ gradient-normal NMS neighbor lookup.
2. Exact cross-multiplication ($D^2 B^* > D^{*2} B$) matched bit-for-bit against portable unsigned 128-bit emulation (two 64-bit limbs using 32-bit partial products, identical to the 32-bit Xtensa ESP32-CAM firmware).
3. Exact bit-width overflow bounds for QQVGA ($160\times 120$) and QVGA ($320\times 240$) RTL datapaths.
4. Table II four-way synthetic ablation (V0--V3).

"""

# ------------------------------------------------------------------------------
# RGB-to-Grayscale & Deterministic Corruption
# ------------------------------------------------------------------------------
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
    """
    Deterministic degradation applied BEFORE RGB-to-grayscale conversion:
      1. Contrast scaling: floor(img * dim_scale) clipped to uint8.
      2. Optional Gaussian blur (ksize x ksize).
      3. Optional zero-mean Gaussian noise (sigma).
      4. Salt-and-pepper noise: sp_density = TOTAL corrupted pixel fraction
         (sp_density/2 salt=255, sp_density/2 pepper=0), applied identically across RGB channels.
    """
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

# ------------------------------------------------------------------------------
# Stage 1: Exact 3x3 Median (Edge-Replicate Border)
# ------------------------------------------------------------------------------
def median_3x3_edge_replicate(gray: np.ndarray) -> np.ndarray:
    p = np.pad(gray, ((1, 1), (1, 1)), mode="edge")
    stack = np.stack([
        p[0:-2, 0:-2], p[0:-2, 1:-1], p[0:-2, 2:],
        p[1:-1, 0:-2], p[1:-1, 1:-1], p[1:-1, 2:],
        p[2:,   0:-2], p[2:,   1:-1], p[2:,   2:],
    ], axis=0)
    return np.partition(stack, 4, axis=0)[4].astype(np.uint8)

# ------------------------------------------------------------------------------
# Stage 2: L1 Sobel + 5/12 Direction Quantization (x right, y downward)
# ------------------------------------------------------------------------------
def sobel_l1_5_12(med: np.ndarray) -> tuple:
    p = np.pad(med, ((1, 1), (1, 1)), mode="edge").astype(np.int32)
    p0, p1, p2 = p[0:-2, 0:-2], p[0:-2, 1:-1], p[0:-2, 2:]
    p3, p4, p5 = p[1:-1, 0:-2], p[1:-1, 1:-1], p[1:-1, 2:]
    p6, p7, p8 = p[2:,   0:-2], p[2:,   1:-1], p[2:,   2:]

    gx = (p2 + 2 * p5 + p8) - (p0 + 2 * p3 + p6)
    gy = (p0 + 2 * p1 + p2) - (p6 + 2 * p7 + p8)
    ax, ay = np.abs(gx), np.abs(gy)
    mag = np.minimum(255, (ax + ay) >> 1).astype(np.uint8)

    is_h   = (12 * ay) <= (5 * ax)
    is_v   = (~is_h) & ((12 * ax) <= (5 * ay))
    is_d45 = (~is_h) & (~is_v) & ((gx * gy) >= 0)

    direction = np.full(mag.shape, 3, dtype=np.uint8)  # D135
    direction[is_h]   = 0
    direction[is_v]   = 1
    direction[is_d45] = 2
    return mag, direction, gx, gy

# ------------------------------------------------------------------------------
# Stage 3: Directional NMS (Zero-Padded Border, Explicit Tie Policy)
# ------------------------------------------------------------------------------
def directional_nms(mag: np.ndarray, direction: np.ndarray, tie_policy: str = "ge_both") -> np.ndarray:
    p = np.pad(mag, ((1, 1), (1, 1)), mode="constant", constant_values=0)
    c  = p[1:-1, 1:-1]
    n_l,  n_r  = p[1:-1, 0:-2], p[1:-1, 2:]
    n_t,  n_b  = p[0:-2, 1:-1], p[2:,   1:-1]
    n_tr, n_bl = p[0:-2, 2:],   p[2:,   0:-2]
    n_tl, n_br = p[0:-2, 0:-2], p[2:,   2:]

    n1 = np.where(direction == 0, n_l,
         np.where(direction == 1, n_t,
         np.where(direction == 2, n_tr, n_tl)))
    n2 = np.where(direction == 0, n_r,
         np.where(direction == 1, n_b,
         np.where(direction == 2, n_bl, n_br)))

    if tie_policy == "ge_both":
        keep = (c >= n1) & (c >= n2)
    elif tie_policy == "gt_one_ge_one":
        keep = (c > n1) & (c >= n2)
    else:
        raise ValueError(f"Unknown tie_policy: {tie_policy}")
    return np.where(keep, c, 0).astype(np.uint8)

# ------------------------------------------------------------------------------
# Portable Unsigned 128-bit Emulation (Two 64-bit Limbs — matches ESP32-CAM)
# ------------------------------------------------------------------------------
MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1

def mul_u64_to_u128(a: int, b: int) -> tuple:
    """Exact uint64 * uint64 -> (hi64, lo64) via 32-bit partial products (no __uint128_t)."""
    a_lo, a_hi = a & MASK32, (a >> 32) & MASK32
    b_lo, b_hi = b & MASK32, (b >> 32) & MASK32
    p0 = a_lo * b_lo
    p1 = a_lo * b_hi
    p2 = a_hi * b_lo
    p3 = a_hi * b_hi
    mid = (p0 >> 32) + (p1 & MASK32) + (p2 & MASK32)
    lo = ((mid & MASK32) << 32) | (p0 & MASK32)
    hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32)
    return (hi & MASK64, lo & MASK64)

def mul_u128_by_u64_to_u192(a_hi: int, a_lo: int, b: int) -> tuple:
    """Exact (hi64, lo64) * uint64 -> (top64, mid64, bot64) for exact QQVGA/QVGA cross-multiplication."""
    h1, l1 = mul_u64_to_u128(a_lo, b)
    h2, l2 = mul_u64_to_u128(a_hi, b)
    mid_sum = h1 + l2
    carry = mid_sum >> 64
    return (h2 + carry, mid_sum & MASK64, l1)

# ------------------------------------------------------------------------------
# Stage 4: Exact Integer Otsu (V0-V3) via Exact Cross-Multiplication
# ------------------------------------------------------------------------------
def exact_integer_otsu_from_hist(
    hist: np.ndarray,
    exclude_zero: bool = True,
    min_floor: int = 10,
    empty_fallback_t_star: int = None,
    use_u64_emulation: bool = False,
) -> tuple:
    h = np.asarray(hist, dtype=np.int64).copy()
    if exclude_zero:
        h[0] = 0
        t_start = 1
    else:
        t_start = 0

    ns = int(h.sum())
    if ns == 0:
        if empty_fallback_t_star is not None:
            return max(int(empty_fallback_t_star) + 1, int(min_floor)), int(empty_fallback_t_star), False
        return max(1, int(min_floor)), 0, False

    st = int(sum(k * int(h[k]) for k in range(t_start, 256)))

    w0 = 0
    s0 = 0
    has_best = False
    best_t = 0
    best_d2 = 0
    best_d2_hl = (0, 0)
    best_b = 1

    for t in range(t_start, 255):
        cnt = int(h[t])
        w0 += cnt
        s0 += t * cnt
        w1 = ns - w0
        if w0 == 0 or w1 == 0:
            continue
        d = abs(ns * s0 - w0 * st)
        b = w0 * w1

        if use_u64_emulation:
            d2_hl = mul_u64_to_u128(d, d)
            lhs = mul_u128_by_u64_to_u192(d2_hl[0], d2_hl[1], best_b)
            rhs = mul_u128_by_u64_to_u192(best_d2_hl[0], best_d2_hl[1], b)
            if (not has_best) or (lhs > rhs):
                has_best = True
                best_t = t
                best_d2_hl = d2_hl
                best_b = b
        else:
            d2 = d * d
            if (not has_best) or (d2 * best_b > best_d2 * b):
                has_best = True
                best_t = t
                best_d2 = d2
                best_b = b

    if not has_best:
        if empty_fallback_t_star is not None:
            return max(int(empty_fallback_t_star) + 1, int(min_floor)), int(empty_fallback_t_star), False
        return max(1, int(min_floor)), 0, False

    return max(best_t + 1, int(min_floor)), best_t, True

# ------------------------------------------------------------------------------
# Stage 5: Unified 5-Stage Pipeline + Baselines + 1-Bit Packing
# ------------------------------------------------------------------------------
def run_unified_pipeline(
    img: np.ndarray,
    variant: str = "V3",
    min_floor: int = None,
    tie_policy: str = "ge_both",
    rtl_zero_border_6px: bool = False,
) -> dict:
    gray = to_gray_uint8(img)
    med = median_3x3_edge_replicate(gray)
    mag, direction, gx, gy = sobel_l1_5_12(med)
    thinned = directional_nms(mag, direction, tie_policy=tie_policy)

    if rtl_zero_border_6px:
        shifted = np.zeros_like(thinned)
        shifted[6:, 6:] = thinned[3:-3, 3:-3]
        thinned_eval = shifted
    else:
        thinned_eval = thinned

    hist = np.bincount(thinned_eval.ravel(), minlength=256)
    variant = variant.upper()
    if variant == "V0":
        excl, flr = False, 0
    elif variant == "V1":
        excl, flr = True, 0
    elif variant == "V2":
        excl, flr = False, (DEFAULT_FLOOR if min_floor is None else min_floor)
    elif variant == "V3":
        excl, flr = True, (DEFAULT_FLOOR if min_floor is None else min_floor)
    else:
        raise ValueError(f"Unknown variant: {variant}")

    T, t_star, has_split = exact_integer_otsu_from_hist(hist, exclude_zero=excl, min_floor=flr)
    binary = (thinned_eval >= T).astype(np.uint8) * 255
    return {
        "gray": gray, "med": med, "mag": mag, "dir": direction,
        "thinned": thinned_eval, "hist": hist,
        "T": int(T), "t_star": int(t_star), "has_split": bool(has_split), "binary": binary,
    }

def run_baseline_pipeline(img: np.ndarray, pipeline: str) -> np.ndarray:
    """
    Baselines:
      - Fixed Sobel: 3x3 median + L1 Sobel + 5/12 directional NMS + fixed cutoff T=40 (no Otsu).
      - OpenCV Canny: Grayscale -> cv2.Canny(50, 150, apertureSize=3, L2gradient=False) (no pre-median).
      - V0..V3: Unified 5-stage integer pipeline.
    """
    if pipeline in ("V0", "V1", "V2", "V3"):
        return run_unified_pipeline(img, variant=pipeline)["binary"]
    gray = to_gray_uint8(img)
    if pipeline == "Fixed Sobel":
        med = median_3x3_edge_replicate(gray)
        mag, direction, _, _ = sobel_l1_5_12(med)
        thinned = directional_nms(mag, direction, tie_policy="ge_both")
        return (thinned >= 40).astype(np.uint8) * 255
    if pipeline == "OpenCV Canny":
        return cv2.Canny(gray, 50, 150, apertureSize=3, L2gradient=False)
    raise ValueError(f"Unknown pipeline: {pipeline}")

def pack_binary_1bit(binary_255: np.ndarray, bitorder: str = "little") -> bytes:
    """Packs HxW binary map (0/255) into ceil(H*W/8) bytes (LSB-first matches ESP32-CAM)."""
    bits = (binary_255.ravel() > 0).astype(np.uint8)
    return np.packbits(bits, bitorder=bitorder).tobytes()

# ------------------------------------------------------------------------------
# RUN ALL MATHEMATICAL & HARDWARE UNIT TESTS
# ------------------------------------------------------------------------------
def run_all_unit_tests():
    # 1. Verify D45 and D135 diagonal geometry (y downward)
    yy, xx = np.mgrid[0:15, 0:15]
    img_d45 = np.where((xx - yy) >= 0, 200, 20).astype(np.uint8)
    mag, d, _, _ = sobel_l1_5_12(img_d45)
    assert d[7, 7] == 2 and directional_nms(mag, d, "ge_both")[7, 7] > 0

    img_d135 = np.where((xx + yy) >= 14, 200, 20).astype(np.uint8)
    mag2, d2, _, _ = sobel_l1_5_12(img_d135)
    assert d2[7, 7] == 3 and directional_nms(mag2, d2, "ge_both")[7, 7] > 0

    # 2. Verify RTL bit-width bounds (QQVGA 160x120 and QVGA 320x240)
    for name, (w, h) in [("QQVGA 160x120", (160, 120)), ("QVGA 320x240", (320, 240))]:
        n_max = w * h
        st_max = 255 * n_max
        d_tight = (255 * n_max * n_max) // 4
        b_max = (n_max // 2) * (n_max - n_max // 2)
        d2_max = d_tight * d_tight
        cross_max = d2_max * b_max
        print(
            f"[Bit-Width {name}] N:{n_max.bit_length()}b<=19b, S_T:{st_max.bit_length()}b<=27b, "
            f"W0*S_T:{(n_max*st_max).bit_length()}b<=46b, B:{b_max.bit_length()}b<=36b, "
            f"D^2:{d2_max.bit_length()}b<=88b, D^2*B:{cross_max.bit_length()}b<=124b"
        )
        assert n_max.bit_length() <= 19 and st_max.bit_length() <= 27
        assert (n_max * st_max).bit_length() <= 46 and b_max.bit_length() <= 36
        assert d2_max.bit_length() <= 88 and cross_max.bit_length() <= 124

    # 3. Verify 4-way synthetic ablation AND 64-bit limb 128-bit ESP32 emulation parity
    synth_cases = {
        "Blank":               {0: 4096},
        "Weak only":           {0: 4096 - 64, 1: 32, 3: 32},
        "Sparse mixed":        {0: 4096 - 416, 4: 320, 16: 96},
        "Two positive levels": {0: 4000, 14: 64, 25: 32},
    }
    expected = {
        "Blank":               {"V0": (1, 0),  "V1": (1, 0),   "V2": (10, 0),  "V3": (10, 0)},
        "Weak only":           {"V0": (2, 32), "V1": (2, 32),  "V2": (10, 0),  "V3": (10, 0)},
        "Sparse mixed":        {"V0": (5, 96), "V1": (5, 96),  "V2": (10, 96), "V3": (10, 96)},
        "Two positive levels": {"V0": (1, 96), "V1": (15, 32), "V2": (10, 96), "V3": (15, 32)},
    }
    for cname, bins in synth_cases.items():
        hist = np.zeros(256, dtype=np.int64)
        for k, v in bins.items():
            hist[k] = v
        for var, (excl, flr) in [("V0", (False, 0)), ("V1", (True, 0)), ("V2", (False, 10)), ("V3", (True, 10))]:
            T1, t1, _ = exact_integer_otsu_from_hist(hist, exclude_zero=excl, min_floor=flr, use_u64_emulation=False)
            T2, t2, _ = exact_integer_otsu_from_hist(hist, exclude_zero=excl, min_floor=flr, use_u64_emulation=True)
            assert (T1, t1) == (T2, t2), "ESP32 limb emulation diverged from exact Python integer!"
            surv = int(hist[T1:].sum())
            assert (T1, surv) == expected[cname][var], f"Mismatch on {cname}/{var}"

    # 4. Random stress test of 64-bit limb emulation on 50 random QQVGA histograms
    rng = np.random.default_rng(7)
    for _ in range(50):
        rh = rng.integers(0, 150, size=256, dtype=np.int64)
        rh[0] = 15000
        assert exact_integer_otsu_from_hist(rh, True, 10, use_u64_emulation=False) == exact_integer_otsu_from_hist(rh, True, 10, use_u64_emulation=True)

    print("ALL UNIT TESTS PASSED: D45/D135 geometry, RTL bit widths, 128-bit ESP32 limb emulation, and Table II ablation.")

run_all_unit_tests()

"""## 2. MedMNIST v2 Data Loader & Exact Split Manifest
Exports `table_dataset_splits.csv` and `table_dataset_splits.tex` detailing original vs. capped train/val/test counts and class ranges.

"""

def stratified_cap(imgs: np.ndarray, labels: np.ndarray, cap: int, seed: int = 42):
    labels_1d = labels.reshape(-1).astype(np.int64)
    n = len(labels_1d)
    if cap is None or n <= cap:
        return imgs, labels_1d, False
    rng = np.random.default_rng(seed)
    classes = np.unique(labels_1d)
    per_class = cap // len(classes)
    chosen = [rng.choice(np.where(labels_1d == c)[0], size=min(int((labels_1d == c).sum()), per_class), replace=False) for c in classes]
    chosen = np.concatenate(chosen)
    if len(chosen) < cap:
        rem = np.setdiff1d(np.arange(n), chosen)
        chosen = np.concatenate([chosen, rng.choice(rem, size=min(cap - len(chosen), len(rem)), replace=False)])
    chosen = np.sort(chosen)
    return imgs[chosen], labels_1d[chosen], True

DATA_CACHE = {}
split_rows = []

for ds_key in DATASETS:
    info = INFO[ds_key]
    DataClass = getattr(medmnist, info["python_class"])
    tr_raw = DataClass(split="train", download=True, size=IMG_SIZE)
    va_raw = DataClass(split="val",   download=True, size=IMG_SIZE)
    te_raw = DataClass(split="test",  download=True, size=IMG_SIZE)

    tr_x, tr_y, _ = stratified_cap(tr_raw.imgs, tr_raw.labels, TRAIN_CAP, seed=42)
    va_x, va_y, _ = stratified_cap(va_raw.imgs, va_raw.labels, VAL_CAP,   seed=42)
    te_x, te_y, te_capped = stratified_cap(te_raw.imgs, te_raw.labels, TEST_CAP, seed=42)

    n_channels = 3 if (tr_x.ndim == 4 and tr_x.shape[-1] == 3) else 1
    DATA_CACHE[ds_key] = {
        "name": DATASET_LABELS[ds_key],
        "n_classes": len(info["label"]),
        "n_channels": n_channels,
        "class_names": info["label"],
        "train": (tr_x, tr_y),
        "val":   (va_x, va_y),
        "test":  (te_x, te_y),
    }
    split_rows.append({
        "Dataset": DATASET_LABELS[ds_key],
        "Modality": "RGB (3-ch)" if n_channels == 3 else "Gray (1-ch)",
        "Classes": len(info["label"]),
        "Orig Train/Val/Test": f"{len(tr_raw.imgs):,} / {len(va_raw.imgs):,} / {len(te_raw.imgs):,}",
        "Used Train/Val/Test": f"{len(tr_x):,} / {len(va_x):,} / {len(te_x):,}",
        "Official Test": "Capped" if te_capped else "Full",
        "Test Class Min/Max": f"{min(Counter(te_y).values())} / {max(Counter(te_y).values())}",
    })

df_splits = pd.DataFrame(split_rows)
df_splits.to_csv(TAB_DIR / "table_dataset_splits.csv", index=False)
with open(TAB_DIR / "table_dataset_splits.tex", "w") as f:
    f.write(df_to_ieee_latex(df_splits, "MedMNIST v2 Dataset Splits and Capping Manifest ($64\\times64$).", "tab:splits"))
display(df_splits)

"""## 3. Real-Image Zero-Bin Dominance Proof & NMS Tie-Policy Audit
Quantifies `%` zero-bin mass, `V0 t*=0` collapse frequency, mean thresholds, edge densities, and NMS tie-policy differences across all 5 MedMNIST datasets, and generates **`fig_real_histogram_evidence.pdf`**.

"""

zb_rows = []
for ds_key in DATASETS:
    te_x, _ = DATA_CACHE[ds_key]["test"]
    for cond in ["Clean", "Degraded"]:
        zero_fracs, t0_collapse, t_v0, t_v3, dens_v0, dens_v3, tie_diff = [], [], [], [], [], [], []
        for idx, img in enumerate(te_x):
            x = img if cond == "Clean" else degrade_image(img, idx, dim_scale=0.5, sp_density=0.05)
            r0 = run_unified_pipeline(x, variant="V0", tie_policy="ge_both")
            r3 = run_unified_pipeline(x, variant="V3", tie_policy="ge_both")
            r3_strict = run_unified_pipeline(x, variant="V3", tie_policy="gt_one_ge_one")

            h = r0["hist"]
            zero_fracs.append(100.0 * h[0] / h.sum())
            t0_collapse.append(1.0 if r0["t_star"] == 0 else 0.0)
            t_v0.append(r0["T"])
            t_v3.append(r3["T"])
            dens_v0.append(100.0 * (r0["binary"] > 0).mean())
            dens_v3.append(100.0 * (r3["binary"] > 0).mean())
            tie_diff.append(100.0 * np.mean(r3["binary"] != r3_strict["binary"]))

        zb_rows.append({
            "Dataset": DATASET_LABELS[ds_key],
            "Condition": cond,
            "Zero-Bin (%)": round(float(np.mean(zero_fracs)), 2),
            "V0 t*=0 (%)": round(100.0 * float(np.mean(t0_collapse)), 2),
            "Mean T (V0)": round(float(np.mean(t_v0)), 1),
            "Mean T (V3)": round(float(np.mean(t_v3)), 1),
            "Edge Dens V0 (%)": round(float(np.mean(dens_v0)), 2),
            "Edge Dens V3 (%)": round(float(np.mean(dens_v3)), 2),
            "NMS Tie Diff (%)": round(float(np.mean(tie_diff)), 3),
        })

df_zb = pd.DataFrame(zb_rows)
df_zb.to_csv(TAB_DIR / "table_zero_bin_statistics.csv", index=False)
with open(TAB_DIR / "table_zero_bin_statistics.tex", "w") as f:
    f.write(df_to_ieee_latex(df_zb, "Real-Image Zero-Bin Dominance and NMS Tie-Policy Statistics on MedMNIST Test Splits.", "tab:zero_bin_stats"))
display(df_zb)

def plot_real_histogram_evidence():
    examples = [
        ("pneumoniamnist", 3, True, "PneumoniaMNIST #3 (0.5x + 5% S&P)"),
        ("bloodmnist",     5, True, "BloodMNIST #5 (0.5x + 5% S&P)"),
    ]
    fig, axes = plt.subplots(2, 6, figsize=(13.2, 4.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.5, 1, 1]})
    for row, (ds_key, idx, is_deg, row_title) in enumerate(examples):
        img = DATA_CACHE[ds_key]["test"][0][idx]
        x = degrade_image(img, idx, 0.5, 0.05) if is_deg else img
        r0 = run_unified_pipeline(x, variant="V0")
        r3 = run_unified_pipeline(x, variant="V3")

        ax0, ax1, ax2, ax3, ax4, ax5 = axes[row]
        ax0.imshow(r0["gray"], cmap="gray", vmin=0, vmax=255)
        ax0.set_title("Input Grayscale" if row == 0 else "")
        ax0.set_ylabel(row_title, fontsize=7.8, fontweight="bold")

        ax1.imshow(r0["mag"], cmap="gray", vmin=0, vmax=255)
        ax1.set_title("L1 Sobel Mag" if row == 0 else "")

        ax2.imshow(r0["thinned"], cmap="gray", vmin=0, vmax=255)
        ax2.set_title("Thinned (NMS)" if row == 0 else "")

        h = r0["hist"]
        z_pct = 100.0 * h[0] / h.sum()
        bins = np.arange(1, 256)
        ax3.bar(bins, h[1:], width=1.2, color="#4C72B0", alpha=0.85, label="Nonzero H[1..255]")
        ax3.axvline(r0["T"], color="#DD8452", ls="--", lw=1.6, label=f"V0 T={r0['T']}")
        ax3.axvline(r3["T"], color="#2CA02C", ls="-",  lw=1.8, label=f"V3 T={r3['T']}")
        nz_idx = np.where(h[1:] > 0)[0]
        xmax = int(nz_idx.max() + 15) if len(nz_idx) else 100
        ax3.set_xlim(0, min(180, xmax))
        ax3.set_xlabel("Thinned Gradient Magnitude k" if row == 1 else "")
        ax3.set_ylabel("Count")
        ax3.set_title(f"Histogram (H[0]={z_pct:.1f}%)" if row == 0 else f"H[0]={z_pct:.1f}% excluded in V3")
        ax3.legend(loc="upper right", fontsize=7, frameon=True)
        ax3.grid(alpha=0.25, ls=":")

        ax4.imshow(r0["binary"], cmap="gray", vmin=0, vmax=255)
        ax4.set_title(f"V0 Output (T={r0['T']})")

        ax5.imshow(r3["binary"], cmap="gray", vmin=0, vmax=255)
        ax5.set_title(f"V3 Output (T={r3['T']})")

        for ax in (ax0, ax1, ax2, ax4, ax5):
            ax.set_xticks([]); ax.set_yticks([])

    fig.tight_layout(w_pad=0.8, h_pad=0.8)
    fig.savefig(FIG_DIR / "fig_real_histogram_evidence.pdf")
    plt.show()

plot_real_histogram_evidence()

"""## 4. Two-Stage Compression Audit (Aggregate Stream vs. Independent Per-Image)
Computes exact percentage savings from unrounded byte sizes before formatting, reports BOTH aggregate-stream and independent per-image (+8 B header) `zlib-6` compression, and benchmarks CPU encode/decode latency.

"""

comp_rows = []
for ds_key in DATASETS:
    tr_x, _ = DATA_CACHE[ds_key]["train"]
    n_imgs = len(tr_x)
    raw_bytes_list = [img.tobytes() for img in tr_x]
    raw_uncomp_kib = sum(len(b) for b in raw_bytes_list) / 1024.0
    raw_agg_zlib_kib = len(zlib.compress(b"".join(raw_bytes_list), level=6)) / 1024.0
    raw_per_img_zlib_kib = sum(len(zlib.compress(b, level=6)) for b in raw_bytes_list) / 1024.0

    v0_agg_exact, v0_per_exact = None, None
    ds_temp = []

    for pipe in PIPELINES_ALL:
        if pipe == "Raw":
            blobs = raw_bytes_list
            packed_kib = raw_uncomp_kib
            agg_zlib_kib = raw_agg_zlib_kib
        else:
            blobs = [pack_binary_1bit(run_baseline_pipeline(img, pipe), bitorder="little") for img in tr_x]
            packed_kib = sum(len(b) for b in blobs) / 1024.0
            agg_zlib_kib = len(zlib.compress(b"".join(blobs), level=6)) / 1024.0

        t0 = time.perf_counter()
        c_blobs = [zlib.compress(b, level=6) for b in blobs]
        t_comp_ms = 1000.0 * (time.perf_counter() - t0) / n_imgs
        t0 = time.perf_counter()
        for cb in c_blobs:
            _ = zlib.decompress(cb)
        t_decomp_ms = 1000.0 * (time.perf_counter() - t0) / n_imgs

        per_img_zlib_kib = sum(len(cb) for cb in c_blobs) / 1024.0
        if pipe == "V0":
            v0_agg_exact, v0_per_exact = agg_zlib_kib, per_img_zlib_kib

        ds_temp.append({
            "Dataset": DATASET_LABELS[ds_key],
            "N": n_imgs,
            "Pipeline": pipe,
            "Orig Uncomp (KiB)": round(raw_uncomp_kib, 1),
            "Packed 1-Bit (KiB)": round(packed_kib, 1),
            "Agg zlib-6 (KiB)": round(agg_zlib_kib, 1),
            "Per-Img zlib-6 (KiB)": round(per_img_zlib_kib, 1),
            "Per-Img+8B Hdr (KiB)": round(per_img_zlib_kib + (8 * n_imgs) / 1024.0, 1),
            "Ratio vs Raw zlib (Agg)": round(raw_agg_zlib_kib / agg_zlib_kib, 2),
            "Ratio vs Raw zlib (Per-Img)": round(raw_per_img_zlib_kib / per_img_zlib_kib, 2),
            "Ratio vs Uncomp (Agg)": round(raw_uncomp_kib / agg_zlib_kib, 2),
            "Comp ms/img": round(t_comp_ms, 4),
            "Decomp ms/img": round(t_decomp_ms, 4),
            "_agg_exact": agg_zlib_kib,
            "_per_exact": per_img_zlib_kib,
        })

    for row in ds_temp:
        agg_ex = row.pop("_agg_exact")
        per_ex = row.pop("_per_exact")
        if row["Pipeline"] in ("V1", "V2", "V3") and v0_agg_exact:
            row["Savings vs V0 Agg (%)"] = round(100.0 * (1.0 - agg_ex / v0_agg_exact), 1)
            row["Savings vs V0 Per-Img (%)"] = round(100.0 * (1.0 - per_ex / v0_per_exact), 1)
        else:
            row["Savings vs V0 Agg (%)"] = np.nan
            row["Savings vs V0 Per-Img (%)"] = np.nan
    comp_rows.extend(ds_temp)

df_comp = pd.DataFrame(comp_rows)
df_comp.to_csv(TAB_DIR / "table_compression_audit.csv", index=False)
with open(TAB_DIR / "table_compression_audit.tex", "w") as f:
    f.write(df_to_ieee_latex(df_comp, "Two-Stage Compression Audit: Aggregate Stream vs. Independent Per-Image zlib-6.", "tab:compression_audit"))
display(df_comp)

"""## 5. CNN Backbones & Validation-Selected Multi-Seed Training Engine
Logs exact parameter counts for 1-channel vs. 3-channel inputs, protects BatchNorm against 1-sample final batches, and selects best checkpoints strictly on official validation splits.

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
    elif arch == "MobileNetV3-Small":
        m = tv_models.mobilenet_v3_small(weights=None)
        if in_ch != 3:
            old = m.features[0][0]
            m.features[0][0] = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
        return m
    elif arch == "ResNet-18":
        m = tv_models.resnet18(weights=None)
        if in_ch != 3:
            m.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        return m
    raise ValueError(f"Unknown arch: {arch}")

param_rows = [
    {"Backbone": arch, "Input Channels": in_ch, "Parameters (9-cls)": sum(p.numel() for p in build_model(arch, in_ch, 9).parameters())}
    for arch in ["SmallCNN", "MobileNetV3-Small", "ResNet-18"] for in_ch in [1, 3]
]
df_params = pd.DataFrame(param_rows)
df_params.to_csv(TAB_DIR / "table_model_params.csv", index=False)
display(df_params)

def preprocess_split(imgs: np.ndarray, pipeline: str, min_floor: int = None) -> np.ndarray:
    if pipeline == "Raw":
        arr = np.asarray(imgs, dtype=np.float32) / 255.0
        if arr.ndim == 3:
            return arr[:, None, :, :]
        return np.transpose(arr, (0, 3, 1, 2))
    if pipeline in ("V0", "V1", "V2", "V3") and min_floor is not None:
        outs = [run_unified_pipeline(im, variant=pipeline, min_floor=min_floor)["binary"] for im in imgs]
    else:
        outs = [run_baseline_pipeline(im, pipeline) for im in imgs]
    return (np.stack(outs, axis=0).astype(np.float32) / 255.0)[:, None, :, :]

class TensorArrayDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y.astype(np.int64))
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return self.x[i], self.y[i]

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
        "y_pred": y_pred,
    }
    if len(np.unique(y)) == 2:
        tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
        res.update({
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "spec": 100.0 * tn / max(1, tn + fp),
            "sens": 100.0 * tp / max(1, tp + fn),
        })
    return res

def train_and_select(arch: str, n_classes: int, x_tr, y_tr, x_va, y_va, seed: int = 42) -> nn.Module:
    set_seed(seed)
    model = build_model(arch, x_tr.shape[1], n_classes).to(DEVICE)
    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    weights = len(y_tr) / (n_classes * np.maximum(counts, 1.0))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=DEVICE))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    tr_loader = DataLoader(
        TensorArrayDataset(x_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True,
        drop_last=(len(y_tr) % BATCH_SIZE == 1)
    )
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

"""## 6. Threshold Floor Sensitivity Analysis ($T_{\min} \in \{0, 5, 10, 15, 20, 30\}$)
Runs strictly on official MedMNIST validation splits (zero test leakage) plus the synthetic Weak-only guardrail. Exports `table_floor_sensitivity.csv/.tex` and `fig_floor_sensitivity.pdf`.

"""

FLOOR_GRID = [0, 5, 10, 15, 20, 30]
floor_rows = []
weak_hist = np.zeros(256, dtype=np.int64)
weak_hist[0], weak_hist[1], weak_hist[3] = 4096 - 64, 32, 32

for flr in FLOOR_GRID:
    T_w, _, _ = exact_integer_otsu_from_hist(weak_hist, exclude_zero=True, min_floor=flr)
    weak_fp = int(weak_hist[T_w:].sum())

    for ds_key in ["pathmnist", "pneumoniamnist", "bloodmnist"]:
        tr_x, tr_y = DATA_CACHE[ds_key]["train"]
        va_x, va_y = DATA_CACHE[ds_key]["val"]
        va_deg_raw = np.stack([degrade_image(im, i, 0.5, 0.05) for i, im in enumerate(va_x)], axis=0)

        x_tr = preprocess_split(tr_x, "V3", min_floor=flr)
        x_va = preprocess_split(va_x, "V3", min_floor=flr)
        x_va_deg = preprocess_split(va_deg_raw, "V3", min_floor=flr)

        edge_dens = 100.0 * float(x_va_deg.mean())
        packed = b"".join(pack_binary_1bit((x_va_deg[i, 0] > 0).astype(np.uint8) * 255) for i in range(len(x_va_deg)))
        zlib_kib = len(zlib.compress(packed, level=6)) / 1024.0

        m = train_and_select("SmallCNN", DATA_CACHE[ds_key]["n_classes"], x_tr, tr_y, x_va, va_y, seed=42)
        m_clean = evaluate_model(m, x_va, va_y)
        m_deg   = evaluate_model(m, x_va_deg, va_y)

        floor_rows.append({
            "T_min": flr,
            "Weak-Only FP": weak_fp,
            "Dataset": DATASET_LABELS[ds_key],
            "Val Edge Dens (%)": round(edge_dens, 2),
            "Val Deg zlib-6 (KiB)": round(zlib_kib, 2),
            "Val Clean F1": round(m_clean["macro_f1"], 4),
            "Val Degr F1": round(m_deg["macro_f1"], 4),
        })

df_floor = pd.DataFrame(floor_rows)
df_floor.to_csv(TAB_DIR / "table_floor_sensitivity.csv", index=False)
with open(TAB_DIR / "table_floor_sensitivity.tex", "w") as f:
    f.write(df_to_ieee_latex(df_floor, "Validation-Split Sensitivity Analysis of Minimum Threshold Floor $T_{\\min}$.", "tab:floor_sens"))
display(df_floor)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
for ds_name in ["PathMNIST", "PneumoniaMNIST", "BloodMNIST"]:
    sub = df_floor[df_floor["Dataset"] == ds_name]
    ax1.plot(sub["T_min"], sub["Val Degr F1"], marker="o", lw=1.6, label=ds_name)
    ax2.plot(sub["T_min"], sub["Val Edge Dens (%)"], marker="s", lw=1.6, label=ds_name)

ax1.axvline(10, color="gray", ls="--", lw=1.1, label="$T_{\\min}=10$ (selected)")
ax2.axvline(10, color="gray", ls="--", lw=1.1)
ax1.set_xlabel("Minimum Threshold Floor $T_{\\min}$")
ax1.set_ylabel("Validation Degraded Macro-$F_1$")
ax1.set_title("(a) Downstream Validation Robustness")
ax1.grid(alpha=0.25, ls=":")
ax1.legend(fontsize=7.5)

ax2.set_xlabel("Minimum Threshold Floor $T_{\\min}$")
ax2.set_ylabel("Degraded Edge Pixel Density (%)")
ax2.set_title("(b) Edge Density vs. Floor")
ax2.grid(alpha=0.25, ls=":")

fig.tight_layout()
fig.savefig(FIG_DIR / "fig_floor_sensitivity.pdf")
plt.show()

"""## 7. Multi-Seed Benchmark (Mean $\pm$ Std) & Expanded 9-Regime Corruption Matrix
Trains across `SEEDS` with validation checkpointing, explicitly includes `ResNet-18` + `V0` on the 3 expanded-corruption datasets so `fig_corruption_sweep.pdf` has all 4 curves (`Raw`, `OpenCV Canny`, `V0`, `V3`) on BOTH `ResNet-18` and `SmallCNN`, and reports `Spec_Std` / `Sens_Std` for binary datasets.

"""

multi_seed_rows = []
pneumonia_cm_store = {}
corruption_rows = []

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

for ds_key in DATASETS:
    tr_x, tr_y = DATA_CACHE[ds_key]["train"]
    va_x, va_y = DATA_CACHE[ds_key]["val"]
    te_x, te_y = DATA_CACHE[ds_key]["test"]
    n_classes = DATA_CACHE[ds_key]["n_classes"]

    te_deg_raw = np.stack([degrade_image(im, i, 0.5, 0.05) for i, im in enumerate(te_x)], axis=0)
    do_expanded = ds_key in ("pneumoniamnist", "pathmnist", "bloodmnist")
    expanded_raw = {}
    if do_expanded:
        for cname, kw in CORRUPTION_SUITE.items():
            expanded_raw[cname] = te_x if cname == "Clean" else np.stack(
                [degrade_image(im, i, **kw) for i, im in enumerate(te_x)], axis=0
            )

    for pipe in PIPELINES_ALL:
        x_tr = preprocess_split(tr_x, pipe)
        x_va = preprocess_split(va_x, pipe)
        x_te = preprocess_split(te_x, pipe)
        x_te_deg = preprocess_split(te_deg_raw, pipe)

        if pipe in ("Raw", "Fixed Sobel", "OpenCV Canny", "V3"):
            archs = ["SmallCNN", "MobileNetV3-Small", "ResNet-18"]
        elif pipe == "V0" and do_expanded:
            archs = ["SmallCNN", "ResNet-18"]
        else:
            archs = ["SmallCNN"]

        for arch in archs:
            if pipe == "V0" and arch == "ResNet-18":
                run_seeds = [SEEDS[0]]
            else:
                run_seeds = SEEDS if (not FAST_MODE or pipe in ("Raw", "V0", "V3")) else [SEEDS[0]]

            for sd in run_seeds:
                model = train_and_select(arch, n_classes, x_tr, tr_y, x_va, va_y, seed=sd)
                mc = evaluate_model(model, x_te, te_y)
                md = evaluate_model(model, x_te_deg, te_y)

                multi_seed_rows.append({
                    "Dataset": DATASET_LABELS[ds_key], "Backbone": arch, "Pipeline": pipe, "Seed": sd,
                    "Clean_Acc": mc["acc"], "Clean_F1": mc["macro_f1"],
                    "Deg_Acc": md["acc"],   "Deg_F1": md["macro_f1"],
                    "Spec": md.get("spec", np.nan), "Sens": md.get("sens", np.nan),
                })

                if ds_key == "pneumoniamnist" and sd == SEEDS[0]:
                    if (arch == "SmallCNN") or (arch == "ResNet-18" and pipe == "V3"):
                        pneumonia_cm_store[f"{arch}: {pipe}"] = md

                if do_expanded and sd == SEEDS[0] and arch in ("SmallCNN", "ResNet-18") and pipe in ("Raw", "OpenCV Canny", "V0", "V3"):
                    for cname, raw_arr in expanded_raw.items():
                        xc = preprocess_split(raw_arr, pipe)
                        m_corr = evaluate_model(model, xc, te_y)
                        corruption_rows.append({
                            "Dataset": DATASET_LABELS[ds_key], "Backbone": arch, "Pipeline": pipe,
                            "Corruption": cname, "Acc": round(m_corr["acc"], 2), "Macro_F1": round(m_corr["macro_f1"], 4),
                        })
    print(f"Completed multi-seed & expanded corruption suite for {DATASET_LABELS[ds_key]}.")

df_raw_runs = pd.DataFrame(multi_seed_rows)
df_raw_runs.to_csv(TAB_DIR / "multiseed_raw_runs.csv", index=False)

df_summary = (
    df_raw_runs
    .groupby(["Dataset", "Backbone", "Pipeline"], as_index=False)
    .agg(
        Seeds=("Seed", "count"),
        Clean_Acc_Mean=("Clean_Acc", "mean"), Clean_Acc_Std=("Clean_Acc", "std"),
        Clean_F1_Mean=("Clean_F1", "mean"),   Clean_F1_Std=("Clean_F1", "std"),
        Deg_Acc_Mean=("Deg_Acc", "mean"),     Deg_Acc_Std=("Deg_Acc", "std"),
        Deg_F1_Mean=("Deg_F1", "mean"),       Deg_F1_Std=("Deg_F1", "std"),
        Spec_Mean=("Spec", "mean"),           Spec_Std=("Spec", "std"),
        Sens_Mean=("Sens", "mean"),           Sens_Std=("Sens", "std"),
    )
)
for col in ["Clean_Acc_Std", "Clean_F1_Std", "Deg_Acc_Std", "Deg_F1_Std", "Spec_Std", "Sens_Std"]:
    df_summary[col] = df_summary[col].fillna(0.0)
df_summary.to_csv(TAB_DIR / "table_multiseed_summary.csv", index=False)

fmt_rows = []
for _, r in df_summary.iterrows():
    fmt_rows.append({
        "Dataset": r["Dataset"], "Backbone": r["Backbone"], "Pipeline": r["Pipeline"],
        "Clean Acc": f"{r['Clean_Acc_Mean']:.1f} +/- {r['Clean_Acc_Std']:.1f}",
        "Clean F1":  f"{r['Clean_F1_Mean']:.3f} +/- {r['Clean_F1_Std']:.3f}",
        "Deg Acc":   f"{r['Deg_Acc_Mean']:.1f} +/- {r['Deg_Acc_Std']:.1f}",
        "Deg F1":    f"{r['Deg_F1_Mean']:.3f} +/- {r['Deg_F1_Std']:.3f}",
        "Spec/Sens": "--" if pd.isna(r["Spec_Mean"]) else f"{r['Spec_Mean']:.1f}/{r['Sens_Mean']:.1f}",
    })
with open(TAB_DIR / "table_multiseed_summary.tex", "w") as f:
    f.write(df_to_ieee_latex(pd.DataFrame(fmt_rows), "Multi-Seed MedMNIST Benchmark Summary (Mean $\\pm$ Std).", "tab:multiseed"))

df_corr = pd.DataFrame(corruption_rows)
df_corr.to_csv(TAB_DIR / "table_expanded_corruptions.csv", index=False)
display(df_summary.head(20))

"""## 8. Exact End-to-End vs. Forward-Pass Inference Latency Breakdown
Measures CPU preprocessing, H2D transfer, and GPU forward pass with explicit CUDA warm-up and `torch.cuda.synchronize()` at **Batch Size = 1** and **Batch Size = 64**.

"""

def benchmark_latency(n_warmup: int = 30, n_iters: int = 200):
    sample_rgb = DATA_CACHE["pathmnist"]["test"][0][0]
    lat_rows = []

    for _ in range(20):
        _ = run_unified_pipeline(sample_rgb, "V3")
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = run_unified_pipeline(sample_rgb, "V3")
    preproc_v3_ms = 1000.0 * (time.perf_counter() - t0) / n_iters

    for _ in range(20):
        _ = run_baseline_pipeline(sample_rgb, "OpenCV Canny")
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = run_baseline_pipeline(sample_rgb, "OpenCV Canny")
    preproc_canny_ms = 1000.0 * (time.perf_counter() - t0) / n_iters

    for arch in ["SmallCNN", "MobileNetV3-Small", "ResNet-18"]:
        for bs in [1, 64]:
            for mode, in_ch, pre_ms in [("Raw (3-ch)", 3, 0.0), ("V3 (1-ch)", 1, preproc_v3_ms), ("Canny (1-ch)", 1, preproc_canny_ms)]:
                model = build_model(arch, in_ch, 9).to(DEVICE).eval()
                cpu_tensor = torch.randn(bs, in_ch, IMG_SIZE, IMG_SIZE)
                gpu_tensor = cpu_tensor.to(DEVICE)

                with torch.no_grad():
                    for _ in range(n_warmup):
                        _ = model(gpu_tensor)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                t0 = time.perf_counter()
                with torch.no_grad():
                    for _ in range(n_iters):
                        _ = model(gpu_tensor)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                fwd_ms = 1000.0 * (time.perf_counter() - t0) / (n_iters * bs)

                t0 = time.perf_counter()
                with torch.no_grad():
                    for _ in range(n_iters):
                        gt = cpu_tensor.to(DEVICE, non_blocking=False)
                        _ = model(gt)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                h2d_fwd_ms = 1000.0 * (time.perf_counter() - t0) / (n_iters * bs)

                lat_rows.append({
                    "Backbone": arch, "Input": mode, "Batch": bs,
                    "CPU Preproc (ms/img)": round(pre_ms, 4),
                    "H2D Transfer (ms/img)": round(max(0.0, h2d_fwd_ms - fwd_ms), 4),
                    "GPU Forward (ms/img)": round(fwd_ms, 4),
                    "End-to-End (ms/img)": round(pre_ms + h2d_fwd_ms, 4),
                })

    df_lat = pd.DataFrame(lat_rows)
    df_lat.to_csv(TAB_DIR / "table_latency_breakdown.csv", index=False)
    with open(TAB_DIR / "table_latency_breakdown.tex", "w") as f:
        f.write(df_to_ieee_latex(df_lat, "Inference Latency Breakdown (CPU Preprocessing, H2D Transfer, and GPU Forward Pass).", "tab:latency"))
    return df_lat

df_latency = benchmark_latency()
display(df_latency)

"""## 9. Complete Publication-Grade IEEE Figure Regeneration
Generates all publication figures with vector PDF formatting:
1. `fig_synthetic_ablation.pdf`
2. `fig_ablation_v0_v3_bars.pdf`
3. `fig_pneumonia_confusion_matrices.pdf`
4. `fig_cnn_scaling_comparison.pdf`
5. `fig_size_vs_robustness_pareto.pdf` (legends placed cleanly outside data cloud)
6. `fig_corruption_sweep.pdf` (`ResNet-18`) & `fig_corruption_sweep_smallcnn.pdf` (`SmallCNN`) — all 4 curves populated
7. `fig_visual_{path,pneumonia,blood,breast,derma}mnist.pdf` (proper RGB vs. grayscale squeezing, non-truncated labels, sample IDs)

"""

def prep_for_imshow(im: np.ndarray):
    arr = np.asarray(im)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr, None, {}
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    return arr, "gray", {"vmin": 0, "vmax": 255}

# 1. Synthetic 4-Way Ablation (Fig. 2)
def plot_synthetic_ablation():
    cases = ["Blank", "Weak only", "Sparse mixed", "Two positive\nlevels"]
    T_vals = {"V0": [1, 2, 5, 1], "V1": [1, 2, 5, 15], "V2": [10, 10, 10, 10], "V3": [10, 10, 10, 15]}
    surv_vals = {"V0": [0, 32, 96, 96], "V1": [0, 32, 96, 32], "V2": [0, 0, 96, 96], "V3": [0, 0, 96, 32]}
    x = np.arange(len(cases))
    w = 0.19
    cols = {"V0": "#4C72B0", "V1": "#DD8452", "V2": "#55A868", "V3": "#C44E52"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.8))
    for i, var in enumerate(["V0", "V1", "V2", "V3"]):
        offset = (i - 1.5) * w
        ax1.bar(x + offset, T_vals[var], width=w, color=cols[var], edgecolor="k", lw=0.5, label=var)
        ax2.bar(x + offset, surv_vals[var], width=w, color=cols[var], edgecolor="k", lw=0.5, label=var)

    ax1.axhline(10, color="black", ls="--", lw=1.0, label="$T_{\min}=10$")
    ax1.set_xticks(x); ax1.set_xticklabels(cases, fontsize=7.5)
    ax1.set_ylabel("Selected Cutoff $T$")
    ax1.set_title("(a) Selected Threshold Cutoff $T$")
    ax1.grid(axis="y", alpha=0.25, ls=":")
    ax1.legend(ncol=2, fontsize=6.8, loc="upper left")

    ax2.set_xticks(x); ax2.set_xticklabels(cases, fontsize=7.5)
    ax2.set_ylabel("Surviving Edge Pixels (of 4,096)")
    ax2.set_title("(b) Surviving Edge Pixels")
    ax2.grid(axis="y", alpha=0.25, ls=":")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_synthetic_ablation.pdf")
    plt.show()

plot_synthetic_ablation()

# 2. Four-Way SmallCNN Ablation Bars (Fig. 3)
def plot_ablation_v0_v3_bars():
    ds_order = ["PathMNIST", "PneumoniaMNIST", "BloodMNIST", "BreastMNIST", "DermaMNIST"]
    variants = ["V0", "V1", "V2", "V3"]
    cols = {"V0": "#4C72B0", "V1": "#DD8452", "V2": "#55A868", "V3": "#C44E52"}
    x = np.arange(len(ds_order))
    w = 0.19

    sm = df_summary[(df_summary["Backbone"] == "SmallCNN") & (df_summary["Pipeline"].isin(variants))]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.0))

    for i, var in enumerate(variants):
        offset = (i - 1.5) * w
        f1s, f1_errs, sizes = [], [], []
        for ds in ds_order:
            r = sm[(sm["Dataset"] == ds) & (sm["Pipeline"] == var)].iloc[0]
            c = df_comp[(df_comp["Dataset"] == ds) & (df_comp["Pipeline"] == var)].iloc[0]
            f1s.append(r["Deg_F1_Mean"]); f1_errs.append(r["Deg_F1_Std"])
            sizes.append(c["Agg zlib-6 (KiB)"])
        ax1.bar(x + offset, f1s, yerr=f1_errs, capsize=2, width=w, color=cols[var], edgecolor="k", lw=0.5, label=var)
        ax2.bar(x + offset, sizes, width=w, color=cols[var], edgecolor="k", lw=0.5, label=var)

    short_ds = ["Path", "Pneum.", "Blood", "Breast", "Derma"]
    ax1.set_xticks(x); ax1.set_xticklabels(short_ds, fontsize=8)
    ax1.set_ylabel("Degraded Macro-$F_1$")
    ax1.set_ylim(0, 1.0)
    ax1.set_title("(a) Degraded-Test Macro-$F_1$ (SmallCNN)")
    ax1.grid(axis="y", alpha=0.25, ls=":")
    ax1.legend(ncol=4, fontsize=7.2, loc="upper right")

    ax2.set_xticks(x); ax2.set_xticklabels(short_ds, fontsize=8)
    ax2.set_ylabel("Aggregate zlib-6 Stream Size (KiB)")
    ax2.set_title("(b) Compressed Stream Size (Lower is Better)")
    ax2.grid(axis="y", alpha=0.25, ls=":")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ablation_v0_v3_bars.pdf")
    plt.show()

plot_ablation_v0_v3_bars()

# 3. Enlarged PneumoniaMNIST Confusion Matrices (Fig. 4)
def plot_pneumonia_cms():
    keys = [
        "SmallCNN: Raw", "SmallCNN: Fixed Sobel", "SmallCNN: OpenCV Canny", "SmallCNN: V0",
        "SmallCNN: V1",  "SmallCNN: V2",          "SmallCNN: V3",           "ResNet-18: V3",
    ]
    avail = [k for k in keys if k in pneumonia_cm_store]
    fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.2))
    for ax, k in zip(axes.ravel(), avail):
        m = pneumonia_cm_store[k]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        cm_pct = cm / np.maximum(1, cm.sum(axis=1, keepdims=True)) * 100.0
        ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
        labels = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                txt_col = "white" if cm_pct[i, j] > 55 else "black"
                ax.text(j, i, f"{labels[i][j]}={cm[i,j]}\n({cm_pct[i,j]:.1f}%)",
                        ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Pneum."], fontsize=8)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Pneum."], fontsize=8)
        ax.set_title(f"{k}\nAcc={m['acc']:.1f}% | Spec={m['spec']:.1f}% | Sens={m['sens']:.1f}%", fontsize=7.8)
    fig.suptitle("PneumoniaMNIST Degraded-Test Confusion Matrices (N=624: 234 Normal, 390 Pneumonia)", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_pneumonia_confusion_matrices.pdf")
    plt.show()

plot_pneumonia_cms()

# 4. CNN Capacity Scaling Comparison (Fig. 5)
def plot_cnn_scaling_comparison():
    ds_order = ["PathMNIST", "PneumoniaMNIST", "BloodMNIST", "BreastMNIST", "DermaMNIST"]
    archs = ["SmallCNN", "MobileNetV3-Small", "ResNet-18"]
    arch_short = ["Small", "MobV3", "Res18"]
    pipes = ["Raw", "Fixed Sobel", "OpenCV Canny", "V3"]
    p_cols = {"Raw": "#2f3e46", "Fixed Sobel": "#8d99ae", "OpenCV Canny": "#d95f02", "V3": "#1b9e77"}

    fig, axes = plt.subplots(2, 5, figsize=(12.5, 4.6), sharey=True)
    x = np.arange(len(archs))
    w = 0.19

    for col, ds in enumerate(ds_order):
        for row, (metric, std_m, ylabel) in enumerate([
            ("Clean_F1_Mean", "Clean_F1_Std", "Clean Macro-$F_1$"),
            ("Deg_F1_Mean",   "Deg_F1_Std",   "Degraded Macro-$F_1$"),
        ]):
            ax = axes[row, col]
            for i, p in enumerate(pipes):
                vals, errs = [], []
                for a in archs:
                    sub = df_summary[(df_summary["Dataset"] == ds) & (df_summary["Backbone"] == a) & (df_summary["Pipeline"] == p)]
                    vals.append(sub[metric].iloc[0] if len(sub) else 0.0)
                    errs.append(sub[std_m].iloc[0] if len(sub) else 0.0)
                ax.bar(x + (i - 1.5) * w, vals, yerr=errs, capsize=1.5, width=w, color=p_cols[p], edgecolor="k", lw=0.4, label=p if (row == 0 and col == 0) else "")
            if row == 0:
                ax.set_title(ds, fontsize=9, fontweight="bold")
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=8.5)
            ax.set_xticks(x); ax.set_xticklabels(arch_short, fontsize=7.5)
            ax.set_ylim(0, 1.05)
            ax.grid(axis="y", alpha=0.25, ls=":")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02), frameon=True, fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig_cnn_scaling_comparison.pdf")
    plt.show()

plot_cnn_scaling_comparison()

# 5. Pareto Frontier (Fig. 6)
def plot_pareto():
    res18 = df_summary[(df_summary["Backbone"] == "ResNet-18") & (df_summary["Pipeline"].isin(["Raw", "Fixed Sobel", "OpenCV Canny", "V3"]))]
    merged = res18.merge(df_comp[["Dataset", "Pipeline", "Ratio vs Raw zlib (Agg)"]], on=["Dataset", "Pipeline"], how="left")

    ds_colors = {"PathMNIST": "#1f77b4", "PneumoniaMNIST": "#ff7f0e", "BloodMNIST": "#d62728", "BreastMNIST": "#8c564b", "DermaMNIST": "#7f7f7f"}
    pipe_markers = {"Raw": "o", "Fixed Sobel": "s", "OpenCV Canny": "^", "V3": "*"}
    pipe_sizes   = {"Raw": 55,  "Fixed Sobel": 55,  "OpenCV Canny": 60,  "V3": 165}

    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    for _, r in merged.iterrows():
        ds, p = r["Dataset"], r["Pipeline"]
        ax.scatter(r["Ratio vs Raw zlib (Agg)"], r["Deg_F1_Mean"], color=ds_colors[ds], marker=pipe_markers[p],
                   s=pipe_sizes[p], edgecolors="black", linewidths=0.7, zorder=4 if p == "V3" else 3)

    offsets = {
        "PneumoniaMNIST": (-4, 8),
        "BloodMNIST":     (-60, 7),
        "BreastMNIST":    (6, -4),
        "PathMNIST":      (-56, -13),
        "DermaMNIST":     (-64, 8),
    }
    for _, r in merged[merged["Pipeline"] == "V3"].iterrows():
        ds = r["Dataset"]
        dx, dy = offsets[ds]
        ax.annotate(f"{ds} (V3)", (r["Ratio vs Raw zlib (Agg)"], r["Deg_F1_Mean"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=7.8, fontweight="bold", color=ds_colors[ds],
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))

    ax.set_xscale("log"); ax.set_xlim(0.8, 95); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Reduction Factor vs. Raw zlib-6 Stream (Aggregate, Log Scale)")
    ax.set_ylabel("Degraded Test Macro-$F_1$ (0.5x Dim + 5% S&P)")
    ax.set_title("Compression vs. Degraded Robustness (ResNet-18)")
    ax.grid(True, which="both", ls=":", alpha=0.3)

    ds_h = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=7, label=d) for d, c in ds_colors.items()]
    p_h  = [plt.Line2D([0], [0], marker=m, color="w", markerfacecolor="#444444", markeredgecolor="k", markersize=8 if p=="V3" else 6.5, label=p) for p, m in pipe_markers.items()]
    leg1 = ax.legend(handles=ds_h, title="Dataset", loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7.5, title_fontsize=8)
    ax.add_artist(leg1)
    ax.legend(handles=p_h, title="Front-End", loc="lower left", bbox_to_anchor=(1.02, 0.0), fontsize=7.5, title_fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_size_vs_robustness_pareto.pdf")
    plt.show()

plot_pareto()

# 6. Expanded Corruption Stress-Test Curves (ResNet-18 & SmallCNN)
def plot_corruption_sweep(backbone: str, filename: str):
    if df_corr.empty:
        return
    order = ["Clean", "Dim 0.75x", "Dim 0.50x", "Dim 0.25x", "S&P 1%", "S&P 5%", "S&P 10%", "0.5x + 5% S&P", "Gauss15 + Blur3x3"]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.3), sharey=True)
    colors = {"Raw": "#333333", "OpenCV Canny": "#d95f02", "V0": "#7570b3", "V3": "#1b9e77"}
    for ax, ds_name in zip(axes, ["PneumoniaMNIST", "PathMNIST", "BloodMNIST"]):
        sub = df_corr[(df_corr["Dataset"] == ds_name) & (df_corr["Backbone"] == backbone)]
        for pipe in ["Raw", "OpenCV Canny", "V0", "V3"]:
            sp = sub[sub["Pipeline"] == pipe].set_index("Corruption").reindex(order)
            ax.plot(range(len(order)), sp["Macro_F1"], marker="o", lw=1.7, color=colors[pipe], label=pipe)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=38, ha="right", fontsize=7.2)
        ax.set_title(f"{ds_name} ({backbone})")
        ax.grid(alpha=0.25, ls=":")
    axes[0].set_ylabel("Test Macro-$F_1$")
    axes[-1].legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename)
    plt.show()

plot_corruption_sweep("ResNet-18", "fig_corruption_sweep.pdf")
plot_corruption_sweep("SmallCNN",  "fig_corruption_sweep_smallcnn.pdf")

# 7. Crisp Qualitative Strips with Sample IDs, Fixed Grayscale Colormap & Non-Truncated Labels
def plot_visual_strip(ds_key: str, sample_indices: list):
    te_x, te_y = DATA_CACHE[ds_key]["test"]
    cls_map = DATA_CACHE[ds_key]["class_names"]
    fig, axes = plt.subplots(len(sample_indices), 5, figsize=(7.8, 1.6 * len(sample_indices)))
    if len(sample_indices) == 1:
        axes = axes[None, :]
    col_titles = ["Clean Input", "0.5x + 5% S&P", "OpenCV Canny", "V0 (No Gate)", "V3 (Proposed)"]
    for r, idx in enumerate(sample_indices):
        clean = te_x[idx]
        deg = degrade_image(clean, idx, 0.5, 0.05)
        canny = run_baseline_pipeline(deg, "OpenCV Canny")
        r0 = run_unified_pipeline(deg, "V0")
        r3 = run_unified_pipeline(deg, "V3")
        lbl = cls_map[str(int(te_y[idx]))]
        short_lbl = (lbl[:18] + "...") if len(lbl) > 20 else lbl

        panels = [
            (clean, ""),
            (deg,   ""),
            (canny, ""),
            (r0["binary"], f"T={r0['T']}"),
            (r3["binary"], f"T={r3['T']}"),
        ]
        for c, (im, sub_t) in enumerate(panels):
            ax = axes[r, c]
            arr, cm, kw = prep_for_imshow(im)
            ax.imshow(arr, cmap=cm, **kw)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=8.5, fontweight="bold")
            if sub_t:
                ax.set_xlabel(sub_t, fontsize=7.5, labelpad=2)
            if c == 0:
                ax.set_ylabel(f"#{idx}\n{short_lbl}", fontsize=7.2, rotation=90, labelpad=4)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{DATASET_LABELS[ds_key]} — Degraded Edge Strips (Test Sample IDs: {sample_indices})", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"fig_visual_{ds_key}.pdf")
    plt.close(fig)

for dsk in DATASETS:
    plot_visual_strip(dsk, [0, 1, 2, 3])
print("ALL manuscript figures regenerated cleanly.")

"""## 10. Cyclone III Golden Vectors, ESP32-CAM Parity Verifier & Results Archive
Exports the 5 ModelSim golden hex vector triplets (`in_*.hex`, `gold_edge_*.hex` for `sw_mode=1`, and `gold_thinned_*.hex` for `sw_mode=0`) using the exact 6-pixel zero border (`0xFF` reserved for UART SOF), provides a drop-in ESP32-CAM parity verifier, and packages everything into `results_01_main_benchmark.zip`.

"""

def generate_cyclone3_modelsim_vectors(width: int = 160, height: int = 120):
    """
    Generates 5 canonical 160x120 frames (pixel values 0..254; 0xFF reserved for UART SOF)
    and RTL-aligned golden outputs (6-pixel zero border). Note: ModelSim sends each frame
    twice so Pass 2 is binarized using Pass 1's latched threshold T.
    """
    rng = np.random.default_rng(2026)
    logo = np.full((height, width), 20, dtype=np.uint8)
    cv2.rectangle(logo, (20, 20), (140, 100), 210, thickness=3)
    cv2.circle(logo, (80, 60), 28, 240, thickness=-1)
    cv2.putText(logo, "EJUST", (44, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 10, 2)

    photo = cv2.resize(to_gray_uint8(DATA_CACHE["pneumoniamnist"]["test"][0][0]), (width, height), interpolation=cv2.INTER_CUBIC)
    photo = np.minimum(photo, 254)
    rand_img = rng.integers(0, 255, size=(height, width), dtype=np.uint8)  # 0..254
    blank = np.full((height, width), 128, dtype=np.uint8)
    noisy = np.minimum(degrade_image(logo, 999, dim_scale=0.5, sp_density=0.05), 254)

    cases = {"logo": logo, "photo": photo, "random": rand_img, "blank": blank, "noisy": noisy}
    summary = []
    for name, frame in cases.items():
        res = run_unified_pipeline(frame, variant="V3", tie_policy="ge_both", rtl_zero_border_6px=True)
        with open(HW_DIR / f"in_{name}.hex", "w") as f:
            f.write("\n".join(f"{int(v):02x}" for v in frame.ravel()) + "\n")
        with open(HW_DIR / f"gold_edge_{name}.hex", "w") as f:
            f.write("\n".join(f"{int(v):02x}" for v in res["binary"].ravel()) + "\n")
        with open(HW_DIR / f"gold_thinned_{name}.hex", "w") as f:
            f.write("\n".join(f"{int(v):02x}" for v in res["thinned"].ravel()) + "\n")
        summary.append({
            "Case": name, "Resolution": f"{width}x{height}",
            "Golden T (V3)": res["T"], "Edge Pixels": int((res["binary"] > 0).sum()),
            "Zero-Bin (%)": round(100.0 * res["hist"][0] / res["hist"].sum(), 2),
        })
    df_hw = pd.DataFrame(summary)
    df_hw.to_csv(HW_DIR / "modelsim_golden_summary.csv", index=False)
    return df_hw

df_hw_vectors = generate_cyclone3_modelsim_vectors()
display(df_hw_vectors)

def verify_esp32_frame_parity(gray_160x120: np.ndarray, esp32_packed_2400b: bytes, esp32_T: int):
    res = run_unified_pipeline(gray_160x120, variant="V3", tie_policy="ge_both", rtl_zero_border_6px=False)
    py_bits = (res["binary"].ravel() > 0).astype(np.uint8)
    esp_bits = np.unpackbits(np.frombuffer(esp32_packed_2400b, dtype=np.uint8), bitorder="little")[:py_bits.size]
    return {
        "py_T": res["T"], "esp32_T": int(esp32_T), "T_match": (res["T"] == int(esp32_T)),
        "mismatches": int(np.sum(py_bits != esp_bits)), "total_pixels": int(py_bits.size),
    }

# Self-check of ESP32 parity helper
sample_160 = cv2.resize(to_gray_uint8(DATA_CACHE["bloodmnist"]["test"][0][0]), (160, 120))
_ref = run_unified_pipeline(sample_160, variant="V3")
assert verify_esp32_frame_parity(sample_160, pack_binary_1bit(_ref["binary"], "little"), _ref["T"])["mismatches"] == 0
print("ESP32 Parity Verifier self-check PASSED (0 / 19,200 mismatches).")

# Export complete results archive
bundle_path = Path("results_01_main_benchmark.zip")
with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk(OUT_DIR):
        for fn in files:
            full = Path(root) / fn
            zf.write(full, full.relative_to(OUT_DIR))

print(f"DONE! Download '{bundle_path}' ({bundle_path.stat().st_size / 1024:.1f} KiB).")