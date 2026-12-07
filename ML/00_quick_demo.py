# -*- coding: utf-8 -*-
"""00_quick_demo.ipynb
"""

!pip install -q medmnist

import zlib
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import medmnist
from medmnist import INFO

# ==========================================================
# Select the medical dataset here (change the dataset key to test another modality):
#   "pathmnist"      -> Colon pathology histology (9 classes, RGB)
#   "bloodmnist"     -> Peripheral blood cell microscopy (8 classes, RGB)
#   "pneumoniamnist" -> Pediatric chest X-ray (Normal vs. Pneumonia, Grayscale)
#   "breastmnist"    -> Breast ultrasound (Normal/Benign vs. Malignant, Grayscale)
# ==========================================================
DATASET_NAME = "bloodmnist"
IMG_SIZE = 64          # Supported sizes: 64 or 128
MAX_TRAIN = 3600       # Subsample cap for fast interactive Colab execution
MAX_TEST = 700
EPOCHS = 15


# ==========================================================
# 1. Proposed Integer Pipeline (Median + Sobel + Directional NMS + Exact Otsu)
# ==========================================================
def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img


def exact_integer_otsu(hist: np.ndarray, prev_t: int = 0) -> int:
    counts = [int(c) for c in hist]
    L = len(counts)
    Ns = sum(counts)
    if Ns == 0:
        return prev_t
    ST = sum(k * counts[k] for k in range(L))
    W0, S0 = 0, 0
    best_t, best_q, best_r, best_B = None, -1, 0, 1
    for t in range(L - 1):
        W0 += counts[t]
        S0 += t * counts[t]
        W1 = Ns - W0
        if W0 == 0 or W1 == 0:
            continue
        D = Ns * S0 - W0 * ST
        B = W0 * W1
        q, r = divmod(D * D, B)
        if (best_t is None) or (q > best_q) or (q == best_q and r * best_B > best_r * B):
            best_t, best_q, best_r, best_B = t, q, r, B
    return prev_t if best_t is None else best_t


def apply_proposed_v3(img: np.ndarray) -> np.ndarray:
    gray = to_gray(img)
    work = median_filter(gray, size=3)

    p = np.pad(work.astype(np.int32), 1, mode="edge")
    p0, p1, p2 = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    p3, p4, p5 = p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:]
    p6, p7, p8 = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]

    gx = (p2 + 2 * p5 + p8) - (p0 + 2 * p3 + p6)
    gy = (p0 + 2 * p1 + p2) - (p6 + 2 * p7 + p8)
    mag = np.minimum(255, (np.abs(gx) + np.abs(gy)) >> 1)

    ax, ay = np.abs(gx), np.abs(gy)
    m = np.pad(mag, 1, mode="constant", constant_values=0)
    c = m[1:-1, 1:-1]
    is_h = (12 * ay) <= (5 * ax)
    is_v = (12 * ax) <= (5 * ay)
    same = (gx * gy) >= 0

    keep = (
        (is_h & (c >= m[1:-1, :-2]) & (c >= m[1:-1, 2:]))
        | ((~is_h) & is_v & (c >= m[:-2, 1:-1]) & (c >= m[2:, 1:-1]))
        | ((~is_h) & (~is_v) & same & (c >= m[:-2, 2:]) & (c >= m[2:, :-2]))
        | ((~is_h) & (~is_v) & (~same) & (c >= m[:-2, :-2]) & (c >= m[2:, 2:]))
    )
    thinned = np.where(keep, mag, 0)

    # Exclude zero-valued NMS-suppressed pixels so Otsu thresholds only nonzero edge responses
    hist = np.bincount(thinned.ravel(), minlength=256)
    hist[0] = 0
    t_star = exact_integer_otsu(hist)
    T = max(t_star + 1, 10)  # Minimum cutoff floor suppresses false edges on blank or near-flat frames
    return (thinned >= T).astype(np.uint8) * 255


def apply_fixed_sobel(img: np.ndarray, thresh: int = 40) -> np.ndarray:
    gray = to_gray(img).astype(np.int32)
    p = np.pad(gray, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:]) - (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:])
    mag = np.minimum(255, (np.abs(gx) + np.abs(gy)) >> 1)
    return (mag >= thresh).astype(np.uint8) * 255


def apply_canny(img: np.ndarray) -> np.ndarray:
    return cv2.Canny(to_gray(img), 50, 150)


def add_noise_and_dim(img: np.ndarray, seed: int, sp_density=0.05, contrast=0.5) -> np.ndarray:
    out = np.clip(img.astype(np.float32) * contrast, 0, 255).astype(np.uint8)
    rng = np.random.default_rng(seed)
    r = rng.random(out.shape[:2])
    out[r < sp_density / 2] = 0
    out[r > 1.0 - sp_density / 2] = 255
    return out


# ==========================================================
# 2. Stream Size Measurement & Stratified Subsampling
# ==========================================================
def stratified_subsample(imgs, labels, max_n, seed=42):
    if len(imgs) <= max_n:
        return imgs, labels
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    per_cls = max(1, max_n // len(classes))
    idxs = []
    for c in classes:
        c_idx = np.where(labels == c)[0]
        chosen = rng.choice(c_idx, size=min(len(c_idx), per_cls), replace=False)
        idxs.extend(chosen)
    rng.shuffle(idxs)
    return imgs[idxs], labels[idxs]


def measure_size_kb(images: np.ndarray, is_binary: bool):
    if is_binary:
        packed = np.packbits((images > 0).astype(np.uint8))
        return packed.nbytes / 1024.0, len(zlib.compress(packed.tobytes(), level=6)) / 1024.0
    return images.nbytes / 1024.0, len(zlib.compress(images.tobytes(), level=6)) / 1024.0


# ==========================================================
# 3. Lightweight SmallCNN Classifier (with BatchNorm)
# ==========================================================
class SmallCNN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def to_tensor(arr: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(arr.astype(np.float32) / 255.0)
    return t.permute(0, 3, 1, 2) if arr.ndim == 4 else t.unsqueeze(1)


def train_and_eval(x_tr, y_tr, x_te_clean, x_te_noisy, y_te, num_classes, device, epochs=15):
    in_ch = 3 if x_tr.ndim == 4 else 1
    model = SmallCNN(in_ch, num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Balanced class weights to prevent majority-class bias on imbalanced medical splits
    weights = compute_class_weight("balanced", classes=np.arange(num_classes), y=y_tr)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    loader = DataLoader(TensorDataset(to_tensor(x_tr), torch.from_numpy(y_tr)), batch_size=64, shuffle=True)
    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss_fn(model(bx), by).backward()
            opt.step()

    def evaluate(x_eval):
        model.eval()
        preds = []
        with torch.no_grad():
            for (bx,) in DataLoader(TensorDataset(to_tensor(x_eval)), batch_size=128):
                preds.extend(model(bx.to(device)).argmax(dim=1).cpu().numpy())
        return accuracy_score(y_te, preds) * 100.0, f1_score(y_te, preds, average="macro")

    return evaluate(x_te_clean), evaluate(x_te_noisy)


# ==========================================================
# 4. Execution & Benchmark Comparison
# ==========================================================
def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    info = INFO[DATASET_NAME]
    DataClass = getattr(medmnist, info["python_class"])
    num_classes = len(info["label"])
    bpp_raw = info["n_channels"] * 8

    print(f"Dataset: {info['python_class']} ({num_classes} classes, {IMG_SIZE}x{IMG_SIZE}) | Device: {device}")
    print("Classes:", info["label"])

    tr_ds = DataClass(split="train", download=True, size=IMG_SIZE)
    te_ds = DataClass(split="test", download=True, size=IMG_SIZE)

    tr_x, tr_y = stratified_subsample(tr_ds.imgs, tr_ds.labels.squeeze().astype(np.int64), MAX_TRAIN)
    te_x, te_y = stratified_subsample(te_ds.imgs, te_ds.labels.squeeze().astype(np.int64), MAX_TEST)
    te_x_noisy = np.array([add_noise_and_dim(im, seed=i) for i, im in enumerate(te_x)])

    pipelines = [
        (f"Raw Original ({bpp_raw}-bit)", lambda im: im, False),
        ("Fixed Sobel (1-bit)", apply_fixed_sobel, True),
        ("OpenCV Canny (1-bit)", apply_canny, True),
        ("Proposed V3 (1-bit)", apply_proposed_v3, True),
    ]

    # Qualitative visual comparison
    fig, axes = plt.subplots(4, 4, figsize=(11, 10))
    for i in range(4):
        axes[0, i].imshow(te_x[i], cmap="gray" if te_x[i].ndim == 2 else None)
        axes[1, i].imshow(te_x_noisy[i], cmap="gray" if te_x_noisy[i].ndim == 2 else None)
        axes[2, i].imshow(apply_canny(te_x_noisy[i]), cmap="gray")
        axes[3, i].imshow(apply_proposed_v3(te_x_noisy[i]), cmap="gray")
        for r in range(4):
            axes[r, i].axis("off")
    axes[0, 0].set_title("Clean Medical Scan")
    axes[1, 0].set_title("Noisy 5% + Dim")
    axes[2, 0].set_title("OpenCV Canny (on Noisy)")
    axes[3, 0].set_title("Proposed V3 (on Noisy)")
    plt.tight_layout()
    plt.savefig("medical_preview.png", dpi=150)
    plt.show()

    print("\n" + "=" * 92)
    print(f"{'Pipeline':<24} | {'Raw Size':>10} | {'Zip Size':>10} | {'Clean Acc (F1)':>16} | {'Noisy+Dim (F1)':>16}")
    print("-" * 92)

    base_raw_kb, base_zip_kb = None, None
    for name, fn, is_bin in pipelines:
        x_tr_p = np.array([fn(im) for im in tr_x])
        x_te_c = np.array([fn(im) for im in te_x])
        x_te_n = np.array([fn(im) for im in te_x_noisy])

        raw_kb, zip_kb = measure_size_kb(x_tr_p, is_binary=is_bin)
        if base_raw_kb is None:
            base_raw_kb, base_zip_kb = raw_kb, zip_kb

        (c_acc, c_f1), (n_acc, n_f1) = train_and_eval(
            x_tr_p, tr_y, x_te_c, x_te_n, te_y, num_classes, device, epochs=EPOCHS
        )
        print(
            f"{name:<24} | {raw_kb:7.1f} KB | {zip_kb:7.1f} KB | "
            f"{c_acc:5.1f}% ({c_f1:.3f}) | {n_acc:5.1f}% ({n_f1:.3f})"
        )

    print("=" * 92)
    print(f"Size Reduction (Raw vs. Proposed V3 1-bit): {base_raw_kb / raw_kb:.1f}x uncompressed | {base_zip_kb / zip_kb:.1f}x compressed")


if __name__ == "__main__":
    main()