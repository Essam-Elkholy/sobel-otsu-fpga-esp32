"""Bit-accurate software model of the Cyclone III Sobel + Otsu hardware.

Shared by prepare_image_gray.py, gen_test_vectors.py and the simulation checks, so the
Python reference is guaranteed to follow the RTL (not a textbook float Otsu).

Hardware semantics modelled here
  * 0xFF is reserved as start-of-frame -> pixels are clamped to 0..254 BEFORE anything else.
  * Output pixel (x,y) is the Sobel of the 3x3 window ENDING at (x,y) (centre (x-1,y-1));
    x<2 or y<2 -> 0.   mag = min(255, (|gx|+|gy|) >> 1).
  * Otsu: class0 = bins 0..T, class1 = bins T+1..255, integer means with 2 fractional bits,
    var = ((w0*w1)>>8) * (mu0-mu1)^2, lowest T with strictly largest var, empty classes
    skipped; no valid split or <=64 pixels -> keep previous T. Start-up T = 40.
  * The threshold computed from frame N is applied to frame N+1 (one-frame lag).
  * edge = mag > T  (255 for edge, 0 otherwise).
"""
import numpy as np

SOF = 0xFF
DEFAULT_THRESH = 40


def clamp_for_link(gray: np.ndarray) -> np.ndarray:
    """0xFF is the SOF marker, so pixel value 255 is sent as 254."""
    return np.minimum(gray, 254).astype(np.uint8)


def bgr_to_gray_bt601(bgr: np.ndarray) -> np.ndarray:
    """Integer BT.601 luma, (77R + 150G + 29B) >> 8 (coefficients sum to 256)."""
    b = bgr[:, :, 0].astype(np.uint32)
    g = bgr[:, :, 1].astype(np.uint32)
    r = bgr[:, :, 2].astype(np.uint32)
    return ((77 * r + 150 * g + 29 * b) >> 8).astype(np.uint8)


def sobel_mag_hw(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.int32)
    h, w = g.shape
    mag = np.zeros((h, w), dtype=np.uint8)
    if h < 3 or w < 3:
        return mag
    p11 = g[0:h-2, 0:w-2]; p12 = g[0:h-2, 1:w-1]; p13 = g[0:h-2, 2:w]
    p21 = g[1:h-1, 0:w-2];                         p23 = g[1:h-1, 2:w]
    p31 = g[2:h,   0:w-2]; p32 = g[2:h,   1:w-1]; p33 = g[2:h,   2:w]
    gx = (p13 + 2 * p23 + p33) - (p11 + 2 * p21 + p31)
    gy = (p31 + 2 * p32 + p33) - (p11 + 2 * p12 + p13)
    val = (np.abs(gx) + np.abs(gy)) >> 1
    mag[2:h, 2:w] = np.minimum(val, 255).astype(np.uint8)
    return mag


def otsu_hw(mag: np.ndarray, prev_thr: int) -> int:
    """Threshold the RTL computes from one frame's magnitude histogram."""
    hist = np.bincount(mag.ravel(), minlength=256).astype(np.int64)
    total = int(hist.sum())
    if total <= 64:
        return prev_thr
    total_moment = int((hist * np.arange(256)).sum())
    big = total > 65535
    best_k, max_var = prev_thr, 0
    w0 = 0
    sum0 = 0
    for k in range(256):
        w0 += int(hist[k])
        sum0 += int(hist[k]) * k
        w1 = total - w0
        if w0 == 0 or w1 == 0:
            continue
        sum1 = total_moment - sum0
        mu0 = (sum0 * 4) // w0 & 0x3FF
        mu1 = (sum1 * 4) // w1 & 0x3FF
        d = abs(mu0 - mu1)
        w0s, w1s = (w0 >> 3, w1 >> 3) if big else (w0 & 0xFFFF, w1 & 0xFFFF)
        var = ((w0s * w1s) >> 8) * (d * d)
        if var > max_var:
            max_var, best_k = var, k
    return best_k


def process_frames(frames, thr0=DEFAULT_THRESH):
    """frames: list of 2-D uint8 arrays (already clamped). Returns list of dicts."""
    thr = thr0
    out = []
    for f in frames:
        mag = sobel_mag_hw(f)
        edges = np.where(mag > thr, 255, 0).astype(np.uint8)
        nxt = otsu_hw(mag, thr)
        out.append(dict(mag=mag, edges=edges, thr_used=thr, thr_next=nxt))
        thr = nxt
    return out


def reference_sobel_otsu(gray: np.ndarray, thr_prev: int = DEFAULT_THRESH):
    """Single-image convenience: (mag, edges using the threshold from THIS image, T).
    This is the 'steady-state' picture (static scene): the hardware converges to it
    from frame 2 on."""
    gray = clamp_for_link(gray)
    mag = sobel_mag_hw(gray)
    t = otsu_hw(mag, thr_prev)
    return mag, np.where(mag > t, 255, 0).astype(np.uint8), t
