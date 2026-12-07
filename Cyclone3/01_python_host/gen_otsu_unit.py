"""Vectors for tb_otsu_unit.v: sequences of Sobel magnitudes + the threshold hw_model.otsu_hw expects
(threshold carried from case to case like the hardware does)."""
import os, numpy as np
from hw_model import otsu_hw, DEFAULT_THRESH
N, rng = 1000, np.random.default_rng(7)
cases = [
    np.repeat(np.array([5, 5, 5, 200]), N // 4)[rng.permutation(N)],         # bimodal, long identical runs
    np.sort(rng.integers(0, 256, N)).astype(np.uint8),                        # sorted -> consecutive equal bins
    np.full(N, 17, np.uint8),                                                 # one bin only -> keep previous T
    np.concatenate([np.zeros(N - 40, np.uint8), np.full(40, 255, np.uint8)]), # flat + saturated edges -> T=0
]
d = os.path.join("..", "04_simulation", "vectors", "otsu_unit"); os.makedirs(d, exist_ok=True)
thr, exp = DEFAULT_THRESH, []
for c in cases:
    thr = otsu_hw(c.astype(np.uint8).reshape(1, -1), thr); exp.append(thr)
open(os.path.join(d, "mags.hex"), "w").write("".join(f"{int(v):02X}\n" for c in cases for v in c))
open(os.path.join(d, "exp_thr.hex"), "w").write("".join(f"{v:02X}\n" for v in exp))
print("otsu unit expected thresholds:", exp)
