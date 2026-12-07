"""Generate multi-frame UART stimulus + expected-output hex files for 04_simulation.

Writes (to ../04_simulation/vectors/<name>/): in.hex (host->FPGA bytes incl. 0xFF SOF),
exp_edge.hex / exp_mag.hex (FPGA->host bytes for sw_mode=1 / 0), exp_thr.hex (LED value
after each frame's sweep, i.e. at the next SOF) and cfg.vh (W,H,frames).
"""
import argparse, os
import numpy as np
from hw_model import SOF, process_frames, clamp_for_link

def make_frames(kind, w, h, n, seed=1):
    rng = np.random.default_rng(seed)
    fr = []
    for i in range(n):
        if kind == "rect":          # strong edges, flat background -> Otsu T = 0 case
            f = np.full((h, w), 20, np.uint8); f[h//4:3*h//4, w//4:3*w//4] = 220
            f = np.roll(f, i, axis=1)
        elif kind == "const":       # constant frame -> no valid split
            f = np.full((h, w), 77 + i, np.uint8)
        elif kind == "noise":       # includes 254/255 and repeated values
            f = rng.integers(0, 256, (h, w), dtype=np.uint8)
        elif kind == "gradient":
            f = ((np.add.outer(np.arange(h), np.arange(w)) * 5 + i * 37) % 256).astype(np.uint8)
        elif kind == "blobs":       # natural-ish: smoothed noise + steps
            base = rng.integers(0, 256, (h // 4 + 1, w // 4 + 1), dtype=np.uint8)
            f = np.kron(base, np.ones((4, 4), np.uint8))[:h, :w]
            f = (f.astype(int) + rng.integers(0, 12, (h, w))).clip(0, 255).astype(np.uint8)
        elif kind == "white":       # all 255 -> clamped to 254
            f = np.full((h, w), 255, np.uint8)
        else:
            raise SystemExit("unknown kind")
        fr.append(f)
    return fr

def wr(path, data):
    with open(path, "w") as fh:
        for b in data: fh.write(f"{int(b):02X}\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--kind", required=True)
    ap.add_argument("--width", type=int, default=16); ap.add_argument("--height", type=int, default=12)
    ap.add_argument("--frames", type=int, default=3); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--outdir", default=os.path.join("..", "04_simulation", "vectors"))
    a = ap.parse_args()
    frames = [clamp_for_link(f) for f in make_frames(a.kind, a.width, a.height, a.frames, a.seed)]
    res = process_frames(frames)
    d = os.path.join(a.outdir, a.name); os.makedirs(d, exist_ok=True)
    stim = []
    for f in frames: stim += [SOF] + list(f.flatten())
    wr(os.path.join(d, "in.hex"), stim)
    wr(os.path.join(d, "exp_edge.hex"), np.concatenate([r["edges"].flatten() for r in res]))
    wr(os.path.join(d, "exp_mag.hex"),  np.concatenate([r["mag"].flatten() for r in res]))
    wr(os.path.join(d, "exp_thr.hex"),  [r["thr_next"] for r in res])
    with open(os.path.join(d, "cfg.vh"), "w") as fh:
        fh.write(f"localparam W={a.width}, H={a.height}, NF={a.frames};\n")
    print(a.name, a.kind, "thr_used/next:", [(r["thr_used"], r["thr_next"]) for r in res],
          "edge px:", [int((r["edges"] > 0).sum()) for r in res])

if __name__ == "__main__":
    main()
