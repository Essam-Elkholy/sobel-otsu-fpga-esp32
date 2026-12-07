# File: prepare_image_gray.py
# Description: Converts an image to the grayscale frame the FPGA receives, writes simulation /
#              reference files, and reconstructs images from simulation hex dumps.
#              The reference model is hw_model.py (bit-accurate to the RTL, see its docstring).
import argparse
import os
import shutil

import cv2
import numpy as np

from frame_input import prepare_frame
from hw_model import (SOF, DEFAULT_THRESH, clamp_for_link,
                      process_frames, reference_sobel_otsu)


def write_hex(gray: np.ndarray, path: str) -> None:
    """One byte per line, clamped to 0x00..0xFE (0xFF is the start-of-frame marker)."""
    with open(path, "w", encoding="utf-8") as f:
        for v in clamp_for_link(gray).flatten():
            f.write(f"{int(v):02X}\n")


def write_mif(gray: np.ndarray, path: str) -> None:
    """Altera .mif of the clamped image. NOT used by the current RTL (pixels arrive via UART);
    kept only for experiments that want a ROM-based image source."""
    flat = clamp_for_link(gray).flatten()
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"DEPTH = {len(flat)};\nWIDTH = 8;\nADDRESS_RADIX = HEX;\nDATA_RADIX = HEX;\nCONTENT\nBEGIN\n")
        for i, v in enumerate(flat):
            f.write(f"{i:X} : {int(v):02X};\n")
        f.write("END;\n")


def write_sim_vectors(gray: np.ndarray, name: str, frames: int = 2) -> str:
    """Create 04_simulation/vectors/<name>/ for tb_top_uart.v from this image (static scene)."""
    g = clamp_for_link(gray)
    res = process_frames([g] * frames)
    d = os.path.join("..", "04_simulation", "vectors", name)
    os.makedirs(d, exist_ok=True)

    def wr(p, data):
        with open(os.path.join(d, p), "w") as fh:
            fh.writelines(f"{int(b):02X}\n" for b in data)

    stim = []
    for _ in range(frames):
        stim += [SOF] + list(g.flatten())
    wr("in.hex", stim)
    wr("exp_edge.hex", np.concatenate([r["edges"].flatten() for r in res]))
    wr("exp_mag.hex", np.concatenate([r["mag"].flatten() for r in res]))
    wr("exp_thr.hex", [r["thr_next"] for r in res])
    return d


def reconstruct_from_hex(hex_path: str, width: int, height: int, out_png: str, frame: int = 0) -> None:
    """Convert a hex dump of returned pixels (frames back to back) into a PNG."""
    if not os.path.exists(hex_path):
        alt = os.path.join("..", "04_simulation", os.path.basename(hex_path))
        if os.path.exists(alt):
            hex_path = alt
        else:
            raise FileNotFoundError(f"Could not find hex file: {hex_path}")
    with open(hex_path, "r", encoding="utf-8") as f:
        vals = [int(line.strip(), 16) for line in f if line.strip()]
    n = width * height
    if len(vals) < (frame + 1) * n:
        raise SystemExit(f"{hex_path}: {len(vals)} bytes, need {(frame + 1) * n} for frame {frame}")
    arr = np.array(vals[frame * n:(frame + 1) * n], dtype=np.uint8).reshape(height, width)
    cv2.imwrite(out_png, arr)


def main():
    p = argparse.ArgumentParser(description="Prepare image data for the Cyclone III Sobel+Otsu project")
    p.add_argument("--input", type=str, help="Path to input image (jpg/png/bmp)")
    p.add_argument("--width", type=int, default=160, help="Must match Verilog IMG_WIDTH")
    p.add_argument("--height", type=int, default=120, help="Must match Verilog IMG_HEIGHT")
    p.add_argument("--reconstruct", type=str, help="Convert a returned-pixel hex dump to PNG")
    p.add_argument("--frame", type=int, default=0, help="Frame index inside the hex dump (with --reconstruct)")
    p.add_argument("--sim-vectors", type=str, metavar="NAME",
                   help="Also write 04_simulation/vectors/NAME/ (2-frame UART stimulus + expected output)")
    args = p.parse_args()

    if args.reconstruct:
        reconstruct_from_hex(args.reconstruct, args.width, args.height, "fpga_sim_reconstructed.png", args.frame)
        print("Wrote fpga_sim_reconstructed.png")
        return
    if not args.input:
        raise SystemExit("Provide --input <image_path> or --reconstruct <hex_path>")

    img = cv2.imread(args.input, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Could not read image: {args.input}")
    gray = clamp_for_link(prepare_frame(img, args.width, args.height))

    cv2.imwrite("input_gray.png", clamp_for_link(gray))
    write_hex(gray, "input_gray.hex")
    write_mif(gray, "input_gray.mif")

    mag, edges, thr = reference_sobel_otsu(gray)          # steady-state (static scene) reference
    cv2.imwrite("ref_sobel_mag.png", mag)
    cv2.imwrite("ref_otsu_edges.png", edges)
    print(f"Prepared {args.width}x{args.height} image. Otsu threshold T={thr} (edge = Sobel magnitude > T).")
    print("  - input_gray.hex / input_gray.png : clamped grayscale frame (0xFF reserved for SOF)")
    print("  - input_gray.mif                  : optional, not used by the current RTL")
    print("  - ref_sobel_mag.png, ref_otsu_edges.png : final Python model, steady state (from frame 2 on)")
    print(f"    Frame 1 in the streaming reference uses the start-up threshold T={DEFAULT_THRESH} instead.")
    if args.sim_vectors:
        d = write_sim_vectors(gray, args.sim_vectors)
        print(f"  - simulation vectors written to {d}")
        print(f"    run: tb_top_uart with W={args.width} H={args.height} NF=2 +VEC={d}")


if __name__ == "__main__":
    main()
