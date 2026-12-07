"""Compare two EDG2 threshold policies entirely in the Python model.

Both masks use the same thinned Sobel responses. Only the histogram supplied
to Otsu changes. A difference measures disagreement, not image quality.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

HOST = Path(__file__).resolve().parents[1] / "host"
sys.path.insert(0, str(HOST))
from frame_input import prepare_frame
from hw_model import DEFAULT_THRESH, clamp_for_link, otsu_hw
from quality_model import gradients


def compare(label, gray, output_dir):
    thin, magnitude = gradients(gray)
    masks = []
    print(label)
    for name, histogram_plane in (("final-thin", thin), ("candidate-magnitude", magnitude)):
        threshold = otsu_hw(histogram_plane, DEFAULT_THRESH)
        mask = np.uint8(thin > threshold) * 255
        masks.append(mask)
        white = np.count_nonzero(mask)
        print(f"  {name}: T={threshold}, {white}/{mask.size} white ({100*white/mask.size:.2f}%)")
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            target = output_dir / f"{name}.png"
            if not cv2.imwrite(str(target), mask):
                raise OSError(f"Could not write {target}")
    baseline, candidate = (mask != 0 for mask in masks)
    added = np.count_nonzero(candidate & ~baseline)
    removed = np.count_nonzero(baseline & ~candidate)
    print(f"  changed={added + removed} pixels (added={added}, removed={removed})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="*", help="Still images (default: bundled logo and photo)")
    parser.add_argument("--output", type=Path, help="Save both masks per input in numbered subfolders")
    parser.add_argument("--low-contrast", action="store_true", help="Also test a synthetic low-contrast scene")
    args = parser.parse_args()
    images = args.images or [HOST / "E-JUST-logo.jpg", HOST / "test.jpg"]
    for index, path in enumerate(images, 1):
        image = cv2.imread(str(path))
        if image is None:
            parser.error(f"Could not read image: {path}")
        gray = clamp_for_link(prepare_frame(image, 320, 240))
        output = args.output / f"{index:02}-{path.stem}" if args.output else None
        compare(str(path), gray, output)
    if args.low_contrast:
        # A shallow intensity ramp creates low gradients; a faint disk adds a contour.
        y, x = np.indices((240, 320))
        gray = np.uint8(96 + x // 32 + 4 * ((x - 160)**2 + (y - 120)**2 < 60**2))
        output = args.output / "synthetic-low-contrast" if args.output else None
        compare("Synthetic low-contrast raster", gray, output)


if __name__ == "__main__":
    main()
