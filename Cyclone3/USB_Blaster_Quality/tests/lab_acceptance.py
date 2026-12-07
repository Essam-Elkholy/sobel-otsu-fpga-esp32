"""Guided physical-board acceptance of the packaged EDG2 image."""
import argparse
import hashlib
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

QUALITY = Path(__file__).resolve().parents[1]
HOST = QUALITY / "host"
sys.path.insert(0, str(HOST))
from quality_model import gradients

SOF_SHA256 = "c1d4c35d727761ea246d71ee4072cfc8c29636a474cc389bf23aa2c9ed924246"


def make_clip(path, logo, photo):
    size = (320, 240)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 1, size)
    if not writer.isOpened():
        raise RuntimeError("Cannot create the three-frame MJPEG clip.")
    try:
        for image in (logo, photo, cv2.flip(photo, 1)):
            writer.write(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
    finally:
        writer.release()
    capture = cv2.VideoCapture(str(path))
    try:
        if sum(capture.read()[0] for _ in range(4)) != 3:
            raise RuntimeError("The local video decoder could not read exactly three frames.")
    finally:
        capture.release()


def check(directory, label, source, mode, frames=1, negative=False):
    print(f"\n{label}", flush=True)
    command = [sys.executable, "-u", str(HOST / "send_image.py"), str(source),
               "--mode", mode, "--frames", str(frames), "--no-display",
               "--output-dir", str(directory / label)]
    started = perf_counter()
    diagnostic = None
    passed_frames = 0
    last = ""
    with (directory / f"{label}.txt").open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace") as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                last = line.strip() or last
                if line.startswith("CHECK PASS:"):
                    passed_frames += 1
                if line.startswith("DIAGNOSTICS: "):
                    diagnostic = Path(line.partition(": ")[2].strip())
            status = process.wait()
    elapsed = perf_counter() - started
    if negative:
        if status == 0 or diagnostic is None or not last.startswith("CHECK FAIL:"):
            raise RuntimeError("Negative control needs a pixel mismatch with saved evidence.")
        received = cv2.imread(str(diagnostic / "fpga-failed.png"), cv2.IMREAD_GRAYSCALE)
        gray = cv2.imread(str(diagnostic / "input.png"), cv2.IMREAD_GRAYSCALE)
        if gray is None or not np.array_equal(received, gradients(gray)[1]):
            raise RuntimeError("Wrong-mode reply did not match the magnitude model. Inspect the saved run.")
        print("Negative control verified: the returned pixels match magnitude with SW0 closed.")
    elif status or passed_frames != frames or not last.startswith("RUN PASS:"):
        raise RuntimeError(f"{label} failed. See {directory / (label + '.txt')}")
    return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true",
                        help="Verify the kit files and make a three-frame clip without accessing JTAG.")
    parser.add_argument("--results", type=Path, default=QUALITY.parents[1] / "Results")
    args = parser.parse_args()
    bitstream = QUALITY / "cyclone3_jtag_quality.sof"
    if hashlib.sha256(bitstream.read_bytes()).hexdigest() != SOF_SHA256:
        raise RuntimeError("The SOF differs from the reviewed EDG2 build.")
    logo, photo = HOST / "E-JUST-logo.jpg", HOST / "test.jpg"
    images = [cv2.imread(str(path)) for path in (logo, photo)]
    if any(image is None for image in images):
        raise RuntimeError("Packaged logo or photo is unavailable.")
    args.results.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("EDG2-%Y%m%d-%H%M%S-"),
                                      dir=args.results)).resolve()
    clip = directory / "lab-3.avi"
    make_clip(clip, *images)
    print(f"SOF SHA-256 verified. Expected Programmer usercode: 006EEA69.\nEvidence: {directory}")
    if args.prepare_only:
        print(f"Preparation complete. Clip: {clip}")
        return
    input("Program the reviewed SOF in Quartus, set user SW0 OPEN (edges), then press Enter. ")
    for i, source in enumerate((logo, logo, photo, logo, logo), start=1):
        check(directory, f"{i:02d}-{source.stem}", source, "edges")
    input("Set user SW0 CLOSED (magnitude), then press Enter. ")
    check(directory, "06-wrong-mode", logo, "edges", negative=True)
    check(directory, "07-magnitude", logo, "mag")
    input("Return user SW0 to OPEN (edges), then press Enter. ")
    seconds = check(directory, "08-video", clip, "edges", frames=3)
    summary = (f"EDG2 lab acceptance passed.\nSOF file SHA-256: {SOF_SHA256}\n"
               "Five still checks, wrong-mode control, magnitude and three clip frames verified.\n"
               f"Three-frame host wall time: {seconds:.3f} s ({3/seconds:.4f} frames/s including startup).\n")
    (directory / "acceptance.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, RuntimeError, KeyboardInterrupt) as error:
        sys.exit(f"Acceptance incomplete. {error}")
