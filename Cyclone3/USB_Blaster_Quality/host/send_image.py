"""Exchange 320 x 240 EDG2 frames with the board and verify every returned pixel."""
import argparse
import csv
from datetime import datetime
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
from frame_input import prepare_frame
from hw_model import clamp_for_link, otsu_hw
from quality_model import gradients

HOST = Path(__file__).resolve().parent
WIDTH, HEIGHT = 320, 240
BLOCKS = WIDTH * HEIGHT // 16


class CheckFailure(Exception):
    pass


class UserStop(Exception):
    pass


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", default=str(HOST / "E-JUST-logo.jpg"))
    parser.add_argument("--camera", action="store_true", help="Use camera index 0")
    parser.add_argument("--frames", type=int, default=1,
                        help="Required video/camera frame count; 0 for the whole clip or continuous camera")
    parser.add_argument("--mode", choices=["edges", "mag"], default="edges")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=HOST,
                        help="Parent of runs/ and the last successfully verified fpga-result.png")
    parser.add_argument("--quartus-stp", default=shutil.which("quartus_stp") or
                        r"C:\altera\13.1\quartus\bin64\quartus_stp.exe")
    args = parser.parse_args()
    if args.frames < 0:
        parser.error("Frame count must be nonnegative.")
    return args


def write_png(path, pixels):
    if not cv2.imwrite(str(path), pixels):
        raise CheckFailure(f"Could not write {path}.")


def write_blocks(path, pixels):
    bits = np.unpackbits(pixels.reshape(-1, 1), axis=1).reshape(BLOCKS, 128)
    with path.open("wb") as stream:
        for row in bits + ord("0"):
            stream.write(row.tobytes() + b"\n")


def transfer(executable, gray, expected, log):
    with tempfile.TemporaryDirectory() as temp:
        input_file, expected_file, output_file = [Path(temp) / s for s in
                                                  ("input.txt", "expected.txt", "reply.txt")]
        write_blocks(input_file, gray)
        write_blocks(expected_file, expected)
        cmd = [executable, "-t", str(HOST / "transfer.tcl"), str(input_file),
               str(output_file), str(expected_file)]
        detail = ""
        quartus_error = ""
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace") as proc:
            for line in proc.stdout:
                line = line.rstrip()
                if line:
                    log(line)
                    if "EDG2 ERROR:" in line and not detail:
                        detail = line.split("EDG2 ERROR:", 1)[1].strip()
                    if line.lstrip().lower().startswith("error") and not quartus_error:
                        quartus_error = line.strip()
            rc = proc.wait()
        if rc or detail:
            raise CheckFailure(detail or quartus_error or f"quartus_stp exited with code {rc}.")
        if not output_file.is_file():
            raise CheckFailure("No image reply from quartus_stp.")
        lines = output_file.read_bytes().splitlines()
        if len(lines) != BLOCKS:
            raise CheckFailure(f"Incomplete FPGA reply: {len(lines)}/{BLOCKS} blocks.")
        if any(not re.fullmatch(b"[01]{128}", row) for row in lines):
            raise CheckFailure("Invalid FPGA reply: each block must contain 128 binary digits.")
        data = b"".join(int(row, 2).to_bytes(16, "big") for row in lines)
        return np.frombuffer(data, np.uint8).reshape(gray.shape)


def verify(gray, expected, args, run, log):
    write_png(run / "input.png", gray)
    write_png(run / "expected.png", expected)
    start = time.perf_counter()
    received = transfer(args.quartus_stp, gray, expected, log)
    log(f"JTAG exchange: {time.perf_counter()-start:.3f} s (two passes).")
    y, x = np.nonzero(received != expected)
    if y.size:
        write_png(run / "fpga-failed.png", received)
        write_png(run / "diff.png", ((received != expected) * 255).astype(np.uint8))
        with (run / "mismatches.csv").open("w", newline="", encoding="utf-8") as stream:
            rows = csv.writer(stream)
            rows.writerow(["x", "y", "raster_index", "block", "lane", "expected", "received"])
            for yy, xx in zip(y, x):
                index = int(yy) * WIDTH + int(xx)
                rows.writerow([xx, yy, index, index // 16, index % 16, expected[yy, xx], received[yy, xx]])
        log(f"DIAGNOSTICS: {run}")
        raise CheckFailure(f"{y.size} mismatching pixels of {gray.size}. See fpga-failed.png and mismatches.csv.")
    return received


def check_frame(image, still, args, run, log, previous):
    gray = clamp_for_link(prepare_frame(image, WIDTH, HEIGHT, still=still))
    thin, mag = gradients(gray)
    # -1 is a Python sentinel: hardware retains its preceding threshold if no split wins.
    threshold = otsu_hw(thin, -1 if previous is None else previous)
    if threshold < 0 and args.mode == "edges" and thin.any():
        log("Initial threshold unknown for this sparse frame. Verifying the bundled logo first.")
        logo = cv2.imread(str(HOST / "E-JUST-logo.jpg"))
        if logo is None:
            raise CheckFailure("The bundled logo needed to initialize the threshold is missing.")
        seed = clamp_for_link(prepare_frame(logo, WIDTH, HEIGHT, still=True))
        seed_thin, _ = gradients(seed)
        threshold = otsu_hw(seed_thin, -1)
        if threshold < 0:
            raise CheckFailure("The bundled logo did not establish a known threshold.")
        prime = run / "threshold-prime"
        prime.mkdir(exist_ok=True)
        log(f"Threshold prime diagnostics: {prime}")
        verify(seed, np.uint8(seed_thin > threshold)*255, args, prime, log)
        log(f"Known threshold established: {threshold}.")
    expected = np.uint8(thin > max(0, threshold))*255 if args.mode == "edges" else mag
    value = str(threshold) if threshold >= 0 else "retained (unknown, irrelevant to this output)"
    log(f"Mode {args.mode}; Python reference threshold {value}.")
    received = verify(gray, expected, args, run, log)
    log(f"0 mismatching pixels of {gray.size}; reference threshold {value}.")
    log(f"CHECK PASS: {gray.size} pixels")
    return gray, received, threshold if threshold >= 0 else None


def run_check(args):
    root = args.output_dir.resolve()
    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=runs))
    verified = 0
    target = args.frames or None
    cap = None
    previous = None
    preview = False
    started = time.perf_counter()
    with (run / "run.log").open("w", encoding="utf-8", buffering=1) as logfile:
        def log(line):
            logfile.write(line + "\n")
            print(line, flush=True)

        def progress():
            return f"{verified}/{target if target is not None else '?'}"

        try:
            source = str(args.image)
            camera = 0 if args.camera else int(source) if source.isdecimal() else None
            if camera is None and not Path(source).is_file():
                raise CheckFailure(f"Missing input file: {source}")
            log(f"Run directory: {run}")
            log(f"Source: {source if camera is None else f'camera {camera}'} | Requested frames: {args.frames}")
            image = cv2.imread(source) if camera is None else None
            still = image is not None
            if still:
                target = 1
            else:
                cap = cv2.VideoCapture(camera if camera is not None else source)
                if not cap.isOpened():
                    raise CheckFailure("Could not open video or camera.")
                declared = cap.get(cv2.CAP_PROP_FRAME_COUNT) if camera is None else 0
                if not args.frames and math.isfinite(declared) and declared >= 1:
                    target = round(declared)
            while True:
                if cap is not None:
                    ok, image = cap.read()
                    if not ok or image is None:
                        if camera is None and args.frames == 0 and verified and verified == target:
                            break
                        if camera is None and args.frames == 0 and target is None:
                            raise CheckFailure("Video ended with unknown total length. Use --frames N to verify a fixed count.")
                        raise CheckFailure("Source ended or failed before the requested frames were verified.")
                frame_start = time.perf_counter()
                log(f"Verifying output frame {verified+1}.")
                gray, received, previous = check_frame(image, still, args, run, log, previous)
                verified += 1
                log(f"Frame {verified} elapsed: {time.perf_counter()-frame_start:.3f} s.")
                if not args.no_display and not still and args.frames != 1:
                    preview = True
                    cv2.imshow("Input | FPGA result", np.hstack([gray, received]))
                    if cv2.waitKey(1) & 255 == ord("q"):
                        raise UserStop()
                if still or (args.frames and verified == args.frames):
                    break

            output = run / "fpga-result.png"
            write_png(output, received)
            # Publish the compatibility copy only after the entire run passes.
            # Rename within one filesystem so simultaneous readers never see partial PNGs.
            pending = run / "publishing.png"
            shutil.copyfile(output, pending)
            os.replace(pending, root / "fpga-result.png")
            if not args.no_display and (still or args.frames == 1):
                try:
                    os.startfile(str(output))
                except OSError as exc:
                    log(f"Viewer could not open: {exc}")
            elapsed = time.perf_counter()-started
            log(f"RESULT: {output}")
            log(f"RUN PASS: {progress()} frames verified in {elapsed:.3f} s ({verified/elapsed:.4f} FPS end to end).")
            return 0
        except (UserStop, KeyboardInterrupt):
            log(f"RUN STOPPED: {progress()} frames verified. Run: {run}")
            return 2
        except (CheckFailure, OSError, cv2.error) as exc:
            log(f"CHECK FAIL: {str(exc).strip()} | {progress()} frames verified. Run: {run}")
            return 1
        finally:
            if cap is not None:
                cap.release()
            if preview:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        sys.exit(run_check(arguments()))
    except OSError as exc:
        print(f"CHECK FAIL: {exc}", flush=True)
        sys.exit(1)
