"""Simulate consecutive video frames and assemble the actual UART captures."""
from pathlib import Path
import math
import subprocess
import cv2
import numpy as np


def simulate_video(source, limit, sample_fps, project, scratch, output):
    from frame_input import prepare_frame
    from hw_model import DEFAULT_THRESH, clamp_for_link, process_frames

    cap = cv2.VideoCapture(str(source))
    count = 0
    try:
        if not cap.isOpened():
            raise ValueError("Could not open the video.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Could not determine the source frame rate.")
        rate = min(fps, sample_fps or fps)
        index = 0
        with (scratch / "gray.raw").open("wb") as raw:
            while not limit or count < limit:
                ok, frame = cap.read()
                if not ok:
                    break
                if index >= round(count * fps / rate):
                    raw.write(clamp_for_link(prepare_frame(frame, 160, 120, still=False)).tobytes())
                    count += 1
                index += 1
    finally:
        cap.release()
    if not count:
        raise ValueError("The video contained no readable frames.")
    print(f"Selected {count} frames at {rate:g} fps.", flush=True)
    tb = Path(__file__).with_name("tb_video_uart.v")
    subprocess.run(["vlib", "work"], cwd=scratch, check=True)
    subprocess.run(["vlog", *sorted((project / "02_fpga_rtl").glob("*.v")), tb], cwd=scratch, check=True)
    for mode, name in [(0, "sobel"), (1, "edges")]:
        print(f"Simulating {name}...", flush=True)
        cmd = ["vsim", "-c", "-t", "1ps", f"-GMODE={mode}", "work.tb_video_uart",
               f"+FRAMES={count}", f"+DUMP={name}.raw", "-do", "run -all; quit -f"]
        with subprocess.Popen(cmd, cwd=scratch, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace") as sim:
            passed = False
            for line in sim.stdout:
                print(line.rstrip(), flush=True)
                passed |= "VIDEO UART PASS" in line
            if sim.wait() or not passed:
                raise ValueError(f"{name} UART simulation failed.")
    files = [scratch / f"{name}.raw" for name in ("gray", "sobel", "edges")]
    if any(path.stat().st_size != count * 19200 for path in files):
        raise ValueError("Incomplete simulated video.")
    temp = scratch / "preview.mp4"
    writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), rate, (960, 240))
    if not writer.isOpened():
        raise ValueError("Could not create the MP4 output.")
    threshold = DEFAULT_THRESH
    try:
        with files[0].open("rb") as g, files[1].open("rb") as m, files[2].open("rb") as e:
            for idx in range(count):
                panels = [np.frombuffer(f.read(19200), np.uint8).reshape(120, 160) for f in (g, m, e)]
                ref = process_frames([panels[0]], threshold)[0]
                if not (np.array_equal(panels[1], ref["mag"]) and np.array_equal(panels[2], ref["edges"])):
                    raise ValueError(f"Reference mismatch at frame {idx + 1}.")
                threshold = ref["thr_next"]
                strip = cv2.resize(np.hstack(panels), (960, 240), interpolation=cv2.INTER_NEAREST)
                writer.write(cv2.cvtColor(strip, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()
    temp.replace(output)
    print(f"Verified all {count} video frames. Saved {output}", flush=True)

