# File: live_stream_cyclone3.py
# Description: Streams grayscale frames (camera / video / image) to the Cyclone III over UART
#              (8N1) and shows the returned Sobel / Otsu result.
# Protocol: 0xFF (SOF) + W*H pixel bytes (0x00..0xFE) -> FPGA returns W*H bytes.
#           FPGA DIP switch SW6.1 open = binary edge map (0x00/0xFF), closed = Sobel magnitude.
import argparse
import threading
import time

import cv2
import numpy as np
import serial

from frame_input import prepare_frame
from hw_model import SOF, clamp_for_link, process_frames


def read_exact(ser, n, timeout_s):
    buf = bytearray()
    deadline = time.monotonic() + timeout_s
    while len(buf) < n and time.monotonic() < deadline:
        chunk = ser.read(min(4096, max(1, getattr(ser, "in_waiting", 0) or 1)))
        if chunk:
            buf.extend(chunk)
    return bytes(buf)


def drain(ser, quiet_s=0.3, max_s=5.0):
    """Discard stale bytes until the line has been quiet for quiet_s (resynchronisation)."""
    end = time.monotonic() + max_s
    last = time.monotonic()
    while time.monotonic() < end and time.monotonic() - last < quiet_s:
        if ser.read(4096):
            last = time.monotonic()
    ser.reset_input_buffer()


def stream_frame(ser, gray, baud):
    """Send one frame, return the FPGA output as an array, or None on timeout (after resync)."""
    h, w = gray.shape
    n = w * h
    payload = bytes([SOF]) + clamp_for_link(gray).tobytes()   # 0xFF only as SOF
    # 10 bit times per byte; allow 2x + 2 s margin for USB latency / the Otsu sweep (~0.2 ms)
    timeout_s = 2.0 + 2.0 * (len(payload) * 10.0 / baud)
    result = {}

    def rx():
        result["data"] = read_exact(ser, n, timeout_s)

    t = threading.Thread(target=rx, daemon=True)
    t.start()
    for i in range(0, len(payload), 512):
        ser.write(payload[i:i + 512])
    ser.flush()
    t.join(timeout_s + 1.0)
    data = result.get("data", b"")
    if len(data) != n:
        print(f"WARNING: got {len(data)}/{n} bytes - resynchronising")
        drain(ser)
        return None
    return np.frombuffer(data, dtype=np.uint8).reshape(h, w)


def open_source(src):
    if src.isdigit():
        return cv2.VideoCapture(int(src)), False
    img = cv2.imread(src, cv2.IMREAD_COLOR)
    if img is not None:
        return img, True
    return cv2.VideoCapture(src), False


def main():
    ap = argparse.ArgumentParser(description="Live UART stream to the Cyclone III Sobel+Otsu design")
    ap.add_argument("--port", required=True, help="Serial port (COM3, /dev/ttyUSB0)")
    ap.add_argument("--baud", type=int, default=115200, help="Must match RTL BAUD_RATE (exact dividers: 115200, 1000000, 2000000)")
    ap.add_argument("--source", default="0", help="Webcam index, image or video path")
    ap.add_argument("--width", type=int, default=160, help="Must match RTL IMG_WIDTH")
    ap.add_argument("--height", type=int, default=120, help="Must match RTL IMG_HEIGHT")
    ap.add_argument("--mode", choices=["edges", "mag"], default="edges",
                    help="Position of DIP switch SW6.1 (open=edges, closed=mag); used only for --check")
    ap.add_argument("--check", action="store_true",
                    help="Compare every returned frame with the bit-accurate model (static image/--frames)")
    ap.add_argument("--frames", type=int, default=0, help="Stop after N frames (0 = run until 'q')")
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    ser = serial.Serial(port=args.port, baudrate=args.baud, bytesize=serial.EIGHTBITS,
                        parity=serial.PARITY_NONE, stopbits=serial.STOPBITS_ONE, timeout=0.2)
    time.sleep(0.2)
    drain(ser, 0.2, 2.0)

    cap, is_image = open_source(args.source)
    if not is_image and not cap.isOpened():
        raise SystemExit(f"Cannot open source: {args.source}")

    sent, model_hist, bad = 0, [], 0
    try:
        while True:
            if is_image:
                frame = cap
            else:
                ok, frame = cap.read()
                if not ok:
                    break
            gray = prepare_frame(frame, args.width, args.height, still=is_image)
            t0 = time.monotonic()
            out = stream_frame(ser, gray, args.baud)
            dt = time.monotonic() - t0
            if out is None:
                continue
            sent += 1
            if args.check:
                model_hist.append(clamp_for_link(gray))
                exp = process_frames(model_hist)[-1]
                ref = exp["edges"] if args.mode == "edges" else exp["mag"]
                nbad = int((ref != out).sum())
                bad += nbad
                print(f"frame {sent}: {nbad} mismatching pixels (model T used={exp['thr_used']}, next={exp['thr_next']})")
            if not args.no_display:
                combined = np.hstack([clamp_for_link(gray), out])
                disp = cv2.resize(combined, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
                cv2.putText(disp, f"gray | FPGA ({1.0 / max(dt, 1e-6):.1f} FPS @ {args.baud} Bd)", (8, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
                cv2.imshow("Cyclone III Sobel+Otsu", disp)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.frames and sent >= args.frames:
                break
    finally:
        ser.close()
        if not is_image:
            cap.release()
        cv2.destroyAllWindows()
    if args.check:
        print(f"CHECK {'PASS' if bad == 0 and sent else 'FAIL'}: {sent} frames, {bad} mismatching pixels")


if __name__ == "__main__":
    main()
