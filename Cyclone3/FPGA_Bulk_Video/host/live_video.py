"""Live binary edges from the Cyclone III bulk-video bitstream."""
import argparse
from pathlib import Path
import secrets
import socket
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "USB_Blaster_Quality" / "host"))
from frame_input import prepare_frame
from quality_model import reference


class Link:
    def __init__(self, log, chunk):
        self.log = log
        self.chunk = chunk
        self.proc = self.sock = self.reader = None
        token = secrets.token_hex(16)
        exe = shutil.which("quartus_stp") or r"C:\altera\13.1\quartus\bin64\quartus_stp.exe"
        try:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                listener.listen(1)
                listener.settimeout(.25)
                port = listener.getsockname()[1]
                self.proc = subprocess.Popen([exe, "-t", str(HERE / "bulk.tcl"), str(port), token],
                                             stdout=log, stderr=subprocess.STDOUT,
                                             creationflags=subprocess.CREATE_NO_WINDOW)
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    if self.proc.poll() is not None:
                        raise RuntimeError(self.error())
                    try:
                        self.sock, _ = listener.accept()
                        break
                    except socket.timeout:
                        continue
                if self.sock is None:
                    raise RuntimeError("Timed out waiting for Quartus.")
            self.sock.settimeout(30)
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.reader = self.sock.makefile("rb")
            hello = self.line(128).split()
            if len(hello) != 3 or hello[:2] != [b"READY",token.encode()] or hello[2] not in (b"19200",b"76800"):
                raise RuntimeError("Invalid Quartus video session.")
            self.pixels = int(hello[2])
        except BaseException:
            self.close()
            raise

    def error(self):
        lines = Path(self.log.name).read_text(errors="replace").splitlines()
        return next((line for line in reversed(lines) if "VIDEO ERROR:" in line),
                    "Quartus closed the video session. See " + self.log.name)

    def line(self, limit):
        line = self.reader.readline(limit)
        if line.startswith(b"ERROR "):
            raise RuntimeError(line.decode(errors="replace").strip())
        if not line.endswith(b"\n"):
            raise RuntimeError(self.error())
        return line.rstrip(b"\r\n")

    def frame(self, gray):
        raw = gray.tobytes()
        chunks = [raw[i:i+self.chunk][::-1].hex() for i in range(0,len(raw),self.chunk)]
        self.sock.sendall((" ".join(chunks)+"\n").encode("ascii"))
        parts = self.line(self.pixels//4+1024).split()
        packed = b"".join(bytes.fromhex(part.decode("ascii"))[::-1] for part in parts)
        if len(packed) != gray.size//8:
            raise RuntimeError(f"Incomplete reply ({len(packed)} bytes)")
        return np.unpackbits(np.frombuffer(packed,np.uint8),bitorder="little").reshape(gray.shape)*255

    def close(self):
        if self.reader is not None:
            self.reader.close()
        if self.sock is not None:
            self.sock.close()
        if self.proc is not None:
            try:
                self.proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


class Camera:
    def __init__(self, index):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}. Close other camera applications.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
        self.condition = threading.Condition()
        self.seq = self.last = 0
        self.latest = None
        self.stopped = False
        self.worker = threading.Thread(target=self.capture, daemon=True)
        self.worker.start()

    def capture(self):
        try:
            while not self.stopped:
                ok, im = self.cap.read()
                if not ok:
                    break
                with self.condition:
                    self.seq += 1
                    self.latest = im
                    self.condition.notify_all()
        finally:
            self.cap.release()
            with self.condition:
                self.stopped = True
                self.condition.notify_all()

    def read(self):
        with self.condition:
            self.condition.wait_for(lambda: self.seq != self.last or self.stopped,timeout=8)
            if self.seq == self.last:
                return False, None
            self.last = self.seq
            return True, self.latest

    def release(self):
        self.stopped = True
        self.worker.join(timeout=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", default="0")
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--chunk", type=int, choices=(1024,4096,16384), default=4096)
    parser.add_argument("--output-dir", type=Path, default=HERE/"runs")
    args = parser.parse_args()
    if args.frames < 0:
        parser.error("--frames must be nonnegative")
    args.output_dir.mkdir(exist_ok=True, parents=True)
    run = Path(tempfile.mkdtemp(dir=args.output_dir.resolve(),prefix="video-"))
    print("Run directory:", run, flush=True)
    cap = None
    count = 0
    im = None
    camera = args.source.isdecimal()
    if not camera:
        if not Path(args.source).is_file():
            raise RuntimeError("Input file does not exist")
        im = cv2.imread(args.source)
    still = im is not None
    limit = 1 if still else args.frames
    with (run/'quartus.log').open('w') as log:
        link = Link(log,args.chunk)
        try:
            width,height = {76800:(320,240),19200:(160,120)}[link.pixels]
            if not still:
                cap = Camera(int(args.source)) if camera else cv2.VideoCapture(args.source)
                if not camera and not cap.isOpened():
                    raise RuntimeError("Could not open clip")
                if not camera and not limit:
                    declared = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    if not np.isfinite(declared) or declared < 1:
                        raise RuntimeError("Unknown clip length. Specify a frame count.")
                    limit = round(declared)
            started = time.perf_counter()
            while not limit or count < limit:
                if cap is not None:
                    ok, im = cap.read()
                    if not ok:
                        raise RuntimeError(f"Input ended after {count} verified frames")
                gray = prepare_frame(im,width,height,still=still)
                result = link.frame(gray)
                expected, _, threshold = reference(gray, 40)
                wrong = np.count_nonzero(expected!=result)
                if wrong:
                    for label, pixels in [('received',result),('expected',expected),('input',gray)]:
                        cv2.imwrite(str(run/(label+'.png')),pixels)
                    raise RuntimeError(f"{wrong} mismatching pixels on frame {count+1}. See {run}")
                count += 1
                fps = count/(time.perf_counter()-started)
                if count==1 or count%10==0:
                    print(f"Frame {count}, {gray.size} pixels matched, T={threshold}, {fps:.2f} FPS",flush=True)
                if not args.no_display:
                    preview = cv2.resize(np.hstack([gray,result]),(800,300),interpolation=cv2.INTER_NEAREST)
                    cv2.imshow("Input | Cyclone III live edges",preview)
                    if (cv2.waitKey(1) & 255) == ord('q') or cv2.getWindowProperty("Input | Cyclone III live edges",cv2.WND_PROP_VISIBLE)<1:
                        print(f"RUN STOPPED: {count} verified frames")
                        return 2
            output = run/'fpga-result.png'
            if not cv2.imwrite(str(output),result):
                raise RuntimeError("Could not save result")
            print(f"RESULT: {output}\nRUN PASS: {count}/{limit} frames verified, {fps:.2f} FPS")
        finally:
            link.close()
            if cap is not None: cap.release()
            if not args.no_display: cv2.destroyAllWindows()
    return 0


if __name__=="__main__":
    try:
        sys.exit(main())
    except (RuntimeError,OSError,ValueError,cv2.error) as err:
        sys.exit("CHECK FAIL: "+str(err))
