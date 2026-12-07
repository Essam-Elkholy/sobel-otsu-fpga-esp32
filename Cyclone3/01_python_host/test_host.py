"""Host-side self-test WITHOUT hardware: a fake serial port emulates the FPGA with hw_model.
Verifies SOF framing, clamping, byte counts, resynchronisation and model agreement.
Run: python3 test_host.py"""
import threading
import numpy as np
from hw_model import SOF, clamp_for_link, process_frames, DEFAULT_THRESH
import live_stream_cyclone3 as host

class FakeFpga:
    """Behavioural stand-in for the board (edges mode)."""
    def __init__(self, w, h, drop_after=None):
        self.w, self.h, self.rx, self.tx = w, h, bytearray(), bytearray()
        self.frames, self.drop_after = [], drop_after
        self.in_waiting = 0
        self.lock = threading.Lock()   # the real serial driver is thread-safe; the fake must be too
    def write(self, b):
        self.rx.extend(b)
        n = self.w * self.h
        while True:
            if SOF not in self.rx: self.rx.clear(); return
            i = self.rx.index(SOF)
            if len(self.rx) - i - 1 < n: return
            px = np.frombuffer(bytes(self.rx[i + 1:i + 1 + n]), np.uint8).reshape(self.h, self.w)
            del self.rx[:i + 1 + n]
            assert SOF not in px.tobytes(), "0xFF leaked into pixel data"
            self.frames.append(px.copy())
            out = process_frames(self.frames)[-1]["edges"].tobytes()
            if self.drop_after is not None and len(self.frames) == 2: out = out[:self.drop_after]
            with self.lock:
                self.tx.extend(out); self.in_waiting = len(self.tx)
    def read(self, k=1):
        with self.lock:
            d = bytes(self.tx[:k]); del self.tx[:k]; self.in_waiting = len(self.tx); return d
    def flush(self): pass
    def reset_input_buffer(self):
        with self.lock:
            self.tx.clear(); self.in_waiting = 0

def main():
    w, h = 32, 24
    rng = np.random.default_rng(0)
    f = FakeFpga(w, h)
    imgs = [rng.integers(0, 256, (h, w), dtype=np.uint8) for _ in range(3)]
    imgs[0][:] = 255                      # all-white frame must not emit 0xFF as pixel data
    for i, g in enumerate(imgs):
        out = host.stream_frame(f, g, 115200)
        exp = process_frames([clamp_for_link(x) for x in imgs[:i + 1]])[-1]["edges"]
        assert out is not None and (out == exp).all(), f"frame {i} mismatch"
    print("PASS: framing/clamping/model agreement over 3 frames")
    # short return -> host must time out, resync and not crash
    import time
    host_timeout_backup = host.read_exact
    host.read_exact = lambda ser, n, timeout_s: host_timeout_backup(ser, n, 0.3)
    f2 = FakeFpga(w, h, drop_after=100)
    host.stream_frame(f2, imgs[1], 115200)                       # frame 1 ok
    r = host.stream_frame(f2, imgs[2], 115200)                   # frame 2 truncated
    assert r is None and f2.in_waiting == 0
    print("PASS: truncated frame detected, input flushed")

if __name__ == "__main__":
    main()
