#!/usr/bin/env python3
"""Run the self-checking regression with Icarus Verilog (or ModelSim via run_sim.do).
Usage: python3 run_tests.py [--quick]   (run from 04_simulation/)"""
import os, subprocess, sys, re, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
RTL = os.path.join(HERE, "..", "02_fpga_rtl")
PY  = os.path.join(HERE, "..", "01_python_host")
SRC = [os.path.join(RTL, f) for f in ("top_cyclone3_sobel_otsu.v", "uart_rx_tx.v", "sync_fifo.v",
       "line_buffer_3x3.v", "sobel_kernel.v", "otsu_dynamic_threshold.v")] + [os.path.join(HERE, "tb_top_uart.v")]

# name, generator args, tb params
CASES = [
 ("rect",     "--kind rect  --width 16 --height 12 --frames 3", dict(BAUD=5000000)),
 ("const",    "--kind const --width 16 --height 12 --frames 3", dict(BAUD=5000000)),
 ("noise",    "--kind noise --width 16 --height 12 --frames 4 --seed 3", dict(BAUD=5000000)),
 ("white",    "--kind white --width 16 --height 12 --frames 3", dict(BAUD=5000000)),
 ("blobs",    "--kind blobs --width 20 --height 15 --frames 4 --seed 5", dict(BAUD=5000000, MODE=0)),
 ("noise_115k","--kind noise --width 12 --height 8 --frames 3 --seed 4", dict(BAUD=115200)),
 ("badstop",  "--kind rect --width 16 --height 12 --frames 3", dict(BAUD=5000000, BADSTOP=1)),
 ("grad_1stop_fast","--kind gradient --width 16 --height 12 --frames 3", dict(BAUD=5000000, PPM=20000)),   # host +2 %, 1 stop bit
 ("grad_2stop_slow","--kind gradient --width 16 --height 12 --frames 3", dict(BAUD=5000000, PPM=-20000, STOPS=2)),
 ("rect_midreset","--kind rect --width 16 --height 12 --frames 3", dict(BAUD=5000000, MIDRESET=1)),
 ("blobs_mag","--kind blobs --width 20 --height 15 --frames 3 --seed 9", dict(BAUD=2000000, MODE=0)),
]
FULL = [("full160x120","--kind blobs --width 160 --height 120 --frames 2 --seed 11", dict(BAUD=5000000))]

def run(name, gen, params, scratch):
    d = os.path.join(HERE, "vectors", name)
    subprocess.check_call([sys.executable, "gen_test_vectors.py", "--name", name] + gen.split(),
                          cwd=PY, stdout=subprocess.DEVNULL)
    w = int(re.search(r"--width (\d+)", gen).group(1)); h = int(re.search(r"--height (\d+)", gen).group(1))
    nf = int(re.search(r"--frames (\d+)", gen).group(1))
    p = dict(W=w, H=h, NF=nf); p.update(params)
    exe = os.path.join(scratch, f"sim_{name}")
    cmd = ["iverilog", "-g2005", "-o", exe] + [f"-Ptb_top_uart.{k}={v}" for k, v in p.items()] + SRC
    subprocess.check_call(cmd)
    r = subprocess.run(["vvp", exe, f"+VEC={d}"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=1500)
    line = [l for l in r.stdout.splitlines() if "TB_RESULT" in l or "MISMATCH" in l or l.startswith("FAIL")]
    ok = any("TB_RESULT: PASS" in l for l in line)
    print(("PASS " if ok else "FAIL ") + name, "|", "; ".join(line[-3:]) if not ok else line[-1].split("(")[1].rstrip(")"))
    return ok

def run_otsu_unit(scratch):
    subprocess.check_call([sys.executable, "gen_otsu_unit.py"], cwd=PY, stdout=subprocess.DEVNULL)
    src = [os.path.join(RTL, "otsu_dynamic_threshold.v"), os.path.join(HERE, "tb_otsu_unit.v")]
    subprocess.check_call(["iverilog", "-g2005", "-o", os.path.join(scratch, "sim_otsu_unit")] + src)
    r = subprocess.run(["vvp", os.path.join(scratch, "sim_otsu_unit"), "+VEC=" + os.path.join(HERE, "vectors", "otsu_unit")],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True)
    ok = "TB_RESULT: PASS" in r.stdout
    print(("PASS " if ok else "FAIL ") + "otsu_unit (back-to-back histogram)", "|", r.stdout.strip().splitlines()[-1])
    return ok

if __name__ == "__main__":
    cases = CASES + ([] if "--quick" in sys.argv else FULL)
    with tempfile.TemporaryDirectory() as scratch:
        results = [run_otsu_unit(scratch)] + [run(*c, scratch) for c in cases]
    print(f"\n{sum(results)}/{len(results)} test cases passed")
    sys.exit(0 if all(results) else 1)
