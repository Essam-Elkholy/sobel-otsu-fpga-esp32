"""Offline EDG2 host regression tests. No Quartus session or FPGA is opened."""
import contextlib
import csv
import io
from pathlib import Path
import sys
import tempfile
import tkinter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

HOST = Path(__file__).resolve().parents[1] / "host"
sys.path.insert(0, str(HOST))
import send_image as sender
from quality_model import reference


class StubQuartus:
    """Simulate the vendor process boundary, including malformed replies."""
    def __init__(self, cmd, fault):
        src, dst, exp = map(Path, cmd[-3:])
        assert len(src.read_bytes().splitlines()) == sender.BLOCKS
        rows = exp.read_bytes().splitlines()
        self.stdout = io.StringIO("EDG2 ERROR: bridge timeout\n" if fault == "timeout" else "")
        self.rc = int(fault == "timeout")
        if fault == "flip":
            # Flip the low bit of byte 18 in raster order, block 1 lane 2.
            i = 2 * 8 + 7
            rows[1] = rows[1][:i] + (b"1" if rows[1][i:i+1] == b"0" else b"0") + rows[1][i+1:]
        if fault == "short":
            rows.pop()
        if fault == "bad":
            rows[0] = b"x"*128
        if not self.rc:
            dst.write_bytes(b"\n".join(rows))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def wait(self):
        return self.rc


class HostTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.args = SimpleNamespace(image=str(HOST/"E-JUST-logo.jpg"), camera=False, mode="edges",
                                    frames=1, output_dir=self.tmp, quartus_stp="fake", no_display=True)

    def run_host(self, faults):
        faults = iter(faults)
        buf = io.StringIO()
        with patch.object(sender.subprocess, "Popen",
                          side_effect=lambda cmd, **kw: StubQuartus(cmd,next(faults))), contextlib.redirect_stdout(buf):
            rc = sender.run_check(self.args)
        log = buf.getvalue()
        run = Path(next(line.split(": ",1)[1] for line in log.splitlines() if line.startswith("Run directory:")))
        return rc, run, log

    def test_pass_mismatch_and_stale_preview(self):
        rc, run1, log = self.run_host(["ok"])
        self.assertEqual(rc, 0, log)
        self.assertIn("RUN PASS: 1/1",log)
        last = (run1/"fpga-result.png").read_bytes()
        self.assertEqual(last, (self.tmp/"fpga-result.png").read_bytes())
        rc, run2, log = self.run_host(["flip"])
        self.assertEqual(rc, 1, log)
        self.assertNotIn("RESULT:",log)
        self.assertIn(f"DIAGNOSTICS: {run2}",log)
        self.assertFalse((run2/"fpga-result.png").exists())
        self.assertEqual(last, (self.tmp/"fpga-result.png").read_bytes())
        with (run2/"mismatches.csv").open() as f: records=list(csv.DictReader(f))
        self.assertEqual(len(records), 1)
        self.assertEqual([records[0][k] for k in ("x","y","block","lane")], ["18","0","1","2"])
        diff=cv2.imread(str(run2/"diff.png"),cv2.IMREAD_GRAYSCALE)
        self.assertEqual(np.count_nonzero(diff),1)
        self.assertEqual(int(diff[0,18]),255)
        for name in ("input.png","expected.png","fpga-failed.png","run.log"):
            self.assertTrue((run2/name).is_file())

    def test_link_errors(self):
        for fault,reason in [("short","4799/4800"),("bad","128 binary digits"),("timeout","bridge timeout")]:
            with self.subTest(fault=fault):
                rc, run, log=self.run_host([fault])
                self.assertEqual(rc,1,log)
                self.assertIn(reason,log.splitlines()[-1])
                self.assertTrue((run/"expected.png").is_file())
                self.assertNotIn("DIAGNOSTICS:",log)
                self.assertNotIn("RESULT:",log)

    def test_clip_counts(self):
        path=self.tmp/"clip.avi"
        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),10,(64,48))
        self.assertTrue(writer.isOpened())
        for n in range(3):
            img=np.zeros((48,64,3),np.uint8)
            img[4+n:38,8:48]=200
            writer.write(img)
        writer.release()
        self.args.image=str(path)
        for n,faults,rc_want,label in [
            (3,["ok"]*3,0,"RUN PASS: 3/3"),
            (4,["ok"]*3,1,"3/4 frames verified"),
            (3,["ok","flip"],1,"1/3 frames verified"),
            (0,["ok"]*3,0,"RUN PASS: 3/3")]:
            with self.subTest(n=n,faults=faults):
                self.args.frames=n
                rc, run, log=self.run_host(faults)
                self.assertEqual(rc,rc_want,log)
                self.assertIn(label,log)
                self.assertEqual((run/"fpga-result.png").exists(),rc == 0)

    def test_sparse_threshold_depends_on_history(self):
        # Treat gray as already prepared. Test the comparison path after USB input preparation.
        gray=np.zeros((240,320),np.uint8)
        gray[0,0]=250
        calls=[]
        threshold=40
        real_prepare=sender.prepare_frame
        def board(gray,expected,args,run,log):
            nonlocal threshold
            result,_,threshold=reference(gray,threshold)
            np.testing.assert_array_equal(expected,result)
            calls.append(run.name)
            return result
        def prepare(image,*args,**kw):
            return image if image.ndim==2 else real_prepare(image,*args,**kw)
        with patch.object(sender,"verify",side_effect=board),patch.object(sender,"prepare_frame",side_effect=prepare):
            _,_,known=sender.check_frame(gray,True,self.args,self.tmp,lambda line:None,None)
            self.assertEqual(known,155)
            self.assertEqual(calls,["threshold-prime",self.tmp.name])
            _,_,known=sender.check_frame(gray,True,self.args,self.tmp,lambda line:None,known)
            self.assertEqual(known,155)
            self.assertEqual(len(calls),3)

    def test_tcl_handshake(self):
        # Exercise the actual Tcl body against registered stand-ins for the Quartus primitives.
        tcl=tkinter.Tcl()
        src=self.tmp/"input.txt"
        rows_for_test=np.arange(76800,dtype=np.uint32).astype(np.uint8)
        sender.write_blocks(src,rows_for_test)
        out=self.tmp/"reply.txt"
        tcl.setvar("quartus(args)",tcl.call("list",str(src),str(out),str(src)))
        tcl.eval("""
            proc load_package {args} {}
            proc get_hardware_names {} {return h}
            proc get_device_names {args} {return d}
            proc get_insystem_source_probe_instance_info {args} {return {{0 130 257 EDG2}}}
            proc start_insystem_source_probe {args} {}
            proc end_insystem_source_probe {} {}
            set ack 0
            set block [string repeat 0 128]
            set writes 0
            proc write_source_data {args} {
                set word [lindex $args end]
                if {[string length $word] != 130 || [string index $word 0] == $::ack} {error "bad toggle"}
                if {[string index $word 1] != ($::writes % 4800 == 0)} {error "bad marker"}
                incr ::writes
                set ::ack [string index $word 0]
                set ::block [string range $word 2 end]
            }
            proc read_probe_data {args} {return "$::ack$::block$::block"}
        """)
        script=(HOST/"transfer.tcl").read_text()
        tcl.eval(script)
        self.assertEqual(int(tcl.getvar("writes")),9600)
        self.assertEqual(src.read_bytes().splitlines(),out.read_bytes().splitlines())
        tcl.eval('proc read_probe_data {args} {return "$::ack[string repeat x 256]"}')
        with self.assertRaisesRegex(tkinter.TclError,"pass 1/2, block 0.*integrity"):
            tcl.eval(script)


if __name__=="__main__":
    unittest.main()
