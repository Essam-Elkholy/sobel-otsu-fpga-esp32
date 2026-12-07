from pathlib import Path
import os,sys,subprocess,tempfile
import cv2
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"host"))
from hw_model import clamp_for_link, otsu_hw, reference_sobel_otsu, bgr_to_gray_bt601
from quality_model import gradients
from frame_input import prepare_frame
logo=cv2.imread(str(root/"host/E-JUST-logo.jpg"))
photo=cv2.imread(str(root/"host/test.jpg"))
def frame(img): return clamp_for_link(prepare_frame(img,320,240))
def write_blocks(name,data): Path(name).write_text("\n".join(b.tobytes().hex() for b in data.reshape(-1,16)))
with tempfile.TemporaryDirectory() as tmp:
    work=Path(tmp)
    def run(cmd): return subprocess.run(cmd,cwd=work,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=True).stdout
    run(["vlib","work"])
    run(["vlog",*sorted((root/"rtl").glob("*.v")),root.parent/"02_fpga_rtl/sync_fifo.v",root.parent/"02_fpga_rtl/otsu_dynamic_threshold.v",root/"tests/quality_tb.v"])
    for case,g,mode in [("logo",frame(logo),"edges"),("photo",frame(photo),"edges"),
                        ("random",np.random.default_rng(31).integers(0,255,(240,320),dtype=np.uint8),"mag"),
                        ("flat",np.full((240,320),254,np.uint8),"edges")]:
        thin,mag=gradients(g); t=otsu_hw(thin,40)
        exp=[mag if mode=="mag" else np.uint8(thin>used)*255 for used in (40,t,t)]
        write_blocks(work/"stim.hex",g);write_blocks(work/"expected.hex",np.concatenate(exp))
        result=run(["vsim","-c","work.tb",*(["+MAG"] if mode=="mag" else []),"-do","run -all; quit -f"])
        if "PASS 230400" not in result: raise RuntimeError(result[-3000:])
        print(case,mode,"PASS 230400 pixels",flush=True)
        if case=="logo":
            returned=np.frombuffer(bytes.fromhex((work/"returned.hex").read_text()),np.uint8).reshape(240,320)
            cv2.imwrite(str(root/"tests/logo-modelsim.png"),returned)
            old_gray=clamp_for_link(bgr_to_gray_bt601(cv2.resize(logo,(160,120),interpolation=cv2.INTER_AREA)))
            uart_gray=clamp_for_link(prepare_frame(logo,160,120))
            panels=[]
            for title,out in [("Previous JTAG / model",reference_sobel_otsu(old_gray)[1]),
                              ("D: UART / model",reference_sobel_otsu(uart_gray)[1]),
                              ("New JTAG / ModelSim",returned)]:
                panel=cv2.resize(out,(320,240),interpolation=cv2.INTER_NEAREST)
                panel=cv2.copyMakeBorder(panel,32,0,0,0,cv2.BORDER_CONSTANT,value=35)
                cv2.putText(panel,title,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.54,255,1,cv2.LINE_AA)
                panels.append(panel)
            cv2.imwrite(str(root/"tests/logo-comparison.png"),np.hstack(panels))
