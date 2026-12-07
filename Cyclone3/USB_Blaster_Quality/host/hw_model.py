from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fpga_model import (DEFAULT_THRESH, SOF, bgr_to_gray_bt601, clamp_for_link,
    otsu_hw, process_frames, reference_sobel_otsu, sobel_mag_hw)
