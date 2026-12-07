# Cyclone III live camera over the onboard USB-Blaster

In Quartus II 13.1 Programmer select the board, select video160.sof for 160 x 120 live motion or bulk_video.sof for 320 x 240 detail, enable Program/Configure and click Start. Both use virtual JTAG instance 0 and always return binary edges. Reprogram after cycling power. The legacy Check FPGA tab requires its own cyclone3_jtag_quality.sof.

Open Run-Demo.cmd in the repository root, select FPGA > Run Camera, enter 0 for the laptop camera or browse to a video. Set frames to 0 for continuous camera capture or the whole clip. Leave Show FPGA result selected. The left pane shows the prepared input and the right pane shows the returned FPGA image. Press Q in the preview or use Stop. A finite successful run saves the last verified frame. The application reads the actual image size from the programmed board.

The bulk-video design stores one grayscale frame, streams it through the project's two 3x3 windows, stores thinned strengths, calculates Otsu on the current frame, then classifies the stored strengths. The fallback threshold for a frame with no winning split is 40, independent of previous camera scenes. It returns one bit per output pixel. One persistent Quartus session exchanges blocks and Python checks every returned image against the reference before display. The latest captured camera frame is used at each iteration. Timing in the app excludes initial connection and camera opening.

Both Quartus projects are in quartus/. The Quartus assignments reference the shared filters in ../USB_Blaster_Quality/rtl and ../02_fpga_rtl. The Python reference and image preparation modules come from the sibling USB_Blaster_Quality/host folder. To repeat a bounded hardware check from the repository root in PowerShell:

    python .\Cyclone3\FPGA_Bulk_Video\host\live_video.py 0 --frames 60

At 320 x 240, tests with 1, 4 and 16 KiB writes achieved 4.08, 4.21 and 4.24 verified frames/s on the same 12-frame sequence without a preview. At 160 x 120, 60 decoded frames passed at 10.72 FPS with 4 KiB writes. Each rate is a recorded example for this laptop and board.
