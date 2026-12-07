# ModelSim/Questa script for the self-checking UART-level testbench.
# Usage (from 04_simulation/, after generating vectors with 01_python_host/gen_test_vectors.py
#        or prepare_image_gray.py --sim-vectors NAME):
#   do run_sim.do                      ;# default: vectors/rect, 16x12, 3 frames, 5 MBd
#   set VEC test_jpg; set W 160; set H 120; set NF 2; do run_sim.do
if {![info exists VEC]}  {set VEC rect}
if {![info exists W]}    {set W 16}
if {![info exists H]}    {set H 12}
if {![info exists NF]}   {set NF 3}
if {![info exists BAUD]} {set BAUD 5000000}   ;# 115200 = real rate (slow); fast baud only shortens simulation
if {![info exists MODE]} {set MODE 1}         ;# sw_mode: 1 = binary edges, 0 = Sobel magnitude

vlib work
vlog -work work ../02_fpga_rtl/top_cyclone3_sobel_otsu.v ../02_fpga_rtl/uart_rx_tx.v \
     ../02_fpga_rtl/sync_fifo.v ../02_fpga_rtl/line_buffer_3x3.v ../02_fpga_rtl/sobel_kernel.v \
     ../02_fpga_rtl/otsu_dynamic_threshold.v tb_top_uart.v tb_otsu_unit.v

# Unit test of the Otsu block with back-to-back input (needs vectors/otsu_unit from gen_otsu_unit.py)
# vsim -c work.tb_otsu_unit +VEC=vectors/otsu_unit -do "run -all; quit"

vsim -t 1ps -GW=$W -GH=$H -GNF=$NF -GBAUD=$BAUD -GMODE=$MODE +VEC=vectors/$VEC work.tb_top_uart
add wave -r /tb_top_uart/dut/*
run -all
# The testbench prints TB_RESULT: PASS or FAIL and stops with $finish.
