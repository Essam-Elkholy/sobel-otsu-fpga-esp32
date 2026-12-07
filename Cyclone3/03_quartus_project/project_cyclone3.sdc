# File: project_cyclone3.sdc
# Synopsys Design Constraints for Altera Cyclone III (50 MHz system clock, Y5 oscillator)

create_clock -name clk_50m -period 20.000 [get_ports {clk_50m}]
derive_clock_uncertainty

# All of the following ports are asynchronous to clk_50m and are captured by the design's own
# 2-FF synchronisers (rst_n -> rst_ff[], sw_mode -> mode_ff[], uart_rx -> rx_sync1/2) or
# are slow human/UART-timed outputs. The false paths therefore end at (or start from) the pin
# only; every internal register-to-register path, including the synchronised reset
# (recovery/removal) and the FIFO/histogram RAM paths, remains fully timed.
set_false_path -from [get_ports {rst_n sw_mode uart_rx}]
set_false_path -to   [get_ports {uart_tx led[*]}]
