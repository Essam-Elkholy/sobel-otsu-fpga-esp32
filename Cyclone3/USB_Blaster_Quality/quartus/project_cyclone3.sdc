create_clock -name clk_50m -period 20.000 [get_ports clk_50m]
derive_clock_uncertainty
set_false_path -from [get_ports {rst_n sw_mode}]
set_false_path -to [get_ports {led[*]}]
