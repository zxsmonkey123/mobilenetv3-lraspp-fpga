set here [file dirname [file normalize [info script]]]
open_project -reset resize_dynamic_hls
set_top spatialops
add_files [file join $here spatialops.cpp]
add_files -tb [file join $here test_resize_dynamic.cpp]
open_solution -reset solution
set_part xc7z020clg484-2
create_clock -period 8
csim_design -O
csynth_design
cosim_design -rtl verilog -tool xsim
exit
