set here [file dirname [file normalize [info script]]]
set root [file normalize [file join $here ../..]]
file mkdir [file join $root fpga build]
cd [file join $root fpga build]
set mhz 150
source [file join $root scripts fastscnn_variant.tcl]
open_project -reset $mask_hls
set_top maskpost
add_files [file join $here maskpost.cpp]
add_files -tb [file join $here test_maskpost.cpp]
open_solution -reset solution
set_part xc7z020clg484-2
create_clock -period 6.667 -name default
csim_design
csynth_design
export_design -format ip_catalog -vendor local.fpga -library user -version 1.0
exit
