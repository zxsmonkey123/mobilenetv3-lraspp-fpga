set here [file dirname [file normalize [info script]]]
set root [file normalize [file join $here ../..]]
file mkdir [file join $root fpga build]
cd [file join $root fpga build]
open_project -reset hls_spatial64
set_top spatialops
add_files [file join $here spatialops.cpp]
open_solution -reset solution
set_part xc7z020clg484-2
create_clock -period 8 -name default
csynth_design
export_design -format ip_catalog -vendor local.fpga -library user -version 1.0
exit

