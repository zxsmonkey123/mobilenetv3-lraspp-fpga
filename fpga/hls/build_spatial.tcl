set here [file dirname [file normalize [info script]]]
set root [file normalize [file join $here ../..]]
file mkdir [file join $root fpga build]
cd [file join $root fpga build]
set name hls_spatial64
set flags ""
if {[info exists ::env(MOBILENET_SPATIAL_MIXED_DSP)] && $::env(MOBILENET_SPATIAL_MIXED_DSP) eq "1"} {
    append name m
    set flags "-DSPATIAL_MIXED_DSP"
}
if {[info exists ::env(MOBILENET_SPATIAL_SPLIT_DSP)] && $::env(MOBILENET_SPATIAL_SPLIT_DSP) eq "1"} {
    set name hls_spatial64s
    set flags "-DSPATIAL_SPLIT_DSP"
}
open_project -reset $name
set_top spatialops
add_files [file join $here spatialops.cpp] -cflags $flags
open_solution -reset solution
set_part xc7z020clg484-2
create_clock -period 8 -name default
csynth_design
export_design -format ip_catalog -vendor local.fpga -library user -version 1.0
exit

