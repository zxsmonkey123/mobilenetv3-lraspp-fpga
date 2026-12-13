set here [file dirname [file normalize [info script]]]
set root [file normalize [file join $here ../..]]
file mkdir [file join $root fpga build]
cd [file join $root fpga build]
set lanes $::env(MOBILENET_GATE_LANES)
if {$lanes ni {4 8}} {error "Expected 4 or 8 gate lanes"}
set name hls_gate64_$lanes
set flags "-DGATE_LANES=$lanes"
if {[info exists ::env(MOBILENET_GATE_POOL_SERIAL)] && $::env(MOBILENET_GATE_POOL_SERIAL) eq "1"} {
    append name q
    append flags " -DSERIAL_POOL_OUTPUT"
}
if {[info exists ::env(MOBILENET_GATE_BURST)] && $::env(MOBILENET_GATE_BURST) eq "1"} {
    append name b
    append flags " -DGATE_WIDE_BURST -DGATE_APPLY_LANES=2"
}
append name "_05"
open_project -reset $name
set_top channelgate
add_files [file join $here channelgate.cpp] -cflags $flags
open_solution -reset solution
set_part xc7z020clg484-2
create_clock -period 8 -name default
csynth_design
export_design -format ip_catalog -vendor local.fpga -library user -version 1.0
exit
