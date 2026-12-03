set here [file dirname [file normalize [info script]]]
set root [file normalize [file join $here ../..]]
cd [file join $root fpga build]
set lanes $::env(MOBILENET_GATE_LANES)
if {$lanes ni {4 8}} {error "Expected 4 or 8 gate lanes"}
set name hls_gate_safe_cosim_$lanes
set flags "-DGATE_LANES=$lanes"
if {[info exists ::env(MOBILENET_GATE_POOL_SERIAL)] && $::env(MOBILENET_GATE_POOL_SERIAL) eq "1"} {
    append name q
    append flags " -DSERIAL_POOL_OUTPUT"
}
if {[info exists ::env(MOBILENET_GATE_BURST)] && $::env(MOBILENET_GATE_BURST) eq "1"} {
    append name b
    append flags " -DGATE_WIDE_BURST"
}
append name "_05"
open_project -reset $name
set_top channelgate
add_files [file join $here channelgate.cpp] -cflags $flags
set package [file normalize $::env(MOBILENET_ROM_PACKAGE)]
add_files -tb [file join $here test_gate.cpp] -cflags "-I$package -I[file join $root board]"
open_solution -reset solution
set_part xc7z020clg484-2
create_clock -period 8
csim_design -O
csynth_design
cosim_design -rtl verilog -tool xsim
exit
