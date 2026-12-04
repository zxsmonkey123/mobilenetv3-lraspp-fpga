set root [file dirname [file dirname [file normalize [info script]]]]
set mhz 125
source [file join $root scripts fpga_variant.tcl]
set build [file join $root fpga build $build_name]
set optimized [file join $build vivado system.runs impl_1 system_wrapper_opt.dcp]
if {![file isfile $optimized]} {error "Missing release input: $optimized"}
set hwdef [file join $build system.hwdef]
foreach name {system.hwdef system.dcp system.bit system.hdf signoff_pass.txt} {
    if {[file exists [file join $build $name]]} {error "Existing release output: $name"}
}

open_project [file join $build vivado system.xpr] -read_only
open_run synth_1
write_hwdef -file $hwdef
close_project

open_checkpoint $optimized
place_design -directive ExtraNetDelay_high
phys_opt_design -directive AggressiveFanoutOpt
route_design -directive Explore -tns_cleanup
phys_opt_design
report_timing_summary -delay_type min_max -max_paths 20 -file [file join $build timing.rpt]
report_utilization -file [file join $build utilization.rpt]
write_checkpoint [file join $build system.dcp]
foreach delay {max min} {
    set path [lindex [get_timing_paths -delay_type $delay -max_paths 1] 0]
    if {$path eq ""} {error "Missing $delay timing path"}
    set margin($delay) [get_property SLACK $path]
}
set clock [get_clocks -quiet clk_fpga_0]
if {[llength $clock] != 1} {error "Missing FCLK0 clock"}
set actual [expr {1000.0 / [get_property PERIOD $clock]}]
if {abs($actual - 125.0) > 0.02} {error "Unexpected FCLK0: $actual MHz"}
set marker [open [file join $build acceptance.txt] w]
puts $marker [format "requested_mhz=125\nactual_mhz=%.6f\nWNS_ns=%s\nWHS_ns=%s" $actual $margin(max) $margin(min)]
close $marker
if {$margin(max) < 0 || $margin(min) < 0} {error "Release timing failed: $margin(max) / $margin(min) ns"}
set bit [file join $build system.bit]
write_bitstream -file $bit
write_sysdef -hwdef $hwdef -bitfile $bit -file [file join $build system.hdf]
