set root [file dirname [file dirname [file normalize [info script]]]]
if {$argc ni {1 2} || [lindex $argv 0] ni {75 100 112 118 125 133 148 150}} {error "Expected target PL MHz and optional build directory"}
set mhz [lindex $argv 0]
source [file join $root scripts fpga_variant.tcl]
set build [file join $root fpga build $build_name]
if {$argc == 2} {set build [file normalize [lindex $argv 1]]}
set standalone [file exists [file join $build system.dcp]]
if {$standalone} {
    open_checkpoint [file join $build system.dcp]
} else {
    open_project [file join $build vivado system.xpr]
    open_run impl_1
}
if {[llength [get_clocks -quiet clk_fpga_0]] != 1} {error "Missing AX7021B FCLK0 timing clock"}
if {$mhz == 118 && abs([get_property PERIOD [get_clocks clk_fpga_0]]-8.4375)>0.001} {error "Unexpected derated period"}
if {$mhz == 112 && abs([get_property PERIOD [get_clocks clk_fpga_0]]-8.888)>0.001} {error "Unexpected derated period"}
if {$mhz == 125 && abs([get_property PERIOD [get_clocks clk_fpga_0]]-8.000)>0.001} {error "Unexpected 125 MHz period"}
read_xdc [file join $root fpga constraints accelerator.xdc]
report_timing_summary -delay_type min_max -report_unconstrained -max_paths 10 -file [file join $build final_timing.rpt]
report_route_status -file [file join $build final_route_status.rpt]
report_clock_interaction -file [file join $build final_clock_interaction.rpt]
check_timing -verbose -file [file join $build final_check_timing.rpt]
set fh [open [file join $build final_check_timing.rpt] r]
set checks [read $fh]
close $fh
if {![regexp {There are 0 register/latch pins with no clock\.} $checks] ||
    ![regexp {There are 0 pins that are not constrained for maximum delay\.} $checks]} {
    error "Clock or internal timing constraint coverage failed"
}
set fh [open [file join $build final_route_status.rpt] r]
set routing [read $fh]
close $fh
if {![regexp {nets with routing errors\.*\s*:\s*0\s*:} $routing]} {
    error "Incomplete routing"
}
report_drc -file [file join $build final_drc.rpt]
set bad [get_drc_violations -quiet -filter {SEVERITY == Error || SEVERITY == {Critical Warning}}]
foreach delay {max min} {
    set path [lindex [get_timing_paths -delay_type $delay -max_paths 1] 0]
    if {$path eq ""} {error "No $delay path"}
    set margin($delay) [get_property SLACK $path]
}
puts "FINAL_TIMING WNS=$margin(max) WHS=$margin(min) critical_drc=[llength $bad]"
if {$margin(max)<0 || $margin(min)<0 || [llength $bad]} {error "Implementation acceptance failed"}
report_utilization -file [file join $build final_utilization.rpt]
set dsp [llength [get_cells -hier -filter {REF_NAME == DSP48E1}]]
if {$dsp<1 || $dsp>220} {error "Unexpected DSP count: $dsp"}
if {!$standalone} {write_checkpoint -force [file join $build system.dcp]}
set marker [open [file join $build signoff_pass.txt] w]
puts $marker "WNS_ns=$margin(max)"
puts $marker "WHS_ns=$margin(min)"
puts $marker "critical_drc=[llength $bad]"
puts $marker "DSP=$dsp"
close $marker
if {$standalone} {close_design} else {close_project}

