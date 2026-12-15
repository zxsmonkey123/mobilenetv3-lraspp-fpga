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

set out $build
set start $optimized
set threads 8
set_param general.maxThreads $threads
open_checkpoint $start
opt_design -control_set_merge
write_checkpoint [file join $out area_opt.dcp]
set rows [dict create]
foreach s [get_sites -filter {SITE_TYPE == SLICEL || SITE_TYPE == SLICEM}] {
 if {[regexp {SLICE_X([0-9]+)Y([0-9]+)} $s -> x y]} {dict lappend rows $y [list $x $s]}
}
set reserve {}
set n 0
foreach y [lsort -integer [dict keys $rows]] {
 set row [lsort -integer -index 0 [dict get $rows $y]]
 set cnt [expr {(($n+1)*5300)/[dict size $rows]-($n*5300)/[dict size $rows]}]
 foreach pair [lrange $row 0 [expr {$cnt-1}]] {lappend reserve [lindex $pair 1]}
 incr n
}
if {[llength $reserve]!=5300} {error "Bad slice reserve"}
set_property PROHIBIT true [get_sites $reserve]
set fd [open [file join $out reserved.txt] w]
puts $fd [join $reserve "\n"]
close $fd

report_utilization -file [file join $out utilization_opt.rpt]
set_clock_uncertainty -setup 0.2 [get_clocks clk_fpga_0]
set_clock_uncertainty -hold 0.055 [get_clocks clk_fpga_0]
puts "Implementation temporary setup=0.2 hold=0.055"
place_design -directive ExtraNetDelay_high
write_checkpoint [file join $out placed.dcp]
report_utilization -file [file join $out utilization_placed.rpt]
report_timing_summary -delay_type min_max -report_unconstrained -file [file join $out timing_placed.rpt]
phys_opt_design -directive AggressiveFanoutOpt
write_checkpoint [file join $out preroute_physopt.dcp]
report_utilization -file [file join $out utilization_preroute_physopt.rpt]
report_timing_summary -delay_type min_max -report_unconstrained -file [file join $out timing_preroute_physopt.rpt]
route_design -directive Explore -tns_cleanup
write_checkpoint [file join $out routed.dcp]
report_utilization -file [file join $out utilization_routed.rpt]
report_timing_summary -delay_type min_max -report_unconstrained -file [file join $out timing_routed.rpt]
phys_opt_design
set_clock_uncertainty -setup 0.050 [get_clocks clk_fpga_0]
set_clock_uncertainty -hold 0.000 [get_clocks clk_fpga_0]
puts "Implementation restored setup=0.050 hold=0.000"
write_checkpoint [file join $out system.dcp]
report_utilization -file [file join $out utilization_system.rpt]
report_timing_summary -delay_type min_max -max_paths 20 -file [file join $out timing.rpt]
report_utilization -file [file join $out utilization.rpt]
report_utilization -hierarchical -file [file join $out hierarchy.rpt]
report_design_analysis -congestion -file [file join $out congestion.rpt]
report_timing -max_paths 12 -file [file join $out critical.rpt]
report_drc -file [file join $out drc.rpt]
report_route_status -file [file join $out route_status.rpt]
set marker [open [file join $out acceptance.txt] w]
set clock [get_clocks clk_fpga_0]
set actual [expr {1000.0 / [get_property PERIOD $clock]}]
foreach delay {max min} {
    set path [lindex [get_timing_paths -delay_type $delay -max_paths 1] 0]
    if {$path eq ""} {error "Missing $delay timing path"}
    set margin($delay) [get_property SLACK $path]
}
puts $marker [format "requested_mhz=125\nactual_mhz=%.6f\nWNS_ns=%s\nWHS_ns=%s" $actual $margin(max) $margin(min)]
close $marker
if {abs($actual-125.0)>0.02 || $margin(max)<0 || $margin(min)<0} {
    error "Release timing failed: $actual MHz, $margin(max) / $margin(min) ns"
}
set bit [file join $out system.bit]
write_bitstream -file $bit
write_sysdef -hwdef $hwdef -bitfile $bit -file [file join $out system.hdf]
