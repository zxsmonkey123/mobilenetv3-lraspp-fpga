proc worst_slack {delay} {
    set path [lindex [get_timing_paths -delay_type $delay -sort_by slack -max_paths 1] 0]
    if {$path eq ""} { error "Missing $delay timing path" }
    return [get_property SLACK $path]
}

# Final export reopens only the selected signed-off checkpoint.
if {$argc == 4 && [lindex $argv 0] eq "bitstream"} {
    lassign $argv mode dcp bitstream threads
    set_param general.maxThreads $threads
    open_checkpoint $dcp
    write_bitstream -force $bitstream
    exit 0
}

if {$argc != 9} {
    error "Expected dcp out_dir opt_d place_d phys_d route_d over_ns post_route_iters threads"
}
lassign $argv dcp out_dir opt_d place_d phys_d route_d over_ns post_route_iters threads
set_param general.maxThreads $threads
open_checkpoint $dcp
set clk [get_clocks clk_fpga_0]
if {[llength $clk] != 1 || abs([get_property PERIOD $clk] - 8.0) > 0.0001} {
    error "Expected clk_fpga_0 at 125 MHz (8.000 ns)"
}
if {[llength [get_cells -quiet -hierarchical -filter {IS_BLACKBOX == 1}]]} {
    error "Unlinked IP in input DCP; export a linked post_synth.dcp first"
}
set_clock_uncertainty -setup 0.05 $clk
if {$over_ns > 0} {
    set_clock_uncertainty -setup [expr {0.05 + $over_ns}] $clk
}
opt_design -directive $opt_d
place_design -directive $place_d
phys_opt_design -directive $phys_d
set place_wns [worst_slack max]
if {$place_wns < -0.8} {
    puts "RESULT_WNS=$place_wns PRUNED=1"
    exit 0
}

route_design -directive $route_d
for {set i 0} {$i < $post_route_iters} {incr i} {
    phys_opt_design -directive AggressiveExplore
}
set_clock_uncertainty -setup 0.05 [get_clocks clk_fpga_0]
if {![report_route_status -boolean_check ROUTED_FULLY] ||
    [report_route_status -boolean_check ERRORS_IN_ROUTES]} {
    error "Final design has incomplete or invalid routing"
}

file mkdir $out_dir
set wns [worst_slack max]
set whs [worst_slack min]
set timing [report_timing_summary -delay_type min_max -report_unconstrained \
    -max_paths 10 -return_string]
# Match the design-wide numeric row below the WNS/TNS column headers.
if {![regexp -line {^[ \t]*WNS\(ns\)[^\n]*\n[ \t-]+\n[ \t]+\S+[ \t]+(-?[0-9]+\.[0-9]+)} $timing -> tns]} {
    error "Cannot find design TNS in report_timing_summary"
}
report_drc -name pnr_signoff -file [file join $out_dir final_drc.rpt]
set critical_drc 0
foreach violation [get_drc_violations -name pnr_signoff] {
    set severity [string map {_ { }} [string toupper [get_property SEVERITY $violation]]]
    if {$severity in {{CRITICAL WARNING} ERROR FATAL}} { incr critical_drc }
}
if {$wns >= 0.0 && $whs >= 0.0 && $critical_drc == 0} {
    set fh [open [file join $out_dir final_timing.rpt] w]
    puts -nonewline $fh $timing
    close $fh
    report_utilization -file [file join $out_dir final_utilization.rpt]
    write_checkpoint -force [file join $out_dir routed_pass.dcp]
}
puts "RESULT_WNS=$wns RESULT_WHS=$whs RESULT_TNS=$tns RESULT_CRITICAL_DRC=$critical_drc PRUNED=0"
exit 0
