set synth_jobs 6
if {[info exists ::env(MOBILENET_VIVADO_JOBS)]} {set synth_jobs $::env(MOBILENET_VIVADO_JOBS)}
launch_runs synth_1 -jobs $synth_jobs
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} {error "Synthesis failed"}
open_run synth_1
report_utilization -file [file join $build synthesis_utilization.rpt]
close_design
if {[info exists ::env(MOBILENET_RELEASE_BUILD)] || ([info exists ::env(MOBILENET_EXTRA_LINE_FUSION)] && $::env(MOBILENET_EXTRA_LINE_FUSION) eq "1")} {
    launch_runs impl_1 -to_step opt_design -jobs 6
    wait_on_run impl_1
    set optimized [file join [get_property DIRECTORY [get_runs impl_1]] system_wrapper_opt.dcp]
    if {![file isfile $optimized]} {error "Missing optimized checkpoint"}
    close_project
    return
}
launch_runs impl_1 -to_step write_bitstream -jobs 6
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {error "Implementation failed"}
open_run impl_1
report_timing_summary -delay_type min_max -report_unconstrained -max_paths 10 -file [file join $build timing.rpt]
report_utilization -file [file join $build utilization.rpt]
report_drc -file [file join $build drc.rpt]
report_route_status -file [file join $build route_status.rpt]
foreach delay {max min} {
    set path [lindex [get_timing_paths -delay_type $delay -max_paths 1] 0]
    if {$path eq ""} {error "No $delay timing path"}
    set slack($delay) [get_property SLACK $path]
}
set fh [open [file join $build acceptance.txt] w]
puts $fh "requested_mhz=$mhz"
puts $fh "actual_mhz=$actual"
puts $fh "WNS_ns=$slack(max)"
puts $fh "WHS_ns=$slack(min)"
close $fh
if {$slack(max) < 0 || $slack(min) < 0} {error "Timing failed: $slack(max) / $slack(min) ns"}
set bit [file join [get_property DIRECTORY [get_runs impl_1]] system_wrapper.bit]
file copy $bit [file join $build system.bit]
write_hwdef -force -file [file join $build system.hwdef]
write_sysdef -force -hwdef [file join $build system.hwdef] -bitfile $bit -file [file join $build system.hdf]
puts "VIVADO_PASS requested=$mhz actual=$actual WNS=$slack(max) WHS=$slack(min)"
