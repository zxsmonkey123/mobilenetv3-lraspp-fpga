set conv_run [get_runs -quiet system_fastconv_0_0_synth_1]
if {![llength $conv_run]} {
    create_ip_run [get_files system.bd]
    set conv_run [get_runs -quiet system_fastconv_0_0_synth_1]
}
if {[llength $conv_run] != 1} {error "Cannot identify fastconv out-of-context run"}
# Preserve the original point_mul mapping after eight requantization DSPs are released.
set_property STEPS.SYNTH_DESIGN.ARGS.MAX_DSP 142 $conv_run
puts "FASTCONV_MAX_DSP=[get_property STEPS.SYNTH_DESIGN.ARGS.MAX_DSP $conv_run]"
