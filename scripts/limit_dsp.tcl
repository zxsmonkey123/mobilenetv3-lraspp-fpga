set conv_run [get_runs -quiet system_fastconv_0_0_synth_1]
if {![llength $conv_run]} {
    create_ip_run [get_files system.bd]
    set conv_run [get_runs -quiet system_fastconv_0_0_synth_1]
}
if {[llength $conv_run] != 1} {error "Cannot identify fastconv out-of-context run"}
set_property STEPS.SYNTH_DESIGN.ARGS.MAX_DSP 184 $conv_run
puts "FASTCONV_MAX_DSP=[get_property STEPS.SYNTH_DESIGN.ARGS.MAX_DSP $conv_run]"
if {$gate_hls in {hls_gate64_8 hls_gate64_8q hls_gate64_8qb}} {
    set gate_run [get_runs system_channelgate_0_0_synth_1]
    set_property STEPS.SYNTH_DESIGN.ARGS.MAX_DSP 29 $gate_run
    puts "CHANNELGATE_MAX_DSP=[get_property STEPS.SYNTH_DESIGN.ARGS.MAX_DSP $gate_run]"
}
if {$spatial_hls in {hls_spatial64m hls_spatial64s}} {
    set spatial_run [get_runs system_spatialops_0_0_synth_1]
    set_property STEPS.SYNTH_DESIGN.ARGS.MAX_DSP 8 $spatial_run
    puts "SPATIALOPS_MAX_DSP=[get_property STEPS.SYNTH_DESIGN.ARGS.MAX_DSP $spatial_run]"
}

