if {![info exists ::env(FPGA_VARIANT)]} {error "Select dw, fused, dwr, fusedr, post, post_dw, post_fused, post_dwr or post_fusedr"}
set variant $::env(FPGA_VARIANT)
if {$variant ni {dw fused dwr fusedr fusedrom post post_dw post_fused post_dwr post_fusedr post_fusedrom}} {error "Unsupported MobileNetV3 variant: $variant"}
set hls_name hls_$variant
if {$variant eq "post_dw"} {set hls_name hls_dw}
if {$variant eq "post_fused"} {set hls_name hls_fused}
if {$variant eq "post_dwr"} {set hls_name hls_dwr}
if {$variant eq "post_fusedr"} {set hls_name hls_fusedr}
if {$variant eq "post_fusedrom"} {set hls_name hls_fusedrom}
set mask_hls hls_post
set build_name [format "ax7021b_%s_%s_cold" $variant $mhz]
if {$variant eq "post_fusedrom" && [info exists ::env(MOBILENET_CONV_PHASES)] && $::env(MOBILENET_CONV_PHASES) eq "1"} {
    append hls_name "_phase"
    append build_name "_phase"
}
if {[info exists ::env(MOBILENET_CONV_DIAG)] && $::env(MOBILENET_CONV_DIAG) eq "1"} {append build_name "_diag"}

set gate_hls hls_gate
set spatial_hls hls_spatial
if {[info exists ::env(MOBILENET_RELEASE_BUILD)]} {
    set build_name $::env(MOBILENET_RELEASE_BUILD)
    if {![regexp {^[A-Za-z][A-Za-z0-9_]+$} $build_name] || $mhz != 125} {
        error "Expected a release build ID at 125 MHz"
    }
    set hls_name [format "hls_fastconv_%s_rtap" $build_name]
    set gate_hls hls_gate64_8qb_05
    set spatial_hls hls_spatial64
    puts "RELEASE_IP gate=$gate_hls fastconv=$hls_name spatial=$spatial_hls"
} elseif {[info exists ::env(MOBILENET_EXTRA_LINE_FUSION)] && $::env(MOBILENET_EXTRA_LINE_FUSION) eq "1"} {
    set hls_name hls_fastconv_fused_rtap
    set gate_hls hls_gate64_8qb_05
    set spatial_hls hls_spatial64
    set build_name [format "ax7021b_fused_%s" $mhz]
    puts "FUSED_IP gate=$gate_hls fastconv=$hls_name spatial=$spatial_hls"
} elseif {[info exists ::env(MOBILENET_GATE64_BURST)] && $::env(MOBILENET_GATE64_BURST) eq "1"} {
    set gate_hls hls_gate64_8qb_05
    set build_name [format "ax7021b_gate64_%s" $mhz]
    puts "GATE64_IP gate=$gate_hls fastconv=$hls_name spatial=$spatial_hls"
}
