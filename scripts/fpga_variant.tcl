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
if {[info exists ::env(MOBILENET_GATE32)] && $::env(MOBILENET_GATE32) eq "1"} {
    set gate_hls hls_gate32
    append build_name "_gate32"
}
if {[info exists ::env(MOBILENET_CONV_EXPERIMENT)] && $::env(MOBILENET_CONV_EXPERIMENT) ne ""} {
    set experiment $::env(MOBILENET_CONV_EXPERIMENT)
    append build_name "_$experiment"
    append hls_name "_$experiment"
    if {$experiment in {a3dense_packed a3dense_reg a3dense_slim a3dense a3 a3m a3s a28 a24 a28q a28b ab8 ab4 ab8q ab8b ab8m ab8s}} {
        set hls_name hls_fusedrom_rtap
        if {$experiment in {a3dense_packed a3dense_reg a3dense_slim a3dense a3 ab8 ab4 ab8q ab8b}} {set spatial_hls hls_spatial64}
        if {$experiment in {a28 ab8}} {set gate_hls hls_gate64_8}
        if {$experiment in {a24 ab4}} {set gate_hls hls_gate64_4}
        if {$experiment in {a28q ab8q}} {set gate_hls hls_gate64_8q}
        if {$experiment in {a28b ab8b ab8m ab8s}} {set gate_hls hls_gate64_8qb}
        if {$experiment in {a3m ab8m}} {set spatial_hls hls_spatial64m}
        if {$experiment in {a3s ab8s}} {set spatial_hls hls_spatial64s}
        if {$experiment eq "a3dense"} {set hls_name hls_fusedrom_dense_rtap}
        if {$experiment eq "a3dense_slim"} {set hls_name hls_fusedrom_dense_slim_rtap}
        if {$experiment eq "a3dense_reg"} {set hls_name hls_fusedrom_dense_reg_rtap}
        if {$experiment eq "a3dense_packed"} {set hls_name hls_fusedrom_dense_packed_rtap}
        set experiment rtap
    }
}
if {[info exists experiment] && [regexp {^a3fault_[0-9]+_[0-9]+_[0-9]+$} $experiment]} {
    set spatial_hls hls_spatial64
}
if {[info exists experiment] && $experiment eq "a3f01"} {set spatial_hls hls_spatial64}
if {[info exists experiment] && $experiment eq "a3z01"} {set spatial_hls hls_spatial64}
if {[info exists experiment] && $experiment eq "a4d01"} {set spatial_hls hls_spatial64}
if {[info exists ::env(OPT22_BUILD)]} {
    set build_name $::env(OPT22_BUILD)
    if {![regexp {^opt22_ab_[A-Za-z0-9]+$} $build_name] || $mhz != 125} {
        error "Expected an opt22 AB build ID at 125 MHz"
    }
    set hls_name [format "hls_%s_rtap" $build_name]
    set gate_hls hls_gate64_8qb_05
    set spatial_hls hls_spatial64
    puts "OPT22_IP gate=$gate_hls fastconv=$hls_name spatial=$spatial_hls"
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
} elseif {$gate_hls eq "hls_gate32"} {
    error "The 32-bit gate requires the matching firmware and sources from v1.5. Use scripts/build_release_fpga.ps1 for v1.7."
}
