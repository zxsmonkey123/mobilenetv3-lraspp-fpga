set here [file dirname [file normalize [info script]]]
set root [file normalize [file join $here ../..]]
cd [file join $root fpga build]
set action $::env(MOBILENET_HLS_ACTION)
set project [expr {$action eq "cosim_retimed" ? "hls_dense_retimed_cosim_packed" :
                   $action eq "cosim" ? "hls_dense_cosim_packed" : "hls_fusedrom_dense_packed"}]
if {$action in {csim vectors}} {set project hls_dynamic_vectors_csim}
if {$action eq "synth" && (![info exists ::env(MOBILENET_HLS_PROJECT)] ||
    ![regexp {^hls_fastconv_[A-Za-z][A-Za-z0-9_]+$} $::env(MOBILENET_HLS_PROJECT)])} {
    error "Select a release build through scripts/build_hls.ps1"
}
if {[info exists ::env(MOBILENET_HLS_PROJECT)]} {set project $::env(MOBILENET_HLS_PROJECT)}
open_project -reset $project
set_top fastconv
set flags "-DMOBILENET_FUSE_LUT -DMOBILENET_SEPARATE_DW_RQ -DMOBILENET_REGISTER_POINTWISE -DMOBILENET_RGB_STEM -DMOBILENET_DW_PARITY -DMOBILENET_DW_WRITER -DMOBILENET_DW_PIPELINED_RQ -DMOBILENET_REGISTER_PRODUCT -DMOBILENET_REGISTER_PRODUCT_OUTPUT"
add_files [file join $here fastconv_dense_slim.cpp] -cflags $flags
add_files -tb [file join $here maskpost.cpp]
set tb_flags "$flags -I[file join $root board]"
if {$action in {cosim cosim_retimed}} {append tb_flags " -DMOBILENET_STEM_COSIM"}
if {$action in {cosim_stem cosim_stem_retimed}} {
    append tb_flags " -DMOBILENET_STEM_COSIM"
    add_files -tb [file join $here test_dynamic_vectors.cpp] -cflags $tb_flags
} else {
    add_files -tb [file join $here test_line13.cpp] -cflags $tb_flags
}
open_solution -reset solution
set_part xc7z020clg484-2
create_clock -period 8 -name default
csim_design -O
if {$action in {csim vectors}} {exit}
csynth_design
if {$action in {cosim_retimed cosim_stem_retimed}} {
    set python [expr {[info exists ::env(PYTHON)] ? $::env(PYTHON) : "python"}]
    puts [exec $python -B [file join $root scripts retime_point_mul.py] \
          [file join [pwd] $project solution syn verilog point_mul.v]]
}
if {$action in {cosim cosim_retimed cosim_stem cosim_stem_retimed}} {
    cosim_design -rtl verilog -tool xsim -trace_level all
} else {
    export_design -format ip_catalog -vendor local.fpga -library user -version 1.0
}
exit
