set here [file dirname [file normalize [info script]]]
set root [file normalize [file join $here ../..]]
set slim [expr {[info exists ::env(OPT13_DENSE_SLIM)] && $::env(OPT13_DENSE_SLIM) eq "1"}]
set packed [expr {[info exists ::env(OPT13_DENSE_PACKED)] && $::env(OPT13_DENSE_PACKED) eq "1"}]
set registered [expr {$packed || [info exists ::env(OPT13_DENSE_REG)] && $::env(OPT13_DENSE_REG) eq "1"}]
cd [file join $root fpga build]
set action $::env(OPT13_HLS_ACTION)
set project [expr {$action eq "cosim_retimed" ? "hls_dense_retimed_cosim" :
                   $action eq "cosim" ? "hls_dense_cosim" : "hls_fusedrom_dense"}]
if {$packed} {append project _packed} elseif {$registered} {append project _reg} elseif {$slim} {append project _slim}
if {$action eq "csim"} {set project hls_stem_ddr_csim}
if {$action eq "vectors"} {set project hls_dynamic_vectors_csim}
open_project -reset $project
set_top fastconv
set flags "-DMOBILENET_FUSE_LUT -DMOBILENET_SEPARATE_DW_RQ -DMOBILENET_REGISTER_POINTWISE -DMOBILENET_RGB_STEM -DMOBILENET_DW_PARITY -DMOBILENET_DW_WRITER -DMOBILENET_DW_PIPELINED_RQ -DMOBILENET_REGISTER_PRODUCT"
if {$registered} {append flags " -DOPT13_REGISTER_PRODUCT_OUTPUT"}
if {$packed} {append flags " -DOPT13_PACKED_STEM"}
set source [expr {$slim || $registered ? "fastconv_dense_slim.cpp" : "fastconv.cpp"}]
add_files [file join $here $source] -cflags $flags
if {$action eq "vectors"} {
    add_files [file join $here maskpost.cpp]
    add_files -tb [file join $here test_dynamic_vectors.cpp] -cflags "$flags -I[file join $root board]"
} else {
    add_files -tb [file join $here test_dense_stem.cpp] -cflags $flags
}
open_solution -reset solution
set_part xc7z020clg484-2
create_clock -period 8 -name default
csim_design -O
if {$action in {csim vectors}} {exit}
csynth_design
if {$action eq "cosim_retimed"} {
    if {!$registered} {error "Retiming requires the registered multiplier"}
    set python C:/Users/20815/miniconda3/envs/S800/python.exe
    puts [exec $python -B [file join $root scripts retime_point_mul.py] \
          [file join [pwd] $project solution syn verilog point_mul.v]]
}
if {$action in {cosim cosim_retimed}} {
    cosim_design -rtl verilog -tool xsim
} else {
    export_design -format ip_catalog -vendor local.fpga -library user -version 1.0
}
exit


