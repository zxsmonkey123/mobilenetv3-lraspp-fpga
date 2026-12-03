# Link the existing OOC netlists before exporting a standalone checkpoint.
if {$argc != 2} { error "Expected <synth_1 DCP> <output DCP>" }
lassign $argv synth_dcp out_dcp
set synth_dcp [file normalize $synth_dcp]
set out_dcp [file normalize $out_dcp]
set root [file dirname [file dirname [file dirname [file normalize [info script]]]]]
set vivado_project [file dirname [file dirname [file dirname $synth_dcp]]]
set xpr [file join $vivado_project system.xpr]
set bd_dir [file join $vivado_project system.srcs sources_1 bd system]
if {![file isfile $synth_dcp] || ![file isfile $xpr] || ![file isfile [file join $bd_dir system.bd]]} {
    error "Expected the existing synth_1 checkpoint, system.xpr and generated system.bd"
}
open_project $xpr -read_only
set repos [get_property ip_repo_paths [current_project]]
close_project
if {![llength $repos]} {error "No IP repositories recorded in $xpr"}

file mkdir [file dirname $out_dcp]
set scratch [file join [file dirname $out_dcp] link_[pid]]
file mkdir $scratch
file copy $bd_dir [file join $scratch system]
cd $scratch
set_param general.maxThreads 6
create_project -in_memory -part xc7z020clg484-2
set_property design_mode GateLvl [current_fileset]
set_property XPM_LIBRARIES {XPM_CDC XPM_FIFO XPM_MEMORY} [current_project]
set_property ip_repo_paths $repos [current_project]
update_ip_catalog
add_files -norecurse $synth_dcp
set_param project.isImplRun true
add_files [file join $scratch system system.bd]
set_param project.isImplRun false
set xdc [file join $root fpga constraints accelerator.xdc]
read_xdc $xdc
set_property PROCESSING_ORDER LATE [get_files $xdc]
set_param project.isImplRun true
link_design -top system_wrapper -part xc7z020clg484-2
set_param project.isImplRun false
if {[llength [get_cells -quiet -hierarchical -filter {IS_BLACKBOX == 1}]]} {
    error "Unlinked IP remains in the design"
}
set clk [get_clocks clk_fpga_0]
if {[llength $clk] != 1 || abs([get_property PERIOD $clk] - 8.0) > 0.0001} {
    error "Expected clk_fpga_0 at 125 MHz"
}
set_clock_uncertainty -setup 0.05 $clk
write_checkpoint -force $out_dcp
close_project
cd [file dirname $out_dcp]
file delete -force $scratch
exit 0
