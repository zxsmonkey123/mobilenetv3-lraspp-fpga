set root [file dirname [file dirname [file normalize [info script]]]]
if {$argc != 1 || [lindex $argv 0] ni {75 100 118 125 133 150}} {error "Expected <75|100|118|125|133|150> MHz"}
set mhz [lindex $argv 0]
source [file join $root scripts fastscnn_variant.tcl]
set has_post 1
set build [file join $root fpga build $build_name]
if {[file exists [file join $build vivado system.xpr]]} {error "Existing build: $build"}
file mkdir $build
set_param general.maxThreads 6
create_project system [file join $build vivado] -part xc7z020clg484-2
set repos [list [file join $root fpga build $spatial_hls solution impl ip] [file join $root fpga build $gate_hls solution impl ip] [file join $root fpga build $hls_name solution impl ip]]
if {$has_post} {lappend repos [file join $root fpga build $mask_hls solution impl ip]}
set_property ip_repo_paths $repos [current_project]
update_ip_catalog
add_files -norecurse [file join $root fpga rtl axis_loopback.v]
create_bd_design system
create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps7
if {$mhz == 118} {set mhz 118.518517; source [file join $root fpga vivado ax7021b_ps7.tcl]; set mhz 118} else {source [file join $root fpga vivado ax7021b_ps7.tcl]}
make_bd_intf_pins_external [get_bd_intf_pins ps7/DDR]
make_bd_intf_pins_external [get_bd_intf_pins ps7/FIXED_IO]
create_bd_cell -type ip -vlnv local.fpga:user:fastconv:1.0 fastconv_0
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma:7.1 dma_0
set_property -dict {CONFIG.c_include_sg 0 CONFIG.c_sg_length_width 23
    CONFIG.c_m_axi_mm2s_data_width 64 CONFIG.c_m_axi_s2mm_data_width 64
    CONFIG.c_m_axis_mm2s_tdata_width 64 CONFIG.c_mm2s_burst_size 32
    CONFIG.c_s2mm_burst_size 32} [get_bd_cells dma_0]
create_bd_cell -type module -reference axis_loopback loopback
foreach {name slave master} {gp_axi 1 2 hp_axi 4 1} {
    create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 $name
    set_property -dict [list CONFIG.NUM_SI $slave CONFIG.NUM_MI $master] [get_bd_cells $name]
}
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 reset_0
set_property CONFIG.C_EXT_RESET_HIGH 0 [get_bd_cells reset_0]
create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 clock_locked
connect_bd_net [get_bd_pins clock_locked/dout] [get_bd_pins reset_0/dcm_locked]
connect_bd_net [get_bd_pins ps7/FCLK_RESET0_N] [get_bd_pins reset_0/ext_reset_in]
foreach {a b} {
    ps7/M_AXI_GP0 gp_axi/S00_AXI
    gp_axi/M00_AXI fastconv_0/s_axi_control
    gp_axi/M01_AXI dma_0/S_AXI_LITE
    fastconv_0/m_axi_gmem hp_axi/S00_AXI
    fastconv_0/m_axi_gmemout hp_axi/S03_AXI
    dma_0/M_AXI_MM2S hp_axi/S01_AXI
    dma_0/M_AXI_S2MM hp_axi/S02_AXI
    hp_axi/M00_AXI ps7/S_AXI_HP0
    dma_0/M_AXIS_MM2S loopback/s_axis
    loopback/m_axis dma_0/S_AXIS_S2MM
} {connect_bd_intf_net [get_bd_intf_pins $a] [get_bd_intf_pins $b]}
set clk [get_bd_pins ps7/FCLK_CLK0]
foreach pin {
    ps7/M_AXI_GP0_ACLK ps7/S_AXI_HP0_ACLK reset_0/slowest_sync_clk
    fastconv_0/ap_clk loopback/aclk dma_0/s_axi_lite_aclk
    dma_0/m_axi_mm2s_aclk dma_0/m_axi_s2mm_aclk gp_axi/ACLK gp_axi/S00_ACLK
    gp_axi/M00_ACLK gp_axi/M01_ACLK hp_axi/ACLK hp_axi/S00_ACLK
    hp_axi/S01_ACLK hp_axi/S02_ACLK hp_axi/S03_ACLK hp_axi/M00_ACLK
} {connect_bd_net $clk [get_bd_pins $pin]}
set reset [get_bd_pins reset_0/peripheral_aresetn]
foreach pin {
    fastconv_0/ap_rst_n loopback/aresetn dma_0/axi_resetn gp_axi/ARESETN
    gp_axi/S00_ARESETN gp_axi/M00_ARESETN gp_axi/M01_ARESETN hp_axi/ARESETN
    hp_axi/S00_ARESETN hp_axi/S01_ARESETN hp_axi/S02_ARESETN hp_axi/S03_ARESETN hp_axi/M00_ARESETN
} {connect_bd_net $reset [get_bd_pins $pin]}
if {$has_post} {
    set_property CONFIG.PCW_USE_S_AXI_HP1 1 [get_bd_cells ps7]
    set_property CONFIG.NUM_MI 3 [get_bd_cells gp_axi]
    create_bd_cell -type ip -vlnv local.fpga:user:maskpost:1.0 maskpost_0
    create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 post_hp
    set_property -dict {CONFIG.NUM_SI 1 CONFIG.NUM_MI 1} [get_bd_cells post_hp]
    foreach {a b} {
        gp_axi/M02_AXI maskpost_0/s_axi_control
        maskpost_0/m_axi_gmem post_hp/S00_AXI
        post_hp/M00_AXI ps7/S_AXI_HP1
    } {connect_bd_intf_net [get_bd_intf_pins $a] [get_bd_intf_pins $b]}
    foreach pin {
        gp_axi/M02_ACLK maskpost_0/ap_clk post_hp/ACLK post_hp/S00_ACLK
        post_hp/M00_ACLK ps7/S_AXI_HP1_ACLK
    } {connect_bd_net $clk [get_bd_pins $pin]}
    foreach pin {
        gp_axi/M02_ARESETN maskpost_0/ap_rst_n post_hp/ARESETN
        post_hp/S00_ARESETN post_hp/M00_ARESETN
    } {connect_bd_net $reset [get_bd_pins $pin]}
}
set_property CONFIG.NUM_MI 4 [get_bd_cells gp_axi]
set_property CONFIG.NUM_SI 2 [get_bd_cells post_hp]
create_bd_cell -type ip -vlnv local.fpga:user:channelgate:1.0 channelgate_0
connect_bd_intf_net [get_bd_intf_pins gp_axi/M03_AXI] [get_bd_intf_pins channelgate_0/s_axi_control]
connect_bd_intf_net [get_bd_intf_pins channelgate_0/m_axi_gmem] [get_bd_intf_pins post_hp/S01_AXI]
foreach pin {gp_axi/M03_ACLK post_hp/S01_ACLK channelgate_0/ap_clk} {
    connect_bd_net $clk [get_bd_pins $pin]
}
foreach pin {gp_axi/M03_ARESETN post_hp/S01_ARESETN channelgate_0/ap_rst_n} {
    connect_bd_net $reset [get_bd_pins $pin]
}
set_property CONFIG.NUM_MI 5 [get_bd_cells gp_axi]
set_property CONFIG.NUM_SI 3 [get_bd_cells post_hp]
create_bd_cell -type ip -vlnv local.fpga:user:spatialops:1.0 spatialops_0
connect_bd_intf_net [get_bd_intf_pins gp_axi/M04_AXI] [get_bd_intf_pins spatialops_0/s_axi_control]
connect_bd_intf_net [get_bd_intf_pins spatialops_0/m_axi_gmem] [get_bd_intf_pins post_hp/S02_AXI]
foreach pin {gp_axi/M04_ACLK post_hp/S02_ACLK spatialops_0/ap_clk} {
    connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins $pin]
}
foreach pin {gp_axi/M04_ARESETN post_hp/S02_ARESETN spatialops_0/ap_rst_n} {
    connect_bd_net [get_bd_pins ps7/FCLK_RESET0_N] [get_bd_pins $pin]
}
assign_bd_address
validate_bd_design
set actual [get_property CONFIG.PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ [get_bd_cells ps7]]
save_bd_design
set bd [get_files system.bd]
generate_target all $bd
add_files -norecurse [make_wrapper -files $bd -top]
set_property top system_wrapper [current_fileset]
set constraint [file join $root fpga constraints accelerator.xdc]
add_files -fileset constrs_1 -norecurse $constraint
set_property PROCESSING_ORDER LATE [get_files $constraint]
update_compile_order -fileset sources_1
set_property strategy Performance_ExplorePostRoutePhysOpt [get_runs impl_1]
if {$mhz >= 100} {set_property STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE AggressiveFanoutOpt [get_runs impl_1]}
source [file join $root scripts limit_dsp.tcl]
source [file join $root scripts implement_fpga.tcl]
