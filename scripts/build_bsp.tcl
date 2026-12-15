# Run with Xilinx SDK 2018.3 xsct from the repository root.
if {$argc != 2} {error "Usage: xsct scripts/build_bsp.tcl <system.hdf> <new-workspace>"}
set hdf [file normalize [lindex $argv 0]]
set ws [file normalize [lindex $argv 1]]
if {![file isfile $hdf]} {error "Missing HDF: $hdf"}
if {[file exists $ws]} {error "Workspace exists: $ws"}
setws $ws
createhw -name hw -hwspec $hdf
createbsp -name bsp -hwproject hw -proc ps7_cortexa9_0 -os standalone
projects -build -type bsp -name bsp
set out [file join $ws bsp ps7_cortexa9_0]
foreach name {include/xparameters.h lib/libxil.a} {
    if {![file isfile [file join $out $name]]} {error "BSP missing $name"}
}
puts "Standalone BSP ready in $out"
exit
