if {$argc != 7} {error "Expected <package> <mode> <count> <RGB blob> <weights_crc32> <schedule> <line-fused>"}
lassign $argv build mode count rgb crc async fused
set init [file join $build ps7_init.tcl]
set elf [file join $build mobilenet.elf]
set bit [file join $build system.bit]
set weights [file join $build model weights.bin]
foreach f [list $init $elf $bit $weights $rgb] {if {![file exists $f]} {error "Missing $f"}}
connect
targets -set -filter {name =~ "ARM*#0"}
rst -system
after 500
source $init
ps7_init
fpga -file $bit
ps7_post_config
targets -set -filter {name =~ "ARM*#0"}
dow -data $weights 0x08000000
dow -data $rgb 0x09000000
dow $elf
mwr 0x17000000 0x4D563334
mwr 0x17000004 $mode
mwr 0x17000008 $count
mwr 0x1700000c $crc
mwr 0x17000010 0
mwr 0x17000014 $async
mwr 0x17000018 0
mwr 0x1700001c 0
mwr 0x17000020 $fused
con
disconnect
puts "JTAG_STARTED"
exit
