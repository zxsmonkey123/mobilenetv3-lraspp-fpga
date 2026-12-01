if {$argc != 2} {error "Expected <input index> <RGB readback path>"}
lassign $argv index rgb
if {$index < 0 || $index >= 100} {error "Input index is outside the fixed batch"}
connect
targets -set -filter {name =~ "ARM*#0"}
set frame_bytes [expr {320*576*3}]
mrd -bin -file $rgb [expr {0x09000000+$index*$frame_bytes}] [expr {$frame_bytes/4}]
disconnect
exit
