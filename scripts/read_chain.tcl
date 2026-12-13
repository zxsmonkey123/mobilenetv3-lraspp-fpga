lassign $argv out count mode
if {$count < 1 || $count > 16384} {error "invalid chain frame count"}
connect
targets -set -filter {name =~ "ARM*#0"}
if {[lindex [mrd -value 0x17000010 1] 0] != 0x4D563334} {error "missing completion mailbox"}
mrd -bin -file [file join $out chain_records.bin] 0x16800000 [expr {$count*15}]
mrd -bin -file [file join $out board_boxes.bin] 0x16900000 [expr {$count*96}]
if {$mode eq "batch"} {mrd -bin -file [file join $out board_head.bin] 0x16400000 [expr {$count*5760}]}
disconnect
exit
