set pair28 0
if {[regexp {^pair28_([0-6])$} [lindex $argv end] -> choice]} {
    set pair28 $choice
    set argv [lrange $argv 0 end-1]
    incr argc -1
}
set dw_prefetch 0
if {[regexp {^dw_prefetch_([0-9]{1,3})$} [lindex $argv end] -> requested] && $requested <= 255} {
    set dw_prefetch $requested
    set argv [lrange $argv 0 end-1]
    incr argc -1
}
set extra_fusion 0
if {[regexp {^extra_fusion_([0-9]+)$} [lindex $argv end] -> requested]} {
    if {$requested > 63} {error "Invalid extra fusion mask"}
    set extra_fusion $requested
    set argv [lrange $argv 0 end-1]
    incr argc -1
}
set prefetch 0
if {[regexp {^prefetch_([1-9]|[12][0-9]|3[01])$} [lindex $argv end] -> requested]} {
    set prefetch $requested
    set argv [lrange $argv 0 end-1]
    incr argc -1
}
set profile 0
if {[regexp {^profile_([12])$} [lindex $argv end] -> choice]} {
    set profile $choice
    set argv [lrange $argv 0 end-1]
    incr argc -1
}
set line18 0
if {[regexp {^line18_([01])$} [lindex $argv end] -> choice]} {
    set line18 $choice
    set argv [lrange $argv 0 end-1]
    incr argc -1
}
set line13 0
if {[regexp {^line13_([01])$} [lindex $argv end] -> choice]} {
    set line13 $choice
    set argv [lrange $argv 0 end-1]
    incr argc -1
}
if {$argc ni {8 9 10 11}} {error "Expected <package> <mode> <count> <RGB blob> <weights_crc32> <schedule> <line-fused> <program_crc32> ?stem_fused? ?resident_elf_entry rgb_crc32?"}
set stem 0
if {$argc in {9 11}} {
    set stem [lindex $argv 8]
    set argv [lreplace $argv 8 8]
}
lassign $argv build mode count rgb crc async fused program_crc entry rgb_crc
if {$entry eq "full_crc"} {set entry ""; puts "FULL_DOWNLOAD_RGB_CRC $rgb_crc"}
set init [file join $build ps7_init.tcl]
set elf [file join $build mobilenet.elf]
set bit [file join $build system.bit]
set weights [file join $build model weights.bin]
foreach f [list $init $elf $bit $weights $rgb] {if {![file exists $f]} {error "Missing $f"}}
connect
targets -set -filter {name =~ "ARM*#0"}
if {$entry eq ""} {
    rst -system
    after 500
    source $init
    ps7_init
    fpga -file $bit
    ps7_post_config
    targets -set -filter {name =~ "ARM*#0"}
} else {
    if {[lindex [mrd -value 0x17000010 1] 0] != 0x4D563334} {
        error "Model reload requires a completed board run"
    }
    stop
    rst -processor
    targets -set -filter {name =~ "ARM*#0"}
}
set program [file join $build model program.bin]
dow -data $program 0x07F00000
dow -data $weights 0x08000000
if {$entry eq ""} {
    dow -data $rgb 0x09000000
    dow $elf
} else {
    dow $elf
    rwr pc $entry
    puts "FRESH_ELF_RESIDENT_RGB $entry"
}
mwr 0x17000000 0x4D563334
mwr 0x17000004 $mode
mwr 0x17000008 $count
mwr 0x1700000c $crc
mwr 0x17000010 0
mwr 0x17000014 $async
if {$entry eq ""} {
    mwr 0x17000018 [expr {$rgb_crc ne ""}]
    mwr 0x1700001c [expr {$rgb_crc eq "" ? 0 : $rgb_crc}]
} else {
    mwr 0x17000018 1
    mwr 0x1700001c $rgb_crc
}
mwr 0x17000020 $fused
mwr 0x17000024 [file size $program]
mwr 0x17000028 $program_crc
mwr 0x1700002c $stem
mwr 0x17000030 $line13
mwr 0x17000034 $line18
mwr 0x17000038 $profile
mwr 0x1700003c $prefetch
mwr 0x17000040 $extra_fusion
mwr 0x17000044 $dw_prefetch
mwr 0x17000048 $pair28
con
disconnect
puts "JTAG_STARTED"
exit
