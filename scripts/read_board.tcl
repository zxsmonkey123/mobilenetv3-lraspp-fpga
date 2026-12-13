if {$argc ni {6 7 9}} {error "Expected <count> <logits> <masks> <trace bytes> <stress count> <extra file> <words per timing row>"}
lassign $argv count logits masks trace stress extra words profile_rows profile_file
if {$argc == 6} {set words 1}
connect
targets -set -filter {name =~ "ARM*#0"}
set mailbox [mrd -value 0x17000010 1]
if {[lindex $mailbox 0] != 0x4D563334} {error "Firmware has not completed: $mailbox"}
# Decode the live FCLK divider and selected PLL (UG585, SLCR).
proc show_fclk {index label} {
    set fclk [lindex [mrd -value [expr {0xF8000170+16*$index}] 1] 0]
    set source [expr {($fclk >> 4) & 3}]
    set pll_index [lindex {2 2 0 1} $source]
    set pll [lindex [mrd -value [expr {0xF8000100+4*$pll_index}] 1] 0]
    set pll_status [lindex [mrd -value 0xF800010C 1] 0]
    set a [expr {($fclk >> 8) & 63}]
    set b [expr {($fclk >> 20) & 63}]
    set feedback [expr {($pll >> 12) & 127}]
    if {$a == 0 || $b == 0 || !($pll_status & (1 << $pll_index)) || ($pll & 16)} {
        error "Live FCLK$index divider or PLL invalid"
    }
    puts [format "%s=%.6f FPGA%d_CLK_CTRL=0x%08X PLL_CTRL=0x%08X" \
        $label [expr {33.333333*$feedback/($a*$b)}] $index $fclk $pll]
}
show_fclk 0 LIVE_FCLK_MHZ
if {$count > 0} {
    mrd -bin -file $logits 0x11000000 [expr {$count*11520/4}]
    mrd -bin -file $masks 0x13000000 [expr {$count*184320/4}]
}
if {$trace > 0} {mrd -bin -file $extra 0x15000000 [expr {$trace/4}]}
if {$stress > 0} {
    mrd -bin -file $extra 0x16000000 [expr {$stress*$words}]
    set slot [expr {100+($words == 1 ? 0 : ($stress-1)%2)}]
    mrd -bin -file $logits [expr {0x11000000+$slot*11520}] [expr {11520/4}]
    mrd -bin -file $masks [expr {0x13000000+$slot*184320}] [expr {184320/4}]
}
if {$argc == 9} {
    if {$profile_rows < 1 || $profile_rows > 2048} {error "Invalid profile record count"}
    mrd -bin -file $profile_file 0x18000000 [expr {$profile_rows*12}]
}
disconnect
exit
