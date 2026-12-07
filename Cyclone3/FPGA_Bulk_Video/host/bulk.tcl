load_package jtag
proc select_ir {n} {
    device_virtual_ir_shift -instance_index 0 -ir_value $n -no_captured_ir_value
}
proc status {} {
    select_ir 0
    set v [device_virtual_dr_shift -instance_index 0 -length 32 -value_in_hex]
    scan $v %x n
    if {($n >> 8) != 0x564944 && ($n >> 8) != 0x564953} {error "Wrong FPGA image. Program bulk_video.sof."}
    set ::pixels [expr {($n >> 8)==0x564953 ? 19200 : 76800}]
    return [expr {$n & 3}]
}
proc pulse {n} {
    select_ir $n
    device_virtual_dr_shift -instance_index 0 -length 1 -dr_value 0 -no_captured_dr_value
}
proc frame {lines} {
    set initial [status]
    if {$initial != 0 && $initial != 3} {error "Frame engine busy. Retry after the current transfer."}
    pulse 1
    select_ir 2
    set total 0
    foreach hex $lines {
        incr total [string length $hex]
        device_virtual_dr_shift -instance_index 0 -length [expr {4*[string length $hex]}] -value_in_hex -dr_value $hex -no_captured_dr_value
    }
    if {$total != 2*$::pixels} {error "Wrong input length"}
    pulse 3
    set deadline [expr {[clock milliseconds]+2000}]
    while {[status] != (3-$initial)} {
        if {[clock milliseconds]>$deadline} {error "Timed out waiting for FPGA processing"}
    }
    select_ir 4
    set values {}
    for {set left [expr {$::pixels/8}]} {$left>0} {incr left -$count} {
        set count [expr {min(4096,$left)}]
        lappend values [device_virtual_dr_shift -instance_index 0 -length [expr {8*$count}] -dr_value [string repeat 0 [expr {2*$count}]] -value_in_hex]
    }
    return [join $values " "]
}
proc session {port token} {
    set targets {}
    foreach h [get_hardware_names] {
        foreach d [get_device_names -hardware_name $h] {
            if {[string match -nocase *020F70DD* $d]} {lappend targets [list $h $d]}
        }
    }
    if {[llength $targets] != 1} {error "Expected one connected Cyclone III 3C120"}
    foreach {h d} [lindex $targets 0] break
    open_device -hardware_name $h -device_name $d
    device_lock -timeout 5000
    set failed [catch {
        status
        set channel [socket 127.0.0.1 $port]
        fconfigure $channel -translation lf -encoding ascii -buffering line
        puts $channel "READY $token $::pixels"
        while {[gets $channel blocks] >= 0} {
            puts $channel [frame $blocks]
        }
    } message]
    if {[info exists channel]} {
        if {$failed} {catch {puts $channel "ERROR $message"}}
        catch {close $channel}
    }
    device_unlock
    close_device
    if {$failed} {error $message}
}
if {[catch {session {*}$quartus(args)} msg]} {
    puts stderr "VIDEO ERROR: $msg"
    error $msg
}
