# EDG2 source: toggle, marker, 128 data bits. Probe: acknowledge, echo, result.
proc read_blocks {path} {
    set f [open $path r]
    set failed [catch {set blocks [split [string trim [read $f]] "\n"]} message]
    close $f
    if {$failed} {error $message}
    if {[llength $blocks] != 4800} {error "Expected 4800 blocks in $path"}
    foreach block $blocks {
        if {![regexp {^[01]{128}$} $block]} {error "Invalid 128-bit block in $path"}
    }
    return $blocks
}

proc exchange_block {index ack marker block} {
    write_source_data -instance_index $index -value "$ack$marker$block"
    set deadline [expr {[clock milliseconds] + 5000}]
    while {1} {
        set reply [read_probe_data -instance_index $index]
        if {[string index $reply 0] eq $ack} {break}
        if {[clock milliseconds] >= $deadline} {error "FPGA acknowledgement timed out. Check power and the programmed EDG2 SOF."}
    }
    set reply [read_probe_data -instance_index $index]
    set confirm [read_probe_data -instance_index $index]
    if {$reply ne $confirm || [string range $reply 1 128] ne $block} {
        error "JTAG block integrity check failed. Save the run log and retry the whole test."
    }
    # Tcl bounds explicit regexp repetition counts at 255.
    if {[string length $reply] != 257 || ![regexp {^[01]+$} $reply] || [string index $reply 0] ne $ack} {
        error "Invalid JTAG response"
    }
    return [string range $reply 129 end]
}

proc transfer {index blocks f expected} {
    set ack [string index [read_probe_data -instance_index $index] 0]
    if {$ack ne "0" && $ack ne "1"} {error "Invalid initial EDG2 acknowledgement"}
    set announced 0
    for {set pass 1} {$pass <= 2} {incr pass} {
        set number 0
        foreach block $blocks {
            set ack [expr {1 - $ack}]
            set marker [expr {$number == 0}]
            if {[catch {exchange_block $index $ack $marker $block} result]} {
                error "pass $pass/2, block $number (zero-based): $result"
            }
            if {$pass == 2} {
                puts $f $result
                if {!$announced && [llength $expected] && $result ne [lindex $expected $number]} {
                    puts "First pixel mismatch in pass 2, block $number (zero-based). Collecting the full frame."
                    flush stdout
                    set announced 1
                }
            }
            incr number
        }
        puts "Received frame $pass of 2"
        flush stdout
    }
}

proc run_transfer {args_list} {
    load_package insystem_source_probe
    if {[llength $args_list] < 2 || [llength $args_list] > 3} {
        error "Expected input and output paths, optionally followed by expected pixels"
    }
    set blocks [read_blocks [lindex $args_list 0]]
    set expected {}
    if {[llength $args_list] == 3} {set expected [read_blocks [lindex $args_list 2]]}
    set matches {}
    foreach hardware [get_hardware_names] {
        foreach device [get_device_names -hardware_name $hardware] {
            if {[catch {get_insystem_source_probe_instance_info -hardware_name $hardware -device_name $device} nodes]} {continue}
            foreach node $nodes {
                if {[lrange $node 1 3] eq {130 257 EDG2}} {
                    lappend matches [list $hardware $device [lindex $node 0]]
                }
            }
        }
    }
    if {[llength $matches] != 1} {
        error "Expected one EDG2 board. Check power, program cyclone3_jtag_quality.sof and close other JTAG tools."
    }
    foreach {hardware device index} [lindex $matches 0] break
    set f [open [lindex $args_list 1] w]
    set started 0
    set failed [catch {
        start_insystem_source_probe -hardware_name $hardware -device_name $device
        set started 1
        transfer $index $blocks $f $expected
    } message]
    set release_failed 0
    if {$started} {set release_failed [catch {end_insystem_source_probe} release_message]}
    set close_failed [catch {close $f} close_message]
    if {$failed} {error $message}
    if {$release_failed} {error $release_message}
    if {$close_failed} {error $close_message}
}

if {[catch {run_transfer $quartus(args)} message]} {
    puts stderr "EDG2 ERROR: $message"
    error $message
}
