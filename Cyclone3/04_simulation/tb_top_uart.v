`timescale 1ns/1ps
// File: tb_top_uart.v
// Self-checking end-to-end testbench of the REAL top level at the UART pins:
//   host UART stimulus (in.hex) -> top_cyclone3_sobel_otsu -> UART capture -> compare
//   byte-for-byte with the bit-accurate Python model (exp_edge.hex / exp_mag.hex),
//   plus LED(threshold) check, X-check, framing check, FIFO/UART error flags.
// Parameters (override with vsim -G.. or iverilog -P tb_top_uart.NAME=..):
//   W,H,NF   image size / number of frames (must match vectors/<VEC>/cfg.vh)
//   BAUD     UART baud (DUT and TB)      PPM   host baud error in ppm (+ = host faster)
//   STOPS    host stop bits (1 or 2)     MODE  sw_mode value (1 = binary edges, 0 = magnitude)
//   MIDRESET 1 = assert reset in the middle of the first frame, then run normally
//   BADSTOP  1 = inject a framing error (low stop bit); DUT must drop the byte and flag it
// Plusargs: +VEC=<directory containing in.hex, exp_edge.hex, exp_mag.hex, exp_thr.hex>
//           +DUMP=<file>  optional: write the bytes captured from uart_tx as hex (one per line)
module tb_top_uart;
    parameter W = 16, H = 12, NF = 3;
    parameter BAUD = 115200;
    parameter integer PPM = 0;
    parameter STOPS = 1;
    parameter MODE = 1;
    parameter MIDRESET = 0;
    parameter BADSTOP  = 0;   // 1 = send one byte with a LOW stop bit before the first SOF (must be discarded)

    localparam NPIX   = W * H;
    localparam NIN    = NF * (NPIX + 1);
    localparam NOUT   = NF * NPIX;
    localparam real BIT_NS_DUT  = 1.0e9 / BAUD;
    localparam real BIT_NS_HOST = 1.0e9 / (BAUD * (1.0 + PPM / 1.0e6));

    reg clk = 0;
    always #10 clk = ~clk;                 // 50 MHz

    reg        rst_n = 0;
    reg        sw_mode = MODE;
    reg        uart_rx = 1;
    wire       uart_tx;
    wire [7:0] led;

    top_cyclone3_sobel_otsu #(.CLK_FREQ(50000000), .BAUD_RATE(BAUD),
                              .IMG_WIDTH(W), .IMG_HEIGHT(H)) dut (
        .clk_50m(clk), .rst_n(rst_n), .sw_mode(sw_mode),
        .uart_rx(uart_rx), .uart_tx(uart_tx), .led(led));

    reg [7:0] in_mem   [0:NIN-1];
    reg [7:0] exp_mem  [0:NOUT-1];
    reg [7:0] thr_mem  [0:NF-1];
    reg [7:0] got_mem  [0:NOUT+63];
    reg [8*200-1:0] vec;
    reg [8*260-1:0] fn;
    integer errors = 0, i, got_n = 0, ox_err = 0, stop_err = 0;
    reg cap_en = 0;

    task send_byte(input [7:0] b);
        integer k;
        begin
            uart_rx = 0; #(BIT_NS_HOST);
            for (k = 0; k < 8; k = k + 1) begin uart_rx = b[k]; #(BIT_NS_HOST); end
            uart_rx = 1; #(BIT_NS_HOST);
            if (STOPS == 2) #(BIT_NS_HOST);
        end
    endtask

    // UART capture at the pin, sampled mid-bit with the ideal DUT bit time
    reg [7:0] cb;
    integer   ck;
    initial begin
        forever begin
            @(negedge uart_tx);
            if (cap_en) begin
                #(BIT_NS_DUT * 1.5);
                for (ck = 0; ck < 8; ck = ck + 1) begin cb[ck] = uart_tx; #(BIT_NS_DUT); end
                if (uart_tx !== 1'b1) stop_err = stop_err + 1;
                if (^cb === 1'bx) ox_err = ox_err + 1;
                got_mem[got_n] = cb; got_n = got_n + 1;
                #(BIT_NS_DUT * 0.3);          // leave the stop bit before re-arming
            end
        end
    end

    // X watchdog on the output pins once out of reset
    always @(posedge clk) if (cap_en && ((^uart_tx === 1'bx) || (^led === 1'bx))) ox_err = ox_err + 1;

    integer f, p, idx, timeout_cycles, waited;
    initial begin
        if (!$value$plusargs("VEC=%s", vec)) begin $display("ERROR: +VEC=<dir> missing"); $finish; end
        $sformat(fn, "%0s/in.hex", vec);  $readmemh(fn, in_mem);
        if (MODE) $sformat(fn, "%0s/exp_edge.hex", vec); else $sformat(fn, "%0s/exp_mag.hex", vec);
        $readmemh(fn, exp_mem);
        $sformat(fn, "%0s/exp_thr.hex", vec); $readmemh(fn, thr_mem);

        #200; rst_n = 1; #2000;
        if (MIDRESET) begin                       // abort a frame half-way with a reset
            for (idx = 0; idx < NPIX/2 + 1; idx = idx + 1) send_byte(in_mem[idx]);
            rst_n = 0; #1000; rst_n = 1;
            #(BIT_NS_DUT * 25);
        end
        got_n = 0; cap_en = 1;
        if (BADSTOP) begin
            uart_rx = 0; #(BIT_NS_HOST);
            for (idx = 0; idx < 8; idx = idx + 1) begin uart_rx = 1'b0 ^ (8'h55 >> idx); #(BIT_NS_HOST); end
            uart_rx = 0; #(BIT_NS_HOST);          // stop bit LOW = framing error
            uart_rx = 1; #(BIT_NS_HOST * 3);
        end
        for (idx = 0; idx < NIN; idx = idx + 1) send_byte(in_mem[idx]);

        // wait for all output bytes (host sender is the bottleneck; allow generous slack)
        waited = 0;
        while (got_n < NOUT && waited < 400 + NOUT / 4) begin
            #(BIT_NS_DUT * 10 * 4); waited = waited + 1;
        end
        #(BIT_NS_DUT * 40);

        if ($value$plusargs("DUMP=%s", fn)) begin : dump_blk
            integer fd, di;
            fd = $fopen(fn, "w");
            for (di = 0; di < got_n; di = di + 1) $fdisplay(fd, "%02X", got_mem[di]);
            $fclose(fd);
        end

        // ---- checks ----
        if (got_n != NOUT) begin
            $display("FAIL: received %0d bytes, expected %0d", got_n, NOUT); errors = errors + 1;
        end
        for (i = 0; i < NOUT && i < got_n; i = i + 1)
            if (got_mem[i] !== exp_mem[i]) begin
                if (errors < 10) $display("MISMATCH frame %0d px %0d (x=%0d y=%0d): got %02h exp %02h",
                                          i / NPIX, i % NPIX, (i % NPIX) % W, (i % NPIX) / W, got_mem[i], exp_mem[i]);
                errors = errors + 1;
            end
        if (NF >= 2 && led !== thr_mem[NF-2]) begin
            $display("FAIL: led=%0d expected threshold %0d", led, thr_mem[NF-2]); errors = errors + 1;
        end
        if (dut.err_flags !== (BADSTOP ? 3'b100 : 3'b000)) begin
            $display("FAIL: sticky error flags = %b (in_ovf,out_ovf,rx_frame_err)", dut.err_flags); errors = errors + 1;
        end
        if (ox_err != 0)   begin $display("FAIL: %0d unknown (X) values on outputs", ox_err); errors = errors + 1; end
        if (stop_err != 0) begin $display("FAIL: %0d TX stop-bit errors", stop_err); errors = errors + 1; end

        if (errors == 0) $display("TB_RESULT: PASS  (vec=%0s bytes=%0d led=%0d baud=%0d ppm=%0d stops=%0d mode=%0d midreset=%0d)",
                                  vec, got_n, led, BAUD, PPM, STOPS, MODE, MIDRESET);
        else             $display("TB_RESULT: FAIL  (%0d errors, vec=%0s)", errors, vec);
        $finish;
    end
endmodule
