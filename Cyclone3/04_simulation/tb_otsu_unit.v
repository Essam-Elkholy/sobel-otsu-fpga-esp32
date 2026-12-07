`timescale 1ns/1ps
// Unit test of otsu_dynamic_threshold with BACK-TO-BACK input (1 magnitude per clock),
// which exercises the histogram read-modify-write forwarding that the UART-fed top level
// never reaches. Vectors from ../01_python_host/gen_otsu_unit.py (hw_model.otsu_hw).
// +VEC=<dir with mags.hex, exp_thr.hex>, parameters N (pixels per case), NC (cases)
module tb_otsu_unit;
    parameter N = 1000, NC = 4;
    reg clk = 0; always #10 clk = ~clk;
    reg rst_n = 0, start = 0, gv = 0; reg [7:0] gin = 0;
    wire busy; wire [7:0] thr;
    otsu_dynamic_threshold dut(.clk(clk), .rst_n(rst_n), .start(start), .busy(busy),
                               .grad_valid(gv), .grad_in(gin), .otsu_threshold(thr));
    reg [7:0] mags [0:N*NC-1];
    reg [7:0] exp_t [0:NC-1];
    reg [8*200-1:0] vec; reg [8*260-1:0] fn;
    integer c, i, errors = 0;
    initial begin
        if (!$value$plusargs("VEC=%s", vec)) begin $display("ERROR: +VEC"); $finish; end
        $sformat(fn, "%0s/mags.hex", vec);    $readmemh(fn, mags);
        $sformat(fn, "%0s/exp_thr.hex", vec); $readmemh(fn, exp_t);
        #100 rst_n = 1;
        while (busy) @(posedge clk);
        for (c = 0; c < NC; c = c + 1) begin
            for (i = 0; i < N; i = i + 1) begin @(posedge clk); gv <= 1; gin <= mags[c*N+i]; end
            @(posedge clk); gv <= 0;
            repeat (10) @(posedge clk);
            start <= 1; @(posedge clk); start <= 0; @(posedge clk);
            while (busy) @(posedge clk);
            if (thr !== exp_t[c]) begin $display("MISMATCH case %0d: thr=%0d expected %0d", c, thr, exp_t[c]); errors = errors + 1; end
        end
        if (errors == 0) $display("TB_RESULT: PASS (otsu unit, %0d cases)", NC); else $display("TB_RESULT: FAIL (%0d)", errors);
        $finish;
    end
endmodule
