// File: otsu_dynamic_threshold.v
// Target: Altera Cyclone III (1 M9K for the histogram + embedded multipliers)
// Description: Accumulates a 256-bin histogram of Sobel magnitudes while idle (busy=0).
//              A 'start' pulse (issued by the top level after the pixel pipeline has
//              drained) runs one Otsu sweep over that histogram (~8.7 k clocks), updates
//              otsu_threshold, clears the histogram and returns to accumulation.
//              The new threshold therefore applies to the NEXT frame (one-frame lag).
//
// Otsu definition used (and mirrored bit-exactly by 01_python_host/hw_model.py):
//   class0 = bins 0..T, class1 = bins T+1..255
//   mu0/mu1 are integer means with 2 fractional bits (floor(4*sum/w), 10 bit)
//   var(T) = ((w0*w1) >> 8) * (mu0-mu1)^2        (w scaled >>3 above 65535 pixels)
//   T = lowest T with the strictly largest var; classes that are empty are skipped.
//   If no valid split exists (e.g. constant frame) or a frame has <= 64 pixels the
//   previous threshold is kept.
// Capacity: bin counters 19 bit -> up to 524,287 pixels per frame.

module otsu_dynamic_threshold #(
    parameter [7:0] DEFAULT_THRESH = 8'd40
)(
    input  wire       clk,
    input  wire       rst_n,
    input  wire       start,        // 1-clock pulse; pixel pipeline must be empty
    output wire       busy,         // high while sweeping/clearing; accumulation paused
    input  wire       grad_valid,
    input  wire [7:0] grad_in,
    output reg  [7:0] otsu_threshold
);
    (* ramstyle = "M9K" *) reg [18:0] hist_ram [0:255];

    reg  [7:0]  ram_raddr;
    reg  [7:0]  ram_waddr;
    reg  [18:0] ram_wdata;
    reg         ram_we;
    reg  [18:0] ram_q;

    always @(posedge clk) begin
        if (ram_we) hist_ram[ram_waddr] <= ram_wdata;
        ram_q <= hist_ram[ram_raddr];
    end

    localparam [2:0] ST_ACCUM  = 3'd0,
                     ST_RD_BIN = 3'd1,
                     ST_LATCH  = 3'd2,
                     ST_DIVIDE = 3'd3,
                     ST_MUL1   = 3'd4,
                     ST_EVAL   = 3'd5,
                     ST_CLEAR  = 3'd6;

    reg [2:0]  state;
    assign busy = (state != ST_ACCUM);

    reg        acc_v_d1, acc_v_d2;
    reg [7:0]  acc_g_d1, acc_g_d2;
    reg [18:0] last_written_cnt;
    reg [18:0] total_pixels;
    reg [26:0] total_moment;

    reg [7:0]  bin_k;
    reg [18:0] w0, w1;
    reg [26:0] sum0;
    reg [4:0]  div_cnt;

    reg [28:0] dvd0, dvd1;
    reg [19:0] rem0, rem1;
    reg [9:0]  quo0, quo1;

    wire [19:0] rem0_shift = {rem0[18:0], dvd0[28]};
    wire [19:0] rem1_shift = {rem1[18:0], dvd1[28]};
    wire        sub0_ok    = (rem0_shift >= {1'b0, w0});
    wire        sub1_ok    = (rem1_shift >= {1'b0, w1});

    wire [9:0]  diff_mu   = (quo0 >= quo1) ? (quo0 - quo1) : (quo1 - quo0);
    wire [15:0] w0_scaled = (total_pixels > 19'd65535) ? w0[18:3] : w0[15:0];
    wire [15:0] w1_scaled = (total_pixels > 19'd65535) ? w1[18:3] : w1[15:0];

    reg [19:0] diff_sq_r;
    reg [31:0] w_prod_r;
    reg [43:0] max_variance;
    reg [7:0]  best_k;

    wire [43:0] cur_var = w_prod_r[31:8] * diff_sq_r;

    // histogram read-modify-write with forwarding for back-to-back identical bins
    wire [18:0] forwarded_base = (acc_v_d2 && (acc_g_d1 == acc_g_d2)) ? last_written_cnt : ram_q;
    wire [18:0] next_bin_cnt   = forwarded_base + 19'd1;

    // sweep arithmetic for the bin currently in ram_q
    wire [18:0] w0_n   = w0 + ram_q;
    wire [18:0] w1_n   = total_pixels - w0_n;
    wire [26:0] sum0_n = sum0 + (ram_q * bin_k);
    wire [26:0] sum1_n = total_moment - sum0_n;

    always @(*) begin
        if (state == ST_ACCUM) ram_raddr = grad_in;
        else                   ram_raddr = bin_k;
    end

    always @(*) begin
        if (state == ST_ACCUM) begin
            ram_we = acc_v_d1; ram_waddr = acc_g_d1; ram_wdata = next_bin_cnt;
        end else if (state == ST_CLEAR) begin
            ram_we = 1'b1;     ram_waddr = bin_k;    ram_wdata = 19'd0;
        end else begin
            ram_we = 1'b0;     ram_waddr = 8'd0;     ram_wdata = 19'd0;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_CLEAR;
            acc_v_d1 <= 1'b0; acc_v_d2 <= 1'b0; acc_g_d1 <= 8'd0; acc_g_d2 <= 8'd0;
            last_written_cnt <= 19'd0; total_pixels <= 19'd0; total_moment <= 27'd0;
            bin_k <= 8'd0; w0 <= 19'd0; w1 <= 19'd0; sum0 <= 27'd0; div_cnt <= 5'd0;
            dvd0 <= 29'd0; dvd1 <= 29'd0; rem0 <= 20'd0; rem1 <= 20'd0;
            quo0 <= 10'd0; quo1 <= 10'd0; diff_sq_r <= 20'd0; w_prod_r <= 32'd0;
            max_variance <= 44'd0;
            best_k <= DEFAULT_THRESH; otsu_threshold <= DEFAULT_THRESH;
        end else begin
            case (state)
                ST_ACCUM: begin
                    acc_v_d1 <= grad_valid;
                    acc_g_d1 <= grad_in;
                    acc_v_d2 <= acc_v_d1;
                    acc_g_d2 <= acc_g_d1;
                    if (acc_v_d1) begin
                        last_written_cnt <= next_bin_cnt;
                        total_pixels     <= total_pixels + 19'd1;
                        total_moment     <= total_moment + {19'd0, acc_g_d1};
                    end
                    if (start) begin
                        acc_v_d1     <= 1'b0;
                        acc_v_d2     <= 1'b0;
                        bin_k        <= 8'd0;
                        w0           <= 19'd0;
                        sum0         <= 27'd0;
                        max_variance <= 44'd0;
                        best_k       <= otsu_threshold;   // keep old T unless a split wins
                        state        <= (total_pixels > 19'd64) ? ST_RD_BIN : ST_CLEAR;
                    end
                end

                ST_RD_BIN: state <= ST_LATCH;

                ST_LATCH: begin
                    w0      <= w0_n;
                    w1      <= w1_n;
                    sum0    <= sum0_n;
                    dvd0    <= {sum0_n, 2'b00};
                    dvd1    <= {sum1_n, 2'b00};
                    rem0 <= 20'd0; rem1 <= 20'd0; quo0 <= 10'd0; quo1 <= 10'd0;
                    div_cnt <= 5'd29;
                    state   <= ST_DIVIDE;
                end

                ST_DIVIDE: begin
                    if (w0 == 19'd0 || w1 == 19'd0) begin
                        state <= ST_MUL1;
                    end else if (div_cnt > 5'd0) begin
                        dvd0 <= {dvd0[27:0], 1'b0};
                        rem0 <= sub0_ok ? (rem0_shift - {1'b0, w0}) : rem0_shift;
                        quo0 <= {quo0[8:0], sub0_ok};
                        dvd1 <= {dvd1[27:0], 1'b0};
                        rem1 <= sub1_ok ? (rem1_shift - {1'b0, w1}) : rem1_shift;
                        quo1 <= {quo1[8:0], sub1_ok};
                        div_cnt <= div_cnt - 5'd1;
                    end else begin
                        state <= ST_MUL1;
                    end
                end

                ST_MUL1: begin
                    diff_sq_r <= diff_mu * diff_mu;
                    w_prod_r  <= w0_scaled * w1_scaled;
                    state     <= ST_EVAL;
                end

                ST_EVAL: begin
                    if (w0 != 19'd0 && w1 != 19'd0 && (cur_var > max_variance)) begin
                        max_variance <= cur_var;
                        best_k       <= bin_k;
                    end
                    if (bin_k == 8'd255) begin
                        otsu_threshold <= best_k;  // bin 255 always has w1 == 0, so it cannot win
                        bin_k          <= 8'd0;
                        state          <= ST_CLEAR;
                    end else begin
                        bin_k <= bin_k + 8'd1;
                        state <= ST_RD_BIN;
                    end
                end

                ST_CLEAR: begin
                    total_pixels <= 19'd0;
                    total_moment <= 27'd0;
                    acc_v_d1 <= 1'b0; acc_v_d2 <= 1'b0;
                    last_written_cnt <= 19'd0;
                    if (bin_k == 8'd255) begin
                        bin_k <= 8'd0;
                        state <= ST_ACCUM;
                    end else begin
                        bin_k <= bin_k + 8'd1;
                    end
                end

                default: state <= ST_CLEAR;
            endcase
        end
    end
endmodule
