// File: line_buffer_3x3.v
// Target: Altera Cyclone III (M9K Simple Dual-Port RAM inference)
// Description: Buffers two image lines and produces a synchronous 3x3 window.
//              Window (p11..p33) ends at the pixel that was just accepted: p33 = (x,y),
//              p11 = (x-2,y-2). is_border=1 while x<2 or y<2 (window not yet valid).
//              Works for back-to-back (1 px/clk) and sparse (UART) pixel arrival.

module line_buffer_3x3 #(
    parameter IMG_WIDTH  = 160,
    parameter IMG_HEIGHT = 120,
    parameter DATA_BITS = 8
)(
    input  wire       clk,
    input  wire       rst_n,
    input  wire       pix_valid,
    input  wire [DATA_BITS-1:0] pix_in,
    input  wire [9:0] x_coord,
    input  wire [9:0] y_coord,
    output reg        win_valid,
    output reg        is_border,
    output reg  [DATA_BITS-1:0] p11, p12, p13,
    output reg  [DATA_BITS-1:0] p21, p22, p23,
    output reg  [DATA_BITS-1:0] p31, p32, p33
);

    (* ramstyle = "M9K" *) reg [DATA_BITS-1:0] line_ram0 [0:IMG_WIDTH-1];
    (* ramstyle = "M9K" *) reg [DATA_BITS-1:0] line_ram1 [0:IMG_WIDTH-1];

    reg [DATA_BITS-1:0] ram0_q, ram1_q;
    reg [DATA_BITS-1:0] pix_d1;
    reg       valid_d1;
    reg [9:0] x_d1, y_d1;

    always @(posedge clk) begin
        if (pix_valid && (x_coord < IMG_WIDTH)) begin
            ram0_q <= line_ram0[x_coord];
            ram1_q <= line_ram1[x_coord];
        end
    end

    always @(posedge clk) begin
        if (valid_d1 && (x_d1 < IMG_WIDTH)) begin
            line_ram0[x_d1] <= ram1_q;
            line_ram1[x_d1] <= pix_d1;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_d1 <= 1'b0;
            pix_d1   <= 8'd0;
            x_d1     <= 10'd0;
            y_d1     <= 10'd0;
        end else begin
            valid_d1 <= pix_valid;
            pix_d1   <= pix_in;
            x_d1     <= x_coord;
            y_d1     <= y_coord;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            p11 <= 8'd0; p12 <= 8'd0; p13 <= 8'd0;
            p21 <= 8'd0; p22 <= 8'd0; p23 <= 8'd0;
            p31 <= 8'd0; p32 <= 8'd0; p33 <= 8'd0;
            win_valid <= 1'b0;
            is_border <= 1'b1;
        end else begin
            win_valid <= valid_d1;

            if (valid_d1) begin
                p11 <= p12; p12 <= p13; p13 <= ram0_q;
                p21 <= p22; p22 <= p23; p23 <= ram1_q;
                p31 <= p32; p32 <= p33; p33 <= pix_d1;

                is_border <= (x_d1 < 10'd2) || (y_d1 < 10'd2);
            end
        end
    end

endmodule
