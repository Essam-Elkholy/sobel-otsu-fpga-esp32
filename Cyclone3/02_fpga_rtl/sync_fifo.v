// File: sync_fifo.v
// Description: Single-clock FIFO, 2^AW entries x WIDTH bits, inferred as one M9K for
//              AW=10, WIDTH<=9. Registered read: assert rd_en (when !empty); the data
//              appears on dout one clock later together with dout_valid.
//              Writes while full are discarded and flagged in the sticky 'overflow' bit.
module sync_fifo #(
    parameter WIDTH = 8,
    parameter AW    = 10
)(
    input  wire             clk,
    input  wire             rst_n,
    input  wire             wr_en,
    input  wire [WIDTH-1:0] din,
    input  wire             rd_en,
    output reg  [WIDTH-1:0] dout,
    output reg              dout_valid,
    output wire             empty,
    output wire             full,
    output reg              overflow
);
    reg [WIDTH-1:0] mem [0:(1<<AW)-1];
    reg [AW:0]      wptr, rptr;

    assign empty = (wptr == rptr);
    assign full  = (wptr[AW-1:0] == rptr[AW-1:0]) && (wptr[AW] != rptr[AW]);

    wire do_wr = wr_en && !full;
    wire do_rd = rd_en && !empty;

    // No address collision is possible: a read needs !empty and a write needs !full,
    // so read and write addresses are equal only when one of the two is blocked.
    always @(posedge clk) begin
        if (do_wr) mem[wptr[AW-1:0]] <= din;
        if (do_rd) dout <= mem[rptr[AW-1:0]];
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wptr       <= {(AW+1){1'b0}};
            rptr       <= {(AW+1){1'b0}};
            dout_valid <= 1'b0;
            overflow   <= 1'b0;
        end else begin
            dout_valid <= do_rd;
            if (do_wr) wptr <= wptr + 1'b1;
            if (do_rd) rptr <= rptr + 1'b1;
            if (wr_en && full) overflow <= 1'b1;
        end
    end
endmodule
