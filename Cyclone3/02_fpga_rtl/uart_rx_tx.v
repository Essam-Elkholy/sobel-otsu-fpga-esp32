// File: uart_rx_tx.v
// Description: 8N1 UART receiver (2-FF synchronised, stop-bit checked) and transmitter.
//              The receiver also tolerates a 2nd stop bit (it simply sees idle level).

module uart_rx_ctrl #(
    parameter CLK_FREQ  = 50000000,
    parameter BAUD_RATE = 115200
)(
    input  wire       clk,
    input  wire       rst_n,
    input  wire       rx_pin,
    output reg        rx_valid,     // 1-clock pulse, byte good (stop bit was high)
    output reg  [7:0] rx_data,
    output reg        rx_frame_err  // 1-clock pulse, stop bit was low (byte discarded)
);
    // Rounded divider (e.g. 921600 Bd -> 54 instead of truncating 54.25 is identical,
    // but 3 MBd -> 17 instead of 16 is closer); error must stay well below ~2 %.
    localparam integer CLKS_PER_BIT = (CLK_FREQ + BAUD_RATE/2) / BAUD_RATE;
    localparam integer HALF_BIT     = CLKS_PER_BIT / 2;

    localparam [2:0] ST_IDLE = 3'd0, ST_START = 3'd1, ST_DATA = 3'd2,
                     ST_STOP = 3'd3, ST_WAIT_HI = 3'd4;

    reg rx_sync1, rx_sync2;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin rx_sync1 <= 1'b1; rx_sync2 <= 1'b1; end
        else        begin rx_sync1 <= rx_pin; rx_sync2 <= rx_sync1; end
    end

    reg [2:0]  state;
    reg [15:0] clk_cnt;
    reg [2:0]  bit_idx;
    reg [7:0]  shift_reg;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE; clk_cnt <= 16'd0; bit_idx <= 3'd0; shift_reg <= 8'd0;
            rx_valid <= 1'b0; rx_data <= 8'd0; rx_frame_err <= 1'b0;
        end else begin
            rx_valid     <= 1'b0;
            rx_frame_err <= 1'b0;
            case (state)
                ST_IDLE: begin
                    clk_cnt <= 16'd0;
                    bit_idx <= 3'd0;
                    if (rx_sync2 == 1'b0) state <= ST_START;
                end
                ST_START: begin   // re-check start bit in its middle (glitch filter)
                    if (clk_cnt == HALF_BIT - 1) begin
                        clk_cnt <= 16'd0;
                        state   <= (rx_sync2 == 1'b0) ? ST_DATA : ST_IDLE;
                    end else clk_cnt <= clk_cnt + 16'd1;
                end
                ST_DATA: begin
                    if (clk_cnt == CLKS_PER_BIT - 1) begin
                        clk_cnt            <= 16'd0;
                        shift_reg[bit_idx] <= rx_sync2;
                        if (bit_idx == 3'd7) begin bit_idx <= 3'd0; state <= ST_STOP; end
                        else bit_idx <= bit_idx + 3'd1;
                    end else clk_cnt <= clk_cnt + 16'd1;
                end
                ST_STOP: begin    // sample in the middle of the stop bit
                    if (clk_cnt == CLKS_PER_BIT - 1) begin
                        clk_cnt <= 16'd0;
                        if (rx_sync2 == 1'b1) begin
                            rx_data  <= shift_reg;
                            rx_valid <= 1'b1;
                            state    <= ST_IDLE;
                        end else begin
                            rx_frame_err <= 1'b1;
                            state        <= ST_WAIT_HI;   // break / garbage: wait for idle
                        end
                    end else clk_cnt <= clk_cnt + 16'd1;
                end
                ST_WAIT_HI: if (rx_sync2 == 1'b1) state <= ST_IDLE;
                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule


module uart_tx_ctrl #(
    parameter CLK_FREQ  = 50000000,
    parameter BAUD_RATE = 115200
)(
    input  wire       clk,
    input  wire       rst_n,
    input  wire       tx_start,   // honoured only while tx_busy == 0
    input  wire [7:0] tx_data,
    output reg        tx_pin,
    output wire       tx_busy
);
    localparam integer CLKS_PER_BIT = (CLK_FREQ + BAUD_RATE/2) / BAUD_RATE;
    localparam [1:0] ST_IDLE = 2'd0, ST_START = 2'd1, ST_DATA = 2'd2, ST_STOP = 2'd3;

    reg [1:0]  state;
    reg [15:0] clk_cnt;
    reg [2:0]  bit_idx;
    reg [7:0]  tx_shift;

    assign tx_busy = (state != ST_IDLE);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE; clk_cnt <= 16'd0; bit_idx <= 3'd0; tx_shift <= 8'd0; tx_pin <= 1'b1;
        end else begin
            case (state)
                ST_IDLE: begin
                    tx_pin <= 1'b1; clk_cnt <= 16'd0; bit_idx <= 3'd0;
                    if (tx_start) begin tx_shift <= tx_data; state <= ST_START; end
                end
                ST_START: begin
                    tx_pin <= 1'b0;
                    if (clk_cnt == CLKS_PER_BIT - 1) begin clk_cnt <= 16'd0; state <= ST_DATA; end
                    else clk_cnt <= clk_cnt + 16'd1;
                end
                ST_DATA: begin
                    tx_pin <= tx_shift[bit_idx];
                    if (clk_cnt == CLKS_PER_BIT - 1) begin
                        clk_cnt <= 16'd0;
                        if (bit_idx == 3'd7) begin bit_idx <= 3'd0; state <= ST_STOP; end
                        else bit_idx <= bit_idx + 3'd1;
                    end else clk_cnt <= clk_cnt + 16'd1;
                end
                ST_STOP: begin
                    tx_pin <= 1'b1;
                    if (clk_cnt == CLKS_PER_BIT - 1) begin clk_cnt <= 16'd0; state <= ST_IDLE; end
                    else clk_cnt <= clk_cnt + 16'd1;
                end
                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
