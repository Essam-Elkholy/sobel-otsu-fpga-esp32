module top_cyclone3_sobel_otsu #(
    parameter IMG_WIDTH      = 320,
    parameter IMG_HEIGHT     = 240,
    parameter LED_ACTIVE_LOW = 0         // UNVERIFIED for this board: set 1 if LEDs light on logic 0
)(
    input  wire       clk_50m,   // Y5 50 MHz oscillator, PIN_AH15 (1.8 V)
    input  wire       rst_n,     // S5 CPU_RESETn push button, PIN_T21 (active low)
    input  wire       sw_mode,   // SW6.1 USER_DIPSW0: open(1)=binary edges, closed(0)=Sobel magnitude
    output wire [7:0] led        // Otsu threshold of the last completed frame
);
    localparam [7:0] SOF = 8'hFF;
    localparam integer DRAIN_CLKS = 32;  // > pipeline depth (line buffer 3 + Sobel 4 + histogram 2)

    // ---------------- reset: async assert, synchronous release ----------------
    reg [1:0] rst_ff;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) rst_ff <= 2'b00;
        else        rst_ff <= {rst_ff[0], 1'b1};
    end
    wire rstn = rst_ff[1];

    // ---------------- mode switch synchroniser ----------------
    reg [1:0] mode_ff;
    always @(posedge clk_50m or negedge rstn) begin
        if (!rstn) mode_ff <= 2'b00;
        else       mode_ff <= {mode_ff[0], sw_mode};
    end
    wire sw_mode_s = mode_ff[1];

    wire rx_valid;
    wire [7:0] rx_byte;
    // ---------------- input FIFO (absorbs the Otsu sweep stall, any host timing) ----
    wire        in_empty, in_full, in_ovf, in_valid;
    wire [8:0]  in_dout;
    wire        in_marker = in_dout[8];
    wire [7:0]  in_data   = in_dout[7:0];

    // ---------------- frame control ----------------
    localparam [2:0] S_RUN = 3'd0, S_DRAIN = 3'd1, S_START = 3'd2, S_WAIT1 = 3'd3, S_WAIT = 3'd4;
    reg [2:0]  fstate;
    reg [5:0]  drain_cnt;
    reg        otsu_start;
    wire       otsu_busy;
    reg        mode_lat;

    reg        pix_valid;
    reg [7:0]  pix_in;
    reg [9:0]  pix_x, pix_y, next_x, next_y;

    // one pop every 2nd clock at most, so a marker can never be followed by a lost pop
    wire in_pop = (fstate == S_RUN) && !otsu_busy && !in_empty && !in_valid;

    sync_fifo #(.WIDTH(9), .AW(10)) u_in_fifo (
        .clk(clk_50m), .rst_n(rstn),
        .wr_en(rx_valid), .din({rx_byte == SOF, rx_byte}),
        .rd_en(in_pop), .dout(in_dout), .dout_valid(in_valid),
        .empty(in_empty), .full(in_full), .overflow(in_ovf));

    always @(posedge clk_50m or negedge rstn) begin
        if (!rstn) begin
            fstate <= S_RUN; drain_cnt <= 6'd0; otsu_start <= 1'b0; mode_lat <= 1'b0;
            pix_valid <= 1'b0; pix_in <= 8'd0;
            pix_x <= 10'd0; pix_y <= 10'd0; next_x <= 10'd0; next_y <= 10'd0;
        end else begin
            pix_valid  <= 1'b0;
            otsu_start <= 1'b0;
            case (fstate)
                S_RUN: begin
                    if (in_valid) begin
                        if (in_marker) begin
                            next_x <= 10'd0; next_y <= 10'd0;
                            mode_lat  <= sw_mode_s;     // mode is frozen for a whole frame
                            drain_cnt <= DRAIN_CLKS[5:0];
                            fstate    <= S_DRAIN;
                        end else begin
                            pix_valid <= 1'b1;
                            pix_in    <= in_data;
                            pix_x     <= next_x;
                            pix_y     <= next_y;
                            if (next_x == IMG_WIDTH - 1) begin
                                next_x <= 10'd0;
                                next_y <= (next_y == IMG_HEIGHT - 1) ? 10'd0 : next_y + 10'd1;
                            end else next_x <= next_x + 10'd1;
                        end
                    end
                end
                S_DRAIN: begin                          // let the last pixels reach the histogram
                    if (drain_cnt == 6'd0) fstate <= S_START;
                    else drain_cnt <= drain_cnt - 6'd1;
                end
                S_START: begin otsu_start <= 1'b1; fstate <= S_WAIT1; end
                S_WAIT1: fstate <= S_WAIT;              // busy rises one clock after start
                S_WAIT:  if (!otsu_busy) fstate <= S_RUN;
                default: fstate <= S_RUN;
            endcase
        end
    end

    // ---------------- 3x3 window, Sobel, Otsu ----------------
    wire       win_valid, win_border;
    wire [7:0] p11, p12, p13, p21, p22, p23, p31, p32, p33;
    line_buffer_3x3 #(.IMG_WIDTH(IMG_WIDTH), .IMG_HEIGHT(IMG_HEIGHT)) u_line_buffer (
        .clk(clk_50m), .rst_n(rstn),
        .pix_valid(pix_valid), .pix_in(pix_in), .x_coord(pix_x), .y_coord(pix_y),
        .win_valid(win_valid), .is_border(win_border),
        .p11(p11), .p12(p12), .p13(p13), .p21(p21), .p22(p22), .p23(p23),
        .p31(p31), .p32(p32), .p33(p33));

    wire [7:0] otsu_thresh;
    wire sobel_valid;
    wire [7:0] sobel_mag, unthinned;
    thin_sobel #(.W(IMG_WIDTH), .H(IMG_HEIGHT)) edges (
        .clk(clk_50m), .rst_n(rstn), .frame_start(otsu_start), .valid(win_valid), .border(win_border),
        .a(p11), .b(p12), .c(p13), .d(p21), .f(p23), .g(p31), .h(p32), .i(p33),
        .ready(sobel_valid), .thin(sobel_mag), .magnitude(unthinned));

    otsu_dynamic_threshold u_otsu (
        .clk(clk_50m), .rst_n(rstn),
        .start(otsu_start), .busy(otsu_busy),
        .grad_valid(sobel_valid), .grad_in(sobel_mag),
        .otsu_threshold(otsu_thresh));

    // Each JTAG request carries 16 pixels. Hold the reply until the next request.
    wire [7:0] tx_pixel = mode_lat ? ((sobel_mag > otsu_thresh) ? 8'hff : 8'h00) : unthinned;
    wire [129:0] source;
    wire [256:0] probe;
    altsource_probe #(.instance_id("EDG2"), .source_width(130), .probe_width(257),
                      .enable_metastability("YES"), .source_initial_value("0")) jtag (
        .source_clk(clk_50m), .source_ena(1'b1), .source(source), .probe(probe));
    image_bridge bridge (.clk(clk_50m), .rst_n(rstn), .source(source), .probe(probe),
        .valid(rx_valid), .pixel(rx_byte), .returned_valid(sobel_valid), .returned(tx_pixel));
    assign led = LED_ACTIVE_LOW ? ~otsu_thresh : otsu_thresh;
endmodule
