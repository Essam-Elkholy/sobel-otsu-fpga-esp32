module bulk_video #(parameter W=320, H=240)(input clk_50m, input rst_n, output [7:0] led);
    localparam N=W*H;
    localparam [23:0] SIGNATURE=(W==160) ? 24'h564953 : 24'h564944;
    wire tck, tdi, capture, shift, update;
    wire [2:0] ir;
    wire tdo;
    sld_virtual_jtag #(.sld_instance_index(0), .sld_ir_width(3)) link(
        .tck(tck), .tdi(tdi), .tdo(tdo), .ir_in(ir), .ir_out(3'b000),
        .virtual_state_cdr(capture), .virtual_state_sdr(shift), .virtual_state_udr(update));

    // IR 0 status, 1 rewind, 2 upload, 3 start, 4 download. Scan LSB first.
    reg [16:0] in_addr, out_addr;
    reg [2:0] bit_index;
    reg [7:0] assemble;
    reg request;
    reg done;
    reg [1:0] done_sync;
    reg [31:0] status;
    reg [7:0] input_ram [0:N-1];
    reg edge_ram [0:N-1];
    reg edge_bit;
    always @(posedge tck) begin
        done_sync <= {done_sync[0],done};
        if (capture && ir==0) status <= {SIGNATURE,6'b0,request,done_sync[1]};
        if (shift && ir==0) status <= {1'b0,status[31:1]};
        if (update && ir==1) begin in_addr<=0; out_addr<=0; bit_index<=0; end
        if (shift && ir==2) begin
            assemble <= {tdi,assemble[7:1]};
            bit_index <= bit_index + 1'b1;
            if (bit_index==7) begin
                input_ram[in_addr] <= {tdi,assemble[7:1]};
                in_addr <= in_addr + 1'b1;
            end
        end
        if (update && ir==3 && in_addr==N && bit_index==0) request<=~request;
        if (shift && ir==4) out_addr<=out_addr+1'b1;
        edge_bit <= edge_ram[(shift && ir==4) ? out_addr+17'd1 : out_addr];
    end
    assign tdo = ir==4 ? edge_bit : status[0];

    reg [1:0] req_sync, reset_sync;
    always @(posedge clk_50m or negedge rst_n)
        if (!rst_n) reset_sync<=0; else reset_sync<={reset_sync[0],1'b1};
    always @(posedge clk_50m) req_sync <= {req_sync[0],request};
    localparam IDLE=0, RESET_CORE=1, INIT=2, FEED=3, DRAIN=4, SWEEP=5, WAIT_BUSY=6, CLASSIFY=7, FINISH=8;
    reg [3:0] state;
    wire core_rst = reset_sync[1] && state!=RESET_CORE;
    reg [8:0] delay_count;
    reg [16:0] index, written, delayed_index;
    reg [9:0] x,y,pixel_x,pixel_y;
    reg [7:0] gray, stored;
    reg valid, classify_valid;
    reg [7:0] strength_ram [0:N-1];
    wire [7:0] a,b,c,d,e,f,g,h,i,thin,threshold;
    wire win,border,ready,busy;
    line_buffer_3x3 #(.IMG_WIDTH(W),.IMG_HEIGHT(H)) linebuf(
        .clk(clk_50m),.rst_n(core_rst),.pix_valid(valid),.pix_in(gray),.x_coord(pixel_x),.y_coord(pixel_y),
        .win_valid(win),.is_border(border),.p11(a),.p12(b),.p13(c),.p21(d),.p22(e),.p23(f),.p31(g),.p32(h),.p33(i));
    thin_sobel #(.W(W),.H(H)) sobel(.clk(clk_50m),.rst_n(core_rst),.frame_start(1'b0),
        .valid(win),.border(border),.a(a),.b(b),.c(c),.d(d),.f(f),.g(g),.h(h),.i(i),.ready(ready),.thin(thin),.magnitude());
    otsu_dynamic_threshold otsu(.clk(clk_50m),.rst_n(core_rst),.start(state==SWEEP),
        .busy(busy),.grad_valid(ready),.grad_in(thin),.otsu_threshold(threshold));
    assign led=threshold;
    always @(posedge clk_50m) begin
        gray<=input_ram[index];
        stored<=strength_ram[index];
        if (ready) strength_ram[written]<=thin;
        if (classify_valid) edge_ram[delayed_index]<=stored>threshold;
        valid<=state==FEED;
        pixel_x<=x; pixel_y<=y;
        delayed_index<=index;
        classify_valid<=state==CLASSIFY;
        if (!reset_sync[1]) begin state<=IDLE; done<=0; valid<=0; classify_valid<=0; end
        else case(state)
            IDLE: if(req_sync[1]!=done) state<=RESET_CORE;
            RESET_CORE: begin index<=0; written<=0; x<=0; y<=0; delay_count<=0; state<=INIT; end
            INIT: if(!busy) state<=FEED;
            FEED: begin
                if(x==W-1) begin x<=0; y<=y+1'b1; end else x<=x+1'b1;
                if(index==N-1) state<=DRAIN; else index<=index+1'b1;
            end
            DRAIN: if(written==N) begin
                if(delay_count==8) state<=SWEEP; else delay_count<=delay_count+1'b1;
            end
            SWEEP: state<=WAIT_BUSY;
            WAIT_BUSY: if(!busy) begin index<=0; state<=CLASSIFY; end
            CLASSIFY: if(index==N-1) state<=FINISH; else index<=index+1'b1;
            FINISH: begin done<=req_sync[1]; state<=IDLE; end
            default: state<=IDLE;
        endcase
        if(ready) written<=written+1'b1;
    end
endmodule

