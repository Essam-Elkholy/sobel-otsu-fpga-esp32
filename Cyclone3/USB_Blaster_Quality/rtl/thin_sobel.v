module thin_sobel #(parameter W=320, H=240)(
    input wire clk, rst_n, frame_start, valid, border,
    input wire [7:0] a,b,c,d,f,g,h,i,
    output reg ready,
    output reg [7:0] thin, magnitude
);
    // Sobel lobes fit in 10 bits. Compare full precision gradients before display scaling.
    reg [9:0] left_sum, right_sum, upper_sum, lower_sum;
    reg v1,v2,v3, border1,border2, opposite;
    reg [9:0] ax,ay;
    reg [12:0] sample;
    reg [9:0] x,y;
    wire [12:0] ax5 = ax * 3'd5, ay5 = ay * 3'd5;
    wire [12:0] ax2 = {ax,1'b0}, ay2 = {ay,1'b0};
    wire [1:0] dir = ay5 <= ax2 ? 0 : ax5 <= ay2 ? 1 : opposite ? 2 : 3;
    wire [10:0] strength = {1'b0,ax}+{1'b0,ay};
    always @(posedge clk) begin
        left_sum <= a + {d,1'b0} + g; right_sum <= c + {f,1'b0} + i;
        upper_sum <= a + {b,1'b0} + c; lower_sum <= g + {h,1'b0} + i;
        ax <= right_sum >= left_sum ? right_sum-left_sum : left_sum-right_sum;
        ay <= lower_sum >= upper_sum ? lower_sum-upper_sum : upper_sum-lower_sum;
        opposite <= (right_sum < left_sum) ^ (lower_sum < upper_sum);
        border1 <= border; border2 <= border1;
        sample <= border2 ? 13'd0 : {dir,strength};
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin v1<=0; v2<=0; v3<=0; x<=0; y<=0; end
        else begin
            v1<=valid; v2<=v1; v3<=v2;
            if (frame_start) begin x<=0; y<=0; end
            else if (v3) begin
                if (x==W-1) begin x<=0; y<=y==H-1 ? 0 : y+1'b1; end
                else x<=x+1'b1;
            end
        end
    end
    wire [12:0] nw,n,ne,w,center,e,sw,s,se;
    wire window_ready, margin;
    line_buffer_3x3 #(.IMG_WIDTH(W), .IMG_HEIGHT(H), .DATA_BITS(13)) neighbors(
        .clk(clk),.rst_n(rst_n),.pix_valid(v3),.pix_in(sample),.x_coord(x),.y_coord(y),
        .win_valid(window_ready),.is_border(margin),.p11(nw),.p12(n),.p13(ne),.p21(w),
        .p22(center),.p23(e),.p31(sw),.p32(s),.p33(se));
    reg [10:0] before_peak, after_peak;
    always @* begin
        case(center[12:11])
            0: begin before_peak=w[10:0]; after_peak=e[10:0]; end
            1: begin before_peak=n[10:0]; after_peak=s[10:0]; end
            2: begin before_peak=ne[10:0]; after_peak=sw[10:0]; end
            3: begin before_peak=nw[10:0]; after_peak=se[10:0]; end
        endcase
    end
    wire [10:0] peak = center[10:0];
    wire [7:0] scaled = peak >= 1020 ? 8'hff : peak[9:2];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin ready<=0; thin<=0; magnitude<=0; end
        else begin
            ready <= window_ready;
            magnitude <= margin ? 0 : scaled;
            thin <= !margin && peak > before_peak && peak >= after_peak ? scaled : 0;
        end
    end
endmodule
