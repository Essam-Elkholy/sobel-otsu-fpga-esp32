// File: sobel_kernel.v
// Target: Altera Cyclone III
// Description: 4-Stage Pipelined Sobel Edge Detector (|Gx| + |Gy|) >> 1 with Dynamic Otsu Comparator

module sobel_kernel (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       win_valid,
    input  wire       is_border,
    input  wire [7:0] p11, p12, p13,
    input  wire [7:0] p21, p22, p23,
    input  wire [7:0] p31, p32, p33,
    input  wire [7:0] otsu_threshold,
    output reg        out_valid,
    output reg  [7:0] grad_mag,
    output reg        edge_detected
);

    reg [10:0] gx_pos, gx_neg;
    reg [10:0] gy_pos, gy_neg;
    reg        v_s1, bd_s1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            gx_pos <= 11'd0; gx_neg <= 11'd0;
            gy_pos <= 11'd0; gy_neg <= 11'd0;
            v_s1   <= 1'b0;
            bd_s1  <= 1'b1;
        end else begin
            gx_pos <= {3'd0, p13} + {2'd0, p23, 1'b0} + {3'd0, p33};
            gx_neg <= {3'd0, p11} + {2'd0, p21, 1'b0} + {3'd0, p31};
            gy_pos <= {3'd0, p31} + {2'd0, p32, 1'b0} + {3'd0, p33};
            gy_neg <= {3'd0, p11} + {2'd0, p12, 1'b0} + {3'd0, p13};
            v_s1   <= win_valid;
            bd_s1  <= is_border;
        end
    end

    reg [10:0] abs_gx, abs_gy;
    reg        v_s2, bd_s2;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            abs_gx <= 11'd0; abs_gy <= 11'd0;
            v_s2   <= 1'b0;
            bd_s2  <= 1'b1;
        end else begin
            abs_gx <= (gx_pos >= gx_neg) ? (gx_pos - gx_neg) : (gx_neg - gx_pos);
            abs_gy <= (gy_pos >= gy_neg) ? (gy_pos - gy_neg) : (gy_neg - gy_pos);
            v_s2   <= v_s1;
            bd_s2  <= bd_s1;
        end
    end

    wire [11:0] mag_sum    = {1'b0, abs_gx} + {1'b0, abs_gy};
    wire [10:0] mag_scaled = mag_sum[11:1];

    reg [7:0] mag_s3;
    reg       v_s3;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mag_s3 <= 8'd0;
            v_s3   <= 1'b0;
        end else begin
            if (bd_s2)
                mag_s3 <= 8'd0;
            else if (mag_scaled > 11'd255)
                mag_s3 <= 8'd255;
            else
                mag_s3 <= mag_scaled[7:0];

            v_s3  <= v_s2;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid     <= 1'b0;
            grad_mag      <= 8'd0;
            edge_detected <= 1'b0;
        end else begin
            out_valid     <= v_s3;
            grad_mag      <= mag_s3;
            // Otsu class 0 = bins 0..T, class 1 = bins T+1..255  ->  edge iff mag > T.
            // (The original '>= T && T != 0' labelled class-0 bin T as edge and suppressed ALL
            //  edges whenever Otsu legitimately returned T = 0, e.g. flat background + strong edges.)
            edge_detected <= (mag_s3 > otsu_threshold);
        end
    end

endmodule
