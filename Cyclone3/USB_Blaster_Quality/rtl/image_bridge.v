module image_bridge(
    input wire clk, rst_n,
    input wire [129:0] source,
    output wire [256:0] probe,
    output reg valid,
    output reg [7:0] pixel,
    input wire returned_valid,
    input wire [7:0] returned
);
    // Host holds request, marker flag and payload stable until all 16 replies arrive.
    reg ack, active, marker, pending;
    reg [4:0] sent;
    reg [3:0] received;
    reg [127:0] result, payload, accepted;
    assign probe = {ack, accepted, result};
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pending <= 0; accepted <= 0; ack <= 0; active <= 0; marker <= 0; sent <= 0; received <= 0;
            result <= 0; payload <= 0; valid <= 0; pixel <= 0;
        end else begin
            valid <= 0;
            if (!active && !pending && source[129] != ack) begin
                pending <= 1; // Leave an extra clock for the synchronized payload to settle.
            end else if (pending) begin
                pending <= 0; accepted <= source[127:0];
                active <= 1; marker <= source[128]; payload <= source[127:0];
                sent <= 0; received <= 0;
            end else if (active) begin
                if (marker) begin
                    valid <= 1; pixel <= 8'hff; marker <= 0;
                end else if (sent < 16) begin
                    valid <= 1; pixel <= payload[127:120];
                    payload <= {payload[119:0],8'h00}; sent <= sent + 1'b1;
                end
                if (returned_valid) begin
                    result <= {result[119:0],returned};
                    received <= received + 1'b1;
                    if (received == 15) begin
                        active <= 0; ack <= source[129];
                    end
                end
            end
        end
    end
endmodule
