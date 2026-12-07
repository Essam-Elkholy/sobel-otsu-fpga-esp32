`timescale 1ns/1ps
// File-backed UART driver for videos. The DUT stays powered between frames.
module tb_video_uart;
    parameter MODE = 1;
    localparam BIT_NS = 200;
    localparam PIXELS = 160*120;
    reg clk=0, rst_n=0, rx=1;
    always #10 clk=~clk;
    wire tx;
    top_cyclone3_sobel_otsu #(.BAUD_RATE(5000000)) dut(
        .clk_50m(clk), .rst_n(rst_n), .sw_mode(MODE != 0),
        .uart_rx(rx), .uart_tx(tx), .led());
    integer input_fd, output_fd, received=0, target, frame, i, data, waited;
    reg [8*128-1:0] dump_name;
    task send_byte(input [7:0] b);
        integer k;
        begin
            rx=0; #BIT_NS;
            for(k=0;k<8;k=k+1) begin rx=b[k]; #BIT_NS; end
            rx=1; #BIT_NS;
        end
    endtask
    reg [7:0] result;
    integer bit_index;
    always begin
        @(negedge tx);
        if(rst_n) begin
            #(BIT_NS*1.5);
            for(bit_index=0;bit_index<8;bit_index=bit_index+1) begin
                result[bit_index]=tx; #BIT_NS;
            end
            if(tx !== 1'b1 || ^result === 1'bx) begin $display("Invalid TX byte"); $finish; end
            $fwrite(output_fd,"%c",result);
            received=received+1;
        end
    end
    initial begin
        if(!$value$plusargs("FRAMES=%d",target) || !$value$plusargs("DUMP=%s",dump_name)) $finish;
        input_fd=$fopen("gray.raw","rb"); output_fd=$fopen(dump_name,"wb");
        if(!input_fd || !output_fd) $finish;
        #200; rst_n=1; #2000;
        for(frame=0;frame<target;frame=frame+1) begin
            received=0;
            send_byte(8'hff);
            for(i=0;i<PIXELS;i=i+1) begin
                data=$fgetc(input_fd);
                if(data<0) $finish;
                send_byte(data[7:0]);
            end
            waited=0;
            while(received<PIXELS && waited<2000) begin #(10*BIT_NS); waited=waited+1; end
            #(40*BIT_NS);
            if(received!=PIXELS || dut.err_flags!==3'b000) begin $display("UART frame failed"); $finish; end
            $display("Frame %0d/%0d captured",frame+1,target);
        end
        $fclose(input_fd); $fclose(output_fd);
        $display("VIDEO UART PASS"); $finish;
    end
endmodule
