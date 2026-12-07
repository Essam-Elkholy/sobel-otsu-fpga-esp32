`timescale 1ns/1ps
// Substitute the source/probe registers only. Every processed byte comes from the project RTL.
module altsource_probe #(parameter instance_id="",source_width=130,probe_width=257,enable_metastability="",source_initial_value="0")
(input source_clk,source_ena,input [probe_width-1:0] probe,output reg [source_width-1:0] source);
endmodule
module tb;
reg clk=0,rst=1,mode; always #10 clk=~clk;
wire [7:0] led;
top_cyclone3_sobel_otsu dut(.clk_50m(clk),.rst_n(rst),.sw_mode(mode),.led(led));
reg [127:0] stim[0:4799], expected[0:14399];
reg toggle=0; integer i,j,timeout,fd;
initial begin
 mode= !$test$plusargs("MAG");
 dut.jtag.source=0; #3 rst=0; #40 rst=1; repeat(300) @(negedge clk);
 $readmemh("stim.hex",stim); $readmemh("expected.hex",expected);
 fd=$fopen("returned.hex","w");
 for(i=0;i<14400;i=i+1) begin
    j=i%4800; toggle=~toggle; dut.jtag.source={toggle,(j==0),stim[j]};
    timeout=0;
    while(dut.probe[256]!==toggle && timeout<12000) begin @(negedge clk);timeout=timeout+1;end
    if(timeout==12000 || dut.probe[255:128]!==stim[j] || dut.probe[127:0]!==expected[i]) begin
        $display("FAIL block %d expected %h received %h",i,expected[i],dut.probe);$finish;
    end
    if(i>=9600) $fdisplay(fd,"%032h",dut.probe[127:0]);
    repeat(i%3) @(negedge clk);
 end
 $fclose(fd);$display("PASS 230400 pixels");$finish;
end
endmodule
