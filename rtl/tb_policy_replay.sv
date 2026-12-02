`timescale 1ns/1ps
`default_nettype none

module tb_policy_replay;
    reg clk = 0;
    always #5 clk = ~clk;
    reg reset = 1'b1;
    reg in_valid = 1'b0, out_ready = 1'b1;
    reg [127:0] in_data = 0;
    wire in_ready, out_valid;
    wire [23:0] out_data;
    policy_accel dut (.*);

    localparam [31:0] STDIN = 32'h8000_0000;
    integer received, steps;
    reg [511:0] text_line;
    reg [127:0] value;
    initial begin
        repeat (2) @(negedge clk);
        reset = 1'b0;
        #1;
        received = $fgets(text_line, STDIN);
        while (received != 0) begin
            if ($sscanf(text_line, "%h", value) != 1) $fatal(1, "invalid request");
            if (!in_ready) $fatal(1, "input unavailable");
            in_data = value;
            in_valid = 1'b1;
            @(negedge clk);
            in_valid = 1'b0;
            steps = 0;
            while (!out_valid && steps < 485) begin
                @(negedge clk);
                steps = steps + 1;
            end
            if (!out_valid) $fatal(1, "inference timeout");
            $display("%06h", out_data);
            $fflush();
            @(negedge clk);
            received = $fgets(text_line, STDIN);
        end
        $finish(0);
    end
endmodule

`default_nettype wire
