`timescale 1ns/1ps
`default_nettype none

module tb_policy_accel;
    localparam integer EXPECTED_CYCLES = 484;
    reg clk = 1'b0;
    always #5 clk = ~clk;

    reg reset = 1'b1;
    reg in_valid = 1'b0, out_ready = 1'b0;
    reg [127:0] in_data = 0;
    wire in_ready, out_valid;
    wire [23:0] out_data;
    policy_accel dut (.*);

    integer cycle = 0;
    always @(posedge clk) cycle <= cycle + 1;
    integer accepted, observed, vectors, stalls, line, fixture, i, shift, half;
    reg [2047:0] text_line;
    reg [127:0] features;
    reg [255:0] expected_a, expected_b;
    reg [23:0] expected;
    reg [255:0] actual_a, actual_b;

    task automatic submit(input [127:0] value);
        begin
            @(negedge clk);
            in_data = value;
            in_valid = 1;
            while (!in_ready) @(negedge clk);
            @(posedge clk);
            #1;
            accepted = cycle;
            if (in_ready || out_valid) $fatal(1, "bad handshake at accept");
            @(negedge clk);
            in_valid = 0;
            in_data = ~value;
        end
    endtask

    task automatic reset_core;
        begin
            @(negedge clk);
            reset = 1;
            @(posedge clk);
            #1;
            if (out_valid || in_ready) $fatal(1, "interface active during reset");
            @(negedge clk);
            reset = 0;
            #1;
            if (!in_ready || out_valid) $fatal(1, "core did not return to idle");
        end
    endtask

    task automatic check_round(input integer value, shift_bits, signed_expected, relu_expected);
        begin
            if (dut.requantize(value, shift_bits, 1'b0) !== signed_expected[7:0] ||
                dut.requantize(value, shift_bits, 1'b1) !== relu_expected[7:0])
                $fatal(1, "rounding contract: acc=%0d shift=%0d", value, shift_bits);
        end
    endtask

    initial begin
        for (shift = 1; shift <= 24; shift = shift + 1) begin
            half = 1 << (shift - 1);
            check_round(-half, shift, -1, 0);
            check_round(1 - half, shift, 0, 0);
            check_round(half - 1, shift, 0, 0);
            check_round(half, shift, 1, 1);
            check_round(3 * half, shift, 2, 2);
            check_round(-3 * half, shift, -2, 0);
        end
        // Extreme accumulators at a legal small shift saturate, without wrapping.
        check_round(-2000000000, 2, -127, 0);
        check_round(2000000000, 2, 127, 127);
        vectors = 0;
        stalls = 0;
        reset_core();
        submit(128'h123456);
        repeat (5) @(posedge clk);
        reset_core();
        submit(128'h789abc);
        wait (out_valid);
        reset_core();

        fixture = $fopen("vectors.hex", "r");
        if (fixture == 0) $fatal(1, "cannot open fixture");
        line = $fgets(text_line, fixture);
        while (line != 0) begin
            if ($sscanf(text_line, "%h %h %h %h", features, expected_a, expected_b, expected) != 4)
                $fatal(1, "bad fixture on line %0d", vectors + 1);
            submit(features);
            while (!out_valid && cycle - accepted < EXPECTED_CYCLES + 1) begin
                @(posedge clk);
                #1;
                if (in_ready) $fatal(1, "ready while busy");
            end
            observed = cycle - accepted;
            if (!out_valid || observed != EXPECTED_CYCLES)
                $fatal(1, "latency vector %0d: got %0d cycles", vectors, observed);
            for (i = 0; i < 32; i = i + 1) begin
                actual_a[i*8 +:8] = dut.hidden_a[i];
                actual_b[i*8 +:8] = dut.hidden_b[i];
            end
            if (actual_a !== expected_a)
                $fatal(1, "layer 0 vector %0d expected %h got %h", vectors, expected_a, actual_a);
            if (actual_b !== expected_b)
                $fatal(1, "layer 1 vector %0d expected %h got %h", vectors, expected_b, actual_b);
            if (out_data !== expected)
                $fatal(1, "layer 2 vector %0d expected %h got %h", vectors, expected, out_data);
            repeat (vectors % 5) begin
                @(posedge clk);
                #1;
                stalls = stalls + 1;
                if (!out_valid || in_ready || out_data !== expected)
                    $fatal(1, "output did not hold under backpressure");
            end
            @(negedge clk);
            out_ready = 1;
            @(posedge clk);
            #1;
            if (out_valid || !in_ready) $fatal(1, "output did not retire");
            @(negedge clk);
            out_ready = 0;
            vectors = vectors + 1;
            line = $fgets(text_line, fixture);
        end
        if (vectors == 0) $fatal(1, "bad fixture");
        $fclose(fixture);
        $display("PASS vectors=%0d cycles=%0d stalled_cycles=%0d resets=3 rounding_cases=146", vectors, observed, stalls);
        $finish;
    end

    initial begin
        #10000000;
        $fatal(1, "testbench watchdog");
    end
endmodule

`default_nettype wire
