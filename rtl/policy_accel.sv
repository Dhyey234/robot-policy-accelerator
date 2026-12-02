`default_nettype none
`include "policy_shifts.svh"

module policy_accel (
    input  wire         clk,
    input  wire         reset,
    input  wire         in_valid,
    output wire         in_ready,
    input  wire [127:0] in_data,
    output reg          out_valid,
    input  wire         out_ready,
    output reg  [23:0]  out_data
);
    localparam [2:0] IDLE = 0, SETUP = 1, STREAM = 2, STORE = 3, OUTPUT = 4;
    reg [2:0] state;
    reg [1:0] layer_index;
    reg [2:0] group_index;

    // One ROM word fans out four signed weights for the same input activation.
    (* ram_style = "block" *) reg [31:0] weights [0:415];
    reg [127:0] biases [0:16];
    initial begin
        $readmemh("weights.hex", weights);
        $readmemh("biases.hex", biases);
    end

    reg [127:0] inputs;
    reg [7:0] hidden_a [0:31];
    reg [7:0] hidden_b [0:31];
    reg [8:0] weight_address;
    reg [4:0] bias_address;
    reg [5:0] issued;
    wire [5:0] count = (layer_index == 0) ? 6'd16 : 6'd32;
    wire issue = state == STREAM && issued < count;

    reg [31:0] weight_word;
    reg signed [7:0] activation;
    reg read_valid, read_last, mac_valid, mac_last;
    reg signed [15:0] product [0:3];
    reg signed [31:0] accum [0:3];
    wire [127:0] bias_word = biases[bias_address];

    function automatic [7:0] requantize(
        input signed [31:0] value,
        input integer shift,
        input bit relu
    );
        reg signed [31:0] half_step, offset, rounded;
        begin
            // Arithmetic right shift floors. Subtract one from the positive
            // offset for negative accumulators to break ties away from zero.
            half_step = 32'sd1 <<< (shift - 1);
            offset = value[31] ? half_step - 32'sd1 : half_step;
            rounded = (value + offset) >>> shift;
            if (relu && value[31])
                requantize = 8'd0;
            else if (rounded > 32'sd127)
                requantize = 8'h7f;
            else if (rounded < -32'sd127)
                requantize = 8'h81;
            else
                requantize = rounded[7:0];
        end
    endfunction

    wire [7:0] result [0:3];
    genvar lane;
    generate
        for (lane = 0; lane < 4; lane = lane + 1) begin : mac_lane
            assign result[lane] =
                (layer_index == 0) ? requantize(accum[lane], `POLICY_SHIFT_0, 1'b1) :
                (layer_index == 1) ? requantize(accum[lane], `POLICY_SHIFT_1, 1'b1) :
                                    requantize(accum[lane], `POLICY_SHIFT_2, 1'b0);
            always @(posedge clk) begin
                if (read_valid)
                    product[lane] <= activation * $signed(weight_word[8*lane +: 8]);
                if (state == SETUP)
                    accum[lane] <= $signed(bias_word[32*lane +: 32]);
                else if (mac_valid)
                    accum[lane] <= accum[lane] + {{16{product[lane][15]}}, product[lane]};
            end
        end
    endgenerate

    // ROM and activation read occupy one stage. A product register separates
    // the multipliers from the accumulation feedback path.
    always @(posedge clk) begin
        if (issue) begin
            weight_word <= weights[weight_address];
            case (layer_index)
                0: activation <= inputs[8*issued[3:0] +: 8];
                1: activation <= hidden_a[issued[4:0]];
                default: activation <= hidden_b[issued[4:0]];
            endcase
        end
    end

    assign in_ready = state == IDLE && !reset;
    integer index;
    always @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            out_valid <= 1'b0;
            out_data <= 0;
            read_valid <= 1'b0;
            mac_valid <= 1'b0;
            read_last <= 1'b0;
            mac_last <= 1'b0;
            layer_index <= 0;
            group_index <= 0;
            bias_address <= 0;
            weight_address <= 0;
            issued <= 0;
        end else begin
            read_valid <= issue;
            read_last <= issue && issued == count - 1'b1;
            mac_valid <= read_valid;
            mac_last <= read_last;
            case (state)
                IDLE: if (in_valid) begin
                    inputs <= in_data;
                    layer_index <= 0;
                    group_index <= 0;
                    bias_address <= 0;
                    weight_address <= 0;
                    state <= SETUP;
                end
                SETUP: begin
                    issued <= 0;
                    state <= STREAM;
                end
                STREAM: begin
                    if (issue) begin
                        issued <= issued + 1'b1;
                        weight_address <= weight_address + 1'b1;
                    end
                    if (mac_valid && mac_last)
                        state <= STORE;
                end
                STORE: begin
                    if (layer_index == 2) begin
                        out_data <= {result[2], result[1], result[0]};
                        out_valid <= 1'b1;
                        state <= OUTPUT;
                    end else begin
                        for (index = 0; index < 4; index = index + 1) begin
                            if (layer_index == 0)
                                hidden_a[{group_index, 2'b00} + index] <= result[index];
                            else
                                hidden_b[{group_index, 2'b00} + index] <= result[index];
                        end
                        bias_address <= bias_address + 1'b1;
                        if (group_index == 7) begin
                            layer_index <= layer_index + 1'b1;
                            group_index <= 0;
                        end else begin
                            group_index <= group_index + 1'b1;
                        end
                        state <= SETUP;
                    end
                end
                OUTPUT: if (out_ready) begin
                    out_valid <= 1'b0;
                    state <= IDLE;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
