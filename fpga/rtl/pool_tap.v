`timescale 1ns/1ps
module pool_tap (
    input wire clk, reset,
    input wire cfg_valid,
    input wire [26:0] cfg,
    input wire write_valid, write_ready,
    input wire [7:0] write_strobe,
    input wire [63:0] write_data,
    input wire next_sum,
    output wire [31:0] status,
    output wire [31:0] sum,
    output reg [23:0] wait_cycles
);
    reg [18:0] remaining;
    reg [5:0] groups, write_group, clear_group, read_group;
    reg [2:0] read_lane;
    reg clearing, sample_valid, enabled, stalled;
    reg [5:0] sample_group;
    reg [63:0] sample_data;
    reg stem_mirror, line18_mirror;
    reg [4:0] pool_row;
    reg [11:0] phase_beat;
    wire [11:0] mirror_beats = line18_mirror ?
        (pool_row == 0 ? 12'd2592 : pool_row == 19 ? 12'd864 : 12'd1728) :
        stem_mirror ? 12'd1152 : 12'd0;
    wire [11:0] row_end = mirror_beats + (line18_mirror ? 12'd431 : 12'd287);
    wire pool_beat = phase_beat >= mirror_beats;
    wire fire = write_valid && write_ready;
    wire complete = enabled && !clearing && !sample_valid && remaining == 0;
    wire [5:0] update_group = clearing ? clear_group : sample_group;
    wire [21:0] read_lane_sum [0:7];
    assign status = {complete, 12'd0, remaining};
    assign sum = {10'd0, read_lane_sum[read_lane]};

    always @(posedge clk) begin
        if (reset) begin
            enabled <= 0;
            clearing <= 0;
            sample_valid <= 0;
            remaining <= 0;
            stalled <= 0;
            wait_cycles <= 0;
            stem_mirror <= 0;
            line18_mirror <= 0;
            pool_row <= 0;
            phase_beat <= 0;
        end else begin
            stalled <= write_valid && !write_ready;
            if (stalled) wait_cycles <= wait_cycles + 1'b1;
            sample_valid <= 0;
            if (enabled && (stem_mirror || line18_mirror) && fire) begin
                phase_beat <= phase_beat == row_end ? 12'd0 : phase_beat + 1'b1;
                if (phase_beat == row_end) pool_row <= pool_row + 1'b1;
            end
            if (cfg_valid) begin
                stem_mirror <= cfg[25];
                line18_mirror <= cfg[26];
                pool_row <= 0;
                phase_beat <= 0;
                enabled <= cfg[5:0] >= 2 && cfg[5:0] <= 36 && cfg[24:6] != 0;
                clearing <= cfg[5:0] >= 2 && cfg[5:0] <= 36;
                remaining <= cfg[24:6];
                groups <= cfg[5:0];
                clear_group <= 0;
                write_group <= 0;
                read_group <= 0;
                read_lane <= 0;
            end else if (clearing) begin
                if (clear_group + 1'b1 == groups) clearing <= 0;
                else clear_group <= clear_group + 1'b1;
            end else if (enabled && remaining != 0 && fire && pool_beat && &write_strobe) begin
                sample_valid <= 1;
                sample_group <= write_group;
                sample_data <= write_data;
                remaining <= remaining - 1'b1;
                write_group <= write_group + 1'b1 == groups ? 0 : write_group + 1'b1;
            end
            if (!cfg_valid && next_sum && complete) begin
                read_lane <= read_lane + 1'b1;
                if (read_lane == 7) read_group <= read_group + 1'b1;
            end
        end
    end

    genvar lane;
    generate for (lane=0; lane<8; lane=lane+1) begin : channels
        (* ram_style = "distributed" *) reg [21:0] running [0:35];
        assign read_lane_sum[lane] = running[read_group];
        always @(posedge clk) begin
            if (!reset && !cfg_valid && (clearing || sample_valid))
                running[update_group] <= clearing ? 22'd0 :
                    running[update_group]+{14'd0, sample_data[8*lane+:8]};
        end
    end endgenerate
endmodule
