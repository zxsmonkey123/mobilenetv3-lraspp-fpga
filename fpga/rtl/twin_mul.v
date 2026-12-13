`timescale 1ns/1ps
module twin_mul(input ap_clk,ap_rst, input [8:0] x_V, input [7:0] w0_V,w1_V, output [31:0] ap_return, input ap_ce);
  // One token per enabled edge. A/D and B1, AD and B2, M, P.
  wire signed [29:0] lo = $signed(w0_V);
  wire signed [24:0] hi = $signed({w1_V,16'b0});
  wire signed [17:0] factor = $signed(x_V);
  wire [47:0] p;
  // Adding 0x8000 corrects the upper product. Undo bit 15 on the lower.
  // Both products must be in [-32640,32640] (centred int8 times int8).
  DSP48E1 #(.USE_DPORT("TRUE"),.AREG(1),.ACASCREG(1),.DREG(1),.ADREG(1),
    .BREG(2),.BCASCREG(2),.MREG(1),.PREG(1),.CREG(0),.INMODEREG(0),
    .ALUMODEREG(0),.OPMODEREG(0),.CARRYINREG(0),.CARRYINSELREG(0)) mac (
    .CLK(ap_clk),.A(lo),.D(hi),.B(factor),.C(48'h8000),.P(p),
    .INMODE(5'b00100),.OPMODE(7'b0110101),.ALUMODE(4'd0),
    .CEA1(1'b0),.CEA2(ap_ce),.CEB1(ap_ce),.CEB2(ap_ce),.CED(ap_ce),
    .CEAD(ap_ce),.CEM(ap_ce),.CEP(ap_ce),.CEC(1'b0),.CEINMODE(1'b0),
    .CEALUMODE(1'b0),.CECTRL(1'b0),.CECARRYIN(1'b0),
    .ACIN(30'd0),.BCIN(18'd0),.PCIN(48'd0),.CARRYCASCIN(1'b0),
    .CARRYIN(1'b0),.CARRYINSEL(3'd0),.MULTSIGNIN(1'b0),
    .RSTA(1'b0),.RSTB(1'b0),.RSTC(1'b0),.RSTD(1'b0),.RSTM(1'b0),
    .RSTP(1'b0),.RSTINMODE(1'b0),.RSTCTRL(1'b0),.RSTALUMODE(1'b0),
    .RSTALLCARRYIN(1'b0));
  assign ap_return = p[31:0] ^ 32'h8000;
endmodule
