from pathlib import Path
import sys

rtl = Path(sys.argv[1]) / "hdl/verilog"
logic = """
reg [23:0] cycles, writes_in, writes_out;
reg running;
always @(posedge ap_clk) begin
    if (ap_rst_n_inv) begin
        cycles <= 0;
        writes_in <= 0;
        writes_out <= 0;
        running <= 0;
    end else begin
        if (ap_start) running <= 1;
        if (ap_done) running <= 0;
        if (running) cycles <= cycles + 1'b1;
        if (m_axi_gmem_WVALID && m_axi_gmem_WREADY) writes_in <= writes_in + 1'b1;
        if (m_axi_gmemout_WVALID && m_axi_gmemout_WREADY) writes_out <= writes_out + 1'b1;
    end
end
"""
names = ("cycles", "writes_in", "writes_out")
def patch_file(name, changes):
    path = rtl / name
    source = path.read_text(encoding="ascii")
    for anchor, replacement in changes:
        assert source.count(anchor) == 1, anchor
        source = source.replace(anchor, replacement)
    path.write_text(source, encoding="ascii")

patch_file("fastconv.v", [
    ("fastconv_control_s_axi #(", logic + "fastconv_control_s_axi #("),
    ("fastconv_control_s_axi_U(\n", "fastconv_control_s_axi_U(\n" +
     "".join(f"    .{name}({name}),\n" for name in names)),
])
anchor = "            case (raddr)\n"
patch_file("fastconv_control_s_axi.v", [
    (")(\n", ")(\n" + "".join(f"    input wire [23:0] {name},\n" for name in names)),
    (anchor, anchor + "".join(f"                8'h{0xdc+4*i:02x}: rdata <= {{8'b0,{name}}};\n"
                             for i, name in enumerate(names))),
])
