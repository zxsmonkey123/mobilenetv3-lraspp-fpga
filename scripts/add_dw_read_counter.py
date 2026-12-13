"""Count accepted 64-bit reads at the fastconv input AXI master."""

import sys
from pathlib import Path


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Expected one generated RTL anchor: {before!r}")
    return text.replace(before, after)


if len(sys.argv) != 2:
    raise SystemExit("Usage: add_dw_read_counter.py <ip-directory>")
rtl = Path(sys.argv[1]) / "hdl/verilog"
top = rtl / "fastconv.v"
control = rtl / "fastconv_control_s_axi.v"
top_source = top.read_text(encoding="ascii")
control_source = control.read_text(encoding="ascii")
if "ADDR_BITS         = 8" not in control_source:
    raise ValueError("Unexpected AXI-Lite decode width")
if "dw_read_beats" in top_source or "dw_read_beats" in control_source:
    raise ValueError("AXI read counter already installed")
top_source = replace_once(top_source, "fastconv_control_s_axi #(", """
reg dw_read_fire, prefetch_read_fire;
reg [23:0] dw_read_beats;
always @(posedge ap_clk) begin
    if (ap_rst_n_inv) begin
        dw_read_fire <= 0;
        prefetch_read_fire <= 0;
        dw_read_beats <= 0;
    end else begin
        dw_read_fire <= m_axi_gmem_RVALID && m_axi_gmem_RREADY;
        prefetch_read_fire <= m_axi_gmem_prefetch_RVALID && m_axi_gmem_prefetch_RREADY;
        if (dw_read_fire || prefetch_read_fire)
            dw_read_beats <= dw_read_beats + {22'b0,(dw_read_fire && prefetch_read_fire),(dw_read_fire ^ prefetch_read_fire)};
    end
end

fastconv_control_s_axi #(""")
top_source = replace_once(top_source, "fastconv_control_s_axi_U(\n",
                          "fastconv_control_s_axi_U(\n    .dw_read_beats(dw_read_beats),\n")
control_source = replace_once(control_source, ")(\n", ")(\n    input wire [23:0] dw_read_beats,\n")
control_source = replace_once(control_source, "            case (raddr)\n", """            case (raddr)
                8'hd0: rdata <= 32'h44575244;
                8'hd4: rdata <= {8'b0, dw_read_beats};
""")
top.write_text(top_source, encoding="ascii")
control.write_text(control_source, encoding="ascii")
