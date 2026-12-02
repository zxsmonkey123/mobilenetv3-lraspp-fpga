"""Attach the pool tap to the generated AXI writer and unused AXI-Lite addresses."""

import sys
from pathlib import Path


def once(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise ValueError(f"Unexpected generated RTL anchor {anchor!r}")
    return source.replace(anchor, replacement)


rtl = Path(sys.argv[1]) / "hdl/verilog"
tap = Path(__file__).resolve().parents[1] / "fpga/rtl/pool_tap.v"
top, controller = (rtl / "fastconv.v", rtl / "fastconv_control_s_axi.v")
top_source, control_source = (path.read_text(encoding="ascii") for path in (top, controller))
if "ADDR_BITS         = 8" not in control_source or "8'hc0:" in control_source:
    raise ValueError("Pool control slots are unavailable")
top_source = once(top_source, "fastconv_control_s_axi #(", """
wire pool_cfg_valid, pool_next;
wire [25:0] pool_cfg;
wire [31:0] pool_status, pool_sum;
wire [23:0] pool_wait;
pool_tap pool_monitor (
    .clk(ap_clk), .reset(ap_rst_n_inv), .cfg_valid(pool_cfg_valid), .cfg(pool_cfg),
    .write_valid(m_axi_gmemout_WVALID), .write_ready(m_axi_gmemout_WREADY),
    .write_strobe(m_axi_gmemout_WSTRB), .write_data(m_axi_gmemout_WDATA),
    .next_sum(pool_next), .status(pool_status), .sum(pool_sum), .wait_cycles(pool_wait)
);
fastconv_control_s_axi #(""")
top_source = once(top_source, "fastconv_control_s_axi_U(\n", """fastconv_control_s_axi_U(
    .pool_cfg_valid(pool_cfg_valid), .pool_cfg(pool_cfg), .pool_next(pool_next),
    .pool_status(pool_status), .pool_sum(pool_sum), .pool_wait(pool_wait),
""")
control_source = once(control_source, ")(\n", """)(
    output wire pool_cfg_valid, pool_next,
    output wire [25:0] pool_cfg,
    input wire [31:0] pool_status, pool_sum,
    input wire [23:0] pool_wait,
""")
control_source = once(control_source, "            case (raddr)\n", """            case (raddr)
                8'hc0: rdata <= pool_status;
                8'hc4: rdata <= pool_sum;
                8'hd8: rdata <= {8'b0, pool_wait};
""")
control_source += "\n" if not control_source.endswith("\n") else ""
end = control_source.rfind("endmodule")
if end < 0:
    raise ValueError("Missing AXI control module end")
control_source = control_source[:end] + """
assign pool_cfg_valid = ACLK_EN && w_hs && waddr == 8'hc0 && (&WSTRB);
assign pool_cfg = WDATA[25:0];
assign pool_next = ACLK_EN && ar_hs && raddr == 8'hc4;
""" + control_source[end:]
top.write_text(top_source + "\n" + tap.read_text(encoding="ascii"), encoding="ascii")
controller.write_text(control_source, encoding="ascii")
