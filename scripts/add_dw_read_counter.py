"""Count accepted 64-bit reads at the fastconv input AXI master."""

import sys
import re
from pathlib import Path


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Expected one generated RTL anchor: {before!r}")
    return text.replace(before, after)


rtl = Path(sys.argv[1]) / "hdl/verilog"
unknown = set(sys.argv[2:]) - {"--phases", "--precise-phases", "--writer-stall"}
if unknown:
    raise ValueError(f"Unknown counter options: {sorted(unknown)}")
top = rtl / "fastconv.v"
control = rtl / "fastconv_control_s_axi.v"
top_source = top.read_text(encoding="ascii")
control_source = control.read_text(encoding="ascii")
if "ADDR_BITS         = 8" not in control_source:
    raise ValueError("Unexpected AXI-Lite decode width")
if "dw_read_beats" in top_source or "dw_read_beats" in control_source:
    raise ValueError("AXI read counter already installed")
precise = "--precise-phases" in sys.argv
if "--writer-stall" in sys.argv:
    if "--phases" in sys.argv or precise:
        raise ValueError("Writer probe shares the phase counter addresses")
    top_source = replace_once(top_source, "fastconv_control_s_axi #(", """
reg writer_stalled;
reg [23:0] writer_stall_cycles;
always @(posedge ap_clk) begin
    if (ap_rst_n_inv) begin
        writer_stalled <= 0;
        writer_stall_cycles <= 0;
    end else begin
        writer_stalled <= m_axi_gmemout_WVALID && !m_axi_gmemout_WREADY;
        if (writer_stalled) writer_stall_cycles <= writer_stall_cycles + 1'b1;
    end
end
fastconv_control_s_axi #(""")
    top_source = replace_once(top_source, "fastconv_control_s_axi_U(\n",
                              "fastconv_control_s_axi_U(\n    .writer_stall_cycles(writer_stall_cycles),\n")
    control_source = replace_once(control_source, ")(\n", ")(\n    input wire [23:0] writer_stall_cycles,\n")
    control_source = replace_once(control_source, "            case (raddr)\n",
                                  "            case (raddr)\n                8'hd8: rdata <= {8'b0, writer_stall_cycles};\n")
if "--phases" in sys.argv or precise:
    compute = rtl / "compute_conv.v"
    wrapper = rtl / "conv_with_writer.v"
    names = ("dot", "requant", "write")
    compute_source = compute.read_text(encoding="ascii")
    wrapper_source = wrapper.read_text(encoding="ascii")
    for n, module in ((compute, compute_source), (wrapper, wrapper_source)):
        ports = "".join(f"        dw_{name},\n" for name in names)
        module = replace_once(module, f"module {n.stem} (\n", f"module {n.stem} (\n{ports}")
        declarations = "".join(f"\noutput dw_{name};" for name in names)
        module = module.replace("\n);\n", f"\n);{declarations}\n", 1)
        if n == compute:
            for name, state in zip(names, (6, 7, 8), strict=True):
                signal = f"ap_CS_fsm_pp{state}_stage0"
                if f"assign {signal} =" not in module:
                    raise ValueError(f"Missing expected HLS loop state {signal}")
                module = replace_once(module, "endmodule //compute_conv",
                                      f"assign dw_{name} = {signal};\nendmodule //compute_conv")
        else:
            match = re.search(r"(?m)^compute_conv\s+\w+\(\n", module)
            if not match:
                raise ValueError("Missing compute_conv instance")
            wiring = "".join(f"    .dw_{name}(dw_{name}),\n" for name in names)
            module = replace_once(module, match[0], match[0] + wiring)
        n.write_text(module, encoding="ascii")
    match = re.search(r"(?m)^conv_with_writer\s+\w+\(\n", top_source)
    if not match:
        raise ValueError("Missing conv_with_writer instance")
    wiring = "".join(f"    .dw_{name}(dw_{name}),\n" for name in names)
    top_source = replace_once(top_source, match[0], match[0] + wiring)
    predicates = dict(dot="dw_dot", requant="dw_requant", write="dw_write",
                      write_beats="m_axi_gmem_WREADY && m_axi_gmem_WVALID",
                      read_stall="m_axi_gmem_RREADY && !m_axi_gmem_RVALID",
                      write_stall="m_axi_gmem_WVALID && !m_axi_gmem_WREADY")
    logic = "".join(f"wire dw_{name};\n" for name in names)
    if precise:
        predicates["read_stall"] += " && outstanding_reads != 0"
        predicates["write_stall"] = "(" + predicates["write_stall"] + ") || (m_axi_gmemout_WVALID && !m_axi_gmemout_WREADY)"
        predicates["write_beats"] = "(" + predicates["write_beats"] + ") || (m_axi_gmemout_WVALID && m_axi_gmemout_WREADY)"
        logic += """
reg [15:0] outstanding_reads;
wire issue_read = m_axi_gmem_ARVALID && m_axi_gmem_ARREADY;
wire accept_read = m_axi_gmem_RVALID && m_axi_gmem_RREADY;
always @(posedge ap_clk) begin
    if (ap_rst_n_inv) outstanding_reads <= 0;
    else if (issue_read) outstanding_reads <= outstanding_reads + {8'b0, m_axi_gmem_ARLEN} + (accept_read ? 16'd0 : 16'd1);
    else if (accept_read) outstanding_reads <= outstanding_reads - 1'b1;
end
"""
    for name, predicate in predicates.items():
        logic += f"""
reg sample_{name};
reg [23:0] count_{name};
always @(posedge ap_clk) begin
    if (ap_rst_n_inv) begin
        sample_{name} <= 0;
        count_{name} <= 0;
    end else begin
        sample_{name} <= {predicate};
        if (sample_{name}) count_{name} <= count_{name} + 1'b1;
    end
end
"""
    top_source = replace_once(top_source, "fastconv_control_s_axi #(", logic+"\nfastconv_control_s_axi #(")
    wiring = "".join(f"    .count_{name}(count_{name}),\n" for name in predicates)
    top_source = replace_once(top_source, "fastconv_control_s_axi_U(\n", "fastconv_control_s_axi_U(\n"+wiring)
    ports = "".join(f"    input wire [23:0] count_{name},\n" for name in predicates)
    control_source = replace_once(control_source, ")(\n", ")(\n"+ports)
    cases = "".join(f"                8'h{0xd8+4*i:02x}: rdata <= {{8'b0, count_{name}}};\n"
                    for i, name in enumerate(predicates))
    if precise:
        cases += "                8'hf0: rdata <= 32'h50524353;\n"
    control_source = replace_once(control_source, "            case (raddr)\n", "            case (raddr)\n"+cases)
top_source = replace_once(top_source, "fastconv_control_s_axi #(", """
reg dw_read_fire;
reg [23:0] dw_read_beats;
always @(posedge ap_clk) begin
    if (ap_rst_n_inv) begin
        dw_read_fire <= 0;
        dw_read_beats <= 0;
    end else begin
        dw_read_fire <= m_axi_gmem_RVALID && m_axi_gmem_RREADY;
        if (dw_read_fire) dw_read_beats <= dw_read_beats + 1'b1;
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
