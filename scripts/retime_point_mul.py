"""Move the point multiplier's second operand register to its product."""
import sys
from pathlib import Path


def retime(path):
    source = path.read_text(encoding="ascii")
    edits = {
        "reg   [7:0] w_V_read_reg_44_pp0_iter1_reg;": "",
        "reg   [8:0] x_V_read_reg_49_pp0_iter1_reg;": "",
        "wire  signed [8:0] ret_V_fu_38_p0;": "reg [16:0] product_pipeline;",
        "wire  signed [7:0] ret_V_fu_38_p1;": "",
        "w_V_read_reg_44_pp0_iter1_reg <= w_V_read_reg_44;": "",
        "x_V_read_reg_49_pp0_iter1_reg <= x_V_read_reg_49;":
            "product_pipeline <= $signed(x_V_read_reg_49) * $signed(w_V_read_reg_44);",
        "assign ret_V_fu_38_p0 = x_V_read_reg_49_pp0_iter1_reg;": "",
        "assign ret_V_fu_38_p1 = w_V_read_reg_44_pp0_iter1_reg;": "",
        "assign ret_V_fu_38_p2 = ($signed(ret_V_fu_38_p0) * $signed(ret_V_fu_38_p1));":
            "assign ret_V_fu_38_p2 = product_pipeline;",
    }
    guard = "if (((1'b1 == ap_ce_reg) & (1'b0 == ap_block_pp0_stage0_11001))) begin"
    # HLS can emit a free-running multiplier with no clock-enable port.
    if "input   ap_ce;" not in source:
        guard = "if ((1'b0 == ap_block_pp0_stage0_11001)) begin"
        old_result = "assign ret_V_fu_38_p2 = ($signed(ret_V_fu_38_p0) * $signed(ret_V_fu_38_p1));"
        del edits[old_result]
        edits["assign ap_return = ($signed(ret_V_fu_38_p0) * $signed(ret_V_fu_38_p1));"] = (
            "assign ap_return = product_pipeline;"
        )
    if source.count(guard) != 1:
        raise ValueError("Unexpected multiplier pipeline enable")
    for old, new in edits.items():
        if source.count(old) != 1:
            raise ValueError(f"Unexpected generated multiplier: {old}")
        source = source.replace(old, new)
    path.write_text(source, encoding="ascii")


if __name__ == "__main__":
    retime(Path(sys.argv[1]))
