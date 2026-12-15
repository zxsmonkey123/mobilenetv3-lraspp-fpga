"""Apply the checked-in RTL changes to Vivado HLS 2018.3 Verilog."""
from pathlib import Path
import re
import shutil
import sys

RTL = Path(__file__).resolve().parents[1] / "fpga/rtl"


def apply(folder, patch, master=None):
    lines = (RTL / patch).read_text().splitlines()
    i = 0
    while i < len(lines):
        name = lines[i].removeprefix("--- ")
        assert lines[i + 1] == "+++ " + name
        path = folder / (master or name)
        text = re.sub(r"(?m)^// File generated on .*\n", "", path.read_text())
        source = [line.rstrip() for line in text.splitlines()]
        result = []
        pos = 0
        i += 2
        while i < len(lines) and lines[i].startswith("@@ "):
            start = int(lines[i].split()[1][1:].split(",")[0]) - 1
            result.extend(source[pos:start])
            pos = start
            i += 1
            while i < len(lines) and not lines[i].startswith(("@@ ", "--- ")):
                line = lines[i] or " "
                body = line[1:]
                if master:
                    body = body.replace("MASTER", Path(master).stem)
                if line[0] != "+":
                    if source[pos] != body:
                        raise ValueError(f"Unexpected HLS output at {path}:{pos + 1}")
                    pos += 1
                if line[0] != "-":
                    result.append(body)
                i += 1
        result.extend(source[pos:])
        path.write_text("\n".join(result) + "\n")


if __name__ == "__main__":
    project = sys.argv[1].removeprefix("build_")
    folder = Path(sys.argv[2]) / "hdl/verilog"
    if project != "post":
        apply(folder, project + ".patch")
    if project == "dense":
        shutil.copyfile(RTL / "client.sv", folder / "client.sv")
    masters = list(folder.glob("*_m_axi.v"))
    if len(masters) != (3 if project == "dense" else 1):
        raise ValueError(f"Unexpected AXI master count in {folder}")
    for path in masters:
        apply(folder, "m_axi.patch", path.name)
