"""Pack the RGB stem weights in FastConv's AXI read order for XSim."""
import json
from pathlib import Path
import sys

package, out = map(Path, sys.argv[1:])
out.mkdir(parents=True)
ops = json.loads((package / "model/graph.json").read_text())["ops"]
weights = (package / "model/weights.bin").read_bytes()
smoke = package / "smoke_test"
layout = json.loads((smoke / "trace_layout.json").read_text())
trace = (smoke / "fixed_trace.bin").read_bytes()


def layer(index):
    row = layout[index]
    return trace[row["offset"]:row["offset"] + row["bytes"]]


def params(index, field="data"):
    offset = ops[index][field]
    return weights[offset:offset + 256]


pw = bytearray(1728 * 8)
dw = bytearray(900 * 8)
for group in range(2):
    for tap in range(27):
        for lane in range(8):
            src = ops[1]["data"] + (9 * group + tap // 3) * 64 + lane * 8 + tap % 3
            pw[384 * group + tap // 8 * 64 + lane * 8 + tap % 8] = weights[src]
for tap in range(9):
    start = (tap // 3 * 5 + tap % 3 + 6) * 36 * 8
    dw[start:start + 16] = params(3)[16 * tap:16 * tap + 16]
q = bytes(576 * 8 - 256)
packed = pw + dw + params(1, "quant") + q + params(3, "quant") + q + params(2) + bytes(range(256))
for name, data in (("w", packed), ("x", (smoke / "sample_rgb.bin").read_bytes()),
                   ("pw", layer(2)), ("dw", layer(3))):
    (out / f"{name}.hex").write_text("".join(data[i:i+8][::-1].hex() + "\n" for i in range(0, len(data), 8)))
