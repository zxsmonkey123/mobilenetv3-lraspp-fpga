"""Serialize the fixed little-endian DDR program ABI."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib

KINDS = ("INPUT", "CONV", "LUT", "POOL", "MUL", "RESIZE", "ADD")
HEADER = struct.Struct("<8I")
OP = struct.Struct("<Ihh4H3I2i8B")
MAGIC = 0x3731504D
MAX_ARENA_BYTES = 2949120
LINE_OUTPUT_OFFSET = 829440


def tensor_bytes(op):
    h, w, c = op["shape"]
    return h * w * ((c + 7) // 8 * 8)


def conv_lut_pairs(ops):
    for i, (conv, lut) in enumerate(zip(ops, ops[1:])):
        if conv["kind"] == "CONV" and lut["kind"] == "LUT" and lut["inputs"] == [i]:
            yield i, conv["inputs"][0]


def validate_layout(graph, *, line_fused=True):
    ops, arena_bytes = graph["ops"], graph["arena_bytes"]
    if not 0 < arena_bytes <= MAX_ARENA_BYTES:
        raise ValueError(f"Activation arena must fit within {MAX_ARENA_BYTES} bytes")
    if len(ops) <= 20:
        raise ValueError("Board layout is missing required fusion operators")
    for i, op in enumerate(ops):
        if not 0 <= op["arena"] <= arena_bytes - tensor_bytes(op):
            raise ValueError(f"Activation tensor for op {i} is outside the arena")
    for i, src in conv_lut_pairs(ops):
        if ops[src]["kind"] == "INPUT":  # The stem reads RGB from a separate DDR buffer.
            continue
        left, right = ops[src], ops[i+1]
        if max(left["arena"], right["arena"]) < min(left["arena"] + tensor_bytes(left),
                                                  right["arena"] + tensor_bytes(right)):
            raise ValueError(f"Unsafe board layout: fused CONV op {i} + LUT op {i+1} overlaps "
                             f"live input op {src}; re-export with tools/quantize.py")
    if line_fused and ops[11]["arena"] - ops[10]["arena"] != LINE_OUTPUT_OFFSET:
        raise ValueError(f"Board layout requires op 10->11 offset of {LINE_OUTPUT_OFFSET} bytes")
    for i in (2, 3, 13, 14, 18, 20):
        if ops[i]["arena"] % 8:
            raise ValueError(f"Fused op {i} must be 8-byte aligned")

def validate_weights(path, graph):
    if path.stat().st_size != graph["weight_bytes"]:
        raise ValueError("Weight size differs from graph")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != graph["weights_sha256"]:
        raise ValueError("Weight hash differs from graph")


def encode_program(graph):
    ops = bytearray()
    for node in graph["ops"]:
        if node["kind"] == "ADD" and node.get("shift") != 29:
            raise ValueError(f"ADD op {node.get('id', len(ops) // OP.size)} requires shift == 29")
        a,b = (node["inputs"] + [-1,-1])[:2]
        ops.extend(OP.pack(KINDS.index(node["kind"]), a,b,*node["shape"],node["zero"],node["arena"],
            *(node.get(k,0) for k in ("data","quant","mult","mult_b","shift","kernel","stride","padding","dilation")),
            int(node.get("groups",1)!=1),node.get("clip",0),0))
    return HEADER.pack(MAGIC,1,len(graph["ops"]),graph["arena_bytes"],graph["weight_bytes"],zlib.crc32(ops),0,0)+ops

def export_program(package, graph):
    data = encode_program(graph)
    (package/"program.bin").write_bytes(data)
    graph["program_sha256"]=hashlib.sha256(data).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("package",type=Path)
    folder=parser.parse_args().package
    path=folder/"graph.json"
    graph=json.loads(path.read_text())
    export_program(folder,graph)
    path.write_text(json.dumps(graph,indent=2)+"\n",encoding="utf-8")

if __name__=="__main__":
    main()
