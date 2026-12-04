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
