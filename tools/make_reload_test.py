"""Make a deterministic replacement pack and its first-frame C reference."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from evaluate_int8 import Reference, trace_layout
from program_binary import export_program

p=argparse.ArgumentParser()
for name in ("package","baseline","out"):
    p.add_argument("--"+name,type=Path,required=True)
a=p.parse_args()
shutil.copytree(a.package,a.out/"package")
pkg=a.out/"package"
ref=a.out/"reference"
ref.mkdir()
model=pkg/"model"
weights=model/"weights.bin"
data=bytearray(weights.read_bytes())
gpath=model/"graph.json"
g=json.loads(gpath.read_text())
data[g["ops"][1]["data"]]^=1
data[g["ops"][13]["data"]]^=1
g["ops"][13]["zero"]=3
data[g["ops"][17]["data"]]^=1
g["ops"][18]["zero"]=17
depthwise=g["ops"][3]
data[depthwise["data"]]^=1
bias=depthwise["quant"]
value=int.from_bytes(data[bias:bias+4],"little",signed=True)
data[bias:bias+4]=(value+64).to_bytes(4,"little",signed=True)
weights.write_bytes(data)
g["weights_sha256"]=hashlib.sha256(data).hexdigest()
g["ops"][2]["zero"]=17
g["ops"][108]["zero"]=17
g["ops"][109].update(zero=29,mult=1000000000,shift=33)
export_program(model,g)
gpath.write_text(json.dumps(g,indent=2)+"\n")
layout,n=trace_layout(g["ops"])
trace=np.empty(n,np.uint8)
sample=np.fromfile(a.baseline/"sample_rgb.bin",np.uint8,count=320*576*3).reshape(320,576,3)
logits,mask=Reference(model,ref).run(sample,trace)
logits.tofile(ref/"single_logits.bin")
mask.tofile(ref/"single_mask.bin")
trace.tofile(ref/"fixed_trace.bin")
(ref/"trace_layout.json").write_text(json.dumps(layout))
m=json.loads((a.baseline/"samples.json").read_text())
(ref/"int8_metrics.json").write_text(json.dumps(dict(weights_sha256=g["weights_sha256"],program_sha256=g["program_sha256"],rgb_sha256=m["rgb_sha256"])))
manifest=pkg/"manifest.json"
m=json.loads(manifest.read_text())
for name in ("model/weights.bin","model/graph.json","model/program.bin"):
    m["sha256"][name]=hashlib.sha256((pkg/name).read_bytes()).hexdigest()
manifest.write_text(json.dumps(m,indent=2)+"\n")
