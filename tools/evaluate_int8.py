"""Evaluate framework PTQ and the board-compatible C reference on frozen BDD4 val."""
import argparse
import ctypes
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import baseline as base


def compile_reference(package, output, fast_arm=False):
    import os
    gcc = os.environ.get("MOBILENET_HOST_GCC",
                         "D:/Xilinx/Vivado/2018.3/tps/mingw/6.2.0/win64.o/nt/bin/gcc.exe")
    options = ["-DMOBILENET_FAST_ARM"] if fast_arm else []
    subprocess.run([gcc,"-shared","-O3","-march=native","-std=c11","-Wall","-Wextra","-Werror",*options,
                    "-Ifpga/hls","-I"+str(package),"tools/reference/inference.c","tools/reference/cpu_conv.c",
                    "tools/reference/host_reference.c","-o",str(output)], cwd=base.ROOT, check=True)


def trace_layout(ops):
    offset = 0
    layout = []
    for step in ops:
        h,w,c = step["shape"]
        size = h*w*((c+7)//8*8)
        layout.append(dict(id=step["id"],name=step["name"],offset=offset,bytes=size))
        offset += size
    return layout, offset


class Reference:
    def __init__(self, package, out, fast_arm=False):
        dll = (out / ("reference_arm_opt.dll" if fast_arm else "reference.dll")).resolve()
        compile_reference(package.resolve(), dll, fast_arm)
        self.function = ctypes.CDLL(str(dll)).reference
        self.function.argtypes = [ctypes.c_void_p]*6
        self.function.restype = ctypes.c_int
        self.program = np.frombuffer((package/"program.bin").read_bytes(),np.uint8)
        self.weights = np.frombuffer((package/"weights.bin").read_bytes(),np.uint8)

    def run(self, rgb, trace=None):
        logits = np.empty((40,72,4),np.uint8)
        mask = np.empty(base.SIZE,np.uint8)
        status = self.function(rgb.ctypes.data,self.weights.ctypes.data,logits.ctypes.data,
                               mask.ctypes.data,None if trace is None else trace.ctypes.data,self.program.ctypes.data)
        if status:
            raise RuntimeError(f"Fixed reference failed at op {status}")
        return logits, mask


class Framework:
    """Float evaluation of the INT8 grids with quantized weights and bias."""
    def __init__(self, ops, package, device):
        self.ops, self.convs = ops, {}
        self.device = device
        with np.load(package/"framework_parameters.npz",allow_pickle=False) as data:
            for op in ops:
                if op["kind"] != "CONV":
                    continue
                i = op["id"]
                acc_scale = data[f"acc_scale_{i}"]
                ins = ops[op["inputs"][0]]
                w = data[f"weight_{i}"]*(acc_scale/ins["scale"])[:,None,None,None]
                b = data[f"param_{i}"][:,0]*acc_scale
                self.convs[i] = (torch.tensor(w,dtype=torch.float32,device=device),
                                 torch.tensor(b,dtype=torch.float32,device=device))

    def run(self, x):
        values = []
        for op in self.ops:
            kind = op["kind"]
            args = [values[j] for j in op["inputs"]]
            if kind == "INPUT":
                y = x
            elif kind == "CONV":
                w,b = self.convs[op["id"]]
                y = F.conv2d(args[0],w,b,op["stride"],op["padding"],op["dilation"],op["groups"])
                if op["relu"]:
                    y = y.relu()
            elif kind == "LUT":
                fn = {"Hardswish": F.hardswish, "Hardsigmoid": F.hardsigmoid,
                      "Sigmoid": torch.sigmoid}[op["activation"]]
                y = fn(args[0])
            elif kind == "POOL":
                y = args[0].mean(dim=(-1,-2),keepdim=True)
            elif kind == "MUL":
                y = args[0]*args[1]
            elif kind == "ADD":
                y = args[0]+args[1]
            elif kind == "RESIZE":
                y = F.interpolate(args[0],op["shape"][:2],mode="bilinear",align_corners=False)
            q = (y/op["scale"]+op["zero"]).round().clamp(0,255)
            values.append((q-op["zero"])*op["scale"])
        return values[-1]


def main():
    args = argparse.ArgumentParser()
    for key in ("bundle","dataset","package","baseline","out"):
        args.add_argument("--"+key,type=Path,required=True)
    args.add_argument("--device",default="cuda")
    args = args.parse_args()
    base.attach(args.bundle)
    from distill.data import MEAN, STD

    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True,exist_ok=False)
    graph = json.loads((args.package/"graph.json").read_text())
    assert base.digest(args.package/"weights.bin") == graph["weights_sha256"]
    engine = Reference(args.package,args.out)
    framework = Framework(graph["ops"],args.package,args.device)
    pairs = base.val_pairs(args.dataset)
    sample_file = args.baseline/"sample_rgb.bin"
    sample_info = json.loads((args.baseline/"samples.json").read_text())
    assert base.digest(sample_file) == sample_info["rgb_sha256"]
    sample_indices = {row["id"]:i for i,row in enumerate(sample_info["frames"])}
    all_logits = np.empty((len(sample_indices),40,72,4),np.uint8)
    all_masks = np.empty((len(sample_indices),*base.SIZE),np.uint8)
    layout, trace_bytes = trace_layout(graph["ops"])
    stages = np.empty(trace_bytes,np.uint8)
    first_frame = np.memmap(sample_file,mode="r",dtype=np.uint8,shape=(*base.SIZE,3))
    logits, mask = engine.run(first_frame, stages)
    stages.tofile(args.out/"fixed_trace.bin")
    logits.tofile(args.out/"single_logits.bin")
    mask.tofile(args.out/"single_mask.bin")
    base.save_json(args.out/"trace_layout.json",layout)
    fixed = base.Metrics()
    fake = base.Metrics()
    mean = torch.tensor(MEAN, device=args.device)[None,:,None,None]
    std = torch.tensor(STD, device=args.device)[None,:,None,None]
    start = time.perf_counter()
    for i in range(0,len(pairs),8):
        group = pairs[i:i+8]
        items = [base.rgb_sample(pair) for pair in group]
        rgb = torch.from_numpy(np.stack([a for a,_ in items])).to(args.device)
        input_tensor = (rgb.permute(0,3,1,2).float()/255-mean)/std
        masks = base.mask(framework.run(input_tensor)).cpu().numpy()
        for pair, (image,label), fp in zip(group,items,masks):
            index = sample_indices.get(pair[0].stem)
            logits, mask = engine.run(image)
            fixed.update(mask,label)
            fake.update(fp,label)
            if index is not None:
                all_logits[index], all_masks[index] = logits, mask
        if i % 80 == 0:
            print(f"validated {i+len(group)} / {len(pairs)} ({time.perf_counter()-start:.1f}s)",flush=True)
        if i == 0:
            print("First group", {"framework":fake.report(),"fixed":fixed.report()},flush=True)
    all_logits.tofile(args.out/"fixed_logits.bin")
    all_masks.tofile(args.out/"fixed_masks.bin")
    report = dict(val_sha256=base.VAL_SHA, checkpoint_sha256=graph["checkpoint_sha256"],
                  weights_sha256=graph["weights_sha256"], program_sha256=graph["program_sha256"],
                  rgb_sha256=sample_info["rgb_sha256"],
                  framework_int8=fake.report(), fixed_int8=fixed.report(), frames=len(pairs),
                  output_hashes={file.name:base.digest(file) for file in args.out.glob("*.bin")})
    base.save_json(args.out/"int8_metrics.json",report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    with torch.inference_mode():
        main()

