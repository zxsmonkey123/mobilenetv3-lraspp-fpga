"""Cross-check the C trace against an independent unpadded tensor implementation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import baseline as base
from evaluate_int8 import Reference


def round_even(value, shift):
    magnitude = value.abs()
    floor = magnitude >> shift
    midpoint = 1 << (shift-1)
    residual = magnitude & ((midpoint << 1)-1)
    rounded = floor + ((residual > midpoint) | ((residual == midpoint) & (floor % 2 == 1)))
    return torch.where(value < 0, -rounded, rounded)


def resize2(x, h, w):
    ny = (2*torch.arange(h)-1).clamp(min=0)
    nx = (2*torch.arange(w)-1).clamp(min=0)
    ya, xa = ny//4, nx//4
    yb, xb = (ya+1).clamp(max=x.shape[-2]-1), (xa+1).clamp(max=x.shape[-1]-1)
    fx, fy = nx%4, (ny%4)[:,None]
    top = x[:,:,ya[:,None],xa]*(4-fx)+x[:,:,ya[:,None],xb]*fx
    bottom = x[:,:,yb[:,None],xa]*(4-fx)+x[:,:,yb[:,None],xb]*fx
    return top*(4-fy)+bottom*fy


def main():
    parser = argparse.ArgumentParser()
    for name in ("package", "reference", "baseline", "out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arm-opt",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    blob = (args.package/"weights.bin").read_bytes()
    graph = json.loads((args.package/"graph.json").read_text())
    assert base.digest(args.package/"weights.bin") == graph["weights_sha256"]
    layout = json.loads((args.reference/"trace_layout.json").read_text())
    trace = (args.reference/"fixed_trace.bin").read_bytes()
    rgb = np.memmap(args.baseline/"sample_rgb.bin",dtype=np.uint8,mode="r",shape=(*base.SIZE,3))
    values, checked = [], []
    with np.load(args.package/"framework_parameters.npz",allow_pickle=False) as q:
        for op,t in zip(graph["ops"],layout,strict=True):
            kind, i = op["kind"], op["id"]
            src = [values[x] for x in op["inputs"]]
            h,w,c = op["shape"]
            def lut(length):
                return np.frombuffer(blob,dtype="u1",count=length,offset=op["data"])

            if kind == "INPUT":
                a = lut(768).reshape(3,256)[np.arange(3),rgb]
                val = torch.from_numpy(a).permute(2,0,1)[None].to(torch.int64)
            elif kind == "CONV":
                weight = torch.from_numpy(q[f"weight_{i}"]).double()
                p = torch.from_numpy(q[f"param_{i}"].astype(np.int64))
                b, multiplier, shift = (p[:,col][None,:,None,None] for col in range(3))
                # Signed operands and partial sums are integral and bounded below 2^24.
                accum = F.conv2d(src[0].double(),weight,b.flatten().double(),
                                 op["stride"],op["padding"],op["dilation"],op["groups"]).to(torch.int64)
                assert accum.abs().max() <= op["max_abs_accumulator"]
                val = round_even(accum*multiplier,shift)+op["zero"]
            elif kind == "LUT":
                val = torch.from_numpy(lut(256).copy())[values[op["inputs"][0]]
                                                        .add(graph["ops"][op["inputs"][0]]["zero"])]
            else:
                if kind == "POOL":
                    v = src[0].sum(dim=(-1,-2),keepdim=True)*op["mult"]
                elif kind == "MUL":
                    v = src[0]*src[1]*op["mult"]
                elif kind == "ADD":
                    v = src[0]*op["mult"]+src[1]*op["mult_b"]
                elif kind == "RESIZE":
                    v = resize2(src[0],h,w)*op["mult"]
                val = round_even(v,op["shift"])+op["zero"]
            val = val.clamp(op.get("clip",0),255)
            values.append(val.to(torch.int64)-op["zero"])
            actual = val[0].permute(1,2,0).numpy()
            expected = np.frombuffer(trace,dtype=np.uint8,count=t["bytes"],offset=t["offset"])
            expected = expected.reshape(h,w,-1)[:,:,:c]
            np.testing.assert_array_equal(actual,expected,err_msg=op["name"])
            checked.append(dict(id=i, name=op["name"], real_channels_bytes=h*w*c))
    expected_mask = np.fromfile(args.reference/"single_mask.bin",np.uint8).reshape(base.SIZE)
    np.testing.assert_array_equal(base.mask(val.float())[0].numpy(),expected_mask)
    arm_exact = None
    if args.arm_opt:
        engine = Reference(args.package,args.out.parent,fast_arm=True)
        rgb_all = np.memmap(args.baseline/"sample_rgb.bin",dtype=np.uint8,mode="r")
        rgb_all = rgb_all.reshape(-1,*base.SIZE,3)
        ref_logits = np.fromfile(args.reference/"fixed_logits.bin",np.uint8).reshape(-1,40,72,4)
        ref_masks = np.fromfile(args.reference/"fixed_masks.bin",np.uint8).reshape(-1,*base.SIZE)
        arm_trace = np.empty(len(trace),np.uint8)
        for i,(frame,logits,mask) in enumerate(zip(rgb_all,ref_logits,ref_masks,strict=True)):
            actual_logits, actual_mask = engine.run(frame,arm_trace if i==0 else None)
            np.testing.assert_array_equal(actual_logits,logits)
            np.testing.assert_array_equal(actual_mask,mask)
            if i==0:
                np.testing.assert_array_equal(arm_trace,np.frombuffer(trace,dtype=np.uint8))
        arm_exact = len(rgb_all)
    base.save_json(args.out,dict(operations=len(checked), layers=checked, fast_arm_exact_frames=arm_exact,
                                trace_sha256=base.digest(args.reference/"fixed_trace.bin"),
                                mask_sha256=base.digest(args.reference/"single_mask.bin")))
    print(f"{len(checked)} layers and mask verified",flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()

