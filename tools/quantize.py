"""Export the fixed-shape MobileNetV3 graph and calibrate an AX7021B INT8 package."""
import argparse
from program_binary import LINE_OUTPUT_OFFSET, conv_lut_pairs, export_program, tensor_bytes, validate_layout
import math
import operator
import random
from pathlib import Path

import numpy as np
import torch
from torch import fx, nn
from torch.fx.passes.shape_prop import ShapeProp
from torch.nn import functional as F

import baseline as base

KINDS = ("INPUT", "CONV", "LUT", "POOL", "MUL", "RESIZE", "ADD")


def model_steps(model):
    graph = fx.symbolic_trace(model)
    x = torch.zeros(1, 3, *base.SIZE)
    ShapeProp(graph).propagate(x)
    steps, ids = [], {}
    for node in graph.graph.nodes:
        if node.op == "output":
            assert ids[node.args[0]] == len(steps) - 1
            break
        if "tensor_meta" not in node.meta or node in ids:
            continue
        result = node
        layer, relu = None, False
        if node.op == "placeholder":
            kind = "INPUT"
        elif node.op == "call_module":
            layer = graph.get_submodule(node.target)
            if isinstance(layer, nn.Conv2d):
                kind = "CONV"
                next_node = only_user(result)
                if next_node and next_node.op == "call_module":
                    next_layer = graph.get_submodule(next_node.target)
                    if isinstance(next_layer, nn.BatchNorm2d):
                        layer = nn.utils.fusion.fuse_conv_bn_eval(layer, next_layer)
                        result = next_node
                next_node = only_user(result)
                if next_node and next_node.op == "call_module":
                    if isinstance(graph.get_submodule(next_node.target), nn.ReLU):
                        relu = True
                        result = next_node
            elif isinstance(layer, (nn.Hardswish, nn.Hardsigmoid, nn.Sigmoid)):
                kind = "LUT"
            elif isinstance(layer, nn.AdaptiveAvgPool2d) and layer.output_size == 1:
                kind = "POOL"
            else:
                raise ValueError(f"Unsupported module {node.target}: {layer}")
        elif node.op == "call_function":
            kind = {operator.add: "ADD", operator.mul: "MUL", F.interpolate: "RESIZE"}[node.target]
            if kind == "RESIZE":
                assert node.kwargs["mode"] == "bilinear" and node.kwargs["align_corners"] is False
        else:
            raise ValueError(node.format_node())

        _, c, h, w = result.meta["tensor_meta"].shape
        step = dict(name=node.name, target=str(node.target), fused=result.name, kind=kind,
                    shape=[h, w, c], inputs=[ids[n] for n in node.args if isinstance(n, fx.Node)])
        if kind == "CONV":
            assert all(t[0] == t[1] for t in (layer.kernel_size, layer.stride, layer.padding, layer.dilation))
            step.update(kernel=layer.kernel_size[0], stride=layer.stride[0],
                        padding=layer.padding[0], dilation=layer.dilation[0], groups=layer.groups,
                        cin=layer.in_channels, relu=relu,
                        mac=h*w*c*(layer.in_channels//layer.groups)*layer.kernel_size[0]**2)
        if kind == "LUT":
            step["activation"] = type(layer).__name__
        steps.append((step, layer))
        current = node
        while current != result:
            ids[current] = len(steps) - 1
            current = only_user(current)
        ids[result] = len(steps) - 1
    return steps


def only_user(node):
    return next(iter(node.users)) if len(node.users) == 1 else None


def apply_float(step, layer, inputs):
    kind = step["kind"]
    if kind == "CONV":
        y = layer(inputs[0])
        return y.relu() if step["relu"] else y
    if kind == "LUT":
        return layer(inputs[0].clone())
    if kind == "POOL":
        return layer(inputs[0])
    if kind == "ADD":
        return inputs[0] + inputs[1]
    if kind == "MUL":
        return inputs[0] * inputs[1]
    if kind == "RESIZE":
        return F.interpolate(inputs[0], step["shape"][:2], mode="bilinear", align_corners=False)
    raise ValueError(kind)


def calibrate(steps, pairs, device, tail):
    from distill.data import image_tensor, read_pair

    histograms = [[] for _ in steps]
    random_indices = torch.Generator().manual_seed(0)
    minima = np.full(len(steps), np.inf)
    maxima = -minima.copy()
    model_layers = [(s, layer.to(device) if layer is not None else None) for s, layer in steps]
    for start in range(0, len(pairs), 8):
        batch = torch.stack([image_tensor(read_pair(pair)[0], base.SIZE)
                             for pair in pairs[start:start+8]]).to(device)
        values = [batch]
        for step, layer in model_layers[1:]:
            values.append(apply_float(step, layer, [values[i] for i in step["inputs"]]))
        bounds = torch.stack([torch.stack((t.amin(), t.amax())) for t in values]).cpu().numpy()
        if tail:
            for i,value in enumerate(values):
                values_flat = value.flatten()
                if values_flat.numel() > 8192:
                    indices = torch.randint(values_flat.numel(),(8192,),generator=random_indices)
                    values_flat = values_flat[indices.to(device)]
                histograms[i].append(values_flat.cpu().numpy())
        minima = np.minimum(minima, bounds[:, 0])
        maxima = np.maximum(maxima, bounds[:, 1])
    if tail:
        return [tuple(np.quantile(np.concatenate(row),(tail,1-tail))) for row in histograms]
    return list(zip(minima, maxima))


def affine(lo, hi):
    scale = max((max(0., hi) - min(0., lo))/255, 1e-12)
    return float(scale), int(np.clip(np.rint(-lo / scale), 0, 255))


def pad8(channels):
    return (channels+7)//8*8


def q31(scale):
    significand, power = math.frexp(scale)
    multiplier = round(significand * (1 << 31))
    if multiplier == 1 << 31:
        multiplier >>= 1
        power += 1
    shift = 31 - power
    if not 1 <= shift <= 62 or not 0 < multiplier < (1 << 31):
        raise ValueError(f"Unsupported multiplier {scale}: {multiplier}, {shift}")
    return multiplier, shift


def reserve(steps):
    live_until = [i for i in range(len(steps))]
    for i, step in enumerate(steps):
        for src in step["inputs"]:
            live_until[src] = i
    # The fused writer can write the LUT output while the convolution still reads its input.
    for i, src in conv_lut_pairs(steps):
        live_until[src] = max(live_until[src], i+1)

    sizes = [(tensor_bytes(step) + 63) // 64 * 64 for step in steps]
    i = 0
    while i < len(steps):
        step = steps[i]
        line_pair = (i == 10 and i+1 < len(steps)
                     and step["kind"] == steps[i+1]["kind"] == "CONV"
                     and step["shape"] == [80, 144, 72]
                     and steps[i+1]["shape"] == [40, 72, 72] and steps[i+1]["inputs"] == [i])
        size = sizes[i]
        if line_pair and size != LINE_OUTPUT_OFFSET:
            raise ValueError("Unexpected op 10 size for the fixed op 10->11 offset")
        need = size + sizes[i+1] if line_pair else size
        active = sorted((s["arena"], s["arena"] + s["allocated"]) for j,s in enumerate(steps[:i])
                        if live_until[j] >= i)
        start = 0
        for left, right in active:
            if left - start >= need:
                break
            start = max(start, right)
        step.update(arena=start, allocated=size)
        if line_pair:
            steps[i+1].update(arena=start + size, allocated=sizes[i+1])
        i += 2 if line_pair else 1
    arena_bytes = max(s["arena"] + s["allocated"] for s in steps)
    validate_layout({"ops": steps, "arena_bytes": arena_bytes})
    return arena_bytes


def pack_conv(w, groups, cin):
    cout, _, k, _ = w.shape
    if groups != 1:
        assert groups == cin == cout
        padded = np.zeros((k, k, pad8(cout)), np.int8)
        padded[:, :, :cout] = w[:, 0].transpose(1, 2, 0)
        return padded
    padded = np.zeros((pad8(cout), k, k, pad8(cin)), np.int8)
    padded[:cout, :, :, :cin] = w.transpose(0, 2, 3, 1)
    # [output word, tapY, tapX, input word, output lane, input lane].
    return padded.reshape(pad8(cout)//8, 8, k, k, pad8(cin)//8, 8).transpose(0, 2, 3, 4, 1, 5)


def export(steps, bounds, out, calibration, checkpoint):
    from distill.data import MEAN, STD

    ops = [s for s, _ in steps]
    arena = reserve(ops)
    out.mkdir(parents=True, exist_ok=False)
    # Input uses the full RGB code range. Gate outputs have a natural exact [0,1] range.
    bounds[0] = (min(-m/s for m,s in zip(MEAN,STD)), max((1-m)/s for m,s in zip(MEAN,STD)))
    blob = bytearray()
    arrays = {}

    def append(a):
        blob.extend(bytes((-len(blob)) % 64))
        start = len(blob)
        blob.extend(np.asarray(a).tobytes())
        return start

    for i, ((step, layer), (lo, hi)) in enumerate(zip(steps, bounds)):
        kind = step["kind"]
        if step.get("activation") in ("Sigmoid", "Hardsigmoid"):
            lo, hi = 0., 1.
        scale, zp = affine(lo, hi)
        step.update(id=i, scale=scale, zero=zp, observed_min=float(lo), observed_max=float(hi))
        ins = [ops[j] for j in step["inputs"]]
        ratio = lambda s: s / scale
        if kind == "INPUT":
            values = torch.arange(256, dtype=torch.float32) / 255
            rgb = torch.stack([(values-m)/s for m,s in zip(MEAN, STD)])
            lut = (rgb/scale + zp).round().clamp(0, 255).numpy().astype("u1")
            step["data"] = append(lut)
        elif kind == "CONV":
            weight = layer.weight.detach().cpu().numpy().astype(np.float64)
            bias = layer.bias.detach().cpu().numpy().astype(np.float64) if layer.bias is not None else np.zeros(weight.shape[0])
            ws = np.maximum(np.max(np.abs(weight), axis=(1, 2, 3))/127, 1e-12)
            qw = np.clip(np.rint(weight/ws[:, None, None, None]), -127, 127).astype("i1")
            acc_scale = ws*ins[0]["scale"]
            qb64 = np.rint(bias/acc_scale).astype(np.int64)
            bound = np.abs(qw.astype(np.int64)).sum(axis=(1,2,3))*max(ins[0]["zero"], 255-ins[0]["zero"]) + np.abs(qb64)
            if np.max(bound) >= 2**23:
                raise ValueError(f"{step['name']} accumulator bound {np.max(bound)}")
            step["max_abs_accumulator"] = int(np.max(bound))
            packed = pack_conv(qw, step["groups"], step["cin"])
            step["data"] = append(packed)
            qp = np.zeros((pad8(len(qw)),4),dtype="<i4")
            qp[:len(qw),0] = qb64
            qp[:len(qw),1:3] = [q31(ratio(s)) for s in acc_scale]
            step["quant"] = append(qp)
            arrays[f"weight_{i}"] = qw
            arrays[f"param_{i}"] = qp[:len(qw)]
            arrays[f"acc_scale_{i}"] = acc_scale
            step["clip"] = zp if step["relu"] else 0
            ih, iw, ic = ins[0]["shape"]
            oh, ow, oc = step["shape"]
            ib, ob, k = pad8(ic)//8,pad8(oc)//8,step["kernel"]
            assert max(iw*ib,ow*ob) <= 1536 and ob <= 36
            assert k*k*ob*(1 if step["groups"] != 1 else ib) <= (900 if step["groups"] != 1 else 2048)
        elif kind == "LUT":
            x = (torch.arange(256,dtype=torch.float64)-ins[0]["zero"])*ins[0]["scale"]
            lut = (layer.to("cpu")(x)/scale+zp).round().clamp(0,255).numpy().astype("u1")
            step["data"] = append(lut)
        elif kind == "POOL":
            h,w,_ = ins[0]["shape"]
            step["mult"],step["shift"] = q31(ratio(ins[0]["scale"])/(h*w))
        elif kind == "MUL":
            # The first tensor is the spatial feature, the other is the 1x1 channel gate.
            step["inputs"].sort(key=lambda j: ops[j]["shape"][0]*ops[j]["shape"][1],reverse=True)
            assert ops[step["inputs"][1]]["shape"] == [1,1,step["shape"][2]]
            step["mult"],step["shift"] = q31(ratio(ins[0]["scale"]*ins[1]["scale"]))
        elif kind == "ADD":
            # Common binary exponent; round once after the sum of products.
            ratios = [ratio(s["scale"]) for s in ins]
            shift = 29-math.frexp(max(ratios))[1]
            step.update(mult=round(ratios[0]*2**shift), mult_b=round(ratios[1]*2**shift), shift=shift)
        elif kind == "RESIZE":
            h,w,c = ins[0]["shape"]
            assert [2*h,2*w,c] == step["shape"]
            step["mult"],step["shift"] = q31(ratio(ins[0]["scale"])/16)

    (out/"weights.bin").write_bytes(blob)
    np.savez_compressed(out/"framework_parameters.npz", **arrays)
    write_header(out/"program.h", ops, arena, len(blob))
    graph = dict(checkpoint_sha256=base.digest(checkpoint), arena_bytes=arena,
                    weight_bytes=len(blob), weights_sha256=base.digest(out/"weights.bin"),
                    mac=sum(s.get("mac",0) for s in ops), calibration=calibration, ops=ops)
    export_program(out,graph)
    base.save_json(out/"graph.json",graph)
    print(f"Exported {len(ops)} operations, {arena} activation bytes, {len(blob)} weight bytes",flush=True)


def write_header(path, ops, arena, size):
    entries = []
    for op in ops:
        h,w,c = op["shape"]
        a,b = (op["inputs"]+[-1,-1])[:2]
        fields = [op["kind"],a,b,h,w,c,op["zero"],op["arena"]]
        fields += [int(op.get(key,0)) for key in ("data","quant","mult","mult_b","shift",
                                                  "kernel","stride","padding","dilation")]
        fields += [int(op.get("groups",1)!=1),op.get("clip",0)]
        entries.append("    {" + ", ".join(map(str,fields)) + "}, /* " + op["name"] + " */")
    path.write_text("#ifndef MOBILENET_PROGRAM_H\n#define MOBILENET_PROGRAM_H\n"
                    f"#define IMG_H 320U\n#define IMG_W 576U\n#define LOGIT_H 40U\n"
                    f"#define LOGIT_W 72U\n#define LOGIT_C 4U\n#define OP_COUNT {len(ops)}U\n"
                    f"#define ARENA_BYTES {arena}U\n#define WEIGHT_BYTES {size}U\n"
                    "static const Op ops[OP_COUNT] = {\n"+"\n".join(entries)+"\n};\n#endif\n",
                    encoding="ascii")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--calibration",type=int,default=128)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--tail",type=float,default=0.,choices=(0.,0.0002))
    args=parser.parse_args()
    base.attach(args.bundle)
    from distill.data import paired_images

    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    model=base.load(args.checkpoint)
    steps=model_steps(model)
    data=paired_images(args.dataset,"train")
    assert len(data)==7000
    selected=random.Random(0).sample(data,args.calibration)
    bounds=calibrate(steps,selected,args.device,args.tail)
    export(steps,bounds,args.out,dict(split="train",seed=0, clipped_fraction_per_tail=args.tail,
                                     ids=[a.stem for a,_ in selected]),args.checkpoint)


if __name__=="__main__":
    with torch.inference_mode():
        main()


