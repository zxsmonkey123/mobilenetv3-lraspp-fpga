"""Build the frozen smoke and auxiliary head references without a release ZIP."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from evaluate_int8 import Reference, trace_layout
from package_release import ROOT, digest, read, require, write_new


def head(features, zero):
    # Mirror board/chain_runtime.inc chain_params and the two 1x1 convolutions.
    x = features.reshape(-1, 24).astype(np.int32) - zero
    for layer, channels in enumerate((16, 8)):
        c, o = np.ogrid[:x.shape[1], :channels]
        w = (o * 13 + c * 7 + (o * c) % 11 + layer * 3) % 7 - 3
        bias = o * 5 % 17 - 8 if not layer else np.where(o < 4, 0, 64 + o)
        x = np.rint((x @ w + bias) / (16 if not layer else 4)).clip(-128, 127)
    return (x + 128).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    for name in ("model", "baseline", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    manifest = read(ROOT / "evidence/manifest.json")
    expected = manifest["sha256"]
    rgb_file = args.baseline / "sample_rgb.bin"
    require(digest(rgb_file) == manifest["benchmark_rgb_sha256"], "Unexpected fixed input sequence")
    model = args.out / "model"
    smoke = args.out / "smoke_test"
    args.out.mkdir(parents=True)
    model.mkdir()
    smoke.mkdir()
    for name in ("weights.bin", "program.bin", "program.h", "graph.json", "framework_parameters.npz"):
        shutil.copyfile(args.model / name, model / name)
    shutil.copyfile(ROOT / "fpga/hls/rgb_lut.h", model / "rgb_lut.h")
    ops = read(model / "graph.json")["ops"]
    layout, size = trace_layout(ops)
    ref = Reference(model, args.out.parent)
    trace = np.empty(size, np.uint8)
    rgb = np.array(Image.open(ROOT / "evidence/demo/synthetic_rgb.png").convert("RGB"))
    rgb.tofile(smoke / "sample_rgb.bin")
    logits, mask = ref.run(rgb, trace)
    logits.tofile(smoke / "expected_logits.bin")
    mask.tofile(smoke / "expected_mask.bin")
    trace.tofile(smoke / "fixed_trace.bin")
    write_new(smoke / "trace_layout.json", layout)
    rgb_hash = digest(smoke / "sample_rgb.bin")
    write_new(smoke / "samples.json", dict(rgb_sha256=rgb_hash, frames=[dict(id="synthetic-rgb-pattern")]))
    write_new(smoke / "int8_metrics.json", dict(weights_sha256=digest(model / "weights.bin"), rgb_sha256=rgb_hash))
    start = layout[16]["offset"]
    features = trace[start:start + layout[16]["bytes"]]
    with (smoke / "fixed_head.bin").open("wb") as out:
        for frame in np.fromfile(rgb_file, np.uint8).reshape(100, 320, 576, 3):
            ref.run(frame, trace)
            head(features, ops[16]["zero"]).tofile(out)
    shutil.copyfile(ROOT / "docs/QUICKSTART.txt", args.out / "QUICKSTART.txt")
    for name, sha in expected.items():
        if name.endswith(".bin"):
            require(digest(args.out / name) == sha, f"Frozen data mismatch in {name}")
    manifest["sha256"] = {p.relative_to(args.out).as_posix(): digest(p)
                          for p in sorted(args.out.rglob("*")) if p.is_file()}
    write_new(args.out / "manifest.json", manifest)
    print("Frozen model, synthetic trace and 100 auxiliary head maps verified")


if __name__ == "__main__":
    main()
