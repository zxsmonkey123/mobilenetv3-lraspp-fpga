"""Reproduce the training evaluation and freeze the board input set."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
SIZE = (320, 576)
VAL_SHA = "cb76efd3f5144727b622dad7dfee63a13071c8eb75fd9b953479bf2a8fd3a6ef"
CLASSES = ("Other", "Road", "Vehicle", "Pedestrian")


def attach(bundle):
    sys.path.insert(0, str(bundle.resolve()))


def load(checkpoint):
    from distill.models import build_model

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert tuple(state["spec"]["size"]) == SIZE and state["spec"]["label_set"] == "bdd4"
    model = build_model(state["spec"]).eval()
    model.load_state_dict(state["model"], strict=True)
    return model


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024**2), b""):
            result.update(chunk)
        return result.hexdigest()


def val_pairs(dataset):
    from distill.data import paired_images

    pairs = sorted(paired_images(dataset, "val"), key=lambda pair: pair[0].stem.casefold())
    ids = [pair[0].stem.casefold() for pair in pairs]
    sha = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    if len(ids) != 1000 or sha != VAL_SHA:
        raise ValueError(f"Validation image list mismatch: {len(ids)} frames, SHA256 {sha}")
    return pairs


def samples(pair):
    from distill.data import BDD4_LUT, image_tensor, read_pair

    image, label = read_pair(pair)
    return image_tensor(image, SIZE), BDD4_LUT[np.asarray(label)]


def rgb_sample(pair):
    from distill.data import BDD4_LUT, read_pair

    image, label = read_pair(pair)
    rgb = np.array(image.resize(SIZE[::-1], Image.Resampling.BILINEAR))
    return rgb, BDD4_LUT[np.asarray(label)]


def mask(logits):
    return F.interpolate(logits.float(), SIZE, mode="bilinear", align_corners=False).argmax(dim=1)


class Metrics:
    def __init__(self):
        self.matrix = np.zeros((4, 4), dtype=np.int64)

    def update(self, mask, labels):
        # F.interpolate(mode="nearest") chooses floor(dst * input / output).
        rows, cols = labels.shape
        y = np.arange(rows) * SIZE[0] // rows
        x = np.arange(cols) * SIZE[1] // cols
        pred = mask[y[:, None], x]
        valid = labels != 255
        self.matrix += np.bincount(labels[valid] * 4 + pred[valid], minlength=16).reshape(4, 4)

    def report(self):
        tp = self.matrix.diagonal()
        truth = self.matrix.sum(axis=1)
        pred = self.matrix.sum(axis=0)
        iou = 100 * tp / np.maximum(1, truth + pred - tp)
        return dict(mIoU=float(iou.mean()), per_class_iou=dict(zip(CLASSES, iou.tolist())),
                    pedestrian_precision=float(100 * tp[3] / max(1, pred[3])),
                    pedestrian_recall=float(100 * tp[3] / max(1, truth[3])),
                    confusion=self.matrix.tolist())


def main():
    from torchvision import __version__ as torchvision_version
    from PIL import __version__ as pillow_version

    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    checkpoints = parser.add_mutually_exclusive_group(required=True)
    checkpoints.add_argument("--checkpoints", type=Path, help="Directory for the two historical checkpoints")
    checkpoints.add_argument("--checkpoint", type=Path, help="Evaluate one checkpoint without the historical golden comparison")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    attach(args.bundle)
    from distill.data import image_tensor

    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=False)
    pairs = val_pairs(args.dataset)
    save_json(args.out / "val.json", dict(count=len(pairs), sha256=VAL_SHA,
                                         ids=[pair[0].stem for pair in pairs]))
    models = {}
    if args.checkpoint is not None:
        models["custom"] = load(args.checkpoint).to(args.device)
    else:
        golden_report = {}
        with np.load(args.bundle / "reference/fp32_golden.npz", allow_pickle=False) as golden:
            rgb = golden["rgb_hwc_u8"]
            x = image_tensor(Image.fromarray(rgb), SIZE)[None]
            np.testing.assert_allclose(x.numpy(), golden["input_nchw_fp32"], atol=1e-7, rtol=0)
            for name, file in (("original", "original_epoch70_best.pt"),
                               ("weighted", "weighted_epoch3_best.pt")):
                path = args.checkpoints / file
                model = load(path)
                logits = model(x)
                expected = golden[f"{name}_logits_fp32"]
                np.testing.assert_allclose(logits.numpy(), expected, atol=5e-4, rtol=1e-4)
                actual_mask = mask(logits).numpy().reshape(SIZE)
                expected_mask = golden[f"{name}_mask_u8"].reshape(SIZE)
                unequal = int(np.count_nonzero(actual_mask != expected_mask))
                if unequal > 1:
                    raise AssertionError(f"{name}: {unequal} unequal golden mask pixels")
                golden_report[name] = dict(checkpoint_sha256=digest(path),
                                           logits_max_abs=float(np.max(np.abs(logits.numpy()-expected))),
                                           mask_unequal_pixels=unequal)
                models[name] = model.to(args.device)
                print(name, golden_report[name], flush=True)
        save_json(args.out / "golden.json", golden_report)

    metrics = {name: Metrics() for name in models}
    for start in range(0, len(pairs), 8):
        items = [samples(pair) for pair in pairs[start:start+8]]
        x = torch.stack([item[0] for item in items]).to(args.device)
        for name, model in models.items():
            for predicted, (_, label) in zip(mask(model(x)).cpu().numpy(), items):
                metrics[name].update(predicted, label)
        if start % 200 == 0:
            print(f"validated {start+len(items)} / {len(pairs)}", flush=True)
    report = dict(python=sys.version, torch=torch.__version__, torchvision=torchvision_version,
                  numpy=np.__version__, pillow=pillow_version, device=args.device,
                  val_sha256=VAL_SHA, metrics={name: metric.report() for name, metric in metrics.items()})
    if args.checkpoint is not None:
        report["checkpoint_sha256"] = digest(args.checkpoint)
    save_json(args.out / "fp32_metrics.json", report)
    print(json.dumps(report["metrics"], indent=2), flush=True)

    selected = random.Random(11).sample(pairs, 100)
    selected_ids = []
    with (args.out / "sample_rgb.bin").open("wb") as stream:
        for pair in selected:
            rgb, _ = rgb_sample(pair)
            stream.write(rgb.tobytes())
            selected_ids.append(dict(id=pair[0].stem, sha256=hashlib.sha256(rgb.tobytes()).hexdigest()))
    save_json(args.out / "samples.json", dict(seed=11, frames=selected_ids,
                                             rgb_sha256=digest(args.out / "sample_rgb.bin")))


if __name__ == "__main__":
    with torch.inference_mode():
        main()

