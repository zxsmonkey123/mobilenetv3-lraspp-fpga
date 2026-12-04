"""Generate traceable four-class pseudo labels using the audited passed list."""
import argparse
import csv
import fcntl
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from distill.data import BDD4_LUT, BDD4_CLASSES, CLASSES, file_digest


def config(path):
    cfg = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    if not 0 <= cfg['threshold'] <= 1 or cfg['batch_size'] < 1 or cfg['workers'] < 0:
        raise ValueError('Invalid threshold, batch size or worker count')
    return cfg


class Teacher:
    def __init__(self, cfg):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required')
        root = Path(cfg['teacher_root'])
        sys.path.insert(0, str(root))
        import vltseg  # Register the upstream model.
        from mmengine.config import Config
        from mmengine.runner import load_checkpoint
        from mmseg.apis import inference_model, init_model
        from mmseg.utils import get_classes

        from mmcv.ops.multi_scale_deform_attn import (
            MultiScaleDeformableAttnFunction, multi_scale_deformable_attn_pytorch,
        )

        def deformable_attention(value, shapes, _starts, locations, weights, _step):
            # Use the upstream PyTorch implementation on CUDA. The installed
            # compiled kernel does not support the AutoDL GPU architecture.
            with torch.autocast('cuda', enabled=False):
                result = multi_scale_deformable_attn_pytorch(
                    value.float(), shapes, locations.float(), weights.float())
            return result.to(value.dtype)

        MultiScaleDeformableAttnFunction.apply = staticmethod(deformable_attention)

        if tuple(get_classes('bdd100k')) != tuple(CLASSES):
            raise ValueError('MMSeg BDD100K class order differs from BDD4_LUT')
        path = Path(cfg['checkpoint'])
        if file_digest(path) != cfg['checkpoint_sha256']:
            raise ValueError('Teacher checkpoint SHA-256 mismatch')
        model_config = Config.fromfile(str(root / 'configs/mask2former_evaclip_2xb4_20k_bdd100k2bdd100k.py'))
        model_config.test_pipeline = [dict(type='LoadImageFromNDArray'),
                                      model_config.test_pipeline[1], dict(type='PackSegInputs')]
        self.model = init_model(model_config, device='cpu')
        state = load_checkpoint(self.model, str(path), map_location='cpu', strict=True)
        declared = state.get('meta', {}).get('dataset_meta', {}).get('classes')
        if declared is not None and tuple(declared) != tuple(CLASSES):
            raise ValueError('Teacher checkpoint declares a different class order')
        self.model.cuda().eval()
        self.infer = inference_model
        self.amp = cfg['amp']
        self.mapping = torch.as_tensor(BDD4_LUT[:len(CLASSES)].copy(), device='cuda', dtype=torch.long)

    @torch.inference_mode()
    def predict(self, images):
        groups = defaultdict(list)
        for i, image in enumerate(images):
            groups[image.shape].append(i)
        answers = [None] * len(images)
        for indices in groups.values():
            with torch.autocast('cuda', dtype=torch.float16, enabled=self.amp):
                outputs = self.infer(self.model, [images[i] for i in indices])
            for i, output in zip(indices, outputs, strict=True):
                scores = output.seg_logits.data.float()
                if scores.shape != (len(CLASSES), *images[i].shape[:2]):
                    raise ValueError(f'Unexpected teacher output shape {tuple(scores.shape)}')
                if not bool((torch.isfinite(scores) & (scores >= 0)).all()):
                    raise ValueError('Expected finite nonnegative Mask2Former query-mixture scores')
                # VLTSeg exposes positive class scores, not raw categorical logits.
                # Softmax(log(score)) normalizes the existing class mass.
                probabilities = scores.clamp_min(1e-12).log().softmax(dim=0)
                merged = probabilities.new_zeros((4, *scores.shape[-2:]))
                merged.index_add_(0, self.mapping, probabilities)
                confidence, label = merged.max(dim=0)
                answers[i] = (label.byte().cpu().numpy(), confidence.cpu().numpy())
        return answers


class Images(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        try:
            with Image.open(path) as image:
                return path, np.asarray(image.convert('RGB'))[:, :, ::-1].copy(), ''
        except OSError as error:
            return path, None, str(error)


def keep_list(batch):
    return batch


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def write_png(path, data):
    temp = path.with_suffix('.tmp')
    Image.fromarray(data).save(temp, format='PNG')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, choices=(2, 1000, 10000, 66164), required=True)
    parser.add_argument('--confirm-full', action='store_true')
    args = parser.parse_args()
    if args.limit == 66164 and not args.confirm_full:
        parser.error('Full generation requires explicit confirmation')
    cfg = config(args.config)
    root = (Path(cfg['dataset']) / 'bdd100k_images_100k/train').resolve()
    with args.manifest.open(encoding='utf-8-sig', newline='') as stream:
        paths = [Path(row['path']).resolve() for row in csv.DictReader(stream) if row['reasons'] == 'passed']
    if len(paths) != 66164 or len({p.stem for p in paths}) != len(paths):
        raise ValueError('Expected exactly 66,164 unique passed image IDs')
    if any(p.parent != root or p.suffix.lower() != '.jpg' for p in paths):
        raise ValueError('Manifest contains a path outside the audited train directory')
    random.Random(cfg['seed']).shuffle(paths)
    torch.manual_seed(cfg['seed'])
    paths = paths[:args.limit]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        generate(cfg, args, paths)


def generate(cfg, args, paths):
    out = args.out
    meta = out / 'generation_config.json'
    settings = dict(config=cfg, limit=args.limit, manifest_sha256=file_digest(args.manifest),
                    attention_backend='mmcv_pytorch_fp32_cuda', classes=list(BDD4_CLASSES), lut=BDD4_LUT[:19].tolist(),
                    confidence='uint16 PNG, round(probability * 65535); includes ignored pixels')
    if meta.exists():
        if json.loads(meta.read_text()) != settings:
            raise ValueError('Output configuration differs; choose a new output directory')
    elif any(p.name != '.lock' for p in out.iterdir()):
        raise ValueError('Output directory has files without generation metadata')
    else:
        atomic_json(meta, settings)
    for sub in ('masks', 'confidence', 'logs'):
        (out/sub).mkdir(exist_ok=True)
    manifest = out / 'manifest.csv'
    fields = ('image','mask','confidence','other','road','vehicle','pedestrian','ignored')
    previous = {}
    if manifest.exists():
        with manifest.open(newline='', encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                if all(row.get(k) is not None for k in fields):
                    if all((out/row[k]).is_file() for k in ('mask','confidence')):
                        previous[row['image']] = row
    # Compact the existing journal before appending, including after interrupted writes.
    temp = manifest.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(previous.values())
    temp.replace(manifest)
    pending = [p for p in paths if str(p) not in previous]
    started, errors = time.monotonic(), {}
    if pending:
        teacher = Teacher(cfg)
        loader = DataLoader(Images(pending), batch_size=cfg['batch_size'], num_workers=cfg['workers'],
                            collate_fn=keep_list, multiprocessing_context='spawn' if cfg['workers'] else None)
        torch.cuda.reset_peak_memory_stats()
        with manifest.open('a', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            for step, batch in enumerate(loader):
                good = [(p, img) for p, img, err in batch if not err]
                errors.update((str(p), err) for p, _, err in batch if err)
                if good:
                    for (p, _), (label, probability) in zip(good, teacher.predict([i for _, i in good]), strict=True):
                        mask = np.where(probability >= cfg['threshold'], label, 255).astype(np.uint8)
                        mp, cp = f'masks/{p.stem}.png', f'confidence/{p.stem}.png'
                        write_png(out/mp, mask)
                        write_png(out/cp, np.rint(probability * 65535).astype(np.uint16))
                        counts = np.bincount(mask.ravel(), minlength=256)
                        row = dict(zip(fields, (str(p), mp, cp, *counts[:4].tolist(), int(counts[255]))))
                        writer.writerow(row)
                        previous[str(p)] = row
                stream.flush()
                if step % 10 == 0 or step + 1 == len(loader):
                    new = len(previous) - (len(paths) - len(pending))
                    fps = new / max(time.monotonic() - started, 1e-6)
                    eta = (len(paths) - len(previous) - len(errors)) / max(fps, 1e-6)
                    print(f'{len(previous)}/{len(paths)} saved, {len(errors)} errors, '
                          f'{fps:.2f} end-to-end FPS, ETA {eta:.0f}s, '
                          f'peak VRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GiB', flush=True)
    totals = {k: sum(int(row[k]) for row in previous.values()) for k in fields[3:]}
    atomic_json(out/'class_statistics.json', dict(images=len(previous), requested=len(paths),
                histogram=totals, coverage=1-totals['ignored']/max(1,sum(totals.values())),
                elapsed_seconds=time.monotonic()-started,
                peak_vram_gib=torch.cuda.max_memory_allocated()/2**30 if pending else 0))
    atomic_json(out/'logs/failed.json', errors)
    if errors:
        raise SystemExit('Some files failed. Rerun the same command to retry pending files.')


if __name__ == '__main__':
    main()

