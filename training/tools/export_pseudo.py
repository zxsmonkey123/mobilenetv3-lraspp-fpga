"""Export hard VLTSeg pseudo-labels for extra BDD100K training images."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from distill.data import CLASSES, DATASET_ROOT, ROOT, file_digest, normalized_scores
from tools.export_teacher import inference_function


def candidates(root, limit, seed):
    images = root / 'bdd100k_images_100k'
    excluded = {p.stem for p in (root / 'bdd100k_images_10k').glob('*/*.jpg')}
    excluded.update(p.stem.removesuffix('_train_id')
                    for p in (root / 'bdd100k_seg_maps' / 'labels').glob('*/*_train_id.png'))
    for split in ('val', 'test'):
        excluded.update(p.stem for p in (images / split).glob('*.jpg'))
    paths = sorted(p for p in (images / 'train').glob('*.jpg') if p.stem not in excluded)
    random.Random(seed).shuffle(paths)
    return paths[:limit]


def pseudo_mask(scores, threshold):
    scores = F.interpolate(scores[None].float(), size=(144, 256), mode='area')[0]
    if scores.shape[0] != len(CLASSES) or not torch.isfinite(scores).all():
        raise ValueError('Invalid teacher score map')
    confidence, labels = normalized_scores(scores).max(0)
    return labels.masked_fill(confidence < threshold, 255).byte().cpu().numpy()


def passes_filters(mask, min_valid, focus_min_pixels):
    if (mask != 255).mean() < min_valid:
        return False
    if not focus_min_pixels:
        return True
    focus = ('rider', 'bicycle', 'motorcycle', 'train')
    return any(np.count_nonzero(mask == CLASSES.index(name)) >= focus_min_pixels
               for name in focus)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=DATASET_ROOT)
    parser.add_argument('--vltseg-root', type=Path, default=ROOT.parent / 'VLTSeg')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--threshold', type=float, default=0.8)
    parser.add_argument('--min-valid', type=float, default=0.25)
    parser.add_argument('--focus-min-pixels', type=int, default=0,
                        help='Require this many confident pixels of a rare road-user class')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.limit < 1 or not 0 < args.threshold <= 1 or not 0 < args.min_valid <= 1:
        parser.error('Expected a positive limit and thresholds in (0, 1]')
    if args.focus_min_pixels < 0:
        parser.error('--focus-min-pixels must be nonnegative')
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint not found: {args.checkpoint}')
    args.teacher = 'vltseg'
    paths = candidates(args.dataset_root, args.limit, args.seed)
    if not paths:
        parser.error('No eligible extra training images')
    settings = dict(classes=list(CLASSES), checkpoint_sha256=file_digest(args.checkpoint),
                    threshold=args.threshold, min_valid=args.min_valid,
                    focus_min_pixels=args.focus_min_pixels, candidates=[p.name for p in paths])
    args.out.mkdir(parents=True, exist_ok=True)
    meta = args.out / 'settings.json'
    if meta.exists():
        if json.loads(meta.read_text(encoding='utf-8')) != settings:
            parser.error('Export settings differ. Choose a separate output directory.')
    else:
        if any(args.out.iterdir()):
            parser.error('Output already contains files without export settings')
        meta.write_text(json.dumps(settings, indent=2), encoding='utf-8')
    predict = None
    accepted = []
    histogram = np.zeros(len(CLASSES), dtype=np.int64)
    with torch.inference_mode():
        for i, path in enumerate(paths, 1):
            target = args.out / f'{path.stem}.png'
            rejected = target.with_suffix('.skip')
            if target.is_file():
                with Image.open(target) as cached:
                    mask = np.asarray(cached).copy()
            elif not rejected.exists():
                if predict is None:
                    predict = inference_function(args)
                with Image.open(path) as image:
                    mask = pseudo_mask(predict(image.convert('RGB')), args.threshold)
                if passes_filters(mask, args.min_valid, args.focus_min_pixels):
                    temp = target.with_suffix('.tmp')
                    Image.fromarray(mask).save(temp, format='PNG')
                    temp.replace(target)
                else:
                    rejected.touch()
            if target.is_file():
                accepted.append(path.name)
                histogram += np.bincount(mask[mask != 255], minlength=len(CLASSES))
            if i == 1 or i % 50 == 0 or i == len(paths):
                print(f'Pseudo labels: {i}/{len(paths)}, accepted={len(accepted)}', flush=True)
    if not accepted:
        raise ValueError('No image passed the confidence and coverage filters')
    manifest = dict(images=accepted, settings=settings,
                    valid_pixels=dict(zip(CLASSES, histogram.tolist())))
    temp = args.out / 'manifest.tmp'
    temp.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    temp.replace(args.out / 'manifest.json')


if __name__ == '__main__':
    main()
