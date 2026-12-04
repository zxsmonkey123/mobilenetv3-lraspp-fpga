"""Cache FP16 class probabilities from VLTSeg, DSNet or LCNet."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from distill.data import (CACHE_SIZE, CLASSES, DATASET_ROOT, ROOT, file_digest,
                          image_tensor, normalized_scores, paired_images, read_pair)
from distill.models import build_model, load_model_weights


def inference_function(args):
    if args.teacher in ('dsnet', 'lcnet'):
        dsnet = args.teacher == 'dsnet'
        model = build_model(dict(model='dsnet_head64' if dsnet else 'lcnet_3_11'))
        checkpoint = load_model_weights(model, args.checkpoint, allow_dsnet_aux=dsnet)
        if dsnet:
            teacher_size = tuple(checkpoint.get('spec', {}).get('size', (512, 896)))
        else:
            teacher_size = tuple(checkpoint['spec']['size'])
        model = model.to(args.device).eval()

        def predict(image):
            x = image_tensor(image, teacher_size)[None].to(args.device)
            return model(x)[0].float().softmax(dim=0)
        return predict

    sys.path.insert(0, str(args.vltseg_root.resolve()))
    import vltseg  # Register upstream model components.
    from mmengine.config import Config
    from mmengine.runner import load_checkpoint
    from mmseg.apis import inference_model, init_model

    config = args.vltseg_root / 'configs/mask2former_evaclip_2xb4_20k_bdd100k2bdd100k.py'
    cfg = Config.fromfile(str(config))
    cfg.test_pipeline = [dict(type='LoadImageFromNDArray'), cfg.test_pipeline[1],
                         dict(type='PackSegInputs')]
    model = init_model(cfg, device='cpu')
    load_checkpoint(model, str(args.checkpoint), map_location='cpu', strict=True)
    model.to(args.device)

    def predict(image):
        bgr = np.array(image)[:, :, ::-1].copy()
        return normalized_scores(inference_model(model, bgr).seg_logits.data)
    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher', choices=('vltseg', 'dsnet', 'lcnet'), required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--dataset-root', type=Path, default=DATASET_ROOT)
    parser.add_argument('--vltseg-root', type=Path, default=ROOT.parent / 'VLTSeg')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint not found: {args.checkpoint}')
    pairs = paired_images(args.dataset_root, 'train', args.limit)
    out = args.out or ROOT / 'work_dirs' / f'soft_{args.teacher}'
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(teacher=args.teacher, checkpoint_sha256=file_digest(args.checkpoint),
                    size=list(CACHE_SIZE), classes=list(CLASSES))
    metadata = out / 'settings.json'
    if metadata.is_file():
        if json.loads(metadata.read_text(encoding='utf-8')) != settings:
            parser.error('Teacher or cache format differs. Use a new --out directory.')
    else:
        if any(out.glob('*.npy')):
            parser.error('Existing soft labels have no metadata. Use a new --out directory.')
        metadata.write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')

    pending = [p for p in pairs if not (out / f'{p[0].stem}.npy').is_file()]
    if pending:
        predict = inference_function(args)
        with torch.inference_mode():
            for i, pair in enumerate(pending, 1):
                image, _ = read_pair(pair)
                p = F.interpolate(predict(image)[None].float(), size=CACHE_SIZE, mode='area')[0]
                if p.shape != (19, *CACHE_SIZE) or not torch.isfinite(p).all():
                    raise ValueError(f'Invalid teacher output for {pair[0]}')
                target = out / f'{pair[0].stem}.npy'
                tmp = target.with_suffix(f'.{os.getpid()}.tmp')
                with tmp.open('wb') as stream:
                    np.save(stream, normalized_scores(p).half().cpu().numpy(), allow_pickle=False)
                tmp.replace(target)
                if i == 1 or i % 100 == 0 or i == len(pending):
                    print(f'Exported {i}/{len(pending)} new samples', flush=True)
    print(f'{len(pairs)} soft targets ready in {out}')


if __name__ == '__main__':
    main()
