"""Train LCNet-3-11 with the paper's native-resolution BDD100K recipe."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageStat
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from distill.data import CLASSES, DATASET_ROOT, file_digest, paired_images, read_pair
from distill.models import build_model, load_model_weights
from distill.training import evaluate, save_atomic


SCALES = (0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
SPEC = dict(model='lcnet_3_11', size=(720, 1280), lr=0.045, momentum=0.9,
            weight_decay=1e-4, poly_power=0.9, scales=SCALES, class_weight_c=1.10,
            ohem_threshold=0.70, ohem_min_kept=256)


def dataset_stats(root, out):
    pairs = paired_images(root, 'train')
    counts = np.zeros(256, dtype=np.int64)
    bgr = np.zeros(3)
    for index, pair in enumerate(pairs, 1):
        image, mask = read_pair(pair)
        bgr += ImageStat.Stat(image).mean[::-1]
        counts += np.bincount(np.asarray(mask).ravel(), minlength=256)
        if index == 1 or index % 1000 == 0 or index == len(pairs):
            print(f'Dataset statistics {index}/{len(pairs)}', flush=True)
    if counts[19:255].any() or not counts[:19].all():
        raise ValueError('Expected all 19 train IDs and optional 255 in the training split')
    stats = dict(dataset_root=str(root.resolve()), images=len(pairs), classes=list(CLASSES),
                 mean_bgr=(bgr / len(pairs)).tolist(), pixel_counts=counts[:19].tolist(),
                 ignore_count=int(counts[255]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as stream:
        json.dump(stats, stream, indent=2)


class NativeBatch:
    """Share the random scale within a batch to limit padding."""

    def __init__(self, mean_bgr, training=False):
        self.mean_bgr = np.asarray(mean_bgr, dtype=np.float32)
        self.training = training

    def __call__(self, pairs):
        scale = SCALES[torch.randint(len(SCALES), ()).item()] if self.training else 1.0
        samples = []
        for pair in pairs:
            image, mask = read_pair(pair)
            if scale != 1:
                size = tuple(round(n * scale) for n in image.size)
                image = image.resize(size, Image.Resampling.BILINEAR)
                mask = mask.resize(size, Image.Resampling.NEAREST)
            if self.training and torch.rand(()) < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            pixels = np.asarray(image, dtype=np.float32)[:, :, ::-1] - self.mean_bgr
            labels = torch.from_numpy(np.array(mask, dtype=np.uint8))
            samples.append((torch.from_numpy(pixels.transpose(2, 0, 1)), labels))
        if not self.training:
            image, labels = samples[0]
            if any(n % 8 for n in labels.shape):
                raise ValueError(f'Validation image must be divisible by stride 8: {pairs[0]}')
            return dict(image=image[None].contiguous(), labels=labels[None].long())
        height = math.ceil(max(mask.shape[0] for _, mask in samples) / 8) * 8
        width = math.ceil(max(mask.shape[1] for _, mask in samples) / 8) * 8
        images = torch.zeros(len(samples), 3, height, width)
        labels = torch.full((len(samples), height, width), 255, dtype=torch.uint8)
        for i, (image, mask) in enumerate(samples):
            h, w = mask.shape
            images[i, :, :h, :w] = image
            labels[i, :h, :w] = mask
        return dict(image=images, labels=labels, scale=scale)


def ohem_loss(logits, labels, weights, threshold=0.70, min_kept=256):
    pixel_ce = F.cross_entropy(logits.float(), labels, ignore_index=255, reduction='none')
    valid = labels.ne(255)
    hardness = pixel_ce.detach().masked_fill(~valid, -torch.inf)
    kth = hardness.flatten().topk(min(min_kept, hardness.numel()), sorted=True).values[-1]
    keep = valid & hardness.ge(kth.clamp(max=threshold))
    pixel_weights = torch.where(keep, weights[labels], 0.0)
    loss = (pixel_ce * pixel_weights).sum() / pixel_weights.sum().clamp_min(1)
    return loss, keep.sum(), valid.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stats', type=Path, required=True)
    parser.add_argument('--dataset-root', type=Path, default=DATASET_ROOT)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--amp', action='store_true')
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument('--init', type=Path, help='Initialize weights from a checkpoint')
    initialization.add_argument('--resume', action='store_true')
    parser.add_argument('--limit-train', type=int)
    parser.add_argument('--limit-val', type=int)
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in
           (args.epochs, args.batch_size, args.limit_train, args.limit_val)):
        parser.error('Epochs, batch size and limits must be positive')
    stats = json.loads(args.stats.read_text(encoding='utf-8'))
    train_pairs = paired_images(args.dataset_root, 'train')
    val_pairs = paired_images(args.dataset_root, 'val', args.limit_val)
    if (stats['dataset_root'] != str(args.dataset_root.resolve()) or
            stats['images'] != len(train_pairs) or stats['classes'] != list(CLASSES)):
        parser.error('Dataset statistics must match the full training split and class order')
    device = torch.device(args.device)
    amp = args.amp and device.type == 'cuda'
    run = dict(spec={**SPEC, 'size': list(SPEC['size']), 'scales': list(SCALES)}, stats=stats,
               seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
               workers=args.workers, amp=amp, device=str(device),
               limit_train=args.limit_train, limit_val=args.limit_val)
    latest = args.out / 'last.pt'
    if args.init:
        if not args.init.is_file():
            parser.error(f'Initialization checkpoint missing: {args.init}')
        run['init'] = dict(path=str(args.init.resolve()), sha256=file_digest(args.init))
    if args.resume:
        checkpoint = torch.load(latest, map_location='cpu', weights_only=True)
        if 'init' in checkpoint['run']:
            run['init'] = checkpoint['run']['init']
        if checkpoint['run'] != run:
            parser.error('Resume settings differ from the checkpoint')
    else:
        try:
            args.out.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error(f'{args.out} already exists. Choose a new output directory or use --resume.')
    generator = torch.Generator()
    train_loader = DataLoader(train_pairs[:args.limit_train], batch_size=args.batch_size,
                              shuffle=True, generator=generator, num_workers=args.workers,
                              collate_fn=NativeBatch(stats['mean_bgr'], training=True))
    val_loader = DataLoader(val_pairs, batch_size=1, num_workers=args.workers,
                            collate_fn=NativeBatch(stats['mean_bgr']))
    torch.manual_seed(args.seed)
    model = build_model(SPEC)
    if args.init:
        load_model_weights(model, args.init)
        print(f'Initialized model weights from {args.init}', flush=True)
    elif not args.resume:
        for layer in model.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode='fan_in')
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=SPEC['lr'], momentum=SPEC['momentum'],
                                weight_decay=SPEC['weight_decay'])
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    weights = torch.zeros(256, device=device)
    counts = torch.tensor(stats['pixel_counts'], dtype=torch.float64)
    weights[:19] = (SPEC['class_weight_c'] + counts / counts.sum()).log().reciprocal()
    start, best = 0, float('-inf')
    if args.resume:
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scaler.load_state_dict(checkpoint['scaler'])
        start, best = checkpoint['epoch'], checkpoint['best']
    else:
        record = dict(run=run, class_weights=dict(zip(CLASSES, weights[:19].tolist())))
        with (args.out / 'run.json').open('x', encoding='utf-8') as stream:
            json.dump(record, stream, indent=2)
    print(f'LCNet-3-11 native SGD + weighted CE/OHEM train={len(train_loader.dataset)} '
          f'val={len(val_loader.dataset)} batch={args.batch_size} amp={amp}', flush=True)
    for epoch in range(start, args.epochs):
        model.train()
        torch.manual_seed(args.seed + epoch)
        generator.manual_seed(args.seed + epoch)
        loss_sum = 0.0
        kept = valid = 0
        scale_counts = dict.fromkeys(SCALES, 0)
        for step, batch in enumerate(train_loader):
            progress = (epoch * len(train_loader) + step) / (args.epochs * len(train_loader))
            lr = SPEC['lr'] * (1 - progress) ** SPEC['poly_power']
            optimizer.param_groups[0]['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            x = batch['image'].to(device)
            labels = batch['labels'].to(device=device, dtype=torch.long)
            with torch.autocast(device.type, enabled=amp):
                logits = model(x)
            loss, selected, labeled = ohem_loss(logits, labels, weights, SPEC['ohem_threshold'],
                                                SPEC['ohem_min_kept'])
            if not loss.isfinite():
                raise RuntimeError(f'Non-finite loss at epoch {epoch + 1}, batch {step + 1}')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item()
            kept += selected.item()
            valid += labeled.item()
            scale_counts[batch['scale']] += x.shape[0]
            done = step + 1
            if done == 1 or done % 50 == 0 or done == len(train_loader):
                print(f'epoch {epoch + 1}/{args.epochs} train batch {done}/{len(train_loader)} '
                      f'loss={loss.item():.4f} lr={lr:.6f} scale={batch["scale"]}', flush=True)
        metrics = dict(epoch=epoch + 1, loss=loss_sum / len(train_loader), lr=lr,
                       ohem_kept=kept, valid_pixels=valid, scale_samples=scale_counts)
        if epoch == 0 or (epoch + 1) % 50 == 0 or epoch + 1 == args.epochs:
            metrics.update(evaluate(model, val_loader, device, progress=True))
        state = dict(model=model.state_dict(), spec=SPEC, qat=False, metrics=metrics)
        if metrics.get('mIoU', float('-inf')) > best:
            best = metrics['mIoU']
            save_atomic(state, args.out / 'best.pt')
        state.update(epoch=epoch + 1, best=best, run=run, optimizer=optimizer.state_dict(),
                     scaler=scaler.state_dict())
        save_atomic(state, latest)
        with (args.out / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(metrics) + '\n')
        message = f"epoch {epoch + 1}/{args.epochs} loss={metrics['loss']:.4f} OHEM={kept}/{valid}"
        if 'mIoU' in metrics:
            message += f" mIoU={metrics['mIoU']:.2f}%"
        print(message, flush=True)


if __name__ == '__main__':
    main()
