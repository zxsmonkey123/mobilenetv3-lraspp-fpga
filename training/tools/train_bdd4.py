"""Run a controlled supervised BDD4 MobileNetV3 fine-tuning experiment."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from distill.bdd4_finetune import (EXPERIMENTS, HISTORICAL_WEIGHTS, TrainTransform,
                                   label_weights, supervised_loss)
from distill.data import (BDD4_CLASSES, CLASSES, DATASET_ROOT, BDDDistillDataset,
                          file_digest, paired_images)
from distill.models import build_model
from distill.training import evaluate, save_atomic

ROOT = Path(__file__).resolve().parents[1]
SIZE = (320, 576)
VAL_SHA = 'cb76efd3f5144727b622dad7dfee63a13071c8eb75fd9b953479bf2a8fd3a6ef'
HISTORY = ROOT / 'work_dirs/bdd4'
INITIAL = HISTORY / 'mobilenetv3_small_lraspp_bdd4_320x576_ped15_e20_seed0_b32w8/best.pt'
ORIGINAL = HISTORY / 'mobilenetv3_small_lraspp_bdd4_320x576_seed0_b32w8/best.pt'
INITIAL_SHA = '3cf26bdb8fceb76069035f559a7b685983cef9497c0b1f55917a35d771115f27'
ORIGINAL_SHA = '96fe639130a5cd89ce89fa8cb44b08fd57073bf87304f2560bdf60f0640a8056'
RARE_CLASSES = ('person', 'rider')
BASE_LRS = (2e-5, 1e-4)
POLY_POWER = 0.9
WEIGHT_DECAY = 1e-4


def validation_set(root, limit=None):
    dataset = BDDDistillDataset(root, 'val', SIZE, label_set='bdd4')
    ids = '\n'.join(image.stem.casefold() for image, _ in dataset.pairs)
    if len(dataset) != 1000 or hashlib.sha256(ids.encode()).hexdigest() != VAL_SHA:
        raise ValueError('The validation list differs from the frozen BDD4 split')
    dataset.pairs = dataset.pairs[:limit]
    return dataset


def load_checkpoint(path, expected_hash=None):
    if expected_hash and file_digest(path) != expected_hash:
        raise ValueError(f'Checkpoint SHA-256 mismatch: {path}')
    state = torch.load(path, map_location='cpu', weights_only=True)
    spec = state['spec']
    if (spec.get('model') != 'mobilenetv3_small_lraspp' or
            spec.get('label_set') != 'bdd4' or tuple(spec['size']) != SIZE or state.get('qat')):
        raise ValueError(f'Expected a floating-point BDD4 MobileNetV3 checkpoint: {path}')
    model = build_model(spec)
    model.load_state_dict(state['model'], strict=True)
    if sum(p.numel() for p in model.parameters()) != 513_304:
        raise ValueError('Unexpected model parameter count')
    return model, state


def write_text(path, payload):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(payload, encoding='utf-8')
    tmp.replace(path)


def publish_epoch(out, state):
    snapshot = {key: state[key] for key in ('model', 'spec', 'qat', 'metrics')}
    for filename in state['save_as']:
        save_atomic(snapshot, out / filename)
    write_text(out / 'metrics.jsonl', ''.join(json.dumps(row) + '\n' for row in state['history']))


def train_epoch(model, loader, optimizer, scaler, weights, args, settings, epoch):
    seed = args.seed + epoch
    torch.manual_seed(seed)
    loader.generator.manual_seed(seed)
    losses = torch.zeros(4, device='cuda')
    pixel_counts = torch.zeros(2, dtype=torch.int64, device='cuda')
    crop_counts = torch.zeros(len(CLASSES) + 1, dtype=torch.int64)
    crops_with_pedestrian = torch.zeros((), dtype=torch.int64, device='cuda')
    torch.cuda.reset_peak_memory_stats()

    for step, batch in enumerate(loader):
        factor = (1 - (epoch + step / len(loader)) / args.epochs) ** POLY_POWER
        for group, lr in zip(optimizer.param_groups, BASE_LRS):
            group['lr'] = lr * factor
        images = batch['image'].cuda(non_blocking=True)
        labels = batch['labels'].cuda(non_blocking=True)
        ped_mask = labels.eq(3)
        pixel_counts += torch.stack((ped_mask.sum(), labels.ne(255).sum()))
        if settings.get('rare_crop'):
            classes = batch['rare_crop_class']
            crop_counts += torch.bincount(classes + 1, minlength=len(crop_counts))
            crops_with_pedestrian += (ped_mask.flatten(1).any(1) & classes.cuda().ge(0)).sum()
        model.train(images.shape[0] > 1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', enabled=args.amp):
            logits = model(images)
        terms = supervised_loss(logits, labels, weights, settings.get('dice', 0),
                                settings.get('ped_dice', 0))
        if not torch.isfinite(terms[0]):
            raise RuntimeError(f'Non-finite loss at epoch {epoch + 1}, batch {step + 1}')
        scaler.scale(terms[0]).backward()
        if step == 0 and epoch == 0:
            if logits.shape != (images.shape[0], 4, 40, 72):
                raise RuntimeError(f'Unexpected native logits shape: {tuple(logits.shape)}')
            scaler.unscale_(optimizer)
            if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                raise RuntimeError('Non-finite gradients in the first batch')
            print(f'First batch: input={tuple(images.shape)}, labels={tuple(labels.shape)}, '
                  f'logits={tuple(logits.shape)}, loss={terms[0].item():.4f}', flush=True)
        scaler.step(optimizer)
        scaler.update()
        losses += torch.stack([term.detach() for term in terms])
        if (step + 1) % 50 == 0:
            print(f'epoch {epoch + 1}/{args.epochs}, batch {step + 1}/{len(loader)}', flush=True)

    total, ce, dice, ped_dice = (losses / len(loader)).tolist()
    ped, valid = pixel_counts.tolist()
    metrics = dict(loss=total, ce=ce, dice=dice, pedestrian_dice=ped_dice,
                   backbone_lr=optimizer.param_groups[0]['lr'],
                   head_lr=optimizer.param_groups[1]['lr'], pedestrian_pixel_fraction=ped / max(valid, 1),
                   train_peak_vram_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1))
    if settings.get('rare_crop'):
        count = int(crop_counts[1:].sum())
        metrics.update(rare_crop_samples=count, rare_crop_fraction=count / len(loader.dataset),
                       rare_crops_with_pedestrian=crops_with_pedestrian.item(),
                       rare_crop_by_class={name: crop_counts[CLASSES.index(name) + 1].item()
                                           for name in RARE_CLASSES})
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=EXPERIMENTS)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dataset-root', type=Path, default=DATASET_ROOT)
    parser.add_argument('--init', type=Path, default=None,
                        help='Custom initial BDD4 checkpoint (defaults to historical ped15 checkpoint)')
    parser.add_argument('--init-sha256', type=str, default=None,
                        help='Optional SHA-256 verification digest for --init')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--limit-train', type=int)
    parser.add_argument('--limit-val', type=int)
    parser.add_argument('--stop-after-epoch', type=int)
    args = parser.parse_args()
    limits = (args.limit_train, args.limit_val, args.stop_after_epoch)
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0 or any(
            n is not None and n < 1 for n in limits):
        parser.error('Epochs, batch size and limits must be positive; workers may be zero')
    if not torch.cuda.is_available():
        parser.error('This training entry requires CUDA')
    if args.stop_after_epoch is not None and args.stop_after_epoch > args.epochs:
        parser.error('--stop-after-epoch must not exceed --epochs')

    torch.set_num_threads(1)
    latest = args.out / 'last.pt'
    if args.resume and not latest.is_file():
        parser.error(f'No checkpoint to resume at {latest}')
    if not args.resume and args.out.exists():
        parser.error(f'{args.out} already exists. Use --resume or choose a new path.')
    settings = EXPERIMENTS[args.experiment]
    train_data = BDDDistillDataset(
        args.dataset_root, 'train', SIZE, limit=args.limit_train, label_set='bdd4',
        rare_crop_prob=0.30 if settings.get('rare_crop') else 0,
        rare_crop_classes=RARE_CLASSES,
        train_transform=TrainTransform(settings['augmentation'], SIZE) if 'augmentation' in settings else None,
    )
    if args.limit_train is None and len(train_data) != 7000:
        raise ValueError('Expected all 7,000 labeled training pairs')
    val_data = validation_set(args.dataset_root, args.limit_val)
    train = DataLoader(train_data, batch_size=args.batch_size, num_workers=args.workers,
                       shuffle=True, generator=torch.Generator(), pin_memory=True)
    val = DataLoader(val_data, batch_size=1, num_workers=args.workers, pin_memory=True)
    init_path = args.init.resolve() if args.init is not None else INITIAL
    expected_init_sha = args.init_sha256 if args.init is not None else INITIAL_SHA
    init_digest = expected_init_sha if expected_init_sha is not None else file_digest(init_path)
    config = dict(experiment=args.experiment, settings=settings, dataset=str(args.dataset_root.resolve()),
                  initialization=str(init_path), initial_sha256=init_digest, val_id_sha256=VAL_SHA,
                  train_images=len(train_data), val_images=len(val_data),
                  train_limit=args.limit_train, val_limit=args.limit_val,
                  epochs=args.epochs, seed=args.seed, batch_size=args.batch_size,
                  workers=args.workers, amp=args.amp, backbone_lr=BASE_LRS[0], head_lr=BASE_LRS[1],
                  poly_power=POLY_POWER, weight_decay=WEIGHT_DECAY,
                  rare_crop_probability=train_data.rare_crop_prob,
                  rare_crop_classes=list(RARE_CLASSES) if train_data.rare_crop_prob else [])
    start, history, best = 0, [], None
    if args.resume:
        model, state = load_checkpoint(latest)
        if any(state['run'].get(key) != value for key, value in config.items()):
            parser.error('Resume settings differ from the saved configuration')
        config = state['run']
        start, history, best = state['epoch'], state['history'], state['best']
        publish_epoch(args.out, state)
    else:
        model, state = load_checkpoint(init_path, expected_init_sha)
        weights, counts = HISTORICAL_WEIGHTS, None
        if settings.get('estimate_weights'):
            print('Counting valid BDD4 pixels from training masks...', flush=True)
            weights, counts = label_weights(train_data.pairs)
        config.update(ce_weights=list(weights), class_pixel_counts=counts)
        args.out.mkdir(parents=True, exist_ok=False)
        write_text(args.out / 'run.json', json.dumps(config, indent=2) + '\n')

    spec = dict(state['spec'], epochs=args.epochs, lr=BASE_LRS[1], ce_class_weights=tuple(config['ce_weights']))
    model.cuda()
    weights = torch.tensor(config['ce_weights'], device='cuda', dtype=torch.float32)
    optimizer = torch.optim.AdamW([dict(params=model.backbone.parameters(), lr=BASE_LRS[0]),
                                  dict(params=model.classifier.parameters(), lr=BASE_LRS[1])],
                                  weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp, init_scale=4096)
    if args.resume:
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        print(f'Resuming from epoch {start}; next epoch {start + 1}', flush=True)
    print(f'{args.experiment}: {len(train_data)} train, {len(val_data)} val, '
          f'batch {args.batch_size}, AMP={args.amp}, weights={config["ce_weights"]}', flush=True)

    for epoch in range(start, args.stop_after_epoch or args.epochs):
        started = time.perf_counter()
        metrics = train_epoch(model, train, optimizer, scaler, weights, args, settings, epoch)
        metrics.update(evaluate(model, val, 'cuda', classes=BDD4_CLASSES, detailed=True),
                       epoch=epoch + 1, seconds=round(time.perf_counter() - started, 1))
        history.append(metrics)
        ped = metrics['per_class_iou']['Pedestrian']
        rank = (metrics['mIoU'], ped if ped is not None else -1)
        ped_rank = (rank[1], rank[0])
        save_as = []
        if best is None or rank > best['mIoU']:
            save_as.append('best.pt')
        if best is None or ped_rank > best['pedestrian']:
            save_as.append('best_pedestrian.pt')
        previous = best or {'mIoU': rank, 'pedestrian': ped_rank}
        best = dict(mIoU=max(previous['mIoU'], rank), pedestrian=max(previous['pedestrian'], ped_rank))
        state = dict(model=model.state_dict(), spec=spec, qat=False, metrics=metrics, history=history,
                     epoch=epoch + 1, best=best, run=config, save_as=save_as,
                     optimizer=optimizer.state_dict(), scaler=scaler.state_dict())
        save_atomic(state, latest)
        publish_epoch(args.out, state)
        print(f'epoch {epoch + 1}/{args.epochs} loss={metrics["loss"]:.4f} '
              f'mIoU={metrics["mIoU"]:.3f}% IoU={metrics["per_class_iou"]} '
              f'peak_GPU={metrics["train_peak_vram_mib"]:.0f} MiB, {metrics["seconds"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()

