"""Run either distillation stage or a matching supervised baseline."""

import argparse
import json
import runpy
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.ao.nn.intrinsic.qat import freeze_bn_stats
from torch.ao.quantization import disable_observer, enable_observer
from torch.utils.data import DataLoader

from distill.data import (BDDDistillDataset, CLASSES, DATASET_ROOT, LABEL_SETS,
                          RARE_CROP_CLASSES, file_digest)
from distill.models import build_model, load_model_weights
from distill.quantization import prepare_student
from distill.training import KDSelection, evaluate, save_atomic, training_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dataset-root', type=Path, default=DATASET_ROOT)
    parser.add_argument('--soft-cache', type=Path)
    parser.add_argument('--teacher', type=Path,
                        help='Run a frozen teacher on the same augmented inputs as the student')
    parser.add_argument('--supervised', action='store_true')
    parser.add_argument('--init', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--qat', action='store_true')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--limit-train', type=int)
    parser.add_argument('--limit-val', type=int)
    parser.add_argument('--pseudo-dir', type=Path,
                        help='Use 100K pseudo masks for supervised pretraining')
    parser.add_argument('--rare-crop-prob', type=float,
                        help='Override the config probability of a class-centered crop')
    parser.add_argument('--kd-weight', type=float,
                        help='Override the config KD weight; 0 disables the KD term')
    parser.add_argument('--kd-selection', choices=('all', 'selective'),
                        help="'all' keeps the original full-grid KD; 'selective' filters grids")
    parser.add_argument('--kd-min-confidence', type=float)
    parser.add_argument('--kd-min-purity', type=float)
    parser.add_argument('--kd-require-agreement', action=argparse.BooleanOptionalAction,
                        help='Selective KD only: require teacher == grid majority class')
    parser.add_argument('--kd-student-wrong', action=argparse.BooleanOptionalAction,
                        help='Selective KD only: require the student to predict the grid wrong')
    args = parser.parse_args()
    spec = runpy.run_path(str(args.config))['spec']
    label_set = spec.get('label_set', 'bdd19')
    if label_set not in LABEL_SETS:
        parser.error(f'Unknown label set: {label_set}')
    if label_set == 'bdd4' and (spec['model'] not in (
            'fastscnn_narrow', 'fastscnn_narrow_deep', 'fastscnn_narrow_deep12',
            'fastscnn_narrow_deep8', 'mobilenetv3_small_lraspp', 'micronet_m2_mraspp',
            'micronet_m2_narrow_deep')
            or not (args.supervised or args.teacher)):
        parser.error('The four-class label set requires a supported model and --supervised or --teacher')
    classes = LABEL_SETS[label_set]
    rare_crop_prob = (args.rare_crop_prob if args.rare_crop_prob is not None
                      else spec.get('rare_crop_prob', 0.0))
    rare_crop_classes = spec.get('rare_crop_classes', RARE_CROP_CLASSES)
    model_size = tuple(spec['size'])
    if min(model_size) < 192 or any(n % 32 for n in model_size):
        parser.error('Input dimensions must be at least 192 and divisible by 32')
    epochs = args.epochs if args.epochs is not None else (10 if args.qat else spec['epochs'])
    if any(n is not None and n < 1
           for n in (epochs, args.batch_size, args.limit_train, args.limit_val)):
        parser.error('Epochs, batch size and limits must be positive')
    if args.qat and (spec['model'] != 'fastscnn_narrow' or not (args.init or args.resume)):
        parser.error('QAT requires a Fast-SCNN FP checkpoint via --init or a QAT --resume')
    if args.resume and args.init:
        parser.error('Choose either --init or --resume')
    if args.teacher and (args.supervised or args.soft_cache or args.qat):
        parser.error('--teacher requires FP distillation without --supervised or --soft-cache')
    if args.supervised and args.soft_cache:
        parser.error('Choose either --supervised or --soft-cache')
    if args.supervised and args.kd_selection == 'selective':
        parser.error('Selective KD requires teacher probabilities')
    if not 0 <= rare_crop_prob <= 1:
        parser.error('--rare-crop-prob must be in [0, 1]')
    if rare_crop_prob and (not args.supervised or args.qat):
        parser.error('--rare-crop-prob requires supervised FP training')
    if args.pseudo_dir is not None and (not args.supervised or args.qat or rare_crop_prob):
        parser.error('--pseudo-dir requires full-image supervised FP training')
    kd_weight = args.kd_weight if args.kd_weight is not None else float(spec.get('kd_weight', 0.25))
    if not kd_weight >= 0:
        parser.error('--kd-weight must be non-negative')
    selection = None
    kd_info = dict(mode='none')
    if not args.supervised:
        def pick(value, key, default):
            return value if value is not None else spec.get(key, default)
        try:
            selection = KDSelection(
                mode=pick(args.kd_selection, 'kd_selection', 'all'),
                min_confidence=pick(args.kd_min_confidence, 'kd_min_confidence', 0.60),
                min_purity=pick(args.kd_min_purity, 'kd_min_purity', 0.75),
                require_agreement=pick(args.kd_require_agreement,
                                       'kd_require_agreement', True),
                student_wrong=pick(args.kd_student_wrong, 'kd_student_wrong', False),
            )
        except ValueError as error:
            parser.error(str(error))
        kd_info = selection.as_dict()
    else:
        kd_weight = 0.0
    device = torch.device(args.device)
    ce_weights = None
    if 'ce_class_weights' in spec:
        ce_weights = torch.tensor(spec['ce_class_weights'], dtype=torch.float32)
        if (ce_weights.shape != (len(classes),) or not torch.isfinite(ce_weights).all()
                or not (ce_weights > 0).all()):
            parser.error('CE requires one finite positive weight per class in label order')
        print(f'CE class weights={dict(zip(classes, ce_weights.tolist()))}', flush=True)
        ce_weights = ce_weights.to(device)
    amp = args.amp and device.type == 'cuda' and not args.qat
    cache = None if (args.supervised or args.teacher) else (args.soft_cache or Path(spec['cache']))
    teacher = None
    teacher_info = None
    if args.teacher:
        checkpoint = torch.load(args.teacher, map_location='cpu', weights_only=True)
        teacher_spec = checkpoint['spec']
        if (checkpoint.get('qat') or teacher_spec.get('label_set', 'bdd19') != label_set
                or tuple(teacher_spec['size']) != model_size):
            parser.error('Online teacher must have the same input size and label set, with FP weights')
        teacher = build_model(teacher_spec)
        teacher.load_state_dict(checkpoint['model'], strict=True)
        teacher.requires_grad_(False).eval().to(device)
        teacher_info = dict(path=str(args.teacher.resolve()), sha256=file_digest(args.teacher),
                            epoch=checkpoint.get('metrics', {}).get('epoch'))
        print(f'Online teacher: {teacher_info}', flush=True)
    latest = args.out / 'last.pt'
    if args.resume:
        if not latest.is_file():
            parser.error(f'No checkpoint to resume at {latest}.')
    else:
        try:
            args.out.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error(f'{args.out} already exists. Choose a new output directory or use --resume.')
    run = dict(spec=spec, qat=args.qat, epochs=epochs, cache=str(cache),
               dataset_root=str(args.dataset_root.resolve()), seed=args.seed,
               batch_size=args.batch_size, limit_train=args.limit_train,
               limit_val=args.limit_val, amp=amp, kd_weight=kd_weight, kd=kd_info)
    if teacher_info is not None:
        run['teacher'] = teacher_info
    if label_set == 'bdd4':
        run['classes'] = list(classes)
    if rare_crop_prob:
        run['rare_crop_prob'] = rare_crop_prob
        print('Indexing rare crop classes in the training masks...', flush=True)
    if args.pseudo_dir is not None:
        run['pseudo_dir'] = str(args.pseudo_dir.resolve())
        run['pseudo_manifest_sha256'] = file_digest(args.pseudo_dir / 'manifest.json')
    train = BDDDistillDataset(args.dataset_root, 'train', model_size, cache, args.limit_train,
                              rare_crop_prob=rare_crop_prob, rare_crop_classes=rare_crop_classes,
                              pseudo_dir=args.pseudo_dir, label_set=label_set)
    if rare_crop_prob:
        crop_counts = {name: len(train.rare_crops.get(CLASSES.index(name), ()))
                       for name in rare_crop_classes}
        print(f'Rare crop probability={rare_crop_prob}, candidate images={crop_counts}', flush=True)
    val = BDDDistillDataset(args.dataset_root, 'val', model_size, limit=args.limit_val,
                            label_set=label_set)
    cache_settings = (json.loads((Path(cache) / 'settings.json').read_text(encoding='utf-8'))
                      if cache is not None else None)
    generator = torch.Generator()
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                              generator=generator, num_workers=args.workers)
    val_loader = DataLoader(val, batch_size=1, num_workers=args.workers)

    torch.manual_seed(args.seed)
    model = build_model(spec)
    if args.init:
        init = load_model_weights(model, args.init, allow_dsnet_aux=spec['model'] == 'dsnet_head64')
        if args.qat and init.get('spec', {}).get('size') != spec['size']:
            parser.error('QAT initialization must use the same student input size')
    if args.qat:
        model = prepare_student(model, spec)
    model.to(device)
    lr = spec['lr'] * (0.1 if args.qat else 1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    start, best = 0, float('-inf')
    if args.resume:
        state = torch.load(latest, map_location='cpu', weights_only=True)
        if state['run'] != run:
            parser.error('Resume settings differ. Use the original settings or start a new run.')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        start, best = state['epoch'], state['best']
    record = dict(run=run, config=str(args.config.resolve()),
                  output=str(args.out.resolve()), cache_settings=cache_settings,
                  cache_resolved=str(Path(cache).resolve()) if cache is not None else None,
                  device=str(device), parameters=sum(p.numel() for p in model.parameters()),
                  started=datetime.now(timezone.utc).isoformat(timespec='seconds'))
    if args.init and (ce_weights is not None or teacher is not None):
        record['initialization'] = dict(path=str(args.init.resolve()),
                                        sha256=file_digest(args.init),
                                        epoch=init.get('metrics', {}).get('epoch'))
    if not args.resume or not (args.out / 'run.json').exists():
        (args.out / 'run.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')

    print(f"{spec['model']} {model_size} train={len(train)} val={len(val)} "
          f"parameters={record['parameters']:,} qat={args.qat} seed={args.seed}", flush=True)
    print(f"cache={cache} kd_weight={kd_weight} kd={kd_info}", flush=True)
    for epoch in range(start, epochs):
        started = time.perf_counter()
        torch.manual_seed(args.seed + epoch)
        generator.manual_seed(args.seed + epoch)
        freeze = args.qat and epoch >= max(1, epochs * 2 // 3)
        if args.qat:
            model.apply(disable_observer if freeze else enable_observer)
        totals = torch.zeros(3, device=device)
        grid_counts = torch.zeros(3, device=device)
        if rare_crop_prob:
            crops_by_class = torch.zeros(len(CLASSES) + 1, dtype=torch.long)
        for step, batch in enumerate(train_loader):
            if rare_crop_prob:
                crops_by_class += torch.bincount(batch['rare_crop_class'] + 1,
                                                 minlength=len(crops_by_class))
            model.train(batch['image'].shape[0] > 1)
            if freeze:
                model.apply(freeze_bn_stats)
            progress = (epoch * len(train_loader) + step) / (epochs * len(train_loader))
            optimizer.param_groups[0]['lr'] = lr * (1 - progress) ** 0.9
            x, labels = batch['image'].to(device), batch['labels'].to(device)
            soft = batch['prob'].to(device) if 'prob' in batch else None
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                logits = model(x)
            if teacher is not None:
                with torch.no_grad():
                    teacher_logits = teacher(x).float()
                    if teacher_logits.shape != logits.shape:
                        raise ValueError('Online teacher and student must share their logit grid')
                    soft = teacher_logits.softmax(dim=1)
            loss, ce, kd, stats = training_loss(logits, labels, soft, kd_weight, selection,
                                               ce_weights=ce_weights)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at epoch {epoch + 1}, step {step + 1}')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            totals += torch.stack((loss.detach(), ce.detach(), kd.detach()))
            grid_counts += torch.stack((stats['selected'], stats['valid'],
                                        stats['total']))
            done = step + 1
            if done == 1 or done % 50 == 0 or done == len(train_loader):
                print(f'train batch {done}/{len(train_loader)} '
                      f'({100 * done / len(train_loader):.1f}%)', flush=True)

        if args.qat:
            model.apply(disable_observer)
        metrics = evaluate(model, val_loader, device, progress=True, classes=classes)
        loss, ce, kd = (totals / len(train_loader)).tolist()
        selected, valid, total = grid_counts.tolist()
        coverage = selected / valid if valid else 0.0
        metrics.update(epoch=epoch + 1, loss=loss, ce=ce, kd=kd,
                       kd_mode=kd_info['mode'], kd_weight=kd_weight,
                       kd_selected_grids=int(selected), kd_valid_grids=int(valid),
                       kd_total_grids=int(total), kd_coverage=round(coverage, 6),
                       lr=optimizer.param_groups[0]['lr'],
                       seconds=round(time.perf_counter() - started, 1))
        if rare_crop_prob:
            full_images, *class_counts = crops_by_class.tolist()
            rare_crop_samples = sum(class_counts)
            metrics.update(rare_crop_samples=rare_crop_samples,
                           rare_crop_fraction=round(rare_crop_samples / (full_images + rare_crop_samples), 6),
                           rare_crop_by_class={name: class_counts[CLASSES.index(name)]
                                               for name in rare_crop_classes})
        improved = metrics['mIoU'] > best
        best = max(best, metrics['mIoU'])
        state = dict(model=model.state_dict(), spec=spec, qat=args.qat,
                     metrics=metrics)
        if improved:
            save_atomic(state, args.out / 'best.pt')
        state.update(epoch=epoch + 1, best=best, run=run,
                     optimizer=optimizer.state_dict(), scaler=scaler.state_dict())
        save_atomic(state, latest)
        with (args.out / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(metrics) + '\n')
        print(f"epoch={epoch + 1}/{epochs} CE={ce:.4f} KD={kd:.4f} "
              f"mIoU={metrics['mIoU']:.2f}% {metrics['seconds']:.1f}s "
              f"kd_grids={int(selected)}/{int(valid)} ({coverage:.2%})", flush=True)


if __name__ == '__main__':
    main()
