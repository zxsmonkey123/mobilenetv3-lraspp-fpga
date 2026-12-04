"""Re-evaluate completed BDD4 candidates and write a comparison report."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from distill.data import BDD4_CLASSES, DATASET_ROOT, read_pair
from distill.training import evaluate
from tools.train_bdd4 import INITIAL, INITIAL_SHA, ORIGINAL, ORIGINAL_SHA, load_checkpoint, validation_set

PALETTE = np.array([[84, 89, 97], [58, 145, 91], [60, 113, 214],
                    [228, 97, 57], [0, 0, 0]], dtype=np.uint8)


def color_mask(mask):
    return PALETTE[np.where(mask == 255, 4, mask)]


def plot_results(root, profiles, dataset, model, metrics):
    vis = root / 'visualizations'
    vis.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
    for profile in profiles:
        rows = [json.loads(line) for line in (root / profile / 'metrics.jsonl').read_text().splitlines()]
        for ax, key in zip(axes, ('loss', 'mIoU')):
            ax.plot([row['epoch'] for row in rows], [row[key] for row in rows], label=profile)
    for ax, label in zip(axes, ('Training loss', 'Validation mIoU (%)')):
        ax.set(xlabel='Epoch', ylabel=label)
        ax.legend(fontsize=8)
    fig.savefig(vis / 'curves.png', dpi=150)
    plt.close(fig)

    matrix = np.array(metrics['confusion'])
    normalized = 100 * matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6, 5), layout='constrained')
    chart = ax.imshow(normalized, cmap='Blues', vmin=0, vmax=100)
    for row in range(4):
        for col in range(4):
            value = normalized[row, col]
            ax.text(col, row, f'{value:.1f}%', ha='center', va='center',
                    color='white' if value > 50 else 'black')
    ax.set(xticks=range(4), yticks=range(4), xticklabels=BDD4_CLASSES, yticklabels=BDD4_CLASSES,
           xlabel='Prediction', ylabel='Ground truth')
    fig.colorbar(chart, ax=ax, label='Share of true class (%)')
    fig.savefig(vis / 'confusion.png', dpi=150)
    plt.close(fig)

    ids = np.linspace(0, len(dataset) - 1, num=min(5, len(dataset)), dtype=int)
    fig, axes = plt.subplots(len(ids), 3, squeeze=False, figsize=(11, 2.3 * len(ids)),
                             layout='constrained')
    with torch.inference_mode():
        model.eval()
        for row, index in zip(axes, ids):
            image, _ = read_pair(dataset.pairs[index])
            sample = dataset[index]
            x = sample['image'][None].cuda()
            labels = sample['labels'].numpy()
            logits = F.interpolate(model(x).float(), size=x.shape[-2:], mode='bilinear',
                                   align_corners=False)
            prediction = F.interpolate(logits.argmax(1, keepdim=True).float(),
                                       size=labels.shape, mode='nearest')[0, 0].long().cpu().numpy()
            prediction[labels == 255] = 255
            for ax, frame in zip(row, (image, color_mask(labels), color_mask(prediction))):
                ax.imshow(frame)
                ax.axis('off')
            row[0].set_title(dataset.pairs[index][0].stem, fontsize=8)
    axes[0, 1].set_title('Ground truth')
    axes[0, 2].set_title('Prediction')
    fig.savefig(vis / 'segmentation.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--limit-val', type=int, help='Smoke test only')
    args = parser.parse_args()
    if args.limit_val is not None and args.limit_val < 1:
        parser.error('--limit-val must be positive')
    torch.set_num_threads(1)
    root = args.run.resolve()
    profiles = list(dict.fromkeys((root / 'profiles.txt').read_text().splitlines()))
    data = validation_set(DATASET_ROOT, args.limit_val)
    loader = DataLoader(data, batch_size=1, num_workers=4, pin_memory=True)
    items = [('original', ORIGINAL, ORIGINAL_SHA), ('weighted', INITIAL, INITIAL_SHA)]
    seen = set()
    for profile in profiles:
        for filename in ('best.pt', 'best_pedestrian.pt'):
            path = root / profile / filename
            _, state = load_checkpoint(path)
            key = (profile, state['metrics']['epoch'])
            if key not in seen:
                seen.add(key)
                items.append((profile, path, None))
    results = []
    for profile, path, digest in items:
        model, state = load_checkpoint(path, digest)
        metrics = evaluate(model.cuda(), loader, 'cuda', classes=BDD4_CLASSES, detailed=True)
        metrics.update(profile=profile, checkpoint=str(path), epoch=state['metrics']['epoch'])
        results.append(metrics)
        print(f'{profile} {path.name}: mIoU={metrics["mIoU"]:.3f}% '
              f'IoU={metrics["per_class_iou"]}', flush=True)
    weighted = results[1]
    def rank(row):
        ped = row['per_class_iou']['Pedestrian']
        return ped if ped is not None else -1, row['mIoU']
    qualifying = [row for row in results[2:]
                  if rank(row)[0] > rank(weighted)[0] and row['mIoU'] >= weighted['mIoU']]
    candidate = max(qualifying or results[2:], key=rank)
    recommended = candidate if qualifying else weighted
    metrics_dir = root / 'metrics'
    metrics_dir.mkdir(exist_ok=True)
    checkpoints = root / 'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    best_path = Path(candidate['checkpoint'])
    shutil.copy2(best_path, checkpoints / 'best.pt')
    shutil.copy2(best_path.with_name('last.pt'), checkpoints / 'last.pt')
    fields = ['profile', 'epoch', 'mIoU', 'delta_mIoU', 'pixel_accuracy',
              *BDD4_CLASSES, 'delta_Pedestrian', 'pedestrian_precision',
              'pedestrian_recall', 'checkpoint']
    with (metrics_dir / 'comparison.tsv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        for row in results:
            writer.writerow({key: row[key] for key in ('profile', 'epoch', 'mIoU',
                                                       'pixel_accuracy', 'checkpoint')} |
                            row['per_class_iou'] |
                            dict(delta_mIoU=row['mIoU'] - weighted['mIoU'],
                                 delta_Pedestrian=rank(row)[0] - rank(weighted)[0],
                                 pedestrian_precision=row['precision']['Pedestrian'],
                                 pedestrian_recall=row['recall']['Pedestrian']))
    (metrics_dir / 'comparison.json').write_text(
        json.dumps(dict(validation_images=len(data), candidate=str(best_path),
                        recommended=recommended['checkpoint'], results=results), indent=2) + '\n',
        encoding='utf-8')
    model, _ = load_checkpoint(best_path)
    plot_results(root, profiles, data, model.cuda(), candidate)
    print(f'Recommended checkpoint: {recommended["checkpoint"]}', flush=True)


if __name__ == '__main__':
    main()

