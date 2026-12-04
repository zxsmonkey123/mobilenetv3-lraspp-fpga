"""Evaluate threshold coverage and four-class segmentation on labeled BDD validation."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from distill.data import BDD4_CLASSES, BDD4_LUT, paired_images, read_pair, file_digest
from tools.generate_pseudo_labels import Teacher, atomic_json, config, keep_list

COLORS = np.array([[90,90,90],[40,170,80],[45,95,240],[245,70,45],[0,0,0]], dtype=np.uint8)


class Validation(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image, mask = read_pair(self.pairs[index])
        return index, np.asarray(image)[:, :, ::-1].copy(), BDD4_LUT[np.asarray(mask)]


def picture(path, image, truth, prediction):
    height, width = truth.shape
    panels = [image[:, :, ::-1], COLORS[np.where(truth == 255, 4, truth)],
              COLORS[np.where(prediction == 255, 4, prediction)]]
    strip = Image.fromarray(np.concatenate(panels, axis=1))
    strip.thumbnail((1536, max(1, height)), Image.Resampling.LANCZOS)
    strip.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cfg = config(args.config)
    import json
    stats = json.loads((args.pilot/'class_statistics.json').read_text())
    meta = json.loads((args.pilot/'generation_config.json').read_text())
    if stats['images'] != 10000 or meta['config'] != cfg:
        raise ValueError('Expected 10,000 completed pilot records generated with the same configuration')
    pairs = paired_images(Path(cfg['dataset']), 'val')
    import hashlib
    digest = hashlib.sha256('\n'.join(p.stem.casefold() for p,_ in pairs).encode()).hexdigest()
    if len(pairs) != 1000 or digest != 'cb76efd3f5144727b622dad7dfee63a13071c8eb75fd9b953479bf2a8fd3a6ef':
        raise ValueError('Validation split differs from the audited 1,000 images')
    thresholds = sorted(set(map(float, cfg['evaluation_thresholds'])) | {float(cfg['threshold'])})
    if any(not 0 <= t <= 1 for t in thresholds):
        raise ValueError('Invalid evaluation threshold')
    args.out.mkdir(parents=True, exist_ok=False)
    vis = args.out/'visualizations'
    vis.mkdir()
    teacher = Teacher(cfg)
    loader = DataLoader(Validation(pairs), batch_size=cfg['batch_size'], num_workers=cfg['workers'],
                        collate_fn=keep_list, multiprocessing_context='spawn' if cfg['workers'] else None)
    confusion = np.zeros((len(thresholds), 4, 5), dtype=np.int64)
    for batch in loader:
        outputs = teacher.predict([item[1] for item in batch])
        for (i, image, truth), (label, conf) in zip(batch, outputs, strict=True):
            valid = truth != 255
            for j, t in enumerate(thresholds):
                prediction = np.where(conf[valid] >= t, label[valid], 4)
                confusion[j] += np.bincount(truth[valid]*5 + prediction, minlength=20).reshape(4, 5)
            if i % 50 == 0:
                picture(vis/f'val_{pairs[i][0].stem}.png', image, truth,
                        np.where(conf >= cfg['threshold'], label, 255))
            if (i+1) % 50 == 0:
                print(f'Validation {i+1}/{len(pairs)}', flush=True)
    with (args.pilot/'manifest.csv').open(newline='', encoding='utf-8') as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            if i >= 12:
                break
            with Image.open(row['image']) as source, Image.open(args.pilot/row['mask']) as mask:
                image = np.asarray(source.convert('RGB'))
                panel = Image.fromarray(np.concatenate((image, COLORS[np.where(np.asarray(mask)==255,4,np.asarray(mask))]), axis=1))
                panel.thumbnail((1280, 720))
                panel.save(vis/f'pilot_{Path(row["image"]).stem}.png')
    rows = []
    for threshold, matrix in zip(thresholds, confusion):
        for k, category in enumerate(BDD4_CLASSES):
            tp, predicted, truth = int(matrix[k,k]), int(matrix[:,k].sum()), int(matrix[k].sum())
            rows.append(dict(threshold=threshold, category=category,
                             precision=tp/max(1,predicted), recall=tp/max(1,truth),
                             iou=tp/max(1,truth+predicted-tp),
                             coverage=1-int(matrix[k,4])/max(1,truth),
                             overall_coverage=1-int(matrix[:,4].sum())/max(1,int(matrix.sum()))))
    atomic_json(args.out/'evaluation.json', dict(metrics=rows, thresholds=thresholds,
                validation_sha256=digest, checkpoint_sha256=cfg['checkpoint_sha256'],
                pilot_statistics=stats, confusion=confusion.tolist()))
    with (args.out/'evaluation.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
