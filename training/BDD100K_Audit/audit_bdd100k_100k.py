"""Audit image IDs and compare perceptual hashes on the dataset host."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SPLITS = ('train', 'val', 'test')
AXIS = np.arange(32)
DCT = np.cos(np.pi / 32 * np.arange(8)[:, None] * (AXIS + 0.5))


def discover(root, split, suffixes):
    folder = root / split
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    return sorted(p for p in folder.rglob('*') if p.suffix.lower() in suffixes and p.is_file())


def phash(path):
    with Image.open(path) as image:
        pixels = np.asarray(ImageOps.exif_transpose(image).convert('L').resize(
            (32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    coefficients = (DCT @ pixels @ DCT.T).flatten()[1:]
    return int.from_bytes(np.packbits(coefficients > np.median(coefficients)).tobytes(), 'big')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    cfg = json.loads(parser.parse_args().config.read_text(encoding='utf-8-sig'))
    cutoff, workers = cfg['phash_threshold'], cfg['workers']
    if not 0 <= cutoff <= 63 or workers < 1:
        raise ValueError('Invalid pHash threshold or worker count')
    images10k, images100k, masks = (Path(cfg[k]) for k in ('images10k', 'images100k', 'seg_maps'))
    masks = masks / 'labels' if (masks / 'labels').is_dir() else masks
    out = Path(cfg['output'])
    out.mkdir(exist_ok=False, parents=True)
    ext = {'.jpg', '.jpeg'}
    mask_index, reference, counts10k = defaultdict(set), [], {}
    for split in ('train', 'val'):
        for path in discover(masks, split, {'.png'}):
            if path.name.lower().endswith('_train_id.png'):
                mask_index[path.stem.lower().removesuffix('_train_id')].add(split)
    for split in SPLITS:
        paths = discover(images10k, split, ext)
        matched = [p for p in paths if p.stem.lower() in mask_index]
        reference.extend((p, split) for p in matched)
        counts10k[split] = {'images': len(paths), 'with_mask': len(matched)}
    if not reference:
        raise ValueError('No labeled 10K reference images')
    query, counts, ids = [], {}, Counter()
    with (out / 'images.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(('split', 'path', 'image_id', 'mask_splits'))
        for split in SPLITS:
            paths = discover(images100k, split, ext)
            if not paths:
                raise ValueError(f'No images in 100K {split}')
            matched = 0
            for path in paths:
                image_id = path.stem.lower()
                ids[image_id] += 1
                labels = mask_index.get(image_id, ())
                matched += bool(labels)
                writer.writerow((split, path, image_id, '|'.join(sorted(labels))))
                if split == 'train' and not labels:
                    query.append(path)
            counts[split] = dict(images=len(paths), with_mask=matched, without_mask=len(paths)-matched)

    cache_path = Path(cfg.get('cache_file', 'phash-cache-v1.json'))
    cache = json.loads(cache_path.read_text()) if cfg['cache'] and cache_path.is_file() else {}
    smoke = cfg.get("smoke_samples")
    if smoke:
        rng = np.random.default_rng(0)
        query = [query[i] for i in rng.choice(len(query), min(smoke, len(query)), replace=False)]
        subset = []
        for split in ("train", "val"):
            group = [(p, s) for p, s in reference if s == split]
            subset.extend(group[i] for i in rng.choice(len(group), min(smoke, len(group)), replace=False))
        reference = subset
    paths = list(dict.fromkeys([p for p, _ in reference] + query))
    def hash_entry(path):
        info = path.stat()
        key = str(path)
        stamp = [info.st_size, info.st_mtime_ns]
        item = cache.get(key)
        try:
            return key, stamp + [item[2] if item and item[:2] == stamp else phash(path)], ''
        except (OSError, ValueError) as error:
            return key, None, str(error)

    hashes, errors = {}, {}
    print(f'Hashing {len(paths)} images with {workers} workers', flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (key, item, error) in enumerate(pool.map(hash_entry, paths), 1):
            if item:
                hashes[key] = item
            else:
                errors[key] = error
            if i % 5000 == 0:
                print(f'Hashed {i}/{len(paths)}', flush=True)
    if cfg['cache']:
        temp = cache_path.with_name(cache_path.name + '.' + Path.cwd().name + '.tmp')
        temp.write_text(json.dumps(hashes), encoding='utf-8')
        temp.replace(cache_path)
    reference = [(p, split) for p, split in reference if str(p) in hashes]
    if not reference:
        raise ValueError('No readable labeled reference images')
    ref_hashes = np.array([hashes[str(p)][2] for p, _ in reference], dtype=np.uint64)
    train_ref = np.flatnonzero([s == 'train' for _, s in reference])
    val_ref = np.flatnonzero([s == 'val' for _, s in reference])
    near = Counter()
    with (out / 'phash_nearest.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(('image', 'reference', 'reference_split', 'distance'))
        readable = [p for p in query if str(p) in hashes]
        for start in range(0, len(readable), 128):
            block = readable[start:start+128]
            values = np.array([hashes[str(p)][2] for p in block], dtype=np.uint64)
            distances = np.bitwise_count(values[:, None] ^ ref_hashes)
            for idx, path in enumerate(block):
                for split in ('train', 'val'):
                    indices = train_ref if split == 'train' else val_ref
                    if not len(indices):
                        continue
                    selected = indices[distances[idx, indices].argmin()]
                    distance = int(distances[idx, selected])
                    if distance <= cutoff:
                        near[split] += 1
                        writer.writerow((path, reference[selected][0], split, distance))
    summary = dict(images100k=counts, images10k=counts10k, smoke_samples=smoke,
                   phash_reference_images=len(reference),
                   duplicate_100k_ids=sum(n > 1 for n in ids.values()),
                   phash_threshold=cutoff, phash_query_images=len(query),
                   phash_flags={s: near[s] for s in ('train', 'val')}, decode_errors=errors)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    rows = ['# BDD100K audit', '', '| Split | Images | With mask | Without mask |',
            '| --- | ---: | ---: | ---: |']
    rows += [f"| {s} | {r['images']} | {r['with_mask']} | {r['without_mask']} |" for s, r in counts.items()]
    if smoke:
        rows += ["", "Smoke run: pHash results are sampled. Image and mask counts are complete."]
    rows += ['', f'Unmatched 100K train images checked for pHash: {len(query)}.',
             f'Nearest-match flags at distance <= {cutoff}: train {near["train"]}, val {near["val"]}.',
             f'Decode errors: {len(errors)}. Flags are candidates for review.']
    (out / 'report.md').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    print('\n'.join(rows), flush=True)


if __name__ == '__main__':
    main()

