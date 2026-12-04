"""Build and record deterministic pseudo-label orders for the pedestrian trial."""
import csv
import json
import random
from collections import Counter
from pathlib import Path

from distill.data import file_digest


GROUPS = ('A_no_pedestrian', 'B_tiny', 'C_small', 'D_medium', 'E_large')
POPULATION = dict(zip(GROUPS, (45441, 1139, 4075, 5670, 9839), strict=True))
EXTRA = dict(zip(GROUPS[2:4], (1449, 2016), strict=True))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def read_audit(cfg, rows, manifest_digest):
    audit = Path(cfg['sampling_audit'])
    for name, expected in cfg['sampling_audit_sha256'].items():
        if file_digest(audit/name) != expected:
            raise ValueError(f'Pedestrian audit SHA-256 differs: {name}')
    summary = json.loads((audit/'pedestrian_distribution_summary.json').read_text(encoding='utf-8'))
    if (summary['manifest_sha256'] != manifest_digest
            or summary['checkpoint_sha256'] != cfg['student_sha256']):
        raise ValueError('Pedestrian audit refers to a different manifest or checkpoint')

    images = read_csv(audit/'pedestrian_distribution.csv')
    by_id = {row['image_id']: row for row in images}
    if len(by_id) != len(images) or len(rows) != len(images):
        raise ValueError('Pedestrian audit has missing or duplicate images')
    index = {}
    for i, row in enumerate(rows):
        key = row['image_id']
        item = by_id[key]
        if any(item[field] != row[field] for field in ('image', 'mask', 'confidence', 'source')):
            raise ValueError(f'Pedestrian audit path mismatch for {key}')
        index[key] = i
    groups = [by_id[row['image_id']]['group'] for row in rows]
    if Counter(groups) != POPULATION:
        raise ValueError('Pedestrian audit groups differ from the approved counts')

    largest = {}
    for region in read_csv(audit/'pedestrian_size_statistics.csv'):
        if region['source'] == 'gt_7k':
            continue
        key = region['image_id']
        # Resolve equal areas by the original connected component index.
        candidate = (int(region['area_pixels']), -int(region['region_id']), float(region['confidence_median']))
        if key not in largest or candidate > largest[key]:
            largest[key] = candidate
    cutoff = summary['confidence_low_cutoff_pixel_p10']
    eligible = {index[key] for key, region in largest.items() if region[2] >= cutoff}
    if any(sum(groups[i] == group for i in eligible) < extra for group, extra in EXTRA.items()):
        raise ValueError('Insufficient eligible pseudo images for strategy D')
    return groups, eligible


def epoch_order(base, groups, eligible, strategy, seed, epoch):
    if strategy == 'A':
        return base
    pools = {group: [] for group in GROUPS}
    for i, group in enumerate(groups):
        pools[group].append(i)

    negative = pools[GROUPS[0]]
    random.Random(seed).shuffle(negative)
    keep = len(negative) - sum(EXTRA.values())
    start = epoch * keep % len(negative)
    chosen = (negative + negative)[start:start + keep]
    for group in GROUPS[1:]:
        chosen.extend(pools[group])
    for group, count in EXTRA.items():
        pool = pools[group]
        if strategy == 'D':
            pool = [i for i in pool if i in eligible]
        random.Random(seed + epoch).shuffle(pool)
        chosen.extend(pool[:count])
    random.Random(seed + epoch).shuffle(chosen)
    return chosen


def write_epoch(out, epoch, chosen, rows, groups):
    folder = out/'sampling'
    folder.mkdir(exist_ok=True)
    counts = Counter(chosen)
    total_groups = Counter(groups[i] for i in chosen)
    path = folder/f'epoch_{epoch+1:02d}.csv'
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('draw', 'image_id', 'group', 'draws_this_epoch'))
        writer.writerows((draw, rows[i]['image_id'], groups[i], counts[i])
                         for draw, i in enumerate(chosen, 1))
        writer.writerows(('', row['image_id'], groups[i], 0)
                         for i, row in enumerate(rows) if i not in counts)
    temporary.replace(path)
    print(f'Sampling epoch {epoch+1}: draws={len(chosen)}, unique={len(counts)}, '
          f'max_per_image={max(counts.values())}, groups={dict(total_groups)}', flush=True)


def build(cfg, rows, manifest_digest, out):
    groups, eligible = read_audit(cfg, rows, manifest_digest)

    def order(base, epoch, smoke):
        chosen = epoch_order(base, groups, eligible, cfg['strategy'], cfg['seed'], epoch)
        if not smoke:
            write_epoch(out, epoch, chosen, rows, groups)
        return chosen

    return order
