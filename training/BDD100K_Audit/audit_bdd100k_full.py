"""Second-pass leakage audit using the existing discovery and pHash functions."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from audit_bdd100k_100k import SPLITS, discover, phash

KEYFRAME = re.compile(r'[0-9a-f]{8}-[0-9a-f]{8}')


def write_csv(path, header, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    cfg = json.loads(parser.parse_args().config.read_text(encoding='utf-8-sig'))
    roots = {'10k': Path(cfg['images10k']), '100k': Path(cfg['images100k'])}
    datasets = {(name, split): discover(root, split, {'.jpg', '.jpeg'})
                for name, root in roots.items() for split in SPLITS}
    for name, expected in [('10k', (7000, 1000, 2000)), ('100k', (70000, 10000, 20000))]:
        actual = tuple(len(datasets[name, split]) for split in SPLITS)
        if actual != expected:
            raise ValueError(f'{name} split counts {actual}, expected {expected}')
    masks = Path(cfg['seg_maps'])
    masks = masks / 'labels' if (masks / 'labels').is_dir() else masks
    labeled = {p.name.lower().removesuffix('_train_id.png') for split in ('train', 'val')
               for p in discover(masks, split, {'.png'}) if p.name.lower().endswith('_train_id.png')}
    train = datasets['100k', 'train']
    queries = [p for p in train if p.stem.lower() not in labeled]
    query_set = set(queries)
    paths = [(p, name, split) for (name, split), files in datasets.items() for p in files]
    ref = {p for split in SPLITS for p in datasets['10k', split]}
    phash_needed = query_set | ref
    cache_file = Path(cfg['cache_file'])
    cache = json.loads(cache_file.read_text()) if cfg['cache'] and cache_file.exists() else {}

    def inspect(row):
        p = row[0]
        digest, visual, error = '', None, ''
        try:
            with p.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if p in phash_needed:
                stat = p.stat()
                stamp = [stat.st_size, stat.st_mtime_ns]
                hit = cache.get(str(p))
                visual = hit[2] if hit and hit[:2] == stamp else phash(p)
        except (OSError, ValueError) as exc:
            error = str(exc)
        return p, digest, visual, error

    out = Path(cfg['output'])
    out.mkdir(parents=True, exist_ok=False)
    sha, hashes, errors = {}, {}, {}
    print(f'SHA256: {len(paths)} files. pHash: {len(phash_needed)} files.', flush=True)
    with ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
        for i, (p, digest, visual, error) in enumerate(pool.map(inspect, paths), 1):
            if digest:
                sha[p] = digest
            if visual is not None:
                hashes[p] = visual
            if error:
                errors[p] = error
            if i % 10000 == 0:
                print(f'Inspected {i}/{len(paths)}', flush=True)
    if ref - hashes.keys():
        raise RuntimeError('Unreadable 10K references; cannot certify the candidate pool')

    grouped = defaultdict(list)
    for p, name, split in paths:
        if p in sha:
            grouped[sha[p]].append((p, name, split))
    exact = defaultdict(set)
    exact_rows = []
    internal_groups = 0
    for digest, members in grouped.items():
        if len(members) == 1:
            continue
        hundred = [(p, split) for p, name, split in members if name == '100k']
        ten = [(p, split) for p, name, split in members if name == '10k']
        if len(hundred) > 1:
            internal_groups += 1
            anchor = hundred[0][0]
            for p, split in hundred:
                exact[p].add('exact_100k_internal')
                peer = hundred[1][0] if p == anchor else anchor
                exact_rows.append(('100k_internal', digest, p, split, peer))
        for p, split in hundred:
            if split == 'train':
                for reference, ref_split in ten:
                    exact[p].add('exact_10k_' + ref_split)
                    exact_rows.append(('10k_' + ref_split, digest, p, split, reference))
    write_csv(out/'exact_duplicates.csv', ('match','sha256','path','split','other_path'), exact_rows)

    cutoff = cfg['phash_threshold']
    near = defaultdict(dict)
    visual_rows = []
    checked = [p for p in queries if p in hashes]
    for split in SPLITS:
        reference = datasets['10k', split]
        values = np.array([hashes[p] for p in reference], dtype=np.uint64)
        for start in range(0, len(checked), 128):
            block = checked[start:start+128]
            query_hash = np.array([hashes[p] for p in block], dtype=np.uint64)
            distances = np.bitwise_count(query_hash[:, None] ^ values)
            for p, row in zip(block, distances):
                i = row.argmin()
                distance = int(row[i])
                if distance <= cutoff:
                    near[p][split] = distance
                    visual_rows.append((p, split, reference[i], distance, distance == 0,
                                        sha[p] == sha[reference[i]]))
        print(f'pHash comparison done: {split}', flush=True)
    write_csv(out/'phash_nearest.csv', ('path','reference_split','reference_path','distance',
                                       'phash_zero','sha256_equal'), visual_rows)

    # These are image-task keyframes. Use the full stem as the clip key.
    # A shared prefix with a different full ID is only a manual-review lead.
    holdout_ids, prefixes = defaultdict(list), defaultdict(list)
    for split in ('val', 'test'):
        for p in datasets['10k', split]:
            key = p.stem.lower()
            if KEYFRAME.fullmatch(key):
                holdout_ids[key].append((split, p))
                prefixes[key.split('-')[0]].append((split, p))
    video, uncertain, video_rows = defaultdict(set), defaultdict(set), []
    for p in train:
        key = p.stem.lower()
        if not KEYFRAME.fullmatch(key):
            uncertain[p].add('unrecognized_image_id')
            continue
        for split, other in holdout_ids.get(key, ()):
            video[p].add('same_clip_key_10k_' + split)
            video_rows.append((p, key, split, other, 'same_full_clip_key'))
        for split, other in prefixes.get(key.split('-')[0], ()):
            if other.stem.lower() != key:
                uncertain[p].add('unverified_prefix_10k_' + split)
                video_rows.append((p, key, split, other, 'unverified_prefix_only'))
    write_csv(out/'video_overlap.csv', ('path','clip_key','reference_split','reference_path','evidence'),
              video_rows)

    csv_header = ('path','reasons','phash_train','phash_val','phash_test')
    lists = defaultdict(list)
    for p in train:
        visual = near.get(p, {})
        holdout = {x for x in exact.get(p, ()) if x in ('exact_10k_val', 'exact_10k_test')}
        holdout |= video.get(p, set()) | {'phash_10k_' + s for s in visual if s != 'train'}
        manual = set(uncertain.get(p, ()))
        if p in errors:
            manual.add('read_error: ' + errors[p])
        if holdout:
            lists['validation_test_excluded'].append((p, '|'.join(sorted(holdout)),
                                                       *(visual.get(s, '') for s in SPLITS)))
        if manual:
            lists['manual_review'].append((p, '|'.join(sorted(manual)),
                                            *(visual.get(s, '') for s in SPLITS)))
        if p not in query_set:
            continue
        if 'train' in visual:
            lists['train_near_duplicate'].append((p, 'phash_10k_train',
                                                  *(visual.get(s, '') for s in SPLITS)))
        if not (holdout or manual or exact.get(p)):
            lists['unlabeled_train_clean'].append((
                p, 'phash_10k_train_review_only' if 'train' in visual else 'passed',
                *(visual.get(s, '') for s in SPLITS)))
    for name in ('train_near_duplicate','validation_test_excluded','manual_review','unlabeled_train_clean'):
        write_csv(out/(name+'.csv'), csv_header, lists[name])
    clean = {r[0] for r in lists['unlabeled_train_clean']}
    summary = dict(
        candidate_images=len(queries), reference_images={s: len(datasets['10k',s]) for s in SPLITS},
        phash_threshold=cutoff, phash={s: sum(s in matches for matches in near.values()) for s in SPLITS},
        phash_zero={s: sum(matches.get(s) == 0 for matches in near.values()) for s in SPLITS},
        phash_multi_split=sum(len(matches)>1 for matches in near.values()),
        sha_candidate_images=sum(p in exact for p in queries),
        sha_train_images=sum(p in exact for p in train),
        sha_train_by_scope={s: sum('exact_'+s in exact.get(p, ()) for p in train)
                            for s in ('10k_train','10k_val','10k_test','100k_internal')},
        sha_100k_internal_groups=internal_groups,
        holdout_candidate_images=sum(r[0] in query_set for r in lists['validation_test_excluded']),
        holdout_by_split={s: sum(any(reason.endswith('_'+s) for reason in r[1].split('|'))
                                  and r[0] in query_set for r in lists['validation_test_excluded'])
                          for s in ('val','test')},
        video_same_full_key_candidates=sum(p in video for p in queries),
        video_same_full_key_100k_train=len(video),
        video_distinct_frames_confirmed=None,
        full_key_coverage={f'{name}_{split}': sum(bool(KEYFRAME.fullmatch(p.stem.lower())) for p in files)
                           for (name,split),files in datasets.items()},
        manual_review_candidates=sum(p in uncertain or p in errors for p in queries),
        error_count=len(errors), clean_candidates=len(clean),
        clean_with_train_phash=sum('train' in near.get(p,{}) for p in clean))
    assert len(clean) + len({p for p in queries if p in exact or p in errors or
                              p in uncertain or p in video or {'val','test'} & near.get(p,{}).keys()}) == len(queries)
    (out/'audit_summary_v2.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    notes = ('Full 8hex-8hex IDs were used as keyframe clip keys. Distinct or adjacent frame identities '
             'require frame or video metadata. Prefix-only hits are unconfirmed and sent to manual review. '
             'SHA256 groups compare file bytes. pHash zero is a visual flag. All members of internal exact '
             'duplicate groups are excluded. Train-only visual matches can remain in the clean list.')
    (out/'audit_summary_v2.md').write_text('# BDD100K leakage audit v2\n\n'+notes+'\n\n'
        + '\n'.join(f'- {k} = {v}' for k,v in summary.items())+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
