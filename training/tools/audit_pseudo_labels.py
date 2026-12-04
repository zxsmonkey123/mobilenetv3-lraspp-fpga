"""Read-only audit and controlled benchmark for the existing VLTSeg pilot."""
import argparse
import csv
import fcntl
import json
import math
import random
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import psutil
from PIL import Image
from torch.utils.data import DataLoader
import torch
import yaml

from distill.data import BDD4_CLASSES, BDD4_LUT, CLASSES, file_digest
from tools.generate_pseudo_labels import Images, Teacher, atomic_json, keep_list, write_png

FIELDS = ('other', 'road', 'vehicle', 'pedestrian', 'ignored')
IDS = (0, 1, 2, 3, 255)
COLOR = np.array([[90,90,90], [35,170,65], [45,95,240], [240,65,40], [0,0,0]], dtype=np.uint8)


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_csv(path, rows, header=None):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=header or list(dict.fromkeys(
            key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def rows_at(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def read_png(path, dtype):
    with Image.open(path) as image:
        if image.format != 'PNG':
            raise ValueError(f'Expected PNG, got {image.format}')
        pixels = np.asarray(image).copy()
    if pixels.ndim != 2 or pixels.dtype != dtype:
        raise ValueError(f'Invalid PNG layout: {pixels.shape} {pixels.dtype}')
    return pixels


def within(root, path):
    path = (root/path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Path escapes {root}: {path}')
    return path


def check_row(row, pilot, image_root, threshold, expected_size):
    issues, counts = [], {}
    entry = {k: row.get(k, '') for k in ('image', 'mask', 'confidence')}
    entry.update(image_ok=False, mask_ok=False, confidence_ok=False, pairing_ok=False)
    try:
        source = within(image_root, Path(entry['image']))
        with Image.open(source) as image:
            image.load()
            if image.format != 'JPEG':
                raise ValueError('Expected JPEG')
            width, height = image.size
        entry.update(image_ok=True, width=width, height=height)
        if (width, height) != expected_size:
            issues.append(f'unexpected_image_size:{width}x{height}')
    except (OSError, ValueError, SyntaxError) as error:
        issues.append('image_read:' + str(error))
    arrays = {}
    for field, directory, dtype in (('mask', 'masks', np.uint8),
                                   ('confidence', 'confidence', np.uint16)):
        try:
            p = within(pilot/directory, pilot/entry[field])
            arrays[field] = read_png(p, dtype)
            entry[field+'_ok'] = True
        except (OSError, ValueError, SyntaxError) as error:
            issues.append(field+'_read:'+str(error))
    name = Path(entry['image']).stem + '.png'
    names_ok = all(Path(entry[k]).name == name for k in ('mask','confidence'))
    sizes_ok = len(arrays) == 2 and entry['image_ok'] and all(
        a.shape == (entry['height'], entry['width']) for a in arrays.values())
    entry['pairing_ok'] = names_ok and sizes_ok
    if not names_ok:
        issues.append('filename_mismatch')
    if not sizes_ok:
        issues.append('size_or_missing_pair')
    if 'mask' in arrays:
        mask = arrays['mask']
        hist = np.bincount(mask.ravel(), minlength=256)
        counts.update(dict(zip(FIELDS, (int(hist[k]) for k in IDS))))
        counts.update(pixels=int(mask.size), invalid_pixels=int(hist.sum()-sum(counts.values())))
        counts['ignore_ratio'] = counts['ignored']/max(1, counts['pixels'])
        if not mask.size:
            issues.append('empty_mask')
        if mask.size and counts['ignored'] == mask.size:
            issues.append('all_ignore')
        if counts['invalid_pixels']:
            issues.append('invalid_class_id')
        try:
            if any(int(row[k]) != counts[k] for k in FIELDS):
                issues.append('manifest_histogram_mismatch')
        except (TypeError, ValueError, KeyError):
            issues.append('invalid_manifest_histogram')
    if sizes_ok:
        mask, confidence = arrays['mask'], arrays['confidence']
        ignored = mask == 255
        cut = threshold*65535
        # uint16 rounding leaves a half-code uncertainty around the boundary.
        low, high = confidence < cut-0.5001, confidence > cut+0.5001
        counts.update(ignore_definitely_below=int(np.count_nonzero(ignored & low)),
                      ignore_boundary=int(np.count_nonzero(ignored & ~(low|high))),
                      ignore_unexpected_above=int(np.count_nonzero(ignored & high)),
                      kept_unexpected_below=int(np.count_nonzero(~ignored & low)))
        if counts['ignore_unexpected_above'] or counts['kept_unexpected_below']:
            issues.append('confidence_mask_mismatch')
    return entry, counts, issues


def draw_examples(pilot, out, entries):
    vis = out/'visualizations'
    vis.mkdir(exist_ok=True)
    valid = [r for r in entries if r['pairing_ok'] and not r.get('invalid_pixels', 0)]
    ordered = sorted(valid, key=lambda row: row['ignore_ratio'])
    groups = (('low', ordered[:2]), ('mid', ordered[len(ordered)//2:len(ordered)//2+2]),
              ('high', ordered[-4:]))
    for tag, group in groups:
        for row in group:
            with Image.open(row['image']) as source:
                rgb = np.asarray(source.convert('RGB'))
            mask = read_png(pilot/row['mask'], np.uint8)
            conf = read_png(pilot/row['confidence'], np.uint16)
            gray = (conf//257).astype(np.uint8)
            panel = Image.fromarray(np.concatenate((rgb, COLOR[np.where(mask==255,4,mask)],
                                                     np.repeat(gray[...,None],3,axis=2)), axis=1))
            panel.thumbnail((1536, 720))
            panel.save(vis/f'{tag}_{Path(row["image"]).stem}.png')


def audit(settings, pilot, out):
    from concurrent.futures import ThreadPoolExecutor
    evaluation = load(Path(settings['evaluation']))
    meta = load(pilot/'generation_config.json')
    saved = load(pilot/'class_statistics.json')
    if meta['lut'] != BDD4_LUT[:len(CLASSES)].tolist() or meta['classes'] != list(BDD4_CLASSES):
        raise ValueError('The saved LUT/classes differ from the project')
    if evaluation['checkpoint_sha256'] != meta['config']['checkpoint_sha256']:
        raise ValueError('Validation and production Teacher weights differ')
    if evaluation['pilot_statistics'] != saved:
        raise ValueError('Evaluation was generated for different pilot statistics')
    source_log = Path(settings['generation_log'])
    source_log_info = dict(path=str(source_log), exists=source_log.is_file())
    if source_log.is_file():
        import shutil
        shutil.copyfile(source_log, out/'generation_source.log')
        log_lines = source_log.read_text(encoding='utf-8', errors='replace').splitlines()
        source_log_info.update(last_lines=log_lines[-5:], suspicious_lines=[
            line for line in log_lines if 'no kernel image' in line or 'Traceback' in line])
    failure_log = pilot/'logs/failed.json'
    source_log_info['failed_files'] = load(failure_log) if failure_log.is_file() else None
    threshold = meta['config']['threshold']
    root = (Path(meta['config']['dataset'])/'bdd100k_images_100k/train').resolve()
    rows = rows_at(pilot/'manifest.csv')
    duplicate = {k: Counter(row[k] for row in rows) for k in ('image','mask','confidence')}
    ids = Counter(Path(r['image']).stem for r in rows)
    candidate_manifest = Path(settings['audit_manifest'])
    if file_digest(candidate_manifest) != meta['manifest_sha256']:
        raise ValueError('Audit manifest hash differs from the generator input')
    candidates = [str(Path(r['path']).resolve()) for r in rows_at(candidate_manifest)
                  if r['reasons'] == 'passed']
    random.Random(meta['config']['seed']).shuffle(candidates)
    expected_rows = set(candidates[:meta['limit']])
    actual_rows = {str(Path(r['image']).resolve()) for r in rows}
    disk_paths = {k: {path.relative_to(pilot).as_posix() for path in (pilot/sub).glob('*.png')}
                  for k, sub in [('mask','masks'), ('confidence','confidence')]}
    errors = []
    for key, counts in duplicate.items():
        for path, n in counts.items():
            if n > 1:
                errors.append(dict(path=path, issue=f'duplicate_{key}', detail=n))
    for image_id, n in ids.items():
        if n > 1:
            errors.append(dict(path=image_id, issue='duplicate_image_id', detail=n))
    for image, why in [(p,'missing_expected_image') for p in sorted(expected_rows-actual_rows)] + [
            (p,'unexpected_image') for p in sorted(actual_rows-expected_rows)]:
        errors.append(dict(path=image, issue=why, detail=''))
    for k, present in disk_paths.items():
        for p in sorted(present-duplicate[k].keys()):
            errors.append(dict(path=p, issue='orphan_'+k, detail=''))

    entries, totals = [], Counter()
    image_size = tuple(settings['expected_size'])
    with ThreadPoolExecutor(max_workers=settings['audit_workers']) as pool:
        for i, (entry, counts, issues) in enumerate(pool.map(
                lambda row: check_row(row, pilot, root, threshold, image_size), rows), 1):
            entries.append(entry | counts | {'issues': '|'.join(issues)})
            totals.update({k:v for k,v in counts.items() if k != 'ignore_ratio'})
            errors.extend(dict(path=entry['image'], issue=issue, detail='') for issue in issues)
            if i % 1000 == 0:
                print(f'Audited {i}/{len(rows)}', flush=True)
    write_csv(out/'file_integrity.csv', [
        {k:r.get(k,'') for k in ('image','mask','confidence','image_ok','mask_ok','confidence_ok','issues')}
        for r in entries])
    write_csv(out/'mask_pairing_report.csv', [
        {k:r.get(k,'') for k in ('image','mask','confidence','width','height','pairing_ok','issues')}
        for r in entries])
    write_csv(out/'class_pixel_statistics.csv', [
        {'image':r['image'], 'pixels':r.get('pixels',''), **{k:r.get(k,'') for k in FIELDS},
         **{k+'_ratio':r[k]/max(r['pixels'],1) if k in r else '' for k in FIELDS}}
        for r in entries])
    write_csv(out/'error_files.csv', errors, ['path','issue','detail'])
    counts_match = all(totals[k] == saved['histogram'][k] for k in FIELDS)
    usable = (len(rows)==meta['limit']==len(expected_rows) and not errors and counts_match
              and len(disk_paths['mask'])==len(disk_paths['confidence'])==len(rows)
              and source_log_info['exists'] and not source_log_info.get('suspicious_lines')
              and source_log_info['failed_files'] == {})
    summary = dict(pilot=str(pilot), manifests=len(rows), images_read=sum(e['image_ok'] for e in entries),
                   mask_png=len(disk_paths['mask']), confidence_png=len(disk_paths['confidence']),
                   valid_pairs=sum(e['pairing_ok'] for e in entries), anomalies=len(errors),
                   counts_match_saved=counts_match, generation_log=source_log_info,
                   histogram={k:totals[k] for k in FIELDS},
                   class_ratios={k:totals[k]/max(1,totals['pixels']) for k in FIELDS},
                   complete=usable)
    data_bytes = sum((pilot/path).stat().st_size for group in disk_paths.values() for path in group)
    summary.update(png_bytes=data_bytes, estimated_remaining_png_bytes=math.ceil(data_bytes/max(1,len(rows))*56164))
    atomic_json(out/'audit_summary.json', summary)
    val_cov = {str(row['threshold']): row['overall_coverage'] for row in evaluation['metrics']}
    by_class = {name: [c for c, value in zip(CLASSES, meta['lut'], strict=True) if value == i]
                for i,name in enumerate(BDD4_CLASSES)}
    ignore = dict(class_mapping=by_class, teacher_classes_mapped_to_ignore=[
        c for c,v in zip(CLASSES,meta['lut'],strict=True) if v == 255],
        thresholds=dict.fromkeys(BDD4_CLASSES,threshold), pixels=totals['pixels'],
        final_ignore=totals['ignored'], ignore_ratio=totals['ignored']/max(1,totals['pixels']),
        mapping_ignore=0, mapping_confidence_overlap=0,
        expected_padding_postprocessing_ignore=0,
        paired_ignore_verified_below_threshold=totals['ignore_definitely_below'],
        paired_ignore_near_quantization_boundary=totals['ignore_boundary'],
        paired_ignore_above_threshold=totals['ignore_unexpected_above'],
        kept_below_threshold=totals['kept_unexpected_below'],
        ignore_pixels_without_paired_confidence_check=totals['ignored']-sum(
            totals[k] for k in ('ignore_definitely_below','ignore_boundary','ignore_unexpected_above')),
        validation_coverage=val_cov,
        validation_denominator='valid GT pixels (GT != 255)',
        pilot_denominator='all original image pixels')
    atomic_json(out/'ignore_source_analysis.json', ignore)
    (out/'ignore_source_analysis.md').write_text(
        '# Ignore audit\n\n'
        'The 19 positive Teacher scores are normalized and aggregated by the saved LUT. '
        'No participating Teacher channel maps to 255. The generator applies its one '
        'threshold after the four-class argmax. MMSeg resizes continuous scores to original '
        'geometry before argmax. The generator writes the resulting integer mask directly '
        'and has no mask interpolation or padding-based 255 assignment. Confidence values '
        'within half a uint16 code of the threshold are checked separately.\n\n'
        'The validation evaluator excludes original GT 255 and uses read_pair for historical '
        'geometry exceptions. Pilot coverage divides by all original-image pixels. Compare the '
        '0.80 validation row with this pilot. The 0.60 mIoU row is a separate threshold.\n\n'
        + '\n'.join(f'- {k} = {v}' for k,v in ignore.items())+'\n', encoding='utf-8')
    (out/'audit_summary.md').write_text(
        '# VLTSeg 10K audit\n\n'
        + '\n'.join(f'- {k} = {v}' for k,v in summary.items() if k != 'generation_log')
        + '\n\nSee ignore_source_analysis.md. Benchmark recommendations are recorded after the batch runs.\n',
        encoding='utf-8')
    draw_examples(pilot, out, entries)
    print(f'Audit complete. verified={usable}, anomalies={len(errors)}', flush=True)


class TimedImages(Images):
    def __getitem__(self, index):
        started = time.perf_counter()
        return (*super().__getitem__(index), time.perf_counter()-started)


class Utilization:
    def __init__(self):
        self.done = threading.Event()
        self.cpu, self.gpu = [], []
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        psutil.cpu_percent()
        while not self.done.wait(1):
            self.cpu.append(psutil.cpu_percent())
            try:
                value = subprocess.check_output(['nvidia-smi', '-i', '0',
                    '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'], text=True, timeout=3)
                self.gpu.append(float(value.strip()))
            except (OSError, ValueError, subprocess.SubprocessError):
                continue

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()


def profile(cfg, paths, directory, batch_size, warmup):
    torch.manual_seed(cfg['seed'])
    teacher = Teacher(cfg)
    elapsed_gpu = 0.0
    original = teacher.model.predict

    def timed(*args, **kwargs):
        nonlocal elapsed_gpu
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        result = original(*args, **kwargs)
        end.record()
        end.synchronize()
        elapsed_gpu += start.elapsed_time(end)/1000
        return result

    teacher.model.predict = timed
    for sub in ('masks','confidence'):
        (directory/sub).mkdir()
    options = dict(batch_size=batch_size, num_workers=cfg['workers'], collate_fn=keep_list,
                   multiprocessing_context='spawn' if cfg['workers'] else None)
    warm_paths = paths['warmup'][:batch_size*warmup]
    loader = DataLoader(TimedImages([Path(p) for p in warm_paths+paths['sample']]), **options)
    it = iter(loader)
    for _ in range(warmup):
        batch = next(it)
        if any(item[2] for item in batch):
            raise ValueError(f'Unreadable warm-up image: {batch[0][0]}')
        teacher.predict([row[1] for row in batch])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    elapsed_gpu, decode, save, wait = 0.0, 0.0, 0.0, 0.0
    count = 0
    with Utilization() as util:
        began = time.perf_counter()
        while True:
            tick = time.perf_counter()
            batch = next(it, None)
            if batch is None:
                break
            wait += time.perf_counter()-tick
            decode += sum(r[3] for r in batch)
            if any(r[2] for r in batch):
                raise ValueError('Benchmark decode failed')
            sizes = {(im.shape[1],im.shape[0]) for _,im,_,_ in batch}
            if sizes != {tuple(paths['size'])}:
                raise ValueError(f'Unexpected benchmark input dimensions: {sizes}')
            predicted = teacher.predict([r[1] for r in batch])
            tick = time.perf_counter()
            for (p, _, _, _), (label, probability) in zip(batch, predicted, strict=True):
                mask = np.where(probability >= cfg['threshold'], label, 255).astype(np.uint8)
                write_png(directory/'masks'/f'{p.stem}.png', mask)
                write_png(directory/'confidence'/f'{p.stem}.png',
                          np.rint(probability*65535).astype(np.uint16))
            save += time.perf_counter()-tick
            count += len(batch)
            if count % 100 < len(batch):
                print(f'batch_size={batch_size} {count}/{len(paths["sample"])}', flush=True)
        total = time.perf_counter()-began
    if count != len(paths['sample']):
        raise ValueError('Incomplete benchmark')
    atomic_json(directory/'result.json', dict(
        batch_size=batch_size, status='ok', images=count, seconds=total, average_fps=count/total,
        end_to_end_fps=count/total, gpu_inference_seconds=elapsed_gpu,
        gpu_inference_fps=count/max(elapsed_gpu,1e-6),
        gpu_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        gpu_peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        gpu_util_percent=sum(util.gpu)/len(util.gpu) if util.gpu else None,
        cpu_system_percent=sum(util.cpu)/len(util.cpu) if util.cpu else None,
        decode_worker_seconds=decode, dataloader_wait_seconds=wait, png_save_seconds=save))


def compare(paths, left, right, batch, group):
    classes, overlaps, total, above, confidence_sum, confidence_max = 0, 0, 0, 0, 0, 0
    other_ignored, baseline_ignored = 0, 0
    for file in paths:
        name = Path(file).stem+'.png'
        a,b = (read_png(d/'masks'/name,np.uint8) for d in (left,right))
        both = (a==3)|(b==3)
        classes += int((a==b).sum())
        total += a.size
        overlaps += int(both.sum())
        above += int(((a==3)&(b==3)).sum())
        baseline_ignored += int((a==255).sum())
        other_ignored += int((b==255).sum())
        x,y = (read_png(d/'confidence'/name,np.uint16).astype(np.int32) for d in (left,right))
        diff = np.abs(x-y)
        confidence_sum += int(diff.sum())
        confidence_max = max(confidence_max,int(diff.max()))
    return dict(batch_size=batch, reference=group, mask_agreement=classes/total,
                pedestrian_agreement=above/max(1,overlaps) if overlaps else 1.0,
                confidence_mae=confidence_sum/total/65535, confidence_max=confidence_max/65535,
                baseline_ignore_pixels=baseline_ignored, candidate_ignore_pixels=other_ignored,
                ignore_delta_pixels=other_ignored-baseline_ignored,
                ignore_delta_ratio=(other_ignored-baseline_ignored)/total)


def completed_profile(directory, batch, paths):
    result_path = directory/'result.json'
    log = directory/'run.log'
    if not result_path.is_file() or not log.is_file():
        return None
    result = load(result_path)
    if (result['status'] != 'ok' or result['batch_size'] != batch or
            result['images'] != len(paths['sample']) or
            'no kernel image' in log.read_text(encoding='utf-8', errors='replace')):
        return None
    for path in paths['sample']:
        name = Path(path).stem+'.png'
        if any(not (directory/sub/name).is_file() for sub in ('masks','confidence')):
            return None
    return result


def benchmark(settings, pilot, out, config_file, lock_fd):
    meta = load(pilot/'generation_config.json')
    cfg = meta['config']
    if meta['attention_backend'] != 'mmcv_pytorch_fp32_cuda' or not cfg['amp']:
        raise ValueError('Unexpected saved Teacher execution mode')
    if not (out/'audit_summary.json').is_file():
        raise ValueError('Run the read-only audit first')
    temp = out/'benchmark_outputs'
    temp.mkdir(exist_ok=True)
    entries = [r for r in rows_at(out/'mask_pairing_report.csv')
               if r['pairing_ok']=='True' and not r['issues']]
    image_size = settings['expected_size']
    entries = sorted(r['image'] for r in entries
                     if [int(r['width']),int(r['height'])]==image_size)
    samples = settings['samples']
    batches = list(dict.fromkeys([cfg['batch_size'],*settings['batch_sizes']]))
    warm_size = max(batches)*settings['warmup_batches']
    if len(entries) < samples+warm_size:
        raise ValueError('Insufficient audited images at the fixed resolution')
    chosen = random.Random(settings['sample_seed']).sample(entries,samples+warm_size)
    paths = dict(sample=chosen[:samples],warmup=chosen[samples:],size=image_size)
    sample_file = out/'benchmark_sample.json'
    if sample_file.exists():
        if load(sample_file) != paths:
            raise ValueError('Existing benchmark sample differs; choose a fresh report directory')
    else:
        atomic_json(sample_file,paths)
    run_file = out/'benchmark_settings.json'
    run_settings = dict(settings=settings, teacher=meta)
    if run_file.exists() and load(run_file) != run_settings:
        raise ValueError('Existing benchmark configuration differs; choose a fresh report directory')
    if not run_file.exists():
        atomic_json(run_file,run_settings)
    perf, comparisons = [], []
    baseline = temp/f'batch_{cfg["batch_size"]}'
    for batch in batches:
        directory = temp/f'batch_{batch}'
        cached = completed_profile(directory,batch,paths)
        if cached is not None:
            print(f'Reusing completed batch {batch}', flush=True)
        else:
            if directory.exists():
                archived = directory.with_name(f'{directory.name}.interrupted-{time.time_ns()}')
                directory.rename(archived)
                print(f'Preserved incomplete batch {batch}: {archived}', flush=True)
            directory.mkdir()
            print(f'Starting batch size {batch}', flush=True)
            command = [sys.executable, '-B','-u','-m','tools.audit_pseudo_labels','profile',
                       '--config',str(config_file),'--pilot',str(pilot),'--out',str(out),
                       '--batch-size',str(batch)]
            with (directory/'run.log').open('w') as stream:
                try:
                    result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                            timeout=settings['max_seconds_per_profile'], pass_fds=(lock_fd,))
                    status = 'failed' if result.returncode else 'ok'
                except subprocess.TimeoutExpired:
                    status = 'timeout'
            if status == 'ok' and 'no kernel image' in (directory/'run.log').read_text(encoding='utf-8', errors='replace'):
                status = 'cuda_kernel_error'
            if status != 'ok':
                perf.append(dict(batch_size=batch,status=status,log=str(directory/'run.log')))
                print(f'Batch {batch} {status}. See {directory}/run.log',flush=True)
                continue
            cached = load(directory/'result.json')
        perf.append(cached)
        comparisons.append(compare(paths['sample'],pilot,directory,batch,'original_pilot'))
        if (baseline/'result.json').is_file():
            comparisons.append(compare(paths['sample'],baseline,directory,batch,'rerun_current_batch'))
        print(f'Batch {batch}: {perf[-1]["end_to_end_fps"]:.3f} end-to-end FPS',flush=True)
    write_csv(out/'performance_benchmark.csv',perf)
    write_csv(out/'prediction_consistency.csv', comparisons, [
        'batch_size', 'reference', 'mask_agreement', 'pedestrian_agreement', 'confidence_mae',
        'confidence_max', 'baseline_ignore_pixels', 'candidate_ignore_pixels',
        'ignore_delta_pixels', 'ignore_delta_ratio'])
    real = {r['batch_size']:r for r in comparisons if r['reference']=='original_pilot'}
    rerun = {r['batch_size']:r for r in comparisons if r['reference']=='rerun_current_batch'}
    limits = settings['consistency']

    def passes(row):
        return (row['mask_agreement']>=limits['min_mask_agreement']
                and row['pedestrian_agreement']>=limits['min_pedestrian_agreement']
                and row['confidence_mae']<=limits['max_confidence_mae']
                and abs(row['ignore_delta_ratio'])<=limits['max_ignore_delta_ratio'])

    for row in perf:
        batch = row['batch_size']
        row['consistency_pass'] = batch in real and batch in rerun and passes(real[batch]) and passes(rerun[batch])
    write_csv(out/'batch_size_comparison.csv',perf)
    eligible = [r for r in perf if r['consistency_pass']]
    best = max(eligible,key=lambda r:r['end_to_end_fps']) if eligible else None
    inspection = load(out/'audit_summary.json')
    free = psutil.disk_usage(str(out)).free
    needed = inspection['estimated_remaining_png_bytes']
    answer = dict(recommendation=best, decision_limits=limits, existing_fps=1.22,
                  existing_remaining_hours=56164/1.22/3600, complete_at_1_22_hours=66164/1.22/3600,
                  remaining_disk_estimate_bytes=needed, disk_free_bytes=free,
                  sufficient_disk_for_remaining=free>=needed, audit_passed=inspection['complete'])
    if best:
        fps = best['end_to_end_fps']
        answer.update(remaining_hours=56164/fps/3600, all_at_best_hours=66164/fps/3600,
                      total_including_completed_hours=(8192.202170755714+56164/fps)/3600,
                      remaining_hours_saved=56164*(1/1.22-1/fps)/3600)
    answer['ready_for_remaining'] = bool(best and inspection['complete'] and free>=needed)
    atomic_json(out/'recommended_config.json',answer)
    with (out/'audit_summary.md').open('a',encoding='utf-8') as stream:
        stream.write('\n## Benchmark and remaining generation\n\n' +
                     '\n'.join(f'- {k} = {v}' for k,v in answer.items())+'\n')
    print(json.dumps(answer,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('audit','benchmark','profile'))
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--pilot',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--batch-size',type=int)
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding='utf-8-sig'))
    pilot,out = args.pilot.resolve(),args.out.resolve()
    if out.is_relative_to(pilot):
        parser.error('Output directory must be outside the existing pilot')
    if args.mode=='audit':
        out.mkdir(parents=True,exist_ok=False)
        audit(settings,pilot,out)
    elif args.mode=='benchmark':
        with (out/'.benchmark.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error('This benchmark is still running')
            benchmark(settings,pilot,out,args.config.resolve(),lock.fileno())
    else:
        meta = load(pilot/'generation_config.json')
        paths = load(out/'benchmark_sample.json')
        profile(meta['config'],paths,out/'benchmark_outputs'/f'batch_{args.batch_size}',
                args.batch_size,settings['warmup_batches'])


if __name__ == '__main__':
    main()






