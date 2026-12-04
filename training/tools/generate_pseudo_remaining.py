"""Extend the audited VLTSeg pilot without writing to its directory."""
import argparse
import csv
import fcntl
import hashlib
import json
import random
import shutil
import sqlite3
import subprocess
import time
from collections import Counter
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader

from distill.data import BDD4_CLASSES, BDD4_LUT, file_digest
from tools import generate_pseudo_labels as original


COUNTS = ('other','road','vehicle','pedestrian','ignored')
FIELDS = ('image_id','image','mask','confidence','source',*COUNTS)
PATH_FIELDS = FIELDS[:5]
ENCODING = 'uint16 PNG, round(probability * 65535); includes ignored pixels'
OLD, NEW, TOTAL = 10000, 56164, 66164
GIB = 1024**3


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, header, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def generator_matches(expected):
    source = Path(original.__file__).read_bytes()
    return expected in (
        hashlib.sha256(source).hexdigest(),
        hashlib.sha256(source.replace(b'\r\n', b'\n')).hexdigest(),
    )


def read_inventory(cfg):
    pilot = Path(cfg['pilot']).resolve()
    source = Path(cfg['audit_manifest']).resolve()
    cfg_file = Path(cfg['generation_config'])
    settings = original.config(cfg_file)
    meta = load(pilot/'generation_config.json')
    val = load(Path(cfg['evaluation']))
    stats = load(pilot/'class_statistics.json')
    audit = load(Path(cfg['benchmark_report'])/'audit_summary.json')
    checks = load(Path(cfg['benchmark_report'])/'recommended_config.json')
    if (meta['config']!=settings or meta['confidence']!=ENCODING or meta['limit']!=OLD
            or meta['attention_backend']!='mmcv_pytorch_fp32_cuda'
            or meta['lut']!=BDD4_LUT[:19].tolist() or meta['classes']!=list(BDD4_CLASSES)
            or not settings['amp'] or settings['batch_size']!=2 or settings['workers']!=4
            or settings['threshold']!=0.80 or stats['images']!=OLD
            or val['checkpoint_sha256']!=settings['checkpoint_sha256']
            or val['pilot_statistics']!=stats or not audit['complete']
            or Path(audit['pilot']).resolve()!=pilot or audit['histogram']!=stats['histogram']
            or checks['recommendation']['batch_size']!=2 or not checks['recommendation']['consistency_pass']):
        raise ValueError('Pilot, Teacher settings or existing reports do not match')
    if file_digest(source)!=meta['manifest_sha256']:
        raise ValueError('Audited candidate CSV differs from the original pilot input')
    if (not generator_matches(cfg['original_source_sha256']) or
            file_digest(Path(settings['checkpoint']))!=settings['checkpoint_sha256']):
        raise ValueError('Teacher weight or validated generator source SHA-256 differs')
    allowed = (Path(settings['dataset'])/'bdd100k_images_100k/train').resolve()
    passed = [Path(r['path']).resolve() for r in read_csv(source) if r['reasons']=='passed']
    if (len(passed)!=TOTAL or len({p.stem.casefold() for p in passed})!=TOTAL
            or any(p.parent!=allowed or p.suffix.lower()!='.jpg' for p in passed)):
        raise ValueError('Expected 66,164 unique and conflict-free passed train image IDs')
    excluded = {Path(r['path']).resolve() for name in (
        'train_near_duplicate','manual_review','validation_test_excluded','exact_duplicates')
        for r in read_csv(source.with_name(name+'.csv'))}
    if excluded.intersection(passed):
        raise ValueError('Passed images intersect the exclusion lists')
    old = []
    for row in read_csv(pilot/'manifest.csv'):
        path = Path(row['image']).resolve()
        item = dict(image_id=path.stem,image=str(path), source='pilot_10k')
        for field,folder in [('mask','masks'),('confidence','confidence')]:
            expected = f'{folder}/{path.stem}.png'
            absolute = pilot/expected
            if row[field]!=expected or not absolute.is_file() or absolute.is_symlink():
                raise ValueError(f'Invalid pilot pair {path}: {field}')
            item[field] = str(absolute)
        item.update({k:int(row[k]) for k in COUNTS})
        old.append(item)
    old_paths = {Path(r['image']) for r in old}
    random.Random(settings['seed']).shuffle(passed)
    if len(old)!=OLD or len(old_paths)!=OLD or old_paths!=set(passed[:OLD]):
        raise ValueError('Pilot Manifest does not match 10,000 expected unique audited images')
    remaining = [p for p in passed if p not in old_paths]
    if len(remaining)!=NEW:
        raise ValueError(f'Expected 56,164 remaining records, got {len(remaining)}')
    return pilot, settings, old, remaining


def file_snapshot(pilot, cfg):
    files = [p for p in pilot.rglob('*') if p.is_file() and p.name!='.lock']
    files += [Path(cfg[k]) for k in ('evaluation','pilot_log') if Path(cfg[k]).is_file()]
    def digest(path):
        return dict(path=str(path),bytes=path.stat().st_size,sha256=file_digest(path))
    with ThreadPoolExecutor(max_workers=cfg['audit_workers']) as pool:
        return list(pool.map(digest,sorted(files)))


def new_row(p,out):
    return dict(image_id=p.stem,image=str(p),mask=str(out/'masks'/f'{p.stem}.png'),
                confidence=str(out/'confidence'/f'{p.stem}.png'),source='remaining_56164')


def disk_report(stage,out,old_bytes,pending,cfg):
    free=shutil.disk_usage(out).free
    reserve=int(cfg['reserve_gib']*GIB)
    expected=int(np.ceil(old_bytes/OLD*pending))
    report=dict(stage=stage, free_bytes=free, expected_png_bytes=expected,reserve_bytes=reserve,
                shortfall_bytes=max(0,expected+reserve-free),pending_images=pending)
    original.atomic_json(out/'disk_usage_report.json',report)
    if stage!='final' and report['shortfall_bytes']:
        raise RuntimeError(f'Insufficient disk space: {report["shortfall_bytes"]/GIB:.2f} GiB short')
    return report


def compare_snapshot(out,cfg,pilot):
    before = read_csv(out/'old_10k_sha256.csv')
    after = file_snapshot(pilot,cfg)
    current = {r['path']:(r['sha256'],r['bytes']) for r in after}
    previous = {r['path']:(r['sha256'],int(r['bytes'])) for r in before}
    differences = sorted(p for p in current.keys()|previous.keys() if current.get(p)!=previous.get(p))
    report=dict(unchanged=not differences, baseline_files=len(previous), current_files=len(current),
                changed_missing_or_added=differences)
    for sub in ('masks','confidence'):
        report[sub+'_png'] = len(list((pilot/sub).glob('*.png')))
    original.atomic_json(out/'old_10k_integrity_check.json',report)
    return report


def precheck(out,cfg):
    pilot, settings, old, remaining = read_inventory(cfg)
    old_bytes=sum(Path(r[k]).stat().st_size for r in old for k in ('mask','confidence'))
    disk_report('precheck',out,old_bytes,NEW,cfg)
    for sub in ('masks','confidence'):
        if {str(p) for p in (pilot/sub).glob('*.png')} != {r['mask' if sub=='masks' else sub] for r in old}:
            raise ValueError(f'Pilot directory has missing or unexpected PNGs: {sub}')
    candidates = original.Images(remaining)
    def readable(index):
        path,image,error=candidates[index]
        return path, image.shape if image is not None else None,error
    with ThreadPoolExecutor(max_workers=cfg['audit_workers']) as pool:
        for i,(p,shape,error) in enumerate(pool.map(readable,range(NEW)),1):
            if error:
                raise ValueError(f'Unreadable remaining image {p}: {error}')
            if shape != (720,1280,3):
                raise ValueError(f'Unexpected image size {p}: {shape}')
            if i%5000==0:
                print(f'Checked original JPEGs {i}/{NEW}',flush=True)
    snapshot=file_snapshot(pilot,cfg)
    plan=[new_row(p,out) | {'status':'pending'} for p in remaining]
    write_csv(out/'remaining_56164.csv',(*PATH_FIELDS,'status'),plan)
    write_csv(out/'old_10k_sha256.csv',('path','bytes','sha256'),snapshot)
    original.atomic_json(out/'precheck.json',dict(
        passed=TOTAL,old=OLD,remaining=NEW,old_png_bytes=old_bytes,settings=settings,
        plan_sha256=file_digest(out/'remaining_56164.csv'),
        candidate_sha256=file_digest(Path(cfg['audit_manifest'])),
        pilot_manifest_sha256=file_digest(pilot/'manifest.csv'),
        pilot_config_sha256=file_digest(pilot/'generation_config.json'),
        snapshot_sha256=file_digest(out/'old_10k_sha256.csv'),configuration=cfg))
    print(f'Precheck passed: {TOTAL} verified − {OLD} preserved = {NEW} remaining.',flush=True)


def plan_at(out,cfg):
    ready=load(out/'precheck.json')
    pilot=Path(cfg['pilot']).resolve()
    plan=out/'remaining_56164.csv'
    if (cfg!=ready['configuration'] or file_digest(plan)!=ready['plan_sha256']
            or file_digest(Path(cfg['audit_manifest']))!=ready['candidate_sha256']
            or file_digest(pilot/'manifest.csv')!=ready['pilot_manifest_sha256']
            or file_digest(pilot/'generation_config.json')!=ready['pilot_config_sha256']
            or file_digest(out/'old_10k_sha256.csv')!=ready['snapshot_sha256']
            or not generator_matches(cfg['original_source_sha256'])):
        raise ValueError('Prechecked inputs changed; resolve provenance before generation')
    rows=read_csv(plan)
    if len(rows)!=NEW or len({r['image_id'] for r in rows})!=NEW:
        raise ValueError('Invalid remaining plan')
    return rows,ready


def inspect_pair(row, expected_hashes=None):
    with Image.open(row['image']) as image, Image.open(row['mask']) as m, Image.open(row['confidence']) as c:
        if (m.format!='PNG' or c.format!='PNG' or image.size!=m.size or m.size!=c.size):
            raise ValueError('Wrong PNG format or paired dimensions')
        mask,confidence=np.asarray(m).copy(),np.asarray(c).copy()
    if mask.dtype!=np.uint8 or confidence.dtype!=np.uint16 or mask.ndim!=2 or not mask.size:
        raise ValueError('Wrong depth or empty mask')
    hist=np.bincount(mask.ravel(),minlength=256)
    counts=tuple(int(hist[i]) for i in (0,1,2,3,255))
    if sum(counts)!=mask.size or np.any((mask!=255)&(confidence<52428)) or np.any((mask==255)&(confidence>52428)):
        raise ValueError('Illegal class ID or inconsistent mask/confidence threshold')
    hashes=tuple(file_digest(Path(row[k])) for k in ('mask','confidence'))
    if expected_hashes is not None and hashes!=expected_hashes:
        raise ValueError('PNG SHA-256 differs from the commit record')
    return counts,hashes,int(confidence.min()),int(confidence.max())


def save_pair(db,row,result):
    counts,hashes,_,_=result
    db.execute('INSERT OR REPLACE INTO done VALUES (?,?,?,?)',
               (row['image_id'],json.dumps(counts),*hashes))
    db.execute('DELETE FROM errors WHERE id=?',(row['image_id'],))


def exports(db,rows,out):
    done=dict(db.execute('SELECT id, counts FROM done'))
    by_id={r['image_id']:r for r in rows}
    write_csv(out/'manifest_remaining.csv',FIELDS,(
        {k:row[k] for k in PATH_FIELDS} | dict(zip(COUNTS,json.loads(done[row['image_id']]),strict=True))
        for row in rows if row['image_id'] in done))
    write_csv(out/'generation_errors.csv',('image_id','image','error'),(
        dict(image_id=k,image=by_id[k]['image'],error=error)
        for k,error in db.execute('SELECT id,error FROM errors ORDER BY id')))
    return len(done)


def generate(out,cfg):
    rows,ready=plan_at(out,cfg)
    settings=ready['settings']
    for sub in ('masks','confidence','quarantine'):
        if (out/sub).is_symlink():
            raise ValueError(f'Output directory may not be a symlink: {sub}')
        (out/sub).mkdir(exist_ok=True)
    with closing(sqlite3.connect(out/'generation.sqlite')) as db:
        db.executescript('''CREATE TABLE IF NOT EXISTS done
                (id TEXT PRIMARY KEY, counts TEXT, mask_sha TEXT, confidence_sha TEXT);
                CREATE TABLE IF NOT EXISTS errors (id TEXT PRIMARY KEY,error TEXT);
                CREATE TABLE IF NOT EXISTS usage (elapsed REAL, generated INTEGER, recovered INTEGER);''')
        db.execute('PRAGMA journal_mode=WAL')
        prior={k:(a,b) for k,a,b in db.execute('SELECT id,mask_sha,confidence_sha FROM done')}
        if set(prior)-{r['image_id'] for r in rows}:
            raise RuntimeError('Journal has entries outside the prechecked remaining list')
        def verify(row):
            paths=[Path(row[k]) for k in ('mask','confidence')]
            if all(p.is_file() for p in paths):
                try:
                    return inspect_pair(row,prior.get(row['image_id']))
                except (ValueError,OSError,SyntaxError):
                    pass
            return None
        pending=[]
        recovered=0
        disk_report('resume_precheck',out,ready['old_png_bytes'],len(rows)-len(prior),cfg)
        with ThreadPoolExecutor(max_workers=cfg['audit_workers']) as pool:
            for row,result in zip(rows,pool.map(verify,rows),strict=True):
                if result is not None:
                    recovered += row['image_id'] not in prior
                    save_pair(db,row,result)
                else:
                    db.execute('DELETE FROM done WHERE id=?',(row['image_id'],))
                    pending.append(row)
        db.commit()
        if recovered:
            db.execute('INSERT INTO usage VALUES (?,?,?)',(0,0,recovered))
            db.commit()
        initial=exports(db,rows,out)
        disk_report('generate',out,ready['old_png_bytes'],len(pending),cfg)
        print(f'Resume check: {initial}/{NEW} pairs verified. Pending {len(pending)}.',flush=True)
        if not pending:
            return
        teacher=original.Teacher(settings)
        random.seed(settings['seed'])
        torch.manual_seed(settings['seed'])
        loader=DataLoader(original.Images([Path(r['image']) for r in pending]),
                          batch_size=2,num_workers=4,collate_fn=original.keep_list,multiprocessing_context='spawn')
        key={r['image']:r for r in pending}
        start=time.monotonic()
        saved_tick=start
        mask_seconds=confidence_seconds=wait=0.
        generated=previous_batch=reported_generated=0
        reported_at=start
        psutil.cpu_percent()
        it=iter(loader)
        torch.cuda.reset_peak_memory_stats()
        for step in range(len(loader)):
            tick=time.monotonic()
            batch=next(it)
            wait+=time.monotonic()-tick
            good=[]
            for p,image,error in batch:
                row=key[str(p)]
                if not error:
                    good.append((row,image))
                else:
                    db.execute('INSERT OR REPLACE INTO errors VALUES (?,?)',(row['image_id'],error))
            try:
                predictions=teacher.predict([im for _,im in good]) if good else []
            except (RuntimeError,ValueError) as exc:
                for row,_ in good:
                    db.execute('INSERT OR REPLACE INTO errors VALUES (?,?)',(row['image_id'],str(exc)))
                db.commit()
                exports(db,rows,out)
                raise
            for (row,_),(labels,confidence) in zip(good,predictions,strict=True):
                pair_paths=[Path(row[k]) for k in ('mask','confidence')]
                if any(p.exists() for p in pair_paths):
                    salvage=out/'quarantine'/f'{row["image_id"]}-{time.time_ns()}'
                    salvage.mkdir()
                    for p in pair_paths:
                        if p.exists():
                            p.rename(salvage/(p.parent.name+'.png'))
                try:
                    tick=time.monotonic()
                    original.write_png(pair_paths[0],np.where(confidence>=.8,labels,255).astype(np.uint8))
                    mask_seconds+=time.monotonic()-tick
                    tick=time.monotonic()
                    original.write_png(pair_paths[1],np.rint(confidence*65535).astype(np.uint16))
                    confidence_seconds+=time.monotonic()-tick
                    save_pair(db,row,inspect_pair(row))
                    generated+=1
                except (OSError,ValueError,SyntaxError) as exc:
                    db.execute('INSERT OR REPLACE INTO errors VALUES (?,?)',(row['image_id'],str(exc)))
            tick=time.monotonic()
            db.execute('INSERT INTO usage VALUES (?,?,?)',(tick-saved_tick,generated-previous_batch,0))
            previous_batch=generated
            db.commit()
            saved_tick=tick
            if step==0 or (step+1)%250==0 or step+1==len(loader):
                count=exports(db,rows,out)
                disk=disk_report('progress',out,ready['old_png_bytes'],NEW-count,cfg)
                errors=db.execute('SELECT COUNT(*) FROM errors').fetchone()[0]
                try:
                    gpu_sample=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=utilization.gpu,memory.used',
                                                       '--format=csv,noheader,nounits'],text=True,timeout=6).strip()
                    gpu_pct,gpu_mem=[int(v.strip()) for v in gpu_sample.split(',')]
                except (OSError,ValueError,subprocess.SubprocessError):
                    gpu_pct=gpu_mem=None
                now=time.monotonic()
                elapsed=now-start
                runtime, output_count=db.execute('SELECT SUM(elapsed),SUM(generated) FROM usage').fetchone()
                perf=dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),completed=count,remaining=NEW-count,
                          errors=errors,session_fps=generated/max(elapsed,1e-6),
                          interval_fps=(generated-reported_generated)/max(now-reported_at,1e-6),
                          cumulative_fps=output_count/max(runtime,1e-6),
                          eta_seconds=(NEW-count)/max(generated/max(elapsed,1e-6),1e-6),
                          gpu_util_percent=gpu_pct,gpu_memory_mib=gpu_mem,
                          peak_gib=torch.cuda.max_memory_allocated()/GIB,cpu_system_percent=psutil.cpu_percent(),
                          loader_wait_seconds=wait,mask_save_seconds=mask_seconds,
                          confidence_save_seconds=confidence_seconds,free_bytes=disk['free_bytes'])
                f=out/'generation_performance.csv'
                fresh=not f.exists()
                with f.open('a',newline='',encoding='utf-8') as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(perf))
                    if fresh:
                        writer.writeheader()
                    writer.writerow(perf)
                print(json.dumps(perf),flush=True)
                reported_at,reported_generated=now,generated
        if exports(db,rows,out)!=NEW:
            raise RuntimeError('Some pairs are incomplete. Rerun generate to retry.')


def audit(out,cfg):
    rows,ready=plan_at(out,cfg)
    pilot,_,old,_=read_inventory(cfg)
    old_check=compare_snapshot(out,cfg,pilot)
    if not (out/'generation.sqlite').is_file():
        raise ValueError('Generation journal is missing')
    with closing(sqlite3.connect(out/'generation.sqlite')) as db:
        prior={k:(json.loads(h),a,b) for k,h,a,b in db.execute(
            'SELECT id,counts,mask_sha,confidence_sha FROM done')}
        elapsed, generated, recovered=db.execute('SELECT COALESCE(SUM(elapsed),0),'
             'COALESCE(SUM(generated),0),COALESCE(SUM(recovered),0) FROM usage').fetchone()
    def inspect(row):
        try:
            if row['source']=='remaining_56164' and row['image_id'] not in prior:
                raise ValueError('No committed pair')
            record=prior.get(row['image_id'])
            counts,hashes,low,high=inspect_pair(row,tuple(record[1:]) if record else None)
            expected=record[0] if record else [row[k] for k in COUNTS]
            if list(counts)!=expected:
                raise ValueError('Pixel counts differ from the committed manifest')
            return dict(**{k:row[k] for k in PATH_FIELDS},**dict(zip(COUNTS,counts,strict=True)),valid=True,
                        all_255=sum(counts)==counts[-1],confidence_min=low,confidence_max=high,
                        mask_sha256=hashes[0],confidence_sha256=hashes[1],error='')
        except (ValueError,OSError,SyntaxError) as exc:
            return dict(**{k:row[k] for k in PATH_FIELDS},valid=False,error=str(exc))
    with ThreadPoolExecutor(max_workers=cfg['audit_workers']) as pool:
        inspected=[]
        for i,r in enumerate(pool.map(inspect,old+rows),1):
            inspected.append(r)
            if i%5000==0:
                print(f'Final audit {i}/{TOTAL}',flush=True)
    fields=(*FIELDS,'valid','all_255','confidence_min','confidence_max','mask_sha256','confidence_sha256','error')
    write_csv(out/'file_integrity_report.csv',fields,inspected)
    invalid=[r for r in inspected if not r['valid']]
    extras=sorted(str(p) for k,folder in [('mask','masks'),('confidence','confidence')]
                  for p in set((out/folder).glob('*.png'))-{Path(row[k]) for row in rows})
    extras+=sorted(set(prior)-{r['image_id'] for r in rows})
    good=[r for r in inspected if r['valid']]
    new_ok=sum(r['source']=='remaining_56164' for r in good)
    hist=Counter()
    for r in good:
        hist.update({k:r[k] for k in COUNTS})
    total=sum(hist.values())
    stats=dict(pixels=total,histogram=dict(hist),ignore_ratio=hist['ignored']/max(total,1),
               class_ratios={k:hist[k]/max(total,1) for k in COUNTS})
    original.atomic_json(out/'class_statistics_full.json',stats)
    storage=sum(Path(r[k]).stat().st_size for r in good for k in ('mask','confidence'))
    final_disk=disk_report('final',out,ready['old_png_bytes'],NEW-new_ok,cfg)
    complete=len(good)==TOTAL and not extras and old_check['unchanged']
    repeated_pairs=Counter((r['mask_sha256'],r['confidence_sha256']) for r in good)
    summary=dict(complete=complete,expected=TOTAL,valid=len(good),new_generated_success=new_ok,
                 masks_png=old_check['masks_png']+len(list((out/'masks').glob('*.png'))),
                 confidence_png=old_check['confidence_png']+len(list((out/'confidence').glob('*.png'))),
                 identical_output_pair_groups=sum(n>1 for n in repeated_pairs.values()),
                 old_skipped=OLD,failed_images=len(invalid),integrity_anomalies=len(invalid)+len(extras)+
                 len(old_check['changed_missing_or_added']),orphan_png=extras,all_255=sum(r['all_255'] for r in good),
                 preserved_10k=old_check['unchanged'],generation_seconds=elapsed,measured_generated=generated,
                 recovered_without_rewrite=recovered,average_fps=generated/max(elapsed,1e-6),
                 all_output_png_bytes=storage,disk=final_disk,class_statistics=stats)
    if complete:
        write_csv(out/'manifest_full_66164.csv',FIELDS,({k:r[k] for k in FIELDS} for r in good))
    original.atomic_json(out/'generation_summary.json',summary)
    (out/'generation_summary.md').write_text('# VLTSeg remaining generation\n\n'+
        '\n'.join(f'- {k} = {v}' for k,v in summary.items())+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)
    if not complete:
        raise RuntimeError('Audit found anomalies. Existing files were left untouched.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('precheck','generate','audit'))
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    cfg=yaml.safe_load(args.config.read_text(encoding='utf-8-sig'))
    out=args.out.resolve()
    protected=(Path(cfg['pilot']).resolve().parent,Path(cfg['audit_manifest']).resolve().parent)
    root=Path(original.config(Path(cfg['generation_config']))['dataset']).resolve()
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in (*protected,root)):
        p.error('Output overlaps protected pilot or data')
    if args.mode=='precheck':
        out.mkdir(parents=True,exist_ok=False)
    elif not out.is_dir():
        p.error('Run precheck first')
    torch.set_num_threads(1)
    with (out/'.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('A process already holds the output lock')
        {'precheck':precheck,'generate':generate,'audit':audit}[args.mode](out,cfg)


if __name__=='__main__':
    main()






