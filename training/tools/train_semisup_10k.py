"""Train the existing BDD4 Student on verified ground truth and VLTSeg masks."""
import argparse
import csv
import fcntl
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from distill.bdd4_finetune import supervised_loss
from distill.data import BDD4_CLASSES, BDD4_LUT, BDDDistillDataset, file_digest, image_tensor
from distill.training import evaluate, save_atomic
from tools.train_bdd4 import SIZE, VAL_SHA, load_checkpoint, validation_set, write_text

BUNDLED_STAGE0 = Path(__file__).resolve().parents[1] / 'checkpoints/stage0_supervised/rare_ped_dice'
ENCODING = 'uint16 PNG, round(probability * 65535); includes ignored pixels'
IDS = (0, 1, 2, 3, 255)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def json_out(path, value):
    write_text(path, json.dumps(value, indent=2, allow_nan=False)+'\n')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def preflight(cfg):
    root, pilot, audit = (Path(cfg[k]).resolve() for k in ('dataset','pilot','data_audit'))
    source_cfg = read_json(Path(cfg['historical_run']))
    meta = read_json(pilot/'generation_config.json')
    inspected = read_json(Path(cfg['pilot_audit']))
    # Match path, pixel totals and generation recipe against the completed pilot.
    saved = read_json(pilot/'class_statistics.json')
    if (not inspected['complete'] or inspected['manifests'] != 10000 or
            Path(inspected['pilot']).resolve() != pilot or inspected['histogram'] != saved['histogram']
            or meta['limit'] != 10000 or saved['images'] != 10000
            or meta['config']['threshold'] != 0.8 or meta['confidence'] != ENCODING
            or meta['config']['checkpoint_sha256'] != cfg['teacher_sha256']
            or meta['classes'] != list(BDD4_CLASSES) or meta['lut'] != BDD4_LUT[:19].tolist()):
        raise ValueError('Pilot provenance, audited statistics or Confidence encoding differs')
    clean_file = audit/'unlabeled_train_clean.csv'
    if file_digest(clean_file) != meta['manifest_sha256']:
        raise ValueError('Audit CSV differs from generation input')
    passed = [Path(r['path']).resolve() for r in read_csv(clean_file) if r['reasons']=='passed']
    if len(set(passed)) != len(passed) or len(passed) != 66164:
        raise ValueError('Expected 66,164 unique passed images')
    random.Random(meta['config']['seed']).shuffle(passed)
    excluded = {Path(row['path']).resolve()
                for name in ('train_near_duplicate','manual_review','validation_test_excluded','exact_duplicates')
                for row in read_csv(audit/(name+'.csv'))}
    blocked_ids = {p.stem.casefold()
                   for base, splits in [('bdd100k_images_10k',('train','val','test')),
                                        ('bdd100k_images_100k',('val','test'))]
                   for split in splits for p in (root/base/split).glob('*.jpg')}
    rows = read_csv(pilot/'manifest.csv')
    images = [Path(row['image']).resolve() for row in rows]
    if len(rows)!=10000 or len({p.stem.casefold() for p in images})!=10000 or set(images)!=set(passed[:10000]):
        raise ValueError('Pilot manifest does not match the seeded audited selection')
    for row, p in zip(rows,images,strict=True):
        if (p.parent != root/'bdd100k_images_100k/train' or not p.is_file()
                or p in excluded or p.stem.casefold() in blocked_ids):
            raise ValueError(f'Leaked, excluded, or missing image: {p}')
        for field, folder in [('mask','masks'),('confidence','confidence')]:
            target = f'{folder}/{p.stem}.png'
            resolved = (pilot/target).resolve()
            if row[field]!=target or resolved.parent!=pilot/folder or not resolved.is_file():
                raise ValueError(f'Invalid {field} path for {p}')
    bundled_stage0 = (Path(cfg['historical_run']).resolve() == BUNDLED_STAGE0/'run.json'
                      and Path(cfg['checkpoint']).resolve() == BUNDLED_STAGE0/'best_pedestrian.pt')
    if (source_cfg['experiment']!='rare_ped_dice' or not source_cfg['settings']['rare_crop']
            or source_cfg['val_id_sha256']!=VAL_SHA
            or (not bundled_stage0 and Path(source_cfg['dataset']).resolve()!=root)):
        raise ValueError('Unexpected supervised provenance')
    model, checkpoint = load_checkpoint(Path(cfg['checkpoint']),cfg['student_sha256'])
    if checkpoint['metrics']['epoch']!=20 or list(checkpoint['spec']['ce_class_weights'])!=source_cfg['ce_weights']:
        raise ValueError('Initial checkpoint does not match historical epoch 20/config')
    gt = BDDDistillDataset(root,'train',SIZE,label_set='bdd4',
        rare_crop_prob=source_cfg['rare_crop_probability'],
        rare_crop_classes=tuple(source_cfg['rare_crop_classes']))
    val = validation_set(root)
    if len(gt)!=7000:
        raise ValueError('Ground-truth train split differs')
    return model, checkpoint, gt, val, Pseudo(pilot,rows), source_cfg, file_digest(pilot/'manifest.csv')


def checked_pixels(mask, confidence):
    if mask.dtype!=np.uint8 or confidence.dtype!=np.uint16 or mask.shape!=confidence.shape or mask.ndim!=2:
        raise ValueError('Expected paired uint8 Mask and uint16 Confidence PNGs')
    if np.any((mask>3)&(mask!=255)):
        raise ValueError('Invalid pseudo class ID')
    # Near the threshold, quantization can make an ignored and kept pixel identical.
    if np.any((mask!=255)&(confidence<52428)) or np.any((mask==255)&(confidence>52428)):
        raise ValueError('Mask and Confidence violate the 0.80 rule')


class Pseudo(Dataset):
    def __init__(self, pilot, rows):
        self.pilot, self.rows = pilot, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row = self.rows[index]
        with Image.open(row['image']) as source, Image.open(self.pilot/row['mask']) as m, Image.open(self.pilot/row['confidence']) as c:
            pic = source.convert('RGB')
            if source.size!=m.size or m.size!=c.size or m.format!='PNG' or c.format!='PNG':
                raise ValueError(f'Invalid pseudo file geometry: {row["image"]}')
            checked_pixels(np.asarray(m),np.asarray(c))
            if torch.rand(()).item()<0.5:
                pic,m,c = [im.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for im in (pic,m,c)]
            mask = np.array(m.resize(SIZE[::-1],Image.Resampling.NEAREST),dtype=np.int64)
            confidence = np.array(c.resize(SIZE[::-1],Image.Resampling.NEAREST),dtype=np.float32)/65535
        return dict(image=image_tensor(pic,SIZE),labels=torch.from_numpy(mask),
                    confidence=torch.from_numpy(confidence))


def pseudo_ce(logits, labels, confidence, weights):
    full = F.interpolate(logits.float(),size=labels.shape[-2:],mode='bilinear',align_corners=False)
    valid = labels!=255
    weighted = confidence * weights[labels.masked_fill(~valid,0)] * valid
    loss = F.cross_entropy(full,labels,ignore_index=255,reduction='none')
    return (loss*weighted).sum()/weighted.sum().clamp_min(1e-12)


def loader(data, indices, batch, workers, seed):
    return DataLoader(data,sampler=indices,batch_size=batch,num_workers=workers,
                      pin_memory=True,generator=torch.Generator().manual_seed(seed))


def optimizer_step(optimizer, scheduler, scaler, finite_gradients, smoke):
    if not finite_gradients and (smoke or not scaler.is_enabled()):
        raise RuntimeError('Non-finite gradient outside recoverable AMP training')
    if not finite_gradients:
        scale = scaler.get_scale()
        scaler.step(optimizer)  # unscale_ recorded overflow, so no parameters are updated.
        scaler.update()
        if scaler.get_scale() >= scale:
            raise RuntimeError('Non-finite gradients were not handled by GradScaler')
        return False
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()
    return True


def train_epoch(model, gt, pseudo, history, cfg, optimizer, scheduler, scaler, epoch, smoke=False,
                pseudo_order=None):
    half = cfg['half_batch']
    seed = cfg['seed']+epoch
    torch.manual_seed(seed)
    rng = random.Random(seed)
    pids = list(range(len(pseudo)))
    rng.shuffle(pids)
    if pseudo_order is not None:
        pids = pseudo_order(pids, epoch, smoke)
    if smoke:
        pids = pids[:half]
    gids = []
    while len(gids)<len(pids):
        gids.extend(rng.sample(range(len(gt)),len(gt)))
    a = loader(gt,gids[:len(pids)],half,cfg['workers']//2,seed)
    b = loader(pseudo,pids,half,cfg['workers']-cfg['workers']//2,seed+1)
    weights = torch.tensor(history['ce_weights'],device='cuda')
    pweights = torch.tensor(cfg.get('pseudo_weights') or history['ce_weights'],device='cuda')
    weight = cfg['lambda_pseudo'][min(epoch,len(cfg['lambda_pseudo'])-1)]
    terms = torch.zeros(6,device='cuda')
    pixels = torch.zeros(4,dtype=torch.int64,device='cuda')
    started = time.perf_counter()
    model.train()
    torch.cuda.reset_peak_memory_stats()
    n_gt,n_pseudo = 0,0
    skipped, consecutive_skips = 0, 0
    first_shape = None
    for step,(g,p) in enumerate(zip(a,b,strict=True)):
        x = torch.cat((g['image'],p['image'])).cuda(non_blocking=True)
        gy,py,pc = [t.cuda(non_blocking=True) for t in (g['labels'],p['labels'],p['confidence'])]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16,enabled=cfg['amp']):
            logits = model(x)
        if logits.shape!=(len(x),4,40,72):
            raise ValueError(f'Unexpected Student output {tuple(logits.shape)}')
        if first_shape is None:
            first_shape = tuple(logits.shape)
        gt_loss,gt_ce,gt_dice,gt_ped = supervised_loss(logits[:len(gy)],gy,weights,history['settings']['dice'],
                                     history['settings']['ped_dice'])
        ploss = pseudo_ce(logits[len(gy):],py,pc,pweights)
        total = gt_loss+weight*ploss
        if not torch.isfinite(total):
            raise RuntimeError('Non-finite loss')
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        maxima = torch.stack([parameter.grad.detach().abs().amax()
                              for parameter in model.parameters() if parameter.grad is not None])
        updated = optimizer_step(optimizer,scheduler,scaler,bool(torch.isfinite(maxima).all()),smoke)
        if updated:
            consecutive_skips = 0
        else:
            skipped += 1
            consecutive_skips += 1
            print(f'AMP overflow at epoch {epoch+1}, step {step+1}; skipped optimizer update, '
                  f'GradScaler reduced to {scaler.get_scale():g}',flush=True)
            if consecutive_skips >= 3:
                raise RuntimeError('Three consecutive AMP overflows after reducing the scale')
        terms += torch.stack((gt_loss.detach(),ploss.detach(),total.detach(),gt_ce.detach(),gt_dice.detach(),gt_ped.detach()))
        pixels += torch.stack([(py==k).sum() for k in range(4)])
        n_gt += len(gy)
        n_pseudo += len(py)
        if step==0 or (step+1)%100==0:
            print(f'epoch {epoch+1} step {step+1}/{len(b)} loss={total.item():.5f} '
                  f'lr={scheduler.get_last_lr()}',flush=True)
    ce,pl,total,gt_ce,gt_dice,gt_ped = (terms/len(b)).tolist()
    by_class = dict(zip(BDD4_CLASSES,pixels.tolist(),strict=True))
    return dict(L_gt=ce,L_pseudo=pl,L_total=total,lambda_pseudo=weight,
                GT_CE=gt_ce,GT_Dice=gt_dice,GT_Pedestrian_Dice=gt_ped,
                valid_pseudo_pixels=sum(by_class.values()),pseudo_pixels_by_class=by_class,
                gt_images=n_gt,pseudo_images=n_pseudo,output_shape=list(first_shape),
                backbone_lr=optimizer.param_groups[0]['lr'],head_lr=optimizer.param_groups[1]['lr'],
                peak_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.perf_counter()-started,
                amp_skipped_steps=skipped)


def delta(metrics, base):
    keys = ('mIoU','pixel_accuracy')
    result = {k:metrics[k]-base[k] for k in keys}
    result.update({k+'_iou':metrics['per_class_iou'][k]-base['per_class_iou'][k] for k in BDD4_CLASSES})
    result.update({k+'_Pedestrian':metrics[k]['Pedestrian']-base[k]['Pedestrian'] for k in ('precision','recall')})
    return result


def qualifies(change,limits):
    return (change['Pedestrian_iou']>=limits['pedestrian_gain_pp']
            and change['mIoU']>=-limits['max_miou_drop_pp']
            and all(change[k+'_iou']>=-limits['max_other_class_drop_pp'] for k in BDD4_CLASSES[:3])
            and change['precision_Pedestrian']>=-limits['max_pedestrian_precision_drop_pp'])


def publish(out,state):
    snap = {k:state[k] for k in ('model','spec','qat','metrics')}
    for name in state['save_as']:
        save_atomic(snap,out/'checkpoints'/name)
    metrics = out/'metrics'
    for row in state['history']:
        json_out(metrics/'confusion_matrices'/f'epoch_{row["epoch"]:02d}.json',row['confusion'])
    table = []
    for row in state['history']:
        flat = {k:v for k,v in row.items() if isinstance(v,(str,int,float))}
        flat.setdefault('amp_skipped_steps',0)
        flat.update({k+'_iou':v for k,v in row['per_class_iou'].items()})
        flat.update({k+'_pseudo_pixels':v for k,v in row['pseudo_pixels_by_class'].items()})
        flat.update(Pedestrian_precision=row['precision']['Pedestrian'], Pedestrian_recall=row['recall']['Pedestrian'])
        flat.update({'delta_'+k:v for k,v in row['delta'].items()})
        table.append(flat)
    with (metrics/'epoch_metrics.tmp').open('w',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in table for k in r)))
        writer.writeheader()
        writer.writerows(table)
    (metrics/'epoch_metrics.tmp').replace(metrics/'epoch_metrics.csv')


def early_stopping(rows, baseline, cfg):
    """Count consecutive epochs without a meaningful gain in either metric."""
    if 'early_stopping' not in cfg:
        return dict(stale_epochs=0, stopped=False)
    rule = cfg['early_stopping']
    min_epochs = rule.get('min_epochs',0)
    if len(rows) <= min_epochs:
        return dict(stale_epochs=0, stopped=False)
    reference = [baseline, *rows[:min_epochs]]
    best_miou = max(row['mIoU'] for row in reference)
    best_ped = max(row['per_class_iou']['Pedestrian'] for row in reference)
    stale = 0
    for row in rows[min_epochs:]:
        miou = row['mIoU']
        ped = row['per_class_iou']['Pedestrian']
        miou_gain = miou - best_miou >= rule['min_delta_pp']
        ped_gain = ped - best_ped >= rule['min_delta_pp']
        if miou_gain:
            best_miou = miou
        if ped_gain:
            best_ped = ped
        stale = 0 if miou_gain or ped_gain else stale + 1
    return dict(stale_epochs=stale, stopped=stale >= rule['patience'])


def snapshot_milestone(out, epoch, cfg):
    if epoch not in cfg.get('milestones', ()):
        return
    source_dir = out/'checkpoints'
    target_dir = source_dir/f'by_epoch_{epoch:02d}'
    target_dir.mkdir(exist_ok=True)
    for name in ('best_miou.pt','best_pedestrian.pt','best_recommended.pt'):
        source = source_dir/name
        if source.is_file():
            target = target_dir/name
            temp = target.with_suffix('.tmp')
            shutil.copy2(source,temp)
            temp.replace(target)


def run(args,cfg,preflight_fn=preflight,sampler_factory=None,validation_fn=None):
    out = args.out.resolve()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    if (cfg['epochs']<1 or cfg['half_batch']<1 or cfg['workers']<0
            or not cfg['lambda_pseudo'] or any(not 0<=x<=1 for x in cfg['lambda_pseudo'])
            or (cfg.get('pseudo_weights') is not None and
                (len(cfg['pseudo_weights'])!=4 or any(not x>0 for x in cfg['pseudo_weights'])))):
        raise ValueError('Invalid semi-supervised configuration')
    model, initial, gt, val, pseudo, historical, digest = preflight_fn(cfg)
    pseudo_order = sampler_factory(cfg,pseudo.rows,digest,out) if sampler_factory else None
    model.cuda()
    print(f'Verified {len(gt):,} GT images, {len(val):,} frozen validation images and {len(pseudo):,} isolated pseudo pairs.',flush=True)
    optimizer = torch.optim.AdamW([
        dict(params=model.backbone.parameters(),lr=historical['backbone_lr']),
        dict(params=model.classifier.parameters(),lr=historical['head_lr'])],
        weight_decay=historical['weight_decay'])
    steps = cfg['epochs']*((len(pseudo)+cfg['half_batch']-1)//cfg['half_batch'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,lambda step: max(0,1-step/steps)**historical['poly_power'])
    scaler = torch.amp.GradScaler('cuda',enabled=cfg['amp'],init_scale=4096)
    record = dict(config=cfg,historical=historical,manifest_sha256=digest,val_sha256=VAL_SHA)
    if args.smoke:
        before = next(model.classifier.parameters()).detach().clone()
        result = train_epoch(model,gt,pseudo,historical,cfg,optimizer,scheduler,scaler,0,True,pseudo_order)
        if torch.equal(before,next(model.classifier.parameters()).detach()):
            raise RuntimeError('Smoke optimizer did not update Student')
        if result['valid_pseudo_pixels']==0:
            raise RuntimeError('Smoke batch has no usable pseudo pixels')
        json_out(out/'smoke.json',dict(ok=True,record=record,optimizer_updated=True,**result))
        print(json.dumps(result,indent=2),flush=True)
        return
    marker = read_json(args.smoke_report)
    if marker['record']!=record or not marker['ok']:
        raise ValueError('Smoke report does not apply to this setup')
    latest = out/'checkpoints/last.pt'
    for rel in ('checkpoints','metrics/confusion_matrices','config','logs'):
        (out/rel).mkdir(parents=True,exist_ok=True)
    setup = out/'config/run.json'
    if setup.exists() and read_json(setup)!=record:
        raise ValueError('Existing output configuration differs')
    if not setup.exists():
        json_out(setup,record)
        write_text(out/'config'/args.config.name,args.config.read_text(encoding='utf-8-sig'))
    val_loader = DataLoader(val,batch_size=1,num_workers=cfg['workers']//2,pin_memory=True)
    baseline_file = out/'metrics/baseline_eval.json'
    if baseline_file.exists():
        baseline = read_json(baseline_file)
    else:
        baseline = evaluate(model,val_loader,'cuda',classes=BDD4_CLASSES,detailed=True)
        baseline['historical_delta'] = delta(baseline,initial['metrics'])
        json_out(baseline_file,baseline)
        print('Baseline differences (percentage points):',baseline['historical_delta'],flush=True)
    if any(abs(value)>cfg['baseline_tolerance_pp'] for value in baseline['historical_delta'].values()):
        raise RuntimeError('Re-evaluated FP32 baseline differs beyond tolerance; inspect baseline_eval.json')
    rows,start = [],0
    if latest.exists():
        saved = torch.load(latest,map_location='cpu',weights_only=True)
        if saved['record']!=record:
            raise ValueError('Checkpoint run configuration differs')
        model.load_state_dict(saved['model'],strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        scaler.load_state_dict(saved['scaler'])
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        random.setstate(saved['python_rng'])
        rows,start = saved['history'],saved['epoch']
        publish(out,saved)
        snapshot_milestone(out,start,cfg)
        if early_stopping(rows,baseline,cfg)['stopped']:
            print(f'Early stop already reached at epoch {start}; proceeding to evaluation.',flush=True)
            return
    spec = initial['spec']
    for epoch in range(start,cfg['epochs']):
        info = train_epoch(model,gt,pseudo,historical,cfg,optimizer,scheduler,scaler,epoch,
                           pseudo_order=pseudo_order)
        score = (validation_fn(model,val_loader,historical) if validation_fn else
                 evaluate(model,val_loader,'cuda',classes=BDD4_CLASSES,detailed=True))
        names = [filename for filename,key in (
            ('best_miou.pt',lambda r:r['mIoU']),
            ('best_pedestrian.pt',lambda r:r['per_class_iou']['Pedestrian']))
            if not rows or key(score)>max(map(key,rows))]
        row = dict(epoch=epoch+1,**info,**score,delta=delta(score,baseline))
        eligible = [r for r in rows if qualifies(r['delta'],cfg['recommendation'])]
        def rank(r):
            return r['per_class_iou']['Pedestrian'],r['mIoU']
        if qualifies(row['delta'],cfg['recommendation']) and (
                not eligible or rank(row)>max(map(rank,eligible))):
            names.append('best_recommended.pt')
        rows.append(row)
        state = dict(model=model.state_dict(),spec=spec,qat=False,metrics=row,record=record,
                     history=rows,epoch=epoch+1,save_as=names,optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),
                     cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                     python_rng=random.getstate())
        save_atomic(state,latest)
        publish(out,state)
        snapshot_milestone(out,epoch+1,cfg)
        print(f'epoch {epoch+1}/{cfg["epochs"]} mIoU={row["mIoU"]:.4f} '
              f'Pedestrian={row["per_class_iou"]["Pedestrian"]:.4f} delta={row["delta"]}',flush=True)
        progress = early_stopping(rows,baseline,cfg)
        if 'early_stopping' in cfg and epoch+1 > cfg['early_stopping'].get('min_epochs',0):
            print(f'Early stopping: {progress["stale_epochs"]}/{cfg["early_stopping"]["patience"]} '
                  'epochs without a meaningful gain',flush=True)
        if progress['stopped']:
            print(f'Early stopping triggered after epoch {epoch+1}.',flush=True)
            break


def main(preflight_fn=preflight,sampler_factory=None,validation_fn=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--smoke-report',type=Path)
    if sampler_factory is not None:
        parser.add_argument('--strategy',choices=('A','B','D'),required=True)
    args = parser.parse_args()
    if not args.smoke and args.smoke_report is None:
        parser.error('Formal training requires a passed --smoke-report')
    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8-sig'))
    if sampler_factory is not None:
        cfg['strategy'] = args.strategy
    out = args.out.resolve()
    protected = [Path(cfg[k]).resolve() for k in ('dataset','pilot','data_audit')]
    protected.append(Path(cfg['checkpoint']).resolve().parents[1])
    if cfg.get('full_labels'):
        protected.append(Path(cfg['full_labels']).resolve())
    if any(out.is_relative_to(path) for path in protected):
        parser.error('Output path overlaps protected data or historical results')
    if args.smoke:
        out.mkdir(parents=True,exist_ok=False)
    else:
        out.mkdir(parents=True,exist_ok=True)
        if any(out.iterdir()) and not ((out/'config/run.json').exists() or
                                      {p.name for p in out.iterdir()} <= {'logs','.lock'}):
            parser.error('Existing output is not a resumable experiment')
    torch.set_num_threads(1)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args,cfg,preflight_fn,sampler_factory,validation_fn)


if __name__=='__main__':
    main()







