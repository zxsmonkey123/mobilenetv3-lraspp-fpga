"""Stage 2 preflight for the full, audited 66K VLTSeg manifest."""


from collections import Counter
from pathlib import Path

from tools import train_semisup_10k as engine
from tools.train_bdd4 import load_checkpoint
from distill.data import BDD4_CLASSES, file_digest

PLAN = 66164
BUNDLED_STAGE1 = Path(__file__).resolve().parents[1] / 'checkpoints/stage1_semisup_10k'
BUNDLED_STAGE1_SHA = 'bcad2e6c806325e728627c06b426bb0dbe97d73dd87f300694fba55df650f333'


def preflight(cfg):
    stage1 = Path(cfg['stage1_run']).resolve()
    bundled = stage1 == BUNDLED_STAGE1
    historical = engine.read_json(stage1/'config/run.json')
    previous = dict(historical['config'])
    if bundled:
        if (Path(cfg['checkpoint']).resolve() != BUNDLED_STAGE1/'best_recommended.pt'
                or cfg['student_sha256'] != BUNDLED_STAGE1_SHA):
            raise ValueError('The bundled Stage 1 receipt requires its pinned checkpoint')
        for key in ('dataset', 'pilot', 'data_audit', 'pilot_audit', 'historical_run'):
            previous[key] = cfg[key]
        previous['checkpoint'] = str(engine.BUNDLED_STAGE0/'best_pedestrian.pt')
    changed = {key for key,value in previous.items() if cfg.get(key)!=value}
    expected_changes = {'checkpoint','student_sha256'}
    if 'early_stopping' in cfg:
        expected_changes.add('epochs')
        rule = cfg['early_stopping']
        if (cfg['epochs']!=30 or rule['patience']!=5 or rule.get('min_epochs')!=20
                or rule['min_delta_pp']<=0):
            raise ValueError('Expected a 30-epoch cap, 20 mandatory epochs and patience 5')
    if changed != expected_changes:
        raise ValueError(f'Unexpected deviations from the 10K recipe: {sorted(changed)}')

    # Reuse the original verification of supervised data, held-out splits and pilot.
    _,_,gt,val,old,history,_ = engine.preflight(previous)
    if history != historical['historical']:
        raise ValueError('Historical supervised recipe changed')
    model, checkpoint = load_checkpoint(Path(cfg['checkpoint']), cfg['student_sha256'])
    if checkpoint['metrics']['epoch'] != 20:
        raise ValueError('Stage 2 requires the Stage 1 epoch 20 checkpoint')
    if not bundled:
        comparison = engine.read_json(stage1/'metrics/comparison.json')
        if comparison['recommendation'] != 'best_recommended.pt':
            raise ValueError('Stage 1 evaluation did not recommend a checkpoint')
        best = comparison['candidates']['best_recommended.pt']
        if best['epoch'] != 20 or any(abs(x)>0.02 for x in
                engine.delta(best['metrics'], checkpoint['metrics']).values()):
            raise ValueError('Stage 1 checkpoint and final evaluation differ')

    full = Path(cfg['full_labels']).resolve()
    pilot = Path(cfg['pilot']).resolve()
    summary = engine.read_json(full/'generation_summary.json')
    preserved = engine.read_json(full/'old_10k_integrity_check.json')
    plan = engine.read_json(full/'precheck.json')
    old_cfg = engine.read_json(pilot/'generation_config.json')
    last_log = (full.parent/'logs/final_audit.log').read_text(encoding='utf-8').strip().splitlines()[-1]
    if (not summary['complete'] or summary['valid']!=PLAN or summary['masks_png']!=PLAN
            or summary['confidence_png']!=PLAN or summary['integrity_anomalies']
            or summary['all_255'] or not preserved['unchanged'] or last_log!='AUDIT_EXIT=0'
            or plan['settings']!=old_cfg['config']
            or plan['candidate_sha256']!=old_cfg['manifest_sha256']
            or file_digest(pilot/'manifest.csv')!=plan['pilot_manifest_sha256']
            or file_digest(pilot/'generation_config.json')!=plan['pilot_config_sha256']):
        raise ValueError('Final audit or pinned generation provenance failed')

    manifest = full/'manifest_full_66164.csv'
    rows = engine.read_csv(manifest)
    integrity = {r['image_id']:r for r in engine.read_csv(full/'file_integrity_report.csv')}
    clean = Path(cfg['data_audit'])/'unlabeled_train_clean.csv'
    if file_digest(clean)!=plan['candidate_sha256']:
        raise ValueError('Audited clean manifest changed')
    allowed = {r['path'] for r in engine.read_csv(clean) if r['reasons']=='passed'}
    seen_paths = {r['image'] for r in rows}
    ids = {r['image_id'].casefold() for r in rows}
    counts = Counter(r['source'] for r in rows)
    if (len(rows)!=PLAN or len(ids)!=PLAN or len(integrity)!=PLAN or len(seen_paths)!=PLAN
            or seen_paths!=allowed or counts!={'pilot_10k':10000,'remaining_56164':56164}
            or {r['image'] for r in rows if r['source']=='pilot_10k'}!={r['image'] for r in old.rows}):
        raise ValueError('Unexpected source coverage, duplicate or missing row')
    dataset = Path(cfg['dataset']).resolve()
    train = (dataset/'bdd100k_images_100k/train').resolve()
    held_out = {p.stem.casefold()
                for base,splits in [('bdd100k_images_10k',('train','val','test')),
                                    ('bdd100k_images_100k',('val','test'))]
                for split in splits for p in (dataset/base/split).glob('*.jpg')}
    if ids & held_out:
        raise ValueError('Held-out or real-training IDs found in the full pseudo manifest')

    for row in rows:
        image = Path(row['image'])
        base = pilot if row['source']=='pilot_10k' else full
        checked = integrity[row['image_id']]
        if image.parent!=train or image.stem!=row['image_id'] or not image.is_file() or checked['valid']!='True':
            raise ValueError(f'Invalid audited image {image}')
        for key in ('image','mask','confidence','source'):
            if row[key]!=checked[key]:
                raise ValueError(f'File mapping differs from audit: {image}')
        for key,sub in [('mask','masks'),('confidence','confidence')]:
            path = base/sub/f'{image.stem}.png'
            if row[key]!=str(path) or path.resolve()!=path or not path.is_file():
                raise ValueError(f'Missing or unexpected audited PNG {path}')
    pseudo = engine.Pseudo(full,rows)  # Absolute manifest paths retain their two source roots.
    for index in (0,10000,PLAN-1):
        sample = pseudo[index]
        if sample['confidence'].shape!=engine.SIZE:
            raise ValueError('Unexpected decoded confidence dimensions')
    print(f'Preflight: real={len(gt)}, validation={len(val)}, old_pseudo=10000, new_pseudo=56164, '
          'usable=66164, duplicates=0, missing=0, ignore=255, '
          f'classes={list(BDD4_CLASSES)}, confidence=uint16/65535',flush=True)
    return model,checkpoint,gt,val,pseudo,history,file_digest(manifest)


def report(out):
    from tools import evaluate_semisup
    import sys
    original_argv=sys.argv
    try:
        sys.argv=[sys.argv[0],'--out',str(out)]
        evaluate_semisup.main()
    finally:
        sys.argv=original_argv
    record=engine.read_json(out/'config/run.json')
    cfg=record['config']
    result=engine.read_json(out/'metrics/comparison.json')
    if not 1 <= result['completed_epochs'] <= cfg['epochs']:
        raise ValueError('Unexpected completed epoch count')
    folder=out/'report'
    folder.mkdir(exist_ok=True)
    train_cfg=record['historical']
    final=out/'REPORT.md'
    epochs=engine.read_csv(out/'metrics/epoch_metrics.csv')
    skipped=sum(int(r['amp_skipped_steps']) for r in epochs)
    elapsed=sum(float(r['seconds']) for r in epochs)
    peak=max(float(r['peak_gib']) for r in epochs)
    lines=[final.read_text(encoding='utf-8'),'',
           '## Provenance and 10K vs 66K configuration','',
           f'- Student initialization {cfg["checkpoint"]}',
           f'- Student SHA-256 {cfg["student_sha256"]}',
           '- Strict MobileNetV3-Small + LR-ASPP load, 513,304 parameters, 4×40×72 output.',
           f'- Audited 66,164 pairs from {cfg["full_labels"]}/manifest_full_66164.csv',
           f'- Full manifest SHA-256 {record["manifest_sha256"]}',
           f'- Frozen validation SHA-256 {record["val_sha256"]}',
           '- AdamW, AMP, GT and pseudo losses, sampling and validation reuse the 10K recipe.',
           f'- 625 → 4,136 optimizer attempts per epoch. Poly spans {cfg["epochs"]*4136:,} attempted batches.',
           f'- Backbone LR {train_cfg["backbone_lr"]}, head LR {train_cfg["head_lr"]}, '
           f'weight decay {train_cfg["weight_decay"]}, Poly power {train_cfg["poly_power"]}.',
           f'- Class weights {train_cfg["ce_weights"]}, pseudo ramp {cfg["lambda_pseudo"]}.','',
           '## Training summary','',
           f'- {len(epochs)} epochs, {elapsed/3600:.2f} hours of training steps, '
           f'{skipped} AMP skips, peak allocated VRAM {peak:.2f} GiB.',
           '- Per-epoch losses, learning rates, metrics and confusion matrices are in metrics/.',
           '- GPU utilization samples and the full training log are in logs/.','',
           '## Deployment candidate','',
           ('The selected FP32 checkpoint qualifies for subsequent INT8 and board evaluation.'
            if result['recommendation'] else 'No 66K checkpoint met the inherited selection rule. Retain the 10K baseline.'),
           'FPGA accuracy and throughput require a separate evaluation. The experiment uses one seed '
           'and the same validation set for checkpoint selection and comparison.']
    if cfg.get('milestones'):
        append_milestones(out, cfg, result, lines)
    engine.write_text(folder/'final_report.md','\n'.join(lines)+'\n')
    print(folder/'final_report.md',flush=True)


def append_milestones(out, cfg, result, lines):
    import csv
    import torch

    state = torch.load(out/'checkpoints/last.pt',map_location='cpu',weights_only=True)
    rows = state['history']
    progress = engine.early_stopping(rows,result['baseline'],cfg)
    if len(rows) < cfg['epochs'] and not progress['stopped']:
        raise ValueError('Training has neither reached its epoch cap nor triggered early stopping')
    limits = cfg['recommendation']
    table = []
    for milestone in cfg['milestones']:
        window = rows[:milestone] if len(rows)>=milestone else []
        eligible = [r for r in window if engine.qualifies(r['delta'],limits)]
        choices = [
            ('best_miou',max(window,key=lambda r:r['mIoU']) if window else None),
            ('best_pedestrian',max(window,key=lambda r:r['per_class_iou']['Pedestrian']) if window else None),
            ('best_recommended',max(eligible,key=lambda r:(r['per_class_iou']['Pedestrian'],r['mIoU'])) if eligible else None),
        ]
        for name,row in choices:
            values = {} if row is None else dict(epoch=row['epoch'],miou=row['mIoU'],
                pedestrian_iou=row['per_class_iou']['Pedestrian'],precision=row['precision']['Pedestrian'],
                recall=row['recall']['Pedestrian'],other_iou=row['per_class_iou']['Other'],
                road_iou=row['per_class_iou']['Road'],vehicle_iou=row['per_class_iou']['Vehicle'],
                checkpoint=f'checkpoints/by_epoch_{milestone:02d}/{name}.pt')
            if row is not None and not (out/values['checkpoint']).is_file():
                raise FileNotFoundError(values['checkpoint'])
            table.append(dict(milestone=milestone,criterion=name,
                              status='recorded' if row else ('not reached' if not window else 'no qualifying model'),
                              **values))
    fields=['milestone','criterion','status','epoch','miou','pedestrian_iou','precision','recall',
            'other_iou','road_iou','vehicle_iou','checkpoint']
    with (out/'metrics/milestones_20_25_30.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    lines.extend(['','## FP32 results through epochs 20, 25 and 30','',
                  '| Through epoch | Selection | Checkpoint epoch | mIoU (%) | Pedestrian IoU (%) |',
                  '| ---: | --- | ---: | ---: | ---: |'])
    for item in table:
        if item['status']=='recorded':
            lines.append(f'| {item["milestone"]} | {item["criterion"]} | {item["epoch"]} | '
                         f'{item["miou"]:.4f} | {item["pedestrian_iou"]:.4f} |')
        else:
            lines.append(f'| {item["milestone"]} | {item["criterion"]} ({item["status"]}) | | | |')
    if progress['stopped']:
        conclusion = 'The five-epoch patience rule fired. Prefer the selected checkpoint over extending this run.'
    else:
        prior = rows[:-5]
        late_miou = max(r['mIoU'] for r in rows) - max(r['mIoU'] for r in prior)
        late_ped = (max(r['per_class_iou']['Pedestrian'] for r in rows) -
                    max(r['per_class_iou']['Pedestrian'] for r in prior))
        delta = cfg['early_stopping']['min_delta_pp']
        conclusion = (f'Best metric gains after epoch 25 were {late_miou:.4f} pp mIoU and {late_ped:.4f} pp '
                      'Pedestrian IoU. ' + ('These results do not support extending this run.'
                      if max(late_miou,late_ped)<delta else
                      'The late gains support testing a longer schedule in a separate controlled run.'))
    rule = cfg['early_stopping']
    lines.extend(['', f'Early stopping starts at epoch {rule["min_epochs"]+1}, '
                  f'with patience {rule["patience"]} and minimum gain {rule["min_delta_pp"]} pp.',
                  f'Stopped after epoch {len(rows)}.', conclusion])


if __name__=='__main__':
    import sys
    if len(sys.argv)==3 and sys.argv[1]=='--report':
        report(Path(sys.argv[2]).resolve())
    else:
        engine.main(preflight_fn=preflight)





