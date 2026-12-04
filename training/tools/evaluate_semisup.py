"""Summarize completed Student epochs and render comparison artifacts."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader

from distill.data import BDD4_CLASSES, read_pair
from distill.training import evaluate
from tools.train_bdd4 import load_checkpoint, validation_set
from tools.train_semisup_10k import delta, json_out, qualifies, read_json

COLORS=np.array([[87,90,100],[50,153,80],[49,94,221],[235,76,49],[0,0,0]],dtype=np.uint8)


def comparison_plots(out, rows, base):
    folder=out/'visualizations'
    folder.mkdir(exist_ok=True)
    epochs=[r['epoch'] for r in rows]
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    for key in ('L_gt','L_pseudo','L_total'):
        ax.plot(epochs,[r[key] for r in rows],label=key)
    ax.set(xlabel='Epoch',ylabel='Loss')
    ax.legend()
    fig.savefig(folder/'loss_curves.png',dpi=160)
    plt.close(fig)
    for filename,key,ylabel in (
        ('miou_curves.png',lambda r:r['mIoU'],'mIoU'),
        ('pedestrian_curves.png',lambda r:r['per_class_iou']['Pedestrian'],'Pedestrian IoU')):
        fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
        ax.plot(epochs,[key(r) for r in rows],label='Semi-supervised')
        ax.axhline(key(base),color='gray',linestyle='--',label='Initialization')
        ax.set(xlabel='Epoch',ylabel=ylabel+' (%)')
        ax.legend()
        fig.savefig(folder/filename,dpi=160)
        plt.close(fig)


@torch.inference_mode()
def examples(out,data,models):
    panels=[]
    for i in (0, 50, 100, 150, 200, 250, 300, 350):
        sample=data[i]
        rgb,_=read_pair(data.pairs[i])
        labels=sample['labels'].numpy()
        images=[np.asarray(rgb),COLORS[np.where(labels==255,4,labels)]]
        x=sample['image'][None].cuda()
        for model in models:
            logits=F.interpolate(model(x).float(),size=x.shape[-2:],mode='bilinear',align_corners=False)
            ids=F.interpolate(logits.argmax(1,keepdim=True).float(),
                              size=labels.shape,mode='nearest')[0,0].long().cpu().numpy()
            images.append(COLORS[np.where(labels==255,4,ids)])
        panels.append(Image.fromarray(np.concatenate(images,axis=1)).resize((1280,180), Image.Resampling.LANCZOS))
    canvas=Image.new('RGB',(1280, len(panels)*180))
    for i,img in enumerate(panels):
        canvas.paste(img,(0,i*180))
    canvas.save(out/'visualizations/segmentation_comparison.png')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    out=args.out.resolve()
    cfg=read_json(out/'config/run.json')['config']
    base=read_json(out/'metrics/baseline_eval.json')
    state=torch.load(out/'checkpoints/last.pt',map_location='cpu',weights_only=True)
    rows=state['history']
    if not rows or len(rows)!=state['epoch']:
        raise ValueError('Invalid finished epoch history')
    data=validation_set(Path(cfg['dataset']))
    loader=DataLoader(data,batch_size=1,num_workers=4,pin_memory=True)
    rechecks={}
    limits=cfg['recommendation']
    qualified=[row for row in rows if qualifies(row['delta'],limits)]
    options=['best_miou.pt','best_pedestrian.pt']
    if qualified:
        options.append('best_recommended.pt')
    for name in options:
        model,snap=load_checkpoint(out/'checkpoints'/name)
        model.cuda()
        checked=evaluate(model,loader,'cuda',classes=BDD4_CLASSES,detailed=True)
        rechecks[name]=dict(epoch=snap['metrics']['epoch'],metrics=checked,delta=delta(checked,base))
        del model
    recommendation=None
    if qualified and qualifies(rechecks['best_recommended.pt']['delta'],limits):
        recommendation='best_recommended.pt'
    report=dict(completed_epochs=len(rows),planned_epochs=cfg['epochs'],baseline=base,
                candidates=rechecks,recommendation=recommendation,requirements=limits,
                qualifying_epochs=[r['epoch'] for r in qualified])
    json_out(out/'metrics/comparison.json',report)
    comparison_plots(out,rows,base)
    initial,_=load_checkpoint(Path(cfg['checkpoint']),cfg['student_sha256'])
    candidate= recommendation or 'best_pedestrian.pt'
    final,_=load_checkpoint(out/'checkpoints'/candidate)
    examples(out,data,[initial.cuda().eval(),final.cuda().eval()])
    lines=['# BDD4 semi-supervised experiment','',
           f'Completed epochs: {len(rows)}/{cfg["epochs"]}',
           f'Baseline mIoU: {base["mIoU"]:.4f}%, Pedestrian IoU: {base["per_class_iou"]["Pedestrian"]:.4f}%',
           f'Recommendation: {recommendation or "No checkpoint met all configured thresholds"}',
           '', '| Checkpoint | Epoch | mIoU | Pedestrian IoU | Pedestrian Precision | Pedestrian Recall |',
           '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name,r in rechecks.items():
        q=r['metrics']
        lines.append(f'| {name} | {r["epoch"]} | {q["mIoU"]:.4f} | {q["per_class_iou"]["Pedestrian"]:.4f} | '
                     f'{q["precision"]["Pedestrian"]:.4f} | {q["recall"]["Pedestrian"]:.4f} |')
    lines.extend(['','All metrics shown in percent. Deltas and every class are in comparison.json.',
                  f'Segmentation columns: RGB, GT, initial Student, {candidate}.'])
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':
    main()

