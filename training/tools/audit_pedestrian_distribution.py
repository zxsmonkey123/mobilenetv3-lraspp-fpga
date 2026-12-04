"""Audit pedestrian regions in the frozen BDD4 train split and 66K pseudolabels."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from distill.data import BDD4_CLASSES, BDD4_LUT, file_digest, paired_images, read_pair

GROUPS = ('A_no_pedestrian', 'B_tiny', 'C_small', 'D_medium', 'E_large')
SIZE_NAMES = GROUPS[1:]
CONFIDENCE_ENCODING = 'uint16 PNG, round(probability * 65535); includes ignored pixels'
PSEUDO_FIELDS = ('image_id','image','mask','confidence','source')
IMAGE_STATS = ('width','height','total_pixels','valid_pixels','ignore_pixels','pedestrian_pixels',
               'pedestrian_fraction_all','pedestrian_fraction_valid','has_pedestrian',
               'ped_conf_mean','ped_conf_median','ped_conf_p10','ped_conf_p90',
               'connected_regions','largest_region_fraction')
REGION_STATS = ('region_id','area_pixels','bbox_width','bbox_height','width_height_ratio',
                'area_fraction','confidence_mean','confidence_median')
PALETTE = np.array([[87,90,100],[50,153,80],[49,94,221],[235,76,49],[0,0,0]],dtype=np.uint8)


def records(path):
    with path.open(encoding='utf-8-sig',newline='') as handle:
        return list(csv.DictReader(handle))


def save_table(path, fields, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def get_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def inputs(cfg):
    manifest = Path(cfg['manifest']).resolve()
    meta = get_json(Path(cfg['pilot'])/'generation_config.json')
    plan = get_json(manifest.parent/'precheck.json')
    audit = get_json(manifest.parent/'generation_summary.json')
    if (file_digest(manifest)!=cfg['manifest_sha256'] or not audit['complete']
            or audit['valid']!=66164 or audit['integrity_anomalies'] or not audit['preserved_10k']
            or plan['settings']!=meta['config'] or meta['confidence']!=CONFIDENCE_ENCODING
            or meta['config']['threshold']!=0.8 or meta['classes']!=list(BDD4_CLASSES)
            or meta['lut']!=BDD4_LUT[:19].tolist()):
        raise ValueError('Manifest, final audit, Confidence encoding or BDD4 mapping failed provenance checks')
    if file_digest(Path(cfg['checkpoint']))!=cfg['checkpoint_sha256']:
        raise ValueError('66K Student checkpoint SHA-256 differs')
    root=Path(cfg['dataset']).resolve()
    train=(root/'bdd100k_images_100k/train').resolve()
    pilot=Path(cfg['pilot']).resolve()
    rows=records(manifest)
    if (len(rows)!=66164 or len({r['image_id'].casefold() for r in rows})!=66164
            or Counter(r['source'] for r in rows)!={'pilot_10k':10000,'remaining_56164':56164}):
        raise ValueError('Unexpected pseudo counts or duplicate IDs')
    for row in rows:
        image=Path(row['image'])
        base=pilot if row['source']=='pilot_10k' else manifest.parent
        if image.parent!=train or image.stem!=row['image_id'] or not image.is_file():
            raise ValueError(f'Invalid training image: {image}')
        for key,folder in [('mask','masks'),('confidence','confidence')]:
            expected=base/folder/f'{image.stem}.png'
            if Path(row[key])!=expected or expected.resolve()!=expected or not expected.is_file():
                raise ValueError(f'Invalid paired PNG: {expected}')
    pairs=paired_images(root,'train')
    if len(pairs)!=7000 or len({p.stem.casefold() for p,_ in pairs})!=7000:
        raise ValueError('Unexpected GT train split')
    validation=paired_images(root,'val')
    val_ids='\n'.join(image.stem.casefold() for image,_ in validation)
    if len(validation)!=1000 or hashlib.sha256(val_ids.encode()).hexdigest()!=cfg['validation_sha256']:
        raise ValueError('The validation list differs from the frozen BDD4 split')
    held={image.stem.casefold() for image,_ in pairs+validation}
    for relative,expected in [('bdd100k_images_10k/test',2000),
                              ('bdd100k_images_100k/val',10000),('bdd100k_images_100k/test',20000)]:
        ids={image.stem.casefold() for image in (root/relative).glob('*.jpg')}
        if len(ids)!=expected:
            raise ValueError(f'Unexpected number of held-out image IDs in {root/relative}: {len(ids)}')
        held.update(ids)
    if {r['image_id'].casefold() for r in rows}&held:
        raise ValueError('GT or held-out image IDs overlap the pseudo split')
    gt=[dict(image_id=image.stem,image=str(image),mask=str(mask),confidence='',source='gt_7k')
        for image,mask in pairs]
    return rows,gt


def components(foreground):
    try:
        import cv2
    except ImportError:
        # Small synthetic fixture on Windows can use SciPy.
        from scipy import ndimage
        labels,count=ndimage.label(foreground,structure=np.ones((3,3),np.uint8))
        areas=np.bincount(labels.ravel())[1:]
        boxes=ndimage.find_objects(labels)
        widths=[b[1].stop-b[1].start for b in boxes]
        heights=[b[0].stop-b[0].start for b in boxes]
        return labels,count,np.column_stack((areas,widths,heights))
    count,labels,stats,_=cv2.connectedComponentsWithStats(foreground.astype(np.uint8),connectivity=8)
    return labels,count-1,stats[1:,[cv2.CC_STAT_AREA,cv2.CC_STAT_WIDTH,cv2.CC_STAT_HEIGHT]]


def describe(row, mask, confidence):
    if mask.ndim!=2 or mask.dtype!=np.uint8 or np.any((mask>3)&(mask!=255)):
        raise ValueError(f'Unexpected four-class mask {row["mask"]}')
    fg=mask==3
    ped=int(fg.sum())
    total=mask.size
    ignored=int(np.count_nonzero(mask==255))
    if confidence is not None and (confidence.shape!=mask.shape or confidence.dtype!=np.uint16):
        raise ValueError(f'Bad uint16 Confidence PNG {row["confidence"]}')
    scores=confidence[fg] if confidence is not None else None
    confidences={}
    region_scores=[]
    histogram=None
    count=0
    regions=[]
    if ped:
        labels,count,stats=components(fg)
        if scores is not None:
            if int(scores.min())<52428:
                raise ValueError(f'Retained pedestrian below the generation threshold: {row["image"]}')
            p10,med,p90=np.quantile(scores,[.1,.5,.9])/65535
            confidences=dict(ped_conf_mean=float(scores.mean()/65535),ped_conf_median=float(med),
                             ped_conf_p10=float(p10),ped_conf_p90=float(p90))
            histogram=np.bincount(scores,minlength=65536)
            order=np.argsort(labels[fg],kind='stable')
            region_scores=np.split(scores[order],np.cumsum(stats[:,0])[:-1])
        for i,(area,width,height) in enumerate(stats,1):
            region=dict(image_id=row['image_id'],source=row['source'],region_id=i,
                        area_pixels=int(area),bbox_width=int(width),bbox_height=int(height),
                        width_height_ratio=float(width/height),area_fraction=float(area/total))
            if scores is not None:
                values=region_scores[i-1]
                region.update(confidence_mean=float(values.mean()/65535),
                              confidence_median=float(np.median(values)/65535))
            regions.append(region)
    result={k:row[k] for k in PSEUDO_FIELDS}
    result.update(width=mask.shape[1],height=mask.shape[0],total_pixels=total,valid_pixels=total-ignored,
                  ignore_pixels=ignored,pedestrian_pixels=ped,pedestrian_fraction_all=ped/total,
                  pedestrian_fraction_valid=ped/(total-ignored) if total>ignored else '',
                  has_pedestrian=bool(ped),connected_regions=count,
                  largest_region_fraction=max((r['area_fraction'] for r in regions),default=0),
                  **confidences)
    return result,regions,histogram


def image_stats(row):
    if row['source']=='gt_7k':
        _,raw=read_pair((Path(row['image']),Path(row['mask'])))
        labels=np.asarray(raw)
        if labels.ndim!=2 or labels.dtype!=np.uint8:
            raise ValueError(f'Unexpected GT train-ID mask: {row["mask"]}')
        return describe(row,BDD4_LUT[labels],None)
    with Image.open(row['image']) as image, Image.open(row['mask']) as m, Image.open(row['confidence']) as c:
        if image.size!=m.size or m.size!=c.size or m.format!='PNG' or c.format!='PNG':
            raise ValueError(f'Pseudo pair mismatch {row["image"]}')
        mask=np.asarray(m)
        if c.mode not in ('I;16','I;16B','I;16L'):
            raise ValueError(f'Unexpected Confidence PNG mode {c.mode}')
        # Absent pedestrians have no region confidence to summarize.
        confidence=np.asarray(c) if np.any(mask==3) else None
        return describe(row,mask,confidence)


def aggregate(images, regions):
    n=len(images)
    area=sum(r['total_pixels'] for r in images)
    ignored=sum(r['ignore_pixels'] for r in images)
    ped=sum(r['pedestrian_pixels'] for r in images)
    conf=[r for r in images if 'ped_conf_mean' in r]
    conf_pixels=sum(r['pedestrian_pixels'] for r in conf)
    return dict(images=n,pedestrian_images=sum(r['has_pedestrian'] for r in images),
                pedestrian_image_fraction=sum(r['has_pedestrian'] for r in images)/max(1,n),
                pixels=area,pedestrian_pixels=ped,pedestrian_fraction_all=ped/max(1,area),
                pedestrian_fraction_valid=ped/max(1,area-ignored),ignore_fraction=ignored/max(1,area),
                regions=len(regions),regions_per_image=dict(sorted(Counter(r['connected_regions'] for r in images).items())),
                mean_ped_confidence=(sum(r['pedestrian_pixels']*r['ped_conf_mean'] for r in conf)/conf_pixels
                                     if conf_pixels else None))


def plots(out,pseudo,gt,p_regions,t_regions,hist):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    vis=out/'visualizations'
    vis.mkdir()
    figure, axes=plt.subplots(2,3,figsize=(16,9),layout='constrained')
    for label,images,regions in [('Pseudo',pseudo,p_regions),('GT',gt,t_regions)]:
        positive=[r for r in images if r['has_pedestrian']]
        axes[0,0].hist([100*r['pedestrian_fraction_all'] for r in positive],bins=np.geomspace(.00001,100,51),
                       histtype='step',weights=np.full(len(positive),1/max(1,len(positive))),label=label)
        axes[0,2].hist([100*r['area_fraction'] for r in regions],bins=np.geomspace(.00001,100,51),
                       histtype='step',weights=np.full(len(regions),1/max(1,len(regions))),label=label)
    for ax,title in ((axes[0,0],'Pedestrian pixels in positive images (%)'),(axes[0,2],'Connected region area / image (%)')):
        ax.set(xscale='log',xlabel=title,ylabel='Share per bin')
        ax.legend()
    for i,(label,images,regions) in enumerate([('Pseudo',pseudo,p_regions),('GT',gt,t_regions)]):
        x=np.arange(5)+(i-.5)*.36
        axes[0,1].bar(np.arange(2)+(i-.5)*.36,[sum(not r['has_pedestrian'] for r in images)/len(images),
                      sum(r['has_pedestrian'] for r in images)/len(images)],width=.36,label=label)
        axes[1,1].bar(np.arange(4)+(i-.5)*.36,[sum(r['size_group']==g for r in regions)/max(1,len(regions))
                       for g in SIZE_NAMES],width=.36,label=label)
        axes[1,2].bar(x,[sum(r['group']==g for r in images) for g in GROUPS],width=.36,label=label)
    axes[0,1].set(xticks=range(2),xticklabels=['No pedestrian','Pedestrian'],ylabel='Share of images')
    axes[1,1].set(xticks=range(4),xticklabels=['Tiny','Small','Medium','Large'],ylabel='Share of regions')
    axes[1,2].set(xticks=range(5),xticklabels=list('ABCDE'),ylabel='Images',xlabel='Sampling group')
    for ax in (axes[0,1],axes[1,1],axes[1,2]):
        ax.legend()
    bins=np.linspace(.8,1,41)
    counts,_=np.histogram(np.arange(65536)/65535,bins=bins,weights=hist)
    axes[1,0].stairs(counts/max(1,counts.sum()),bins)
    axes[1,0].set(xlabel='Pseudo pedestrian confidence',ylabel='Share of pixels per bin')
    figure.savefig(vis/'pedestrian_distributions.png',dpi=175)
    plt.close(figure)
    rnd=random.Random(0)
    for group in GROUPS:
        group_rows=[r for r in pseudo if r['group']==group]
        if not group_rows:
            continue
        r=rnd.choice(group_rows)
        with Image.open(r['image']) as im, Image.open(r['mask']) as m, Image.open(r['confidence']) as c:
            rgb=np.asarray(im.convert('RGB'))
            mask=np.asarray(m)
            conf=np.asarray(c)/65535
        fig, axs=plt.subplots(1,4,figsize=(12,3),layout='constrained')
        for ax,values,title in zip(axs,[rgb,PALETTE[np.where(mask==255,4,mask)],mask==3,conf],
                                   ['RGB','BDD4 mask','Pedestrian pixels','Confidence'],strict=True):
            ax.imshow(values,cmap='gray',vmin=0,vmax=1)
            ax.set_title(title)
            ax.axis('off')
        fig.savefig(vis/f'{group}_{r["image_id"]}.png',dpi=150)
        plt.close(fig)


def run(out,cfg,pseudo_rows,gt_rows):
    try:
        import cv2
    except ImportError:
        pass
    else:
        cv2.setNumThreads(1)
    subsets=[]
    global_conf=np.zeros(65536,dtype=np.int64)
    for label,source in [('pseudo',pseudo_rows),('gt',gt_rows)]:
        images,regions=[],[]
        with ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
            for start in range(0,len(source),256):
                for im,regs,hist in pool.map(image_stats,source[start:start+256]):
                    images.append(im)
                    regions.extend(regs)
                    if hist is not None:
                        global_conf+=hist
                if start==0 or start//256%10==0 or len(images)==len(source):
                    print(f'{label}: {len(images):,}/{len(source):,}',flush=True)
        subsets.append((images,regions))
    pseudo,p_regions=subsets[0]
    gt,t_regions=subsets[1]
    if not p_regions:
        raise ValueError('Cannot derive area groups without pseudo pedestrian regions')
    q=np.quantile([r['area_fraction'] for r in p_regions],[.25,.5,.75]).tolist()
    if global_conf.sum()==0:
        raise ValueError('No retained pseudo pedestrian confidence values')
    code=int(np.searchsorted(np.cumsum(global_conf),np.ceil(.1*global_conf.sum())))
    low=code/65535

    summaries={}
    for key,(images,regions) in zip(('pseudo','gt'),subsets,strict=True):
        indexed={}
        for row in images:
            group=GROUPS[int(np.searchsorted(q,row['largest_region_fraction'],side='right'))+1] if row['has_pedestrian'] else GROUPS[0]
            row['group']=group
            indexed[row['image_id']]=group
        for region in regions:
            region['size_group']=SIZE_NAMES[int(np.searchsorted(q,region['area_fraction'],side='right'))]
            region['image_group']=indexed[region['image_id']]
        stats=aggregate(images,regions)
        stats['small_or_tiny_region_fraction']=sum(r['size_group'] in SIZE_NAMES[:2] for r in regions)/max(1,len(regions))
        stats['region_size_counts']=dict(Counter(r['size_group'] for r in regions))
        stats['groups']={}
        for group in GROUPS:
            group_images=[r for r in images if r['group']==group]
            group_regions=[r for r in regions if r['image_group']==group]
            g=aggregate(group_images,group_regions)
            g['share_of_dataset']=len(group_images)/len(images)
            g['regions_with_median_conf_at_or_below_pseudo_p10']=(
                sum(r['confidence_median']<=low for r in group_regions) if key=='pseudo' else None)
            stats['groups'][group]=g
        summaries[key]=stats
    (out/'pedestrian_distribution_summary.json').write_text(json.dumps(dict(
        manifest_sha256=cfg['manifest_sha256'],checkpoint_sha256=cfg['checkpoint_sha256'],
        area_fraction_quartiles=q,confidence_low_cutoff_pixel_p10=low,confidence_encoding=CONFIDENCE_ENCODING,
        size_measure='component_area / inspected_image_area; boundaries included in higher group',
        image_group_measure='largest pedestrian region area / inspected image area',
        gt_confidence_available=False,connectivity=8,**summaries),indent=2)+'\n',encoding='utf-8')
    save_table(out/'pedestrian_distribution.csv',(*PSEUDO_FIELDS,*IMAGE_STATS,'group'),pseudo)
    save_table(out/'real_gt_pedestrian_statistics.csv',(*PSEUDO_FIELDS,*IMAGE_STATS,'group'),gt)
    save_table(out/'pedestrian_size_statistics.csv',('source','image_id','image_group','size_group',*REGION_STATS),
               p_regions+t_regions)
    save_table(out/'pedestrian_confidence_statistics.csv',
               (*PSEUDO_FIELDS,'group','pedestrian_pixels','ped_conf_mean','ped_conf_median','ped_conf_p10','ped_conf_p90'),
               (r for r in pseudo if r['has_pedestrian']))
    lines=['# BDD4 pedestrian sampling audit','',
           'Connected regions use 8-connectivity and approximate instances. A region can merge people or split an occluded person.',
           'Image groups use the largest region. Component size is normalized by the inspected image area.',
           f'Pseudo component area quartiles: {q}. The same thresholds are applied to GT.',
           f'Pseudo retained pedestrian pixel P10 confidence: {low:.6f}. GT has no Teacher confidence.',
           'GT uses the existing read_pair geometry and BDD4 LUT without random augmentation. Pseudo masks are already BDD4.',
           'Removed pseudo pixels have no stored class ID. Confidence statistics describe retained pedestrian pixels only.',
           'The three non-pedestrian classes and ignore remain part of the dataset. Sampling weights are selected in a later step.']
    for key,stats in summaries.items():
        lines.extend(['',f'## {key}','',
              f'{stats["pedestrian_images"]:,}/{stats["images"]:,} images contain pedestrian pixels. '
              f'Pedestrian pixels account for {stats["pedestrian_fraction_all"]:.4%} of all pixels and '
              f'{stats["pedestrian_fraction_valid"]:.4%} of valid pixels. '
              f'Tiny and small regions account for {stats["small_or_tiny_region_fraction"]:.2%} of regions.','',
              '| Group | Images | Share | Pedestrian pixels | Ignore | Regions | Mean confidence |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
        for name,g in stats['groups'].items():
            conf=f'{g["mean_ped_confidence"]:.5f}' if g['mean_ped_confidence'] is not None else '—'
            lines.append(f'| {name} | {g["images"]:,} | {g["share_of_dataset"]:.2%} | {g["pedestrian_pixels"]:,} | '
                         f'{g["ignore_fraction"]:.2%} | {g["regions"]:,} | {conf} |')
    (out/'pedestrian_sampling_audit.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    plots(out,pseudo,gt,p_regions,t_regions,global_conf)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    cfg=yaml.safe_load(args.config.read_text(encoding='utf-8-sig'))
    out=args.out.resolve()
    protected=[Path(cfg[k]).resolve() for k in ('dataset','pilot')]
    protected.extend(Path(cfg[k]).resolve().parents[1] for k in ('manifest','checkpoint'))
    if any(out.is_relative_to(path) for path in protected):
        parser.error('Output must be outside existing data and experiment directories')
    pseudo,gt=inputs(cfg)
    out.mkdir(parents=True,exist_ok=False)
    run(out,cfg,pseudo,gt)
    print(f'Audit complete: {out}',flush=True)


if __name__=='__main__':
    main()


