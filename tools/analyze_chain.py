import csv
import json
import re
import struct
import sys
import zlib
from pathlib import Path
import numpy as np

folder=Path(sys.argv[1])
reference=Path(sys.argv[3]).read_bytes()
SIZE=40*72*8

def intersection(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))

def boxes(raw):
    candidates=[]
    for n in range(40*72):
        p=raw[8*n:8*n+8]
        category=max(range(3),key=lambda c:p[4+c])
        score=p[4+category]*p[7]
        if score<39000:
            continue
        cx=8*(n%72)+4+int((p[0]-128)/8)
        cy=8*(n//72)+4+int((p[1]-128)/8)
        w,h=4+p[2]//8,4+p[3]//8
        b=(max(0,cx-w),max(0,cy-h),min(576,cx+w),min(320,cy+h),score,category)
        if b[0]<b[2] and b[1]<b[3]:
            candidates.append(b)
    candidates.sort(key=lambda b:-b[4])
    kept=[]
    for a in candidates[:16]:
        if all(a[5]!=b[5] or 3*intersection(a,b)<=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])
               for b in kept):
            kept.append(a)
    return kept

def plan(kept,prev=-1,valid=True):
    if not valid:
        return -1
    costs=[]
    for left,bias in ((104,16),(216,0),(328,16)):
        overlap=[intersection((left,176,left+144,320),b) for b in kept]
        costs.append(1<<20 if max(overlap,default=0)>=96 else bias+sum(overlap))
    best=min((1,0,2),key=costs.__getitem__)
    if costs[best]>=1<<20:
        return -1
    if prev>=0 and costs[prev]<(1<<20) and costs[prev]<=costs[best]+24:
        return prev
    return best

assert plan([])==1
assert plan([(264,216,304,256,0,0)])==0
assert plan([(104,176,472,320,0,0)])==-1
assert plan([],2)==2 and plan([],2,False)==-1
expected=[boxes(reference[i*SIZE:(i+1)*SIZE]) for i in range(100)]
keys="frame_id input head_crc box_crc box_count action start_lo start_hi end_lo end_hi seg_us detect_us post_us plan_us mask_us".split()
summary={}
tags=[sys.argv[2]]
for tag in tags:
    run=folder/tag
    uart=(run/"uart.log").read_text(errors="replace")
    fields=re.findall(r"^CHAIN,(\d+),(\d+),([0-9A-Fa-f]+),([0-9A-Fa-f]+)\s*$",uart,re.M)
    if len(fields)!=1:
        raise ValueError(f"{tag}: expected one CHAIN record")
    raw_n,raw_freq,raw_hi,raw_lo=fields[0]
    n,freq,hi,lo=int(raw_n),int(raw_freq),int(raw_hi,16),int(raw_lo,16)
    wall=(hi<<32)|lo
    pipe=re.findall(r"^PIPELINE,(\d+),(\d+),\d+,(\d+)\s*$",uart,re.M)
    if pipe!=[(str(n),str(n),"0")]:
        raise ValueError(f"{tag}: pipeline count disagrees")
    rows=[dict(zip(keys,row)) for row in struct.iter_unpack("<15I",(run/"chain_records.bin").read_bytes())]
    if len(rows)!=n:
        raise ValueError(f"{tag}: record count disagrees")
    if sys.argv[4]=="batch":
        actual=(run/"board_head.bin").read_bytes()
        if actual!=reference:
            first=next((i for i,(x,y) in enumerate(zip(actual,reference)) if x!=y),min(len(actual),len(reference)))
            raise ValueError(f"first head mismatch frame {first//SIZE}, byte {first%SIZE}")
    raw_boxes=(run/"board_boxes.bin").read_bytes()
    if len(raw_boxes)!=n*384:
        raise ValueError(f"{tag}: box record length differs")
    last=-1
    for index,row in enumerate(rows):
        i=index%100
        m=reference[i*SIZE:(i+1)*SIZE]
        packed=b"".join(struct.pack("<6i",*b) for b in expected[i])
        if raw_boxes[384*index:384*(index+1)]!=packed.ljust(384,b"\x00"):
            raise ValueError(f"{tag}: raw boxes differ at frame {index}")
        last=plan(expected[i],last)
        values=(row["frame_id"],row["input"],row["head_crc"],row["box_crc"],row["box_count"],row["action"])
        expected_values=(index,i,zlib.crc32(m),zlib.crc32(packed),len(expected[i]),last & 0xffffffff)
        if values!=expected_values:
            raise ValueError(f"{tag}: frame {index} actual={values} expected={expected_values}")
        row["start_ticks"]=(row["start_hi"]<<32)|row["start_lo"]
        row["end_ticks"]=(row["end_hi"]<<32)|row["end_lo"]
        row["latency_ms"]=1000*(row["end_ticks"]-row["start_ticks"])/freq
    if rows[-1]["end_ticks"]-rows[0]["start_ticks"]!=wall:
        raise ValueError(f"{tag}: wall mismatch")
    with (run/"chain_frames.csv").open("w",newline="") as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    p50,p95,pmax=np.percentile([row["latency_ms"] for row in rows],[50,95,100]).tolist()
    fps=n*freq/wall
    summary[tag]={"submitted":n,"segmentation_completed":n,"detection_verified":n,
                  "planning_verified":n,"wall_ticks":wall,"ticks_per_second":freq,
                  "wall_seconds":wall/freq,"fps":fps,"latency_ms":[p50,p95,pmax],
                  "median_stage_us":{k:float(np.median([r[k] for r in rows]))
                    for k in ("seg_us","detect_us","post_us","plan_us","mask_us")},
                  "pass":sys.argv[4]=="batch" or (wall>=60*freq)}
name=f"{tags[0]}_verification.json"
(folder/name).write_text(json.dumps(summary,indent=2)+"\n")
if not all(row["pass"] for row in summary.values()):
    sys.exit(1)
