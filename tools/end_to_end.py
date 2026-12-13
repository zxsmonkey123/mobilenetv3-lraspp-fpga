from pathlib import Path
import csv,statistics as st,math,sys,json
def dist(vals):
    v=sorted(vals)
    return dict(mean=st.mean(v),p50=v[math.ceil(len(v)*.5)-1],p95=v[math.ceil(len(v)*.95)-1],p99=v[math.ceil(len(v)*.99)-1],maximum=max(v),over31=sum(x>1000/31 for x in v),over30=sum(x>1000/30 for x in v))
def audit(d):
    p=d.parent
    name=d.name
    ref=json.loads((p/(name+'_verification.json')).read_text())[name]
    rows=list(csv.DictReader((d/'chain_frames.csv').open()))
    hz=ref["ticks_per_second"]
    n=len(rows)
    start=[int(r["start_ticks"]) for r in rows]
    end=[int(r["end_ticks"]) for r in rows]
    assert all(int(r['frame_id'])==i and int(r['input'])==i%100 for i,r in enumerate(rows))
    assert all(a<b for a,b in zip(end,end[1:])) and all(a<b for a,b in zip(start,start[1:]))
    assert all(n==ref[k] for k in ('submitted','segmentation_completed','detection_verified','planning_verified'))
    assert end[-1]-start[0]==ref['wall_ticks']
    data=dict(n=n,wall=(end[-1]-start[0])/hz,submit_span=(start[-1]-start[0])/hz,drain_ms=(end[-1]-start[-1])*1000/hz,fps=n*hz/(end[-1]-start[0]),interval_ms=dist([(y-x)*1000/hz for x,y in zip(end,end[1:])]),latency_ms=dist([(y-x)*1000/hz for x,y in zip(start,end)]))
    for key in ['seg_us','detect_us','post_us','plan_us','mask_us']:
        data[key]=dist([int(r[key])/1000 for r in rows])
    (d/'end_to_end_ms.json').write_text(json.dumps(data,indent=2))
    print(name,n,data['wall'],data['submit_span'],data['fps'],data['interval_ms']['p95'],data['latency_ms']['p95'])
if __name__=='__main__':
 for folder in sys.argv[1:]:audit(Path(folder))
