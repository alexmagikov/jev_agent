"""Offline diagnostic curves for the saved batching/polarity study."""
import argparse
from collections import defaultdict
import csv
import json
from math import nextafter
from pathlib import Path
from statistics import mean

METHODS = [f'V{i}' for i in range(6)]
PAIRS = [('V0','V3'), ('V1','V4'), ('V2','V5')]
METRICS = ['precision','recall','f1','fpr']
COLORS = ['#1555a5','#02745b','#5938a0','#bc4b13','#a72169','#65511f']


def save_csv(path, records):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    p=parser.parse_args().run
    from versions.v32.challenge.p0 import bootstrap, DEFAULT_RUNTIME
    bootstrap(DEFAULT_RUNTIME)
    from src.research_scoring import binary_metrics, probability_metrics
    idx=defaultdict(dict)
    truth,printing={},set()
    with (p/'paired-scores.csv').open() as f:
        for r in csv.DictReader(f):
            if r['level']!='root':
                continue
            rep=int(r['repeat'])
            k=(r['case_id'],r['path'])
            wrong=r['root_error']=='True'
            assert truth.setdefault(k,wrong)==wrong
            if r['printing_loss']=='True':
                printing.add(k)
            for m,name in ((r['baseline'],'before'),(r['variant'],'after')):
                v=float(r[name])
                assert idx[rep,m].setdefault(k,v)==v
    reps=sorted({rep for rep,_ in idx})
    common={rep:set.intersection(*(set(idx[rep,m]) for m in METHODS)) for rep in reps}
    fixed=set.intersection(*common.values())
    curves,matched,gaps,prints=[],[],[],[]
    for scope in ('per_repeat','same_fields_all_repeats'):
        panels=common if scope=='per_repeat' else {rep:fixed for rep in reps}
        for rep, keys in panels.items():
            neg={k for k in keys if not truth[k]}
            pos=set(keys)-neg
            observed={idx[rep,m][k] for m in METHODS for k in keys}
            grid=sorted({i/100 for i in range(101)} | observed | {nextafter(v,2.) for v in observed}
                        | {nextafter(1.,2.)})
            frontiers={}
            for m in METHODS:
                scores=idx[rep,m]
                points=[(scores[k],truth[k]) for k in sorted(keys)]
                frontiers[m]=[binary_metrics(points,t) if t<=1 else
                              dict(tp=0,fp=0,fn=len(pos),tn=len(neg),precision=None,recall=0.,f1=0.,fpr=0.)
                              for t in grid]
                for t,q in zip(grid,frontiers[m],strict=True):
                    curves.append(dict(scope=scope,repeat=rep,method=m,threshold=t,
                        **{k:q[k] for k in ('tp','fp','fn','tn',*METRICS)}))
                low=min(scores[k] for k in pos)
                high=max(scores[k] for k in neg)
                rank=probability_metrics(points,.8,True,sweep=False)
                gaps.append(dict(scope=scope,repeat=rep,method=m,positives=len(pos),negatives=len(neg),
                    error_mean=mean(scores[k] for k in pos),correct_mean=mean(scores[k] for k in neg),
                    minimum_error=low,maximum_correct=high,signed_margin=low-high,
                    minimum_absolute_distance=min(abs(scores[a]-scores[b]) for a in pos for b in neg),
                    roc_auc=rank['roc_auc'],ap=rank['average_precision']))
                if scope=='per_repeat':
                    subset=printing & pos
                    rank=probability_metrics([(scores[k],truth[k]) for k in sorted(subset|neg)],.8,True,sweep=False)
                    prints.append(dict(repeat=rep,method=m,available=len(subset),mean_score=mean(scores[k] for k in subset),
                        minimum=min(scores[k] for k in subset),maximum=max(scores[k] for k in subset),
                        detected_at_080=sum(scores[k]>=.8 for k in subset),
                        detected_at_zero_fp=sum(scores[k]>high for k in subset),
                        signed_margin=min(scores[k] for k in subset)-high,roc_auc=rank['roc_auc'],ap=rank['average_precision']))
            for a,b in PAIRS:
                for kind in ('exact_tp','exact_fp','fp_cap'):
                    anchor='tp' if kind=='exact_tp' else 'fp'
                    best='fp' if kind=='exact_tp' else 'tp'
                    qa,qb=frontiers[a],frontiers[b]
                    levels=sorted({q[anchor] for q in qa}&{q[anchor] for q in qb}) if kind!='fp_cap' else range(len(neg)+1)
                    for n in levels:
                        def bound(rows):
                            values=[q[best] for q in rows if (q[anchor]<=n if kind=='fp_cap' else q[anchor]==n)]
                            return min(values) if kind=='exact_tp' else max(values)
                        x,y=bound(qa),bound(qb)
                        matched.append(dict(scope=scope,repeat=rep,positive=a,negative=b,
                            comparison=kind,level=n,positive_result=x,negative_result=y,delta=y-x))
    out=p/'threshold-analysis'
    out.mkdir(exist_ok=True)
    save_csv(out/'curves.csv',curves)
    save_csv(out/'matched-operating-points.csv',matched)
    save_csv(out/'separation.csv',gaps)
    save_csv(out/'printing.csv',prints)
    save_csv(out/'printing-case-scores.csv',[
        dict(repeat=rep,case_id=k[0],field=k[1],**{m:idx[rep,m].get(k) for m in METHODS})
        for rep in reps for k in sorted(printing)])
    plot(out/'threshold-curves.svg',curves)
    print(json.dumps(dict(common={r:len(k) for r,k in common.items()},fixed=len(fixed),output=str(out))))


def plot(path, curves):
    # One faint trace per repeat. Undefined precision is a gap.
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="730" viewBox="0 0 1000 730">',
         '<rect width="1000" height="730" fill="white"/>',
         '<text x="50" y="33" font-family="sans-serif" font-size="21">JEV diagnostic threshold curves · three repeats</text>']
    for i,(m,color) in enumerate(zip(METHODS,COLORS,strict=True)):
        svg.append(f'<text x="{55+83*i}" y="64" fill="{color}" font-family="sans-serif">{m}</text>')
    for i,metric in enumerate(METRICS):
        x,y=60+485*(i%2),100+307*(i//2)
        w,h=395,242
        svg.append(f'<text x="{x}" y="{y-8}" font-family="sans-serif">{metric.upper()}</text>')
        for v in (0,.25,.5,.75,1):
            yy=y+h*(1-v)
            svg.append(f'<path d="M{x} {yy}h{w}" stroke="#ddd"/>')
            svg.append(f'<text x="{x-38}" y="{yy+4}" font-size="11">{v:g}</text>')
        svg.append(f'<path d="M{x+.8*w} {y}v{h}" stroke="#555" stroke-dasharray="4 4"/>')
        for v in (0,.2,.4,.6,.8,1):
            svg.append(f'<text x="{x+v*w-5}" y="{y+h+17}" font-size="11">{v:g}</text>')
        for m,color in zip(METHODS,COLORS,strict=True):
            for rep in (1,2,3):
                rs=[r for r in curves if r['scope']=='per_repeat' and r['method']==m and r['repeat']==rep and r['threshold']<=1]
                coords=[]
                last=None
                for r in rs:
                    t,v=r['threshold'],r[metric]
                    xx=x+t*w
                    if v is None:
                        if last is not None:
                            coords.append(f'H{xx:.2f}')
                        last=None
                        continue
                    yy=y+(1-v)*h
                    coords.append(f'M{xx:.2f} {yy:.2f}' if last is None else f'H{xx:.2f}V{yy:.2f}')
                    last=v
                svg.append(f'<path d="{" ".join(coords)}" stroke="{color}" stroke-width="1.5" opacity=".58" fill="none"/>')
    svg.append('</svg>')
    path.write_text('\n'.join(svg))


if __name__=='__main__':
    main()
