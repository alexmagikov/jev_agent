"""Diagnostic 3×2 C-split experiment with three fresh repeats, no repair."""
import argparse
import asyncio
from collections import Counter
import csv
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import mean, median, stdev

from versions.v32.challenge.p0 import ROOT, DEFAULT_RUNTIME, bootstrap, sha
from versions.v32.challenge.minimal_jev import diagnostic, R2, DATA, wire

METHODS = tuple(f'V{i}' for i in range(6))
THRESHOLD = .8
REPEATS = 3
OVERRIDE = ("Use this question's local polarity: YES means the specified error is present. "
            "For this question this overrides the positive-polarity wording in the shared state. ")


def root(key):
    return key.split('::')[0].split('[',1)[0].split('.',1)[0]


def questions(row):
    from src.verification import build_verification_questions
    from versions.v32.study.bound_report import _candidate_parts
    state,pos,_=wire(row,'V0')
    messages,dt,proposal,prepared=_candidate_parts(row)
    neg=build_verification_questions(prepared,proposal=proposal,document_type=dt,messages=messages,
                                      architecture='c-split-negative').model_dump(mode='json')
    assert list(pos)==list(neg)
    for k,q in neg.items():
        p=pos[k]
        assert q['type']==p['type']=='noul'
        assert q['instructions']['question']!=p['instructions']['question']
        assert q['criteria']['true']==p['criteria']['false'].replace('Never false merely','Never true merely')
        assert q['criteria']['false']==p['criteria']['true']
        assert {k:v for k,v in q['instructions'].items() if k!='question'}=={
            k:v for k,v in p['instructions'].items() if k!='question'}
        q['instructions']['question']=OVERRIDE+q['instructions']['question']
    return state,pos,neg


def batches(row,method):
    state,pos,neg=questions(row)
    index=int(method[1:])
    qs=neg if index>=3 else pos
    mode=index%3
    if mode==0:
        return state,[qs]
    selected=set(row['targets'])
    grouped={}
    for key,q in qs.items():
        if root(key) in selected:
            grouped.setdefault(root(key) if mode==1 else key,{})[key]=q
    return state,list(grouped.values())


async def checkpoint(row,method,folder,client,phase,*,profile):
    from src.hybrid_verifier import JevTypedClient, checked_answers
    from src.verifier_scores import error_probability
    from src.verification import VerificationError
    from src.research_journal import write_json
    from typesafe_sdk import TypeSafeError
    from httpx2 import HTTPError
    from versions.v32.study.bound_report import verdict_path
    target=verdict_path(folder,row['candidate_id'],method,profile)
    if target.exists():
        return 'present'
    state,packets=batches(row,method)
    scores,failures={},[]
    for i,packet in enumerate(packets,1):
        try:
            with phase('verification'):
                answers=checked_answers(packet,await JevTypedClient(client).evaluate(state,packet))
        except (VerificationError,TypeSafeError,HTTPError,TimeoutError,ValueError) as error:
            failures.append(dict(batch=i,keys=list(packet),error=type(error).__name__))
            continue
        scores.update({key:error_probability(a['noul'],'error' if int(method[1:])>=3 else 'correctness')
                       for key,a in answers.items()})
    target.parent.mkdir(parents=True,exist_ok=True)
    write_json(target,dict(candidate_id=row['candidate_id'],method=method,question_scores=scores,failures=failures))
    return 'partial' if failures else 'complete'


def score(output,jobs,truth):
    from scripts.final_study_transport import receipts
    from src.research_scoring import probability_metrics
    from src.research_journal import write_json
    from versions.v32.study.bound_report import verdict_path
    logs=receipts(output/'receipts')
    buckets={m:[] for m in METHODS}
    keys={}
    for row in jobs:
        _,pos,_=questions(row)
        keys[row['case_id']]={k for k in pos if root(k) in row['targets']}
    cells={}
    for m in METHODS:
        for row in jobs:
            uid,cid,rep=row['candidate_id'],row['case_id'],row['repeat']
            file=verdict_path(output/'verdicts',uid,m,'native')
            r=json.loads(file.read_text())
            assert (r['candidate_id'],r['method'])==(uid,m)
            q={k:v for k,v in r['question_scores'].items() if k in keys[cid]}
            roots={}
            for field in row['targets']:
                needed={k for k in keys[cid] if root(k)==field}
                if needed and needed <= q.keys():
                    roots[field]=max(q[k] for k in needed)
            cells[m,cid,rep]=(q,roots)
            buckets[m].append(file.stem)
    report=dict(threshold=THRESHOLD,repeats=REPEATS,diagnostic_only=True,
                planned_fields=len(truth),methods={},contrasts={})
    printing={'I32-026','I32-034','I32-062','I32-070','I32-073','I32-076','I32-101','I32-109'}
    common={rep:{k for k in truth if all(k[1] in cells[m,k[0],rep][1] for m in METHODS)}
            for rep in range(1,REPEATS+1)}
    for m in METHODS:
        by_repeat=[]
        for rep in range(1,REPEATS+1):
            values={k:cells[m,k[0],rep][1][k[1]] for k in common[rep]}
            own={k:cells[m,k[0],rep][1][k[1]] for k in truth if k[1] in cells[m,k[0],rep][1]}
            by_repeat.append(dict(repeat=rep,own_fields=len(own),common_fields=len(values),
                own=probability_metrics([(v,truth[k]) for k,v in sorted(own.items())],THRESHOLD,True,sweep=False),
                common=probability_metrics([(v,truth[k]) for k,v in sorted(values.items())],THRESHOLD,True,sweep=False),
                printing={cid:v for (cid,f),v in sorted(values.items()) if cid in printing and f=='items'}))
            print_scores=by_repeat[-1]['printing']
            by_repeat[-1]['printing_detection']=dict(planned=len(printing),scored=len(print_scores),
                tp=sum(v>=THRESHOLD for v in print_scores.values()),
                fn=sum(v<THRESHOLD for v in print_scores.values()))
        summaries={}
        for scope in ('own','common'):
            summaries[scope]={}
            for k in ('tp','fp','fn','tn','precision','recall','f1','roc_auc','average_precision'):
                a=[r[scope][k] for r in by_repeat if r[scope][k] is not None]
                summaries[scope][k]=dict(mean=mean(a) if a else None,sd=stdev(a) if len(a)>1 else None,
                    min=min(a) if a else None,max=max(a) if a else None,defined=len(a))
        ids=set(buckets[m])
        raw=[l for l in logs if l['task_id'] in ids]
        delays=sorted(l['response']['elapsed_seconds'] for l in raw if l.get('response'))
        tokens=Counter()
        priced=0
        for l in raw:
            if l.get('response'):
                try:
                    usage=json.loads(l['response']['body'])['usage']
                    if type(usage.get('input_tokens')) is int:
                        priced+=1
                    tokens.update({k:v for k,v in usage.items() if k.endswith('_tokens') and type(v) is int})
                except (KeyError,ValueError,TypeError):
                    pass
        flips=Counter()
        for cid,field in truth:
            values=[cells[m,cid,rep][1].get(field) for rep in range(1,REPEATS+1)]
            for a,b in zip(values,values[1:]):
                if a is not None and b is not None:
                    flips['comparable_adjacent_repeats']+=1
                    flips['crossings']+=(a>=THRESHOLD)!=(b>=THRESHOLD)
        report['methods'][m]=dict(repeats=by_repeat,summary=summaries,stability=flips,attempts=len(raw),
            responses=len(delays),tokens=tokens,priced_responses=priced,estimated_usd=tokens['input_tokens']*.052/1e6,
            bytes=sum(len(l['request_body'].encode()) for l in raw),
            median_http_seconds=median(delays) if delays else None,
            p95_http_seconds=delays[(95*len(delays)+99)//100-1] if delays else None)

    contrasts=[('V0',m) for m in METHODS[1:]]+[('V1','V4'),('V2','V5'),('V3','V4'),('V3','V5')]
    with (output/'paired-scores.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['baseline','variant','case_id','repeat','level','path','root_error','printing_loss','before','after','delta','crossing'])
        for a,b in contrasts:
            stats={}
            for row in jobs:
                cid,rep=row['case_id'],row['repeat']
                for level,x,y in zip(('question','root'),cells[a,cid,rep],cells[b,cid,rep],strict=True):
                    for key in sorted(x.keys() & y.keys()):
                        wrong=truth[cid,root(key)]
                        subset='error' if wrong else 'correct'
                        is_print=cid in printing and root(key)=='items'
                        u,v=x[key],y[key]
                        cross='up' if u<THRESHOLD<=v else 'down' if v<THRESHOLD<=u else ''
                        writer.writerow([a,b,cid,rep,level,key,wrong,is_print,u,v,v-u,cross])
                        for cat in ([subset,'printing_loss'] if is_print else [subset]):
                            stats.setdefault((rep,level,cat),[]).append((v-u,cross))
            report['contrasts'][a+'/'+b]=[
                dict(repeat=rep,level=level,subset=cat,n=len(v),mean_delta=mean(d for d,_ in v),
                     median_delta=median(d for d,_ in v),crossings=dict(Counter(c for _,c in v if c)))
                for (rep,level,cat),v in sorted(stats.items())]
    write_json(output/'report.json',report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    for name in ('dry-run','examples','selftest','live','score'):
        mode.add_argument('--'+name,action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    output=args.output.resolve()
    rt=bootstrap(DEFAULT_RUNTIME)
    from versions.v32.verdict_binding import json_digest
    originals,truth=diagnostic()
    jobs=[dict(row,repeat=rep,candidate_id=f'r{rep:02d}:{row["case_id"]}',
               targets=sorted(field for cid,field in truth if cid==row['case_id']))
          for rep in range(1,REPEATS+1) for row in originals]
    wires={m:[batches(row,m) for row in jobs[:len(originals)]] for m in METHODS}
    runner_path=ROOT/'versions/v32/study/run_architectures.py'
    design=dict(threshold=THRESHOLD,repeats=REPEATS,concurrency=2,methods=list(METHODS),
        inputs={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),runner_path,DATA/'manifest.sha256',
                   R2/'candidates.jsonl',R2/'report-reviewed.json',Path(__file__).with_name('minimal_jev.py'),
                   Path(__file__).with_name('wording_dev.py'),DEFAULT_RUNTIME/'src/verification.py')},
        inputs_sha256={m:json_digest(xs) for m,xs in wires.items()},
        truth=[[cid,f,v] for (cid,f),v in sorted(truth.items())])
    if args.examples:
        example=next(row for row in jobs if row['case_id']=='I32-052')
        state,pos,neg=questions(example)
        selected=('items::value_wrong','amount_rub::value_wrong','amount_rub::status_wrong')
        rt.write_json(output,dict(case_id=example['case_id'],positive={k:pos[k] for k in selected},
                                  negative={k:neg[k] for k in selected}))
        return 0
    if args.dry_run:
        for m,payloads in wires.items():
            n=sum(len(ps) for _,ps in payloads)*REPEATS
            b=sum(len(json.dumps(dict(model='typesafe/jev-1.14',state=s,questions=p),ensure_ascii=False).encode())
                  for s,ps in payloads for p in ps)*REPEATS
            print(f'{m}\t{n} requests\t{b} bytes')
        return 0
    if args.selftest:
        from src.verifier_scores import error_probability
        from pydantic import RootModel
        from src.hybrid_verifier import JevTypedClient, checked_answers, TypedEnvelope
        class Mock:
            async def ainvoke(self,state,qs,response_model):
                assert isinstance(state.root,dict) and len(qs.root)==1
                return response_model.model_validate({'answers':{next(iter(qs.root)):{'type':'noul','noul':.8}}})
        for i,row in enumerate(jobs[:len(originals)]):
            state,pos,neg=questions(row)
            target={k for k in pos if root(k) in row['targets']}
            for m,payloads in wires.items():
                s,ps=payloads[i]
                assert state==s
                source=neg if int(m[1:])>=3 else pos
                flat={k:q for p in ps for k,q in p.items()}
                assert flat=={k:source[k] for k in (source if m in ('V0','V3') else target)}
                if m in ('V2','V5'):
                    assert all(len(p)==1 for p in ps)
        state,ps=wires['V2'][0]
        checked_answers(ps[0],asyncio.run(JevTypedClient(Mock()).evaluate(state,ps[0])))
        assert error_probability(.2)==error_probability(.8,'error')==THRESHOLD
        print('Passed: state, question scope, original questions, inversion, singleton SDK and threshold')
        return 0
    if args.score:
        saved=json.loads((output/'config.json').read_text())
        if any(saved.get(k)!=v for k,v in design.items()):
            raise ValueError('Frozen scoring configuration differs')
        score(output,jobs,truth)
        return 0
    settings=rt.DecisionModelSettings(DECISION_MAX_RETRIES=0)
    if (settings.model,settings.base_url.rstrip('/'))!=('typesafe/jev-1.14','https://routerai.ru/api'):
        parser.error('Expected JEV 1.14 via RouterAI')
    settings=settings.model_copy(update={'input_price_per_million':.052,'output_price_per_million':0.})
    design['decision']=rt.record_settings(settings)
    spec=spec_from_file_location('_jev_batching_runner',runner_path)
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    result=asyncio.run(runner.run(output,jobs,settings,'native',2,design,resume=args.resume,
                                  methods=METHODS,checkpoint=checkpoint))
    print(json.dumps(result))
    return 2 if result['tasks'].get('provider_stop') else 0


if __name__=='__main__':
    raise SystemExit(main())
