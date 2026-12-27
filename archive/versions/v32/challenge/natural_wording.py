"""Verification-only follow-up on separately frozen natural dev proposals."""
import argparse
import asyncio
import csv
import fcntl
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from versions.v32.challenge.p0 import ROOT, DEFAULT_RUNTIME, bootstrap, inputs, rows, sha, verify_manifest

DATA = ROOT/'data/wording-natural-v3.2-dev'
MANIFEST = '1d0b13f23cbc42f3a2a2b3ef7c4c4c7dbb9fe465105d4df2897304c2744f001f'
METHODS = ('P4','V0','V1')


def scoring(rt, output, candidates, labels, config, review_file):
    from scripts.final_study_transport import receipts
    from src.research_scoring import natural_detection, probability_metrics
    from versions.v32.study.bound_report import verdict_path
    from versions.v32.challenge.wording_dev import plan

    review_rows = rows(review_file) if review_file else []
    reviews = [r for r in review_rows if type(r.get('equivalent')) is bool and r.get('reason','').strip()]
    kinds = {(r['case_id'],r['field']):r['error_type'] for r in review_rows if r.get('error_type')}
    if any(v not in ('completeness','other') for v in kinds.values()):
        raise ValueError('error_type must be completeness or other')
    reports,indices = {},{}
    p4_dir = output/'deepseek/checkpoints/natural/first-verdict'
    p4_rows = {r['case_id']:r for p in p4_dir.glob('*.json') for r in [json.loads(p.read_text())]}
    if set(p4_rows)!=set(labels):
        raise ValueError('DeepSeek stage is incomplete')
    for method in METHODS:
        records = []
        for candidate in candidates:
            cid = candidate['case_id']
            _,_,prepared = plan(candidate,'V0')
            initial = dict(document_type=candidate['document_type'],fields=prepared)
            if method=='P4':
                record = p4_rows[cid]
                if record['initial'] and (record['initial']['document_type'] != initial['document_type'] or
                    any({k:v for k,v in f.items() if k!='validation_status'} !=
                        {k:v for k,v in record['initial']['fields'][n].items() if k!='validation_status'}
                        for n,f in prepared.items())):
                    raise ValueError(f'Candidate mismatch {cid}')
                verdicts = record['verdicts'][:1]
            else:
                file = verdict_path(output/'jev/verdicts',cid,method,'native')
                record = json.loads(file.read_text())
                verdicts = [dict(scores=record['scores'])] if record['status']=='complete' else []
            records.append(dict(case_id=cid,initial=initial,prediction=None,verdicts=verdicts))
        result = natural_detection(records,labels,reviews,.8,True,sweep=False)
        reports[method]=result
        indices[method]={(s['case_id'],s['field']):s for s in result['scores']}
    union=set.union(*(set(i) for i in indices.values()))
    common=set.intersection(*(set(i) for i in indices.values()))
    truth={}
    template=[]
    for cid,field in sorted(union):
        key=cid,field
        states={index[key]['semantic_error'] for index in indices.values() if key in index}
        if len(states)!=1:
            raise ValueError(f'Disagreement in candidate truth {key}')
        truth[key]=states.pop()
        if truth[key] is not False:
            candidate=next(c for c in candidates if c['case_id']==cid)
            _,_,prepared=plan(candidate,'V0')
            from src.semantic_metrics import snapshot
            template.append(dict(case_id=cid,field=field,expected=snapshot(labels[cid]['fields'][field]),
                predicted=snapshot(prepared[field]),equivalent=None if truth[key] is None else False,
                reason='Скорер v3.2 подтвердил расхождение.' if truth[key] else '',error_type=kinds.get(key)))
    if not (output/'review-template.jsonl').exists():
        (output/'review-template.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in template))
    resolved={k for k in common if truth[k] is not None}
    negatives={k for k in resolved if not truth[k]}
    slices={'all':resolved}
    for kind in ('completeness','other'):
        slices[kind]=negatives | {k for k in resolved if truth[k] and kinds.get(k)==kind}
    tables={}
    for name,keys in slices.items():
        tables[name]={m:probability_metrics([(i[k]['score'],truth[k]) for k in sorted(keys)],.8,True,sweep=False)
                      for m,i in indices.items()}

    telemetry={}
    jev_logs=receipts(output/'jev/receipts')
    for m in METHODS:
        if m=='P4':
            logs=receipts(output/'deepseek/traces')
        else:
            ids={verdict_path(output/'jev/verdicts',r['candidate_id'],m,'native').stem for r in candidates}
            logs=[l for l in jev_logs if l['task_id'] in ids]
        delays=sorted(l['response']['elapsed_seconds'] for l in logs if l.get('response'))
        usage=[json.loads(l['response']['body']).get('usage',{}) for l in logs
               if l.get('response') and l['response']['status_code']==200]
        prices=[u['cost'] for u in usage if type(u.get('cost')) in (int,float)]
        tokens=[u['input_tokens'] for u in usage if type(u.get('input_tokens')) is int]
        telemetry[m]=dict(attempts=len(logs),median_http_seconds=median(delays) if delays else None,
            p95_http_seconds=delays[(95*len(delays)+99)//100-1] if delays else None,
            known_rub=sum(prices) if prices else None,priced_responses=len(prices if m=='P4' else tokens),
            estimated_jev_usd=sum(tokens)*.052/1e6 if m!='P4' else None)
    rt.write_json(output/'report.json',dict(planned=len(labels),scored_candidates=len(candidates),
        unavailable_cases=sorted(set(labels)-{c['case_id'] for c in candidates}),
        common_fields=len(common),resolved_common_fields=len(resolved),
        untyped_errors=sum(truth[k] is True and k not in kinds for k in resolved),
        common=tables,per_method=reports,telemetry=telemetry,config=config))
    with (output/'paired-scores.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['case_id','field','semantic_error','error_type','DeepSeek','V0','V1','delta_V1_minus_V0'])
        for cid,field in sorted(common):
            k=cid,field
            p4,v0,v1=(indices[m][k]['score'] for m in METHODS)
            writer.writerow([cid,field,truth[k],kinds.get(k),p4,v0,v1,v1-v0])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    for name in ('dry-run','live','score'):
        mode.add_argument('--'+name,action='store_true')
    parser.add_argument('--freeze-from',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reviews',type=Path)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    rt=bootstrap(DEFAULT_RUNTIME)
    from scripts import run_final_study as study
    from versions.v32.study.run_independent_final import final_settings, FinalExtractor
    from versions.v32.challenge.wording_dev import plan, checkpoint

    verify_manifest(DATA)
    if sha(DATA/'manifest.sha256')!=MANIFEST or study.THRESHOLD!=.8:
        raise ValueError('Dataset or threshold changed')
    cases,_=inputs(rt,'challenge',DATA)
    labels={r['case_id']:r for r in rows(DATA/'labels.jsonl')}
    if args.dry_run and not args.freeze_from:
        print(dict(cases=len(cases),extractor='qwen/qwen3.8-27b',planned_extraction_http=60,
                   max_verification_http_without_retries=90,paid_calls=0))
        return 0
    if not args.freeze_from:
        parser.error('Supply the completed P0 model directory')
    source=args.freeze_from.resolve()
    out=args.output.resolve()
    if out==source or source in out.parents:
        parser.error('Choose separate verification output')
    cfg=json.loads((source/'config.json').read_text())
    profile=json.loads(Path(__file__).with_name('profiles.json').read_text())['qwen38-27b-chutes']
    if (cfg['dataset_manifest_sha256']!=MANIFEST or cfg['profile']!=profile or cfg['pipeline_attempts']!=1
            or cfg['case_ids']!=[c.case_id for c in cases]
            or json.loads((source/'execution.json').read_text())['status']!='complete'):
        raise ValueError('Expected the completed Qwen P0 with one pipeline attempt')
    tasks=[study.Task(1,'natural','freeze','P0',rt.Job(c,None)) for c in cases]
    if not (source/'candidates.jsonl').is_file():
        raise ValueError('Archived freeze is missing')
    jobs=study.frozen_candidates(tasks,source)
    candidates=[]
    for job in jobs:
        if job.seed and job.seed[1] is not None:
            decision,proposal=job.seed
            row=dict(case_id=job.case.case_id,candidate_id=job.case.case_id,
                messages=[m.model_dump(mode='json') for m in job.case.messages],
                document_type=decision.document_type,proposal=proposal.model_dump(mode='json'))
            state,base,_=plan(row,'V0')
            variant_state,variant,_=plan(row,'V1')
            assert state==variant_state and list(base)==list(variant)
            for key,question in variant.items():
                question['instructions']['question']=base[key]['instructions']['question']
            assert variant==base
            candidates.append(row)
    runner_path=ROOT/'versions/v32/study/run_architectures.py'
    cfg=dict(dataset=MANIFEST,freeze=sha(source/'candidates.jsonl'),source=sha(source/'config.json'),
             runner=sha(Path(__file__)),wording=sha(ROOT/'versions/v32/challenge/wording_dev.py'),
             architecture_runner=sha(runner_path),threshold=.8,concurrency=2)
    if args.dry_run:
        print(dict(planned=len(cases),candidates=len(candidates),verification_jobs=3*len(candidates),paid_calls=0))
        return 0
    if args.score:
        if json.loads((out/'config.json').read_text())!=cfg:
            raise ValueError('Run inputs differ')
        scoring(rt,out,candidates,labels,cfg,args.reviews)
        return 0
    if not candidates:
        parser.error('The freeze contains no document candidates')
    settings=rt.DecisionModelSettings(DECISION_MAX_RETRIES=0)
    if (settings.model,settings.base_url.rstrip('/'))!=('typesafe/jev-1.14','https://routerai.ru/api'):
        parser.error('Expected JEV 1.14 via RouterAI')
    settings=settings.model_copy(update={'input_price_per_million':.052,'output_price_per_million':0.})
    llm=final_settings()
    out.mkdir(parents=True,exist_ok=args.resume)
    lock = (out/'.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    config=out/'config.json'
    if config.exists():
        if not args.resume or json.loads(config.read_text())!=cfg:
            raise ValueError('Resume configuration differs')
    else:
        rt.write_json(config,cfg)
    deepseek=out/'deepseek'
    deepseek.mkdir(exist_ok=True)
    ds_config=dict(llm=rt.record_settings(llm))
    if (deepseek/'config.json').exists():
        if json.loads((deepseek/'config.json').read_text())!=ds_config:
            raise ValueError('DeepSeek settings changed')
    else:
        rt.write_json(deepseek/'config.json',ds_config)
    original=study.work_for
    study.work_for=lambda rnd,sample,jobs,design: (study.Task(rnd,sample,'first-verdict','P4',j) for j in jobs)
    try:
        execution=SimpleNamespace(round=1,concurrency=2,luna_concurrency=2,jev_concurrency=2,frozen_input=True)
        status=asyncio.run(study.execute_round(deepseek,execution,(llm,settings),{}, {'natural':jobs},
                                             extractor_cls=FinalExtractor))
    finally:
        study.work_for=original
    if status!='complete':
        print(status)
        return 2
    spec=spec_from_file_location('_natural_wording_study',runner_path)
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    jev_cfg=dict(cfg, decision=rt.record_settings(settings))
    result=asyncio.run(runner.run(out/'jev',candidates,settings,'native',2,jev_cfg,
        resume=(out/'jev/config.json').exists(),methods=('V0','V1'),checkpoint=checkpoint))
    print(json.dumps(result))
    return 2 if result['tasks'].get('provider_stop') else 0


if __name__=='__main__':
    raise SystemExit(main())
