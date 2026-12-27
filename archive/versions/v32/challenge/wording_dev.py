"""One-factor C-split wording ablations, dev only."""
import argparse
import asyncio
import copy
import csv
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median

from versions.v32.challenge.p0 import ROOT, DEFAULT_RUNTIME, bootstrap, rows, sha

VARIANTS = ('V0', 'V1', 'V2', 'V3')
STUDY = ROOT/'experiments/v32-network/factorial-paced-live-recovery/approved-arbitration'
BUNDLE = STUDY/'architecture-inputs-proposed.jsonl'
DEV = ROOT/'data/v3.2/cases_dev.jsonl'
GOLD = ROOT/'data/v3.2/labels_dev.jsonl'
REVIEWS = STUDY/'E4-reviews.jsonl'
# Selected by mechanism, before collecting answers in this experiment.
PAIRS = {'V001':'role', 'V028':'role', 'V025':'completeness', 'V081':'completeness'}


def panel():
    from versions.v32.study.build_independent_test import INVOICE, raw, item
    from versions.v32.study.bound_report import _candidate_parts
    designs = [
        ('completeness','Счёт за поверку манометра. Новый прибор покупать не будем.',
         ['поверка манометра'],['метрологическая поверка манометра'],['манометр']),
        ('completeness','Выставьте счёт за выездную диагностику компрессора под нагрузкой.',
         ['выездная диагностика компрессора под нагрузкой'],['диагностика компрессора под нагрузкой с выездом'],['диагностика компрессора']),
        ('completeness','Нужен счёт за оцинкованные крепления для кровли.',
         ['оцинкованные крепления для кровли'],['кровельные крепления с цинковым покрытием'],['крепления для кровли']),
        ('completeness','Счёт на единый комплект: зарядная станция с переходником.',
         ['зарядная станция с переходником'],['комплект из зарядной станции и переходника'],['зарядная станция']),
        ('completeness','Предмет оплаты — подготовка сети. В счёте отдельные позиции: прокладка кабеля и проверка изоляции.',
         ['прокладка кабеля','проверка изоляции'],['прокладка кабеля','проверка изоляции'],['прокладка кабеля']),
        ('role','Оформите счёт за настройку контроллера целиком за 3200 рублей. По часам не выставляем.',
         ['настройка контроллера'],['наладка контроллера'],['настройка контроллера']),
        ('role','Прошу счёт за калибровку стенда. Стоимость всей услуги 4700 рублей. Тариф за единицу не назначен.',
         ['калибровка стенда'],['калибровка стенда'],['калибровка стенда']),
    ]
    for n,(mechanism,text,gold,good,bad) in enumerate(designs,1):
        cid = f'WD-{n:02d}'
        messages = [dict(id='m1',role='user',text=text)]
        fields = {k:raw() for k in INVOICE}
        fields['subject'] = raw('подготовка сети' if n==5 else gold[0],[(1,text)])
        amount = {6:3200,7:4700}.get(n)
        if amount is not None:
            fields['amount_rub'] = raw(amount,[(1,text)])
        template = dict(case_id=cid,slice='controlled',messages=messages,document_type='invoice_draft',
                        target='items',mechanism=mechanism)
        snapshots = {}
        for variant,descriptions in [('correct',good),('wrong',bad)]:
            data = copy.deepcopy(fields)
            data['items'] = raw([item(d,price=amount if variant=='wrong' else None) for d in descriptions],[(1,text)])
            row = dict(template,candidate_id=f'wording:{cid}:{variant}',variant=variant,proposal={'fields':data})
            _,_,_,prepared = _candidate_parts(row)
            snapshots[variant] = prepared.model_dump(mode='json')
            yield row
        assert {k for k in snapshots['correct'] if snapshots['correct'][k]!=snapshots['wrong'][k]} == {'items'},cid


def inputs():
    dev = {r['case_id']:r['messages'] for r in rows(DEV)}
    approved = json.loads((STUDY/'jev-native-01/approved-inputs.json').read_text())
    if approved['candidate_sha256'] != sha(BUNDLE):
        raise ValueError('Historical approved dev bundle changed')
    bundle = rows(BUNDLE)
    candidates = []
    for row in bundle:
        cid = row['case_id']
        assert row['messages']==dev[cid],cid
        if row['proposal'] is not None and (row['slice']=='natural' or
                row['slice']=='controlled' and cid in PAIRS):
            row = dict(row)
            if row['slice']=='controlled':
                row['mechanism'] = PAIRS[cid]
            candidates.append(row)
    return candidates + list(panel())


def plan(row, variant):
    from versions.v32.study.bound_report import _candidate_parts
    from src.decision_architectures import prepared_plan
    messages,dt,proposal,prepared = _candidate_parts(row)
    state,base = prepared_plan('A1',messages,dt,proposal,prepared)['baseline']
    questions = copy.deepcopy(base)
    for k,q in questions.items():
        path,check = k.split('::')
        old = q['instructions']['question']
        if variant=='V1' and path.endswith('.description') and check=='value_wrong':
            q['instructions']['question'] = (
                f'Does {path} preserve every material detail of the selected billed line, including the kind of work? '
                + old.split('? ',1)[1])
        elif variant=='V2' and check=='value_wrong' and path.endswith('.unit_price_rub'):
            q['instructions']['question'] = (
                f'Does the dialogue support {path} as the price of one unit of this line? '+old.split('? ',1)[1])
        elif variant=='V2' and check=='value_wrong' and path in ('recipient_inn','recipient_account','recipient_bik','amount_rub'):
            role = {'recipient_inn':'the current buyer’s tax identifier','recipient_account':'the current buyer’s applicable account',
                    'recipient_bik':'the bank identifier for the current buyer’s applicable account',
                    'amount_rub':'the current invoice total' if dt=='invoice_draft' else 'the current requested transfer amount'}[path]
            q['instructions']['question'] = f'Is {path} supported specifically as {role}? '+old.split('? ',1)[1]
        elif variant=='V3' and check=='value_wrong' and path.startswith('items['):
            q['instructions']['question'] = (
                f'Is {path} correct for this billed line under the supplied rules? '
                'Match the current line and apply corrections and calculation semantics. '
                'Check only this attribute. Leave arithmetic and format to Python.')
    return state,questions,prepared.model_dump(mode='json')


async def checkpoint(row, method, folder, client, phase, *, profile):
    from src.hybrid_verifier import JevTypedClient, checked_answers
    from src.research_journal import write_json
    from src.verification import VerificationError
    from src.schemas.document_schemas import field_root
    from src.verifier_scores import error_probability
    from typesafe_sdk import TypeSafeError
    from httpx2 import HTTPError
    from versions.v32.study.bound_report import verdict_path
    target = verdict_path(folder,row['candidate_id'],method,profile)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return 'present'
    state,questions,_ = plan(row,method)
    try:
        with phase('verification'):
            answers = checked_answers(questions,await JevTypedClient(client).evaluate(state,questions))
    except (VerificationError, TypeSafeError, HTTPError, TimeoutError, ValueError) as error:
        write_json(target,dict(status='unavailable',error=type(error).__name__,candidate_id=row['candidate_id'],method=method))
        return 'unavailable'
    scores = {}
    for key,answer in answers.items():
        root = field_root(key.split('::')[0])
        scores[root] = max(scores.get(root,0),error_probability(answer['noul']))
    write_json(target,dict(status='complete',candidate_id=row['candidate_id'],method=method,scores=scores,
                           question_scores={k:error_probability(a['noul']) for k,a in answers.items()}))
    return 'complete'


def score(candidates, output):
    from scripts.final_study_transport import receipts
    from src.research_scoring import merge_review_catalogue, natural_detection, probability_metrics
    from src.research_journal import write_json
    from versions.v32.study.bound_report import verdict_path

    gold = {r['case_id']:r for r in rows(GOLD)}
    reviews = merge_review_catalogue([r for r in rows(REVIEWS)
                                      if r["contract"] == "3.2" and r["decision"] == "approved"])
    groups = {}
    calls = receipts(output/'receipts')
    report = {}
    bytes_by_variant = {}
    for method in VARIANTS:
        natural, controlled = [], []
        for row in candidates:
            path = verdict_path(output/'verdicts',row['candidate_id'],method,'native')
            if not path.exists():
                raise ValueError(f'Incomplete run: {method} {row["candidate_id"]}')
            result = json.loads(path.read_text())
            if (result['candidate_id'],result['method'])!=(row['candidate_id'],method):
                raise ValueError('Checkpoint identity mismatch')
            scores = result.get('scores',{})
            if row['slice']=='natural':
                _,_,fields = plan(row,'V0')
                natural.append(dict(case_id=row['case_id'],initial=dict(document_type=row['document_type'],fields=fields),
                                    prediction=None,verdicts=[dict(scores=scores)] if scores else []))
            else:
                target = row['target'].split('[',1)[0].split('.',1)[0]
                controlled.extend(dict(candidate_id=row['candidate_id'],field=k,score=v,
                    error=row['variant']=='wrong' and k==target, target=k==target,
                    mechanism=row['mechanism'],case_id=row['case_id']) for k,v in scores.items())
        labels = {row['case_id']:gold[row['case_id']] for row in natural}
        nat = natural_detection(natural,labels,reviews,.8,True,sweep=False)
        groups[method] = {
            'natural': [dict(candidate_id=x['case_id'],field=x['field'],score=x['score'],error=x['semantic_error'])
                        for x in nat['scores'] if x['semantic_error'] is not None],
            'controlled_roots': controlled,
            **{name:[x for x in controlled if x['target'] and x['mechanism']==name]
               for name in ('role','completeness')},
        }
        keys = {verdict_path(output/'verdicts',row['candidate_id'],method,'native').stem for row in candidates}
        logs = [x for x in calls if x['task_id'] in keys]
        delays = sorted(x['response']['elapsed_seconds'] for x in logs if x.get('response'))
        tokens, priced = 0,0
        for x in logs:
            try:
                usage = json.loads(x['response']['body'])['usage']
                tokens += usage['input_tokens']
                priced += 1
            except (TypeError,KeyError,ValueError):
                continue
        bytes_by_variant[method] = sum(len(x['request_body'].encode()) for x in logs)
        report[method] = dict(natural=nat, attempts=len(logs), priced=priced,input_tokens=tokens,
                              request_bytes=bytes_by_variant[method],known_jev_usd=tokens*.052/1e6,
                              median_http_seconds=median(delays) if delays else None,
                              p95_http_seconds=delays[(95*len(delays)+99)//100-1] if delays else None)
    comparison, deltas = {}, []
    for group in groups['V0']:
        indices = {m:{(x['candidate_id'],x['field']):x for x in groups[m][group]} for m in VARIANTS}
        common = set.intersection(*(set(i) for i in indices.values()))
        comparison[group] = dict(common_fields=len(common), methods={})
        for method,index in indices.items():
            own = [(row['score'],row['error']) for row in index.values()]
            paired = [(index[k]['score'],index[k]['error']) for k in sorted(common)]
            comparison[group]['methods'][method] = dict(scored=len(own),
                own=probability_metrics(own,.8,True,sweep=False),
                common=probability_metrics(paired,.8,True,sweep=False))
            if method!='V0':
                for k in sorted(common):
                    before,after = indices['V0'][k],index[k]
                    if before['error']!=after['error']:
                        raise ValueError('Inconsistent score truth')
                    deltas.append(dict(group=group,method=method,candidate_id=k[0],field=k[1],
                                       error=after['error'],baseline=before['score'],score=after['score'],
                                       delta=after['score']-before['score']))
    write_json(output/'report.json',dict(planned_per_variant=len(candidates),threshold=.8,
                                        comparison=comparison,telemetry=report))
    with (output/'paired-scores.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['group','method','candidate_id','field','error','baseline','score','delta'])
        writer.writeheader()
        writer.writerows(deltas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ('dry-run','live','score'):
        modes.add_argument('--'+mode,action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    output=args.output.resolve()
    rt=bootstrap(DEFAULT_RUNTIME)
    runner_path=ROOT/'versions/v32/study/run_architectures.py'
    spec=spec_from_file_location('_wording_dev_runner',runner_path)
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    candidates=inputs()
    signatures = {m:[] for m in VARIANTS}
    counts = dict.fromkeys(VARIANTS,0)
    for row in candidates:
        state,baseline,_=plan(row,'V0')
        for method in VARIANTS:
            new_state,questions,_=plan(row,method)
            assert state==new_state and list(questions)==list(baseline)
            for key, question in questions.items():
                reference=copy.deepcopy(question)
                reference['instructions']['question']=baseline[key]['instructions']['question']
                assert reference==baseline[key],(method,key)
                counts[method] += question!=baseline[key]
            signatures[method].append([row['candidate_id'],state,questions])
    from versions.v32.verdict_binding import json_digest
    cfg=dict(variants=list(VARIANTS),threshold=.8,concurrency=2,
             inputs={str(p.relative_to(ROOT)):sha(p) for p in (BUNDLE,DEV,GOLD,REVIEWS,runner_path,Path(__file__).resolve())},
             payload_sha256={m:json_digest(v) for m,v in signatures.items()})
    if args.dry_run:
        print(json.dumps(dict(natural=sum(r['slice']=='natural' for r in candidates),
                              controlled=sum(r['slice']=='controlled' for r in candidates),
                              http_without_retries=4*len(candidates),changed_questions=counts,
                              request_data_bytes={m:sum(len(json.dumps(x[1:],ensure_ascii=False).encode()) for x in v)
                                                  for m,v in signatures.items()},paid_calls_sent=0)))
        return 0
    if args.score:
        saved=json.loads((output/'config.json').read_text())
        # The original launcher has identical wire payloads. Its scorer used
        # both contract versions of the review catalogue.
        source = str(Path(__file__).resolve().relative_to(ROOT))
        legacy = '2a639d86a466b8a88a0b8d47d1d1e04bfad3619b88e134be3285634109bd5e0a'
        if saved.get('inputs', {}).get(source) == legacy:
            cfg['inputs'][source] = legacy
        if any(saved.get(k)!=v for k,v in cfg.items()):
            raise ValueError('Scoring inputs differ from run')
        score(candidates,output)
        return 0
    settings=rt.DecisionModelSettings(DECISION_MAX_RETRIES=0)
    if (settings.model,settings.base_url.rstrip('/'))!=('typesafe/jev-1.14','https://routerai.ru/api'):
        parser.error('Expected JEV 1.14 via RouterAI')
    settings=settings.model_copy(update={'input_price_per_million':.052,'output_price_per_million':0.})
    cfg['decision']=rt.record_settings(settings)
    result=asyncio.run(runner.run(output,candidates,settings,'native',2,cfg,resume=args.resume,
                                  methods=VARIANTS,checkpoint=checkpoint))
    print(json.dumps(result))
    return 2 if result['tasks'].get('provider_stop') else 0


if __name__=='__main__':
    raise SystemExit(main())
