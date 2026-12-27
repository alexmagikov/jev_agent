"""Analyze checkpointed dev P0–P5 verdicts and repairs, offline."""
import json
from collections import Counter
from pathlib import Path
from statistics import median

from scripts.final_study_transport import receipts
from src.research_scoring import controlled_report, matching_reviews, merge_review_catalogue, natural_detection, quality_report
from src.semantic_metrics import compare_field, snapshot

import argparse
from src.main import InputCase
from versions.v32.study.independent_scoring import (
    PRIMARY_COMPARISONS, SECONDARY_COMPARISONS, controlled_review, field_changes, paired_interval,
)
from versions.v32.study.run_independent_final import inputs
from versions.v32.prepare import sha256

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--run", type=Path, required=True)
parser.add_argument("--reviews", type=Path)
opts = parser.parse_args()
out = opts.run
manifest, _ = inputs(opts.dataset)
config = json.loads((out / 'config.json').read_text())
if config["dataset_manifest_sha256"] != sha256(manifest) or config["threshold"] != 0.8:
    raise ValueError("Run and holdout fingerprints differ")
execution = json.loads((out / 'execution.json').read_text())
if execution["status"] != "complete":
    raise ValueError("Score a completed run")
def rows(name):
    return [json.loads(x) for x in (opts.dataset / name).read_text().splitlines()]
bundle = [{"case_id":x["case_id"],"slice":"natural"} for x in rows("cases.jsonl")]
bundle += [{"case_id":x["case_id"],"slice":"controlled","variant":v,"target":x["target"]}
           for x in rows("controlled.jsonl") for v in ("correct","wrong")]
bundle += [{"case_id":x["case_id"],"slice":"clean"} for x in rows("clean.jsonl")]
labels = {x["case_id"]:x for x in rows("labels.jsonl")}
reviews = [json.loads(x) for x in opts.reviews.read_text().splitlines()] if opts.reviews else []
cases = {x["case_id"]: InputCase.model_validate(x) for x in rows("cases.jsonl")}
families = {x["case_id"]: x["family"] for x in rows("plan.jsonl")}
mutation_reviews = [
    controlled_review(cases[x["case_id"]], labels[x["case_id"]], x)
    for x in rows("controlled.jsonl")
]


def catalogue(gold, *sets, controlled=False):
    candidates = merge_review_catalogue(reviews, mutation_reviews if controlled else ())
    return merge_review_catalogue(*(matching_reviews(gold, predictions, candidates) for predictions in sets))


def read_checkpoints(sample, mode, method):
    return [x for p in sorted((out/'checkpoints'/sample/mode).glob(f'*-{method}.json'))
            if (x:=json.loads(p.read_text()))['method']==method]

def telemetry(sample, method, mode):
    files=(out/'traces'/sample/mode).glob(f'*-{method}')
    logs=[r for f in files for r in receipts(f)]
    latencies=[]; usage=Counter(); phases=Counter(); http=Counter()
    for r in logs:
        phases[r['backend']+'/'+r['phase']]+=1
        response=r.get('response')
        if response is None:
            http['no_response']+=1
            continue
        http[str(response['status_code'])]+=1
        latencies.append(response['elapsed_seconds'])
        try:
            u=json.loads(response['body']).get('usage',{})
        except (ValueError, KeyError):
            continue
        usage.update({r['backend']+'/'+k:v for k,v in u.items() if k.endswith('tokens') and type(v) is int})
    return dict(attempts=len(logs), phases=dict(phases), statuses=dict(http), tokens=dict(usage),
                median_http_seconds=median(latencies) if latencies else None,
                p95_http_seconds=sorted(latencies)[(95*len(latencies)+99)//100-1] if latencies else None)

def prediction(r,key):
    return r.get(key)

def cell(sample, variant, method):
    planned={x['case_id'] for x in bundle if x['slice']==sample and
             (sample!='controlled' or x['variant']==variant)}
    gold={k:v for k,v in labels.items() if k in planned}
    rows=[r for r in read_checkpoints(sample,'end-to-end',method) if sample!='controlled' or r['variant']==variant]
    initial={r['case_id']:prediction(r,'initial') for r in rows if prediction(r,'initial') is not None}
    final={r['case_id']:prediction(r,'prediction') for r in rows if prediction(r,'prediction') is not None}
    controlled = sample == "controlled" and variant == "wrong"
    rev = catalogue(gold, initial, final, controlled=controlled)
    report = quality_report(gold, final, catalogue(gold, final, controlled=controlled))
    changes, aggregate = field_changes(gold, initial, final, rev)
    states = {r["case_id"]: r["status"] for r in rows}
    for change in changes:
        change["status"] = states[change["case_id"]]
    return dict(planned=len(planned),checkpointed=len(rows),outcomes=dict(Counter(r['status'] for r in rows)),
                technical_failures=[dict(case_id=r['case_id'],status=r['status'],code=r.get('failure_code')) for r in rows
                                    if r['status'] not in ('complete','no_document')],
                initial=quality_report(gold,initial,catalogue(gold,initial,controlled=controlled)),final=report,
                transitions=aggregate,changes=changes)

result={'execution':execution,'slices':{}}
summary=[]
for sample in ('natural','controlled','clean'):
    result['slices'][sample]={}
    golden={x['case_id']:labels[x['case_id']] for x in bundle if x['slice']==sample}
    for method in (f'P{i}' for i in range(6)):
        first=read_checkpoints(sample,'first-verdict',method)+read_checkpoints(sample,'first-verdict-derived',method)
        e2e=read_checkpoints(sample,'end-to-end',method)
        expected={(x['case_id'],x.get('variant','natural')) for x in bundle if x['slice']==sample}
        for records in (first,e2e):
            if len(records)!=len(expected) or {(r['case_id'],r['variant']) for r in records}!=expected:
                raise ValueError(f'Incomplete or mismatched matrix for {sample}/{method}')
        before={r['case_id']:r['initial'] for r in first if r.get('initial') is not None}
        detect=(controlled_report(first,golden,.8,method in ('P4','P5'),sweep=False) if sample=='controlled'
                else natural_detection(first,golden,catalogue(golden,before),.8,method in ('P4','P5'),sweep=False))
        metrics = detect['targets'] if sample=='controlled' else detect['semantic_reviewed']
        if sample == 'controlled':
            plan_pos=len(golden)
            plan_neg=len(golden)
            unresolved=0
        else:
            # Natural truth is defined only for the frozen, available draft.
            # Missing inputs and unresolved fields are outside the known sign totals.
            known=[]; unresolved=0
            fixed={r['case_id']:r['initial'] for r in read_checkpoints(sample,'end-to-end','P0') if r['initial'] is not None}
            override={(x['case_id'],x['field']):x['equivalent'] for x in catalogue(golden,fixed)}
            for cid,g in golden.items():
                a=fixed.get(cid)
                for k,v in g['fields'].items():
                    if not a or a['document_type'] != g['document_type']:
                        unresolved+=1
                        continue
                    sem=override.get((cid,k),compare_field(g['document_type'],k,v,a['fields'].get(k))[-1])
                    if sem is None: unresolved+=1
                    else: known.append(sem)
            plan_pos=known.count(False)
            plan_neg=known.count(True)
        known_scored=sum(metrics[k] for k in ('tp','tn','fp','fn'))
        plan = dict(positive=plan_pos,negative=plan_neg,unknown_truth=unresolved,
                    scored=known_scored, scored_fraction=known_scored/(plan_pos+plan_neg+unresolved)
                    if plan_pos+plan_neg+unresolved else None,
                    recall=metrics['tp']/plan_pos if plan_pos else None,
                    false_positive_fraction=metrics['fp']/plan_neg if plan_neg else None)
        detect['full_plan']=plan
        detect['full_plan']['precision_at_observed_flags']=metrics.get('precision')
        detect['full_plan']['f1']=2*metrics['tp']/(2*metrics['tp']+metrics['fp']+plan_pos-metrics['tp']) if metrics['tp']+metrics['fp']+plan_pos else None
        observed={}
        for variant in (('correct','wrong') if sample=='controlled' else (sample,)):
            q=cell(sample,variant,method)
            observed[variant]=q
            m=q['final']['metrics']; s=m['semantic']
            tr=q['transitions']['semantic']
            before=q['initial']['metrics']['semantic']
            fields=sum(s[k] for k in ('fields_correct','fields_incorrect','fields_unresolved'))
            accepted=m['acceptance']['accepted_cases']
            summary.append((sample,variant,method,f"{q['checkpointed']}/{q['planned']}",
                            f"{before['documents_correct']} → {s['documents_correct']}/{q['planned']}",
                            s['documents_unresolved'],f"{before['fields_correct']} → {s['fields_correct']}/{fields}",
                            f"{accepted}/{q['planned']}",tr['corrected'],tr['spoiled'],len(q['technical_failures'])))
        result['slices'][sample][method]=dict(variants=observed,detection=detect,
                usage={mode:telemetry(sample,method,mode) for mode in ('end-to-end','first-verdict')})
        if sample == "controlled":
            correct = observed["correct"]["final"]["correctness"]["semantic"]
            repaired = observed["wrong"]["final"]["correctness"]["semantic"]
            pair_pass = sum(correct[cid] is True and repaired[cid] is True for cid in golden)
            pair_pending = sum(None in (correct[cid], repaired[cid]) and
                               False not in (correct[cid], repaired[cid]) for cid in golden)
            result["slices"][sample][method]["semantic_end_to_end_pairs"] = {
                "passed": pair_pass, "unresolved": pair_pending, "planned": len(golden),
            }
            detect.pop("final_pair_correct_all_planned", None)
            for block in detect["mechanisms"].values():
                for entry in block["details"]:
                    entry.pop("final_pair_correct", None)
natural = {
    method: block["variants"]["natural"]["final"]["correctness"]["semantic"]
    for method, block in result["slices"]["natural"].items()
}
result["paired_natural"] = {
    f"{a}→{b}": {"primary": (a,b) in PRIMARY_COMPARISONS,
                 **paired_interval(natural[a], natural[b], families)}
    for a,b in (*PRIMARY_COMPARISONS, *SECONDARY_COMPARISONS)
}
def write(name,data):
    target=out/('final-'+name)
    temp=target.with_suffix('.tmp')
    temp.write_text(data)
    temp.replace(target)
write('report.json',json.dumps(result,ensure_ascii=False,indent=2)+'\n')
lines=['# DeepSeek v3.2 P0–P5 · независимый test','','Статус: '+result['execution']['status'],'',
       '| Срез | Вариант | Метод | Чекпойнты / план | Сем. документы до → после | Нерешённые | Сем. поля до → после | Выданы без оговорок | Исправлено | Регрессии | Тех. исходы |',
       '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
lines.extend('| '+' | '.join(map(str,row))+' |' for row in summary)
lines.extend(['', '## Парные различия natural', '',
    '| Сравнение | Первичное | Разобрано / план | Δ точности, п.п. | Кластерный 95% интервал, п.п. | Семейный 99% интервал, п.п. |',
    '|---|---|---:|---:|---:|---:|'])
def percent(x):
    return '—' if x is None else f'{100*x:.2f}'

def interval_text(values):
    return '—' if values is None else ' … '.join(map(percent, values))

for comparison, paired in result["paired_natural"].items():
    lines.append(f"| {comparison} | {'да' if paired['primary'] else 'нет'} | {paired['paired']}/{paired['planned']} | "
                 f"{percent(paired['delta'])} | {interval_text(paired['ci95'])} | "
                 f"{interval_text(paired['ci99']) if paired['primary'] else '—'} |")
lines.extend(['', '## Первый вердикт и запросы', '',
    '| Срез | Метод | TP / FP / TN / FN | F1 | Пары | HTTP end-to-end / отдельный first-verdict | Медиана / p95 HTTP end-to-end, с | Токены end-to-end |',
    '|---|---|---:|---:|---:|---:|---:|---|'])
def fmt(x):
    return '—' if x is None else f'{x:.3f}'
for sample, methods in result['slices'].items():
    for method, block in methods.items():
        d=block['detection']
        m=d['targets'] if sample=='controlled' else d['semantic_reviewed']
        e=block['usage']['end-to-end']; first=block['usage']['first-verdict']
        counts=' / '.join(str(m[k]) for k in ('tp','fp','tn','fn'))
        tokens=', '.join(f"{k}={v}" for k,v in sorted(e['tokens'].items())) or '—'
        lines.append(f"| {sample} | {method} | {counts} | {fmt(m.get('f1'))} | {fmt(d.get('pair_success_all_planned'))} | {e['attempts']} / {first['attempts']} | {fmt(e['median_http_seconds'])} / {fmt(e['p95_http_seconds'])} | {tokens} |")
lines.extend(['', '## Покейсные изменения полей', '',
    'Семантические оценки, которые требуют независимого разбора, отмечены как unresolved. Невыдачи учтены отдельно и не считаются исправлениями.',
    '', '| Срез | Вариант | Метод | Кейс | Поле | Исходное | Итог | Решение |',
    '|---|---|---|---|---|---|---|---|'])
def value(field):
    if field is None: return '—'
    return json.dumps(snapshot(field),ensure_ascii=False).replace('|','&#124;')
for sample, methods in result['slices'].items():
    for method, block in methods.items():
        for variant, section in block['variants'].items():
            for case in section['changes']:
                lines.append('| '+' | '.join((sample,variant,method,case['case_id'],case['field'],
                              value(case['before']),value(case['after']),case['change']))+' |')
write('report.md','\n'.join(lines)+'\n')
