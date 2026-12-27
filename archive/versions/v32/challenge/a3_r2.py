"""Verification-only A3 Diagnostic Choice on the archived Qwen3.8 r2 freeze."""
import argparse
import asyncio
import csv
import json
from importlib.util import module_from_spec, spec_from_file_location
from inspect import signature
from pathlib import Path
from statistics import median

from versions.v32.challenge.p0 import ROOT, DEFAULT_RUNTIME, bootstrap, rows, sha, verify_manifest

SOURCE = ROOT / 'experiments/challenge-v32/r2-qwen38-01'
DATA = ROOT / 'data/v3.2-independent-test-r2'
THRESHOLD = .8


def compare(output, archived, scored):
    from src.research_scoring import probability_metrics
    from scripts.final_study_transport import receipts

    series = {'A3': scored['metrics']['scores']}
    for method in ('P4', 'P5'):
        series[method] = archived['methods'][method]['first_verdict_inside_end_to_end']['scores']
    indices = {m: {(row['case_id'], row['field']): row for row in values}
               for m, values in series.items()}
    common = set.intersection(*(set(index) for index in indices.values()))
    if any(len(index) != len(series[m]) for m, index in indices.items()):
        raise ValueError('Duplicate scored field')
    if any({indices[m][key]['semantic_error'] for m in indices} not in ({True}, {False}) for key in common):
        raise ValueError('Inconsistent or unresolved common truth')

    scores = {}
    sweep = []
    for method, index in indices.items():
        points = [(index[k]['score'], index[k]['semantic_error']) for k in sorted(common)]
        scores[method] = probability_metrics(points, THRESHOLD, True, sweep=False)
        for t in range(101):
            q = probability_metrics(points, t/100, False, sweep=False)
            sweep.append(dict(method=method, threshold=t/100, **q, flagged=q['tp']+q['fp']))
    baseline_keys = indices['P4'].keys() & indices['P5'].keys()
    errors = [dict(case_id=k[0], field=k[1], scores={
        m: index[k]['score'] if k in index else None for m, index in indices.items()})
        for k in sorted(baseline_keys) if indices['P4'][k]['semantic_error'] is True]
    if len(errors) != 12:
        raise ValueError('Expected the 12 previously adjudicated baseline errors')
    types = {'I32-051':'line_total_as_unit_price','I32-052':'line_total_as_unit_price',
             'I32-055':'line_total_as_unit_price'}
    for row in errors:
        row['type'] = ('vat_total' if row['field']=='amount_rub'
                       else types.get(row['case_id'],'printing_service_omitted'))

    logs = receipts(output/'receipts')
    delays = sorted(row['response']['elapsed_seconds'] for row in logs if row.get('response'))
    telemetry = dict(attempts=len(logs), responses=len(delays),
                     median_http_seconds=median(delays) if delays else None,
                     p95_http_seconds=delays[(95*len(delays)+99)//100-1] if delays else None,
                     ledger=json.loads((output/'usage.json').read_text()))
    return dict(threshold=THRESHOLD, common_fields=len(common),
                common_positive_fields=sum(indices['P4'][k]['semantic_error'] for k in common),
                common_metrics=scores, earlier_errors=errors, native_A3=scored,
                A3_telemetry=telemetry, archived_baseline_usage=archived['usage']), sweep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ('dry-run','live','score'):
        modes.add_argument('--'+mode,action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    if output == SOURCE or SOURCE in output.parents:
        parser.error('Choose a separate output directory')
    rt = bootstrap(DEFAULT_RUNTIME)
    # Use the subset-aware orchestration entry point with frozen runtime imports.
    runner_path = ROOT/'versions/v32/study/run_architectures.py'
    spec = spec_from_file_location('_jev_a3_study_runner', runner_path)
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    run = runner.run
    signature(run).bind(None, None, None, 'native', 2, {}, methods=('A3',))
    from versions.v32.study.bound_report import _candidate_parts, score_batch
    from src.decision_architectures import prepared_plan

    verify_manifest(DATA)
    manifest = sha(DATA/'manifest.sha256')
    source = json.loads((SOURCE/'config.json').read_text())
    if (source['manifest'] != manifest or manifest !=
            'ae7f892496531fc6862c27a9fadd0d349174215ecc8c01a31c38028223999247'
            or source['freeze_profile']['model'] != 'qwen/qwen3.8-27b'
            or source['threshold'] != THRESHOLD
            or json.loads((SOURCE/'execution.json').read_text())['status'] != 'complete'):
        raise ValueError('Expected the completed Qwen3.8 r2 run')

    cases = {c['case_id']: c for c in rows(DATA/'cases.jsonl')}
    seeds = {c['case_id']: c for c in rows(SOURCE/'candidates.jsonl')}
    if cases.keys() != seeds.keys() or len(cases) != 150:
        raise ValueError('Freeze cohort differs')
    candidates = []
    questions = 0
    for cid, case in cases.items():
        seed = seeds[cid]
        if not seed.get('seed_proposal') or not seed.get('initial'):
            continue
        row = dict(candidate_id=cid, case_id=cid, slice='natural', messages=case['messages'],
                   document_type=seed['decision']['document_type'], proposal=seed['seed_proposal'])
        messages, dt, proposal, fields = _candidate_parts(row)
        # Python review flags describe issuance, not the proposal sent to A3.
        def content(values):
            return {key:{k:v for k,v in field.items() if k!='validation_status'}
                    for key,field in values.items()}
        if (seed['initial']['document_type'] != dt
                or content(seed['initial']['fields']) != content(fields.model_dump(mode='json'))):
            raise ValueError(f'Candidate replay differs for {cid}')
        _, query = prepared_plan('A3',messages,dt,proposal,fields)['diagnostic']
        questions += len(query)
        candidates.append(row)
    if len(candidates) != 135:
        raise ValueError('Expected 135 validated frozen candidates')
    paths = [SOURCE/'candidates.jsonl', SOURCE/'semantic-reviews.jsonl', SOURCE/'report-reviewed.json',
             DEFAULT_RUNTIME/'src/decision_architectures.py',
             Path(__file__).resolve(), ROOT/'versions/v32/study/run_architectures.py',
             ROOT/'versions/v32/study/architectures.py', ROOT/'versions/v32/study/bound_report.py']
    cfg = dict(method='A3', context='native', threshold=THRESHOLD, concurrency=2, dataset=manifest,
               inputs={str(path.relative_to(ROOT)):sha(path) for path in paths})
    if args.dry_run:
        print(json.dumps(dict(dialogues=150, non_document=10, unavailable_seed=5, tasks=len(candidates), questions=questions, paid_calls_sent=0)))
        return 0
    if args.score:
        if not (output/'config.json').is_file():
            parser.error('No saved run. Start with --live before scoring.')
        saved = json.loads((output/'config.json').read_text())
        if any(saved.get(key)!=value for key,value in cfg.items()):
            raise ValueError('Run inputs differ')
        labels = {row['case_id']:row for row in rows(DATA/'labels.jsonl')}
        review = rows(SOURCE/'semantic-reviews.jsonl')
        scored = asyncio.run(score_batch(candidates,'A3',output/'verdicts',labels,reviews=review))['natural']
        archived = json.loads((SOURCE/'report-reviewed.json').read_text())
        report,sweep = compare(output,archived,scored)
        rt.write_json(output/'report.json',report)
        with (output/'threshold-diagnostic.csv').open('w') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(sweep[0]))
            writer.writeheader()
            writer.writerows(sweep)
        print(json.dumps(report['common_metrics']))
        return 0
    settings = rt.DecisionModelSettings(DECISION_MAX_RETRIES=0)
    if (settings.model, settings.base_url.rstrip('/')) != ('typesafe/jev-1.14','https://routerai.ru/api'):
        parser.error('Expected JEV 1.14 via RouterAI')
    settings = settings.model_copy(update={'input_price_per_million':.052,'output_price_per_million':0.})
    cfg['decision'] = rt.record_settings(settings)
    result = asyncio.run(run(output,candidates,settings,'native',2,cfg,resume=args.resume,methods=('A3',)))
    print(json.dumps(result))
    return 2 if result['tasks'].get('provider_stop') else 0


if __name__ == '__main__':
    raise SystemExit(main())
