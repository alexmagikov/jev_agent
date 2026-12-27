"""Run P0/P4/P5 using the frozen final runner on one Challenge cohort."""
import argparse
import asyncio
from collections import Counter
import fcntl
import json
from statistics import median
from pathlib import Path
from types import SimpleNamespace

from versions.v32.challenge.p0 import ROOT, DEFAULT_RUNTIME, bootstrap, rows, sha, verify_manifest

METHODS = ('P0', 'P4', 'P5')


def score(rt, dataset, output, reviews):
    from scripts.final_study_transport import receipts
    from src.research_scoring import natural_detection, quality_report, transitions
    from versions.v32.study.independent_scoring import paired_interval

    labels = {row['case_id']: row for row in rows(dataset/'labels.jsonl')}
    families = {r['case_id']: r['family'] for r in rows(dataset/('plan.jsonl' if dataset.name=='v3.2-independent-test-r2' else 'annotations.jsonl'))}
    folder = output/'checkpoints/natural/end-to-end'
    runs, predictions, report = {}, {}, {}
    catalogue = rows(reviews) if reviews else []
    for method in METHODS:
        records = {r['case_id']: r for p in folder.glob(f'*-{method}.json')
                   for r in [json.loads(p.read_text())]}
        if set(records) != set(labels):
            raise ValueError(f'{method}: incomplete checkpoints ({len(records)}/{len(labels)})')
        predictions[method] = {cid: r['prediction'] for cid,r in records.items() if r['prediction'] is not None}
        runs[method] = quality_report(labels,predictions[method],catalogue)
        runs[method]['metrics']['contract_version'] = '3.2'
        report[method] = {'quality':runs[method], 'changes_from_P0':transitions(labels,predictions['P0'],predictions[method],catalogue),
                          'outcomes':dict(Counter(r['status'] for r in records.values()))}

        if method != 'P0':
            report[method]['first_verdict_inside_end_to_end'] = natural_detection(
                list(records.values()), labels, catalogue, .8, True, sweep=False)

    telemetry = {}
    latencies = {}
    ledger = json.loads((output/'usage.json').read_text())
    for entry in receipts(output/'traces'):
        phase = entry['task_id'].split('/')[1]
        method = entry['task_id'].rsplit('-',1)[-1]
        key = f'{phase}/{method}/{entry["backend"]}'
        if dataset.name=='v3.2-independent-test-r2':
            key += '/' + json.loads(entry['request_body'])['model']
        totals = telemetry.setdefault(key, dict(attempts=0, priced=0, known_router_cost_rub=0., tokens={}))
        totals['attempts'] += 1
        response = entry.get('response')
        if not response:
            continue
        latencies.setdefault(key, []).append(response['elapsed_seconds'])
        try:
            usage = json.loads(response['body']).get('usage') or {}
        except (ValueError, AttributeError):
            continue
        for name,value in usage.items():
            if name.endswith('_tokens') and type(value) is int:
                totals['tokens'][name] = totals['tokens'].get(name,0)+value
        if type(usage.get('cost')) in (int,float):
            totals['priced'] += 1
            totals['known_router_cost_rub'] += usage['cost']
    comparisons = {}
    for a,b in [('P0','P4'),('P0','P5'),('P4','P5')]:
        comparisons[f'{a}/{b}'] = paired_interval(runs[a]['correctness']['semantic'],
                                                  runs[b]['correctness']['semantic'],families)
    for key, totals in telemetry.items():
        samples = sorted(latencies.get(key, []))
        totals['median_http_seconds'] = median(samples) if samples else None
        totals['p95_http_seconds'] = samples[(95*len(samples)+99)//100-1] if samples else None
        if '/jev/' in key and 'input_tokens' in totals['tokens']:
            rate = json.loads((output/'config.json').read_text())['decision']
            if rate.get('input_price_per_million') is not None and rate.get('output_price_per_million') is not None:
                totals['estimated_jev_usd'] = sum(totals['tokens'].get(f'{side}_tokens',0)*rate[f'{side}_price_per_million'] for side in ('input','output'))/1e6
        totals['attempts_without_reported_cost'] = totals['attempts'] - totals['priced']
    result = dict(execution=json.loads((output/'execution.json').read_text()) if (output/'execution.json').exists() else None, planned=len(labels), methods=report, paired=comparisons, usage=telemetry, ledger=ledger)
    if dataset.name=='v3.2-independent-test-r2':
        result['ledger_note'] = 'Legacy USD ledger assumes one LLM tariff. Use per-model RouterAI receipt costs for LLM and Jev token tariff separately.'
    rt.write_json(output/('report-reviewed.json' if reviews else 'report.json'),result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ('dry-run','live','score'):
        mode.add_argument('--'+name,action='store_true')
    parser.add_argument('--sample',choices=('dev','test','r2-qwen27','r2-qwen38'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--reviews',type=Path)
    parser.add_argument('--freeze-from',type=Path,help='Completed challenge P0 output for DeepSeek or Qwen9')
    args = parser.parse_args()
    rt = bootstrap(DEFAULT_RUNTIME)
    from scripts.run_final_study import THRESHOLD, Task, frozen_candidates
    from versions.v32.study.run_independent_final import final_settings, FinalExtractor
    assert THRESHOLD == .8
    qwen38 = args.sample == 'r2-qwen38'
    r2 = args.sample in ('r2-qwen27','r2-qwen38')
    concurrency = 2 if qwen38 else 4
    datasets = {'dev':'challenge-v3.2-dev','test':'challenge-v3.2-short-test','r2-qwen27':'v3.2-independent-test-r2','r2-qwen38':'v3.2-independent-test-r2'}
    dataset = ROOT/'data'/datasets[args.sample]
    profile = json.loads(Path(__file__).with_name('profiles.json').read_text())['qwen38-27b-chutes' if qwen38 else 'qwen27'] if r2 else None

    class QwenFreezeExtractor(FinalExtractor):
        async def _send(self, payload):
            if '/freeze/' in rt.CURRENT.get()['task_id']:
                from src.research_journal import ResearchExtractor
                return await ResearchExtractor._send(
                    self, {**payload, 'model':profile['model'], **profile['extra_body']})
            return await super()._send(payload)

    verify_manifest(dataset)
    manifest = sha(dataset/'manifest.sha256')
    expected_manifest = {
        'r2-qwen27':'ae7f892496531fc6862c27a9fadd0d349174215ecc8c01a31c38028223999247',
        'dev':'29121e9c53356d4d65496345352af9713605bb922c61b67b3188b16734d4b75a',
        'test':'eb14610026e7087c6764d4b27e6598ea4cf1d37f0c0d2ff582416c231b0bd6e1',
    }
    if manifest != expected_manifest['r2-qwen27' if r2 else args.sample]:
        parser.error('Dataset differs from the frozen Challenge release')
    cases = [rt.InputCase.model_validate(row) for row in rows(dataset/'cases.jsonl')]
    assert len({c.case_id for c in cases}) == len(cases) == (150 if r2 else {'dev':30,'test':60}[args.sample])
    assert all(c.split==('test' if r2 else args.sample) for c in cases)
    jobs = [rt.Job(case,None) for case in cases]
    freeze_sha = None
    if args.freeze_from:
        if args.sample != 'dev':
            parser.error('--freeze-from expects the existing challenge-dev P0 runner')
        source = args.freeze_from.resolve()
        metadata = json.loads((source/'config.json').read_text())
        if not (metadata['sample']=='challenge' and metadata['dataset_manifest_sha256']==manifest
                and metadata['input_sha256']==sha(dataset/'cases.jsonl')
                and metadata['case_ids']==[c.case_id for c in cases]
                and json.loads((source/'execution.json').read_text())['status']=='complete'
                and (source/'candidates.jsonl').is_file()):
            parser.error('Incompatible or incomplete source freeze')
        jobs = frozen_candidates([Task(1,'natural','freeze','P0',j) for j in jobs],source)
        freeze_sha = sha(source/'candidates.jsonl')
    if args.dry_run:
        print(json.dumps(dict(cases=len(jobs), concurrency=concurrency, methods=METHODS, threshold=THRESHOLD, manifest=manifest,
                              external_freeze=freeze_sha, extraction_model=profile['model'] if r2 else None, repair_model='deepseek/deepseek-v4.1-flash')))
        return
    if args.score:
        config = json.loads((args.output/'config.json').read_text())
        if config['manifest'] != manifest:
            parser.error('Dataset manifest differs from run')
        score(rt,dataset,args.output,args.reviews)
        return
    llm = final_settings()
    jev = rt.DecisionModelSettings(DECISION_MAX_RETRIES=0)
    if (llm.model,jev.model,jev.base_url.rstrip('/')) != (
            'deepseek/deepseek-v4.1-flash','typesafe/jev-1.14','https://routerai.ru/api'):
        parser.error('Expected DeepSeek and Jev via RouterAI')
    design = dict(methods=list(METHODS),architectures=[],luna_first_verdict='reuse')
    cfg = dict(manifest=manifest,release=sha(DEFAULT_RUNTIME/'versions/v32/release.sha256'),
               runner=sha(Path(__file__)), runtime=sha(Path(__file__).with_name('runtime.sha256')),
               freeze=freeze_sha,threshold=THRESHOLD, concurrency=concurrency, design=design,
               llm=rt.record_settings(llm), decision=rt.record_settings(jev))
    if r2:
        cfg['freeze_profile'] = profile
    args.output.mkdir(parents=True,exist_ok=args.resume)
    with (args.output/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path = args.output/'config.json'
        if path.exists():
            if not args.resume or json.loads(path.read_text()) != cfg:
                parser.error('Resume configuration differs')
        else:
            rt.write_json(path,cfg)
        if freeze_sha:
            target = args.output/'candidates.jsonl'
            if not target.exists():
                target.write_bytes((source/'candidates.jsonl').read_bytes())
            if sha(target)!=freeze_sha:
                raise ValueError('Local freeze differs')
        execution = SimpleNamespace(round=1,concurrency=concurrency,luna_concurrency=concurrency,jev_concurrency=concurrency,
                                    frozen_input=freeze_sha is not None)
        class DiagnosedTransport(rt.httpx2.AsyncHTTPTransport):
            async def handle_async_request(self, request):
                try:
                    response = await super().handle_async_request(request)
                    try:
                        await response.aread()
                    except BaseException:
                        await response.aclose()
                        raise
                    return response
                except (rt.httpx2.TransportError, TimeoutError, asyncio.CancelledError) as error:
                    task = rt.CURRENT.get()
                    # The existing journal writes the attempt before sending.
                    entries = sorted(task['directory'].glob(f"{task['ordinal']:03d}-[12].json"))
                    if entries:
                        rt.write_json(entries[-1].with_suffix('.transport-error.json'),
                                      dict(exception=type(error).__name__, phase=task['phase'],
                                           message=str(error)))
                    raise

        delegates = {name:DiagnosedTransport(retries=0) for name in ('luna','jev')} if qwen38 else None
        status = asyncio.run(rt.execute_round(args.output,execution,(llm,jev),design,{'natural':jobs}, delegates=delegates,
                                             extractor_cls=QwenFreezeExtractor if r2 else FinalExtractor))
        print(status)
        if status=='complete':
            score(rt,dataset,args.output,args.reviews)
        else:
            return 2


if __name__ == '__main__':
    raise SystemExit(main())
