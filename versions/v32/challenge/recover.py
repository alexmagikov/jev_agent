"""One technical recovery pass for the registered Challenge-test freeze."""
import argparse
import asyncio
import fcntl
import json
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from versions.v32.challenge.p0 import ROOT, DEFAULT_RUNTIME, bootstrap, rows, sha, verify_manifest
from versions.v32.challenge.run_study import score

SOURCE = ROOT/'experiments/challenge-v32/short-test-01'
DATA = ROOT/'data/challenge-v3.2-short-test'
PROTOCOL = Path(__file__).with_name('recovery.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ('live', 'dry-run', 'score'):
        mode.add_argument('--'+name, action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    if out == SOURCE or SOURCE in out.parents:
        parser.error('Recovery must use a separate directory')
    rt = bootstrap(DEFAULT_RUNTIME)
    from src.llm import LLMError
    from scripts import run_final_study as study
    from scripts.final_study_transport import ProviderStop, read_attempt, restored_response
    from versions.v32.study.run_independent_final import final_settings, FinalExtractor

    protocol = json.loads(PROTOCOL.read_text())
    ids = set(protocol['ids'])
    original = json.loads((SOURCE/'config.json').read_text())
    verify_manifest(DATA)
    if (sha(SOURCE/'candidates.jsonl') != protocol['freeze_sha256']
            or sha(DATA/'manifest.sha256') != original['manifest'] or study.THRESHOLD != .8):
        raise ValueError('Frozen inputs differ')
    jobs = [rt.Job(rt.InputCase.model_validate(c),None) for c in rows(DATA/'cases.jsonl') if c['case_id'] in ids]
    design = dict(methods=['P0','P4','P5'],architectures=[],luna_first_verdict='reuse')
    stages = {}
    for job in jobs:
        task = study.Task(1,'natural','freeze','P0',job)
        path = task.location(SOURCE/'traces')
        previous = [read_attempt(p) for p in sorted(path.glob('[0-9][0-9][0-9]-[12].json'))]
        successful = [r for r in previous if r['response'] is not None]
        if len(successful)>1 or any(r['phase']!='classification' or r['response']['status_code']!=200 for r in successful):
            raise ValueError(f'Unexpected archived response in {task.key}')
        stages[task.key] = successful[0] if successful else None
    if args.dry_run:
        print(dict(selected=len(jobs), classifications=sum(r is None for r in stages.values()),
                   replayed=sum(r is not None for r in stages.values()), extractions_at_most=len(jobs)))
        return 0
    if args.score:
        if json.loads((out/'execution.json').read_text())['status'] != 'complete':
            parser.error('Resume recovery before scoring')
        with TemporaryDirectory() as tmp:
            merged = Path(tmp)
            for phase in ('end-to-end',):
                target = merged/'checkpoints/natural'/phase
                target.mkdir(parents=True)
                for source in (SOURCE,out):
                    for path in (source/'checkpoints/natural'/phase).glob('*.json'):
                        cid = json.loads(path.read_text())['case_id']
                        if (cid in ids) == (source == out):
                            shutil.copyfile(path,target/path.name)
            for source in (SOURCE,out):
                for path in (source/'traces').rglob('*.json'):
                    target = merged/'traces'/source.name/path.relative_to(source/'traces')
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(path,target)
            ledger = {key:json.loads((source/'usage.json').read_text())
                      for key,source in [('original',SOURCE),('recovery',out)]}
            rt.write_json(merged/'usage.json',ledger)
            score(rt,DATA,merged,SOURCE/'semantic-reviews.jsonl')
            result = json.loads((merged/'report-reviewed.json').read_text())
            result['original'] = json.loads((SOURCE/'report-reviewed.json').read_text())
            recovered = rows(out/'candidates.jsonl')
            result['recovery'] = dict(planned=len(recovered), no_document=sum(
                (r.get('decision') or {}).get('document_type')=='none' and r.get('initial') is not None for r in recovered),
                available=sum(r.get('seed_proposal') is not None for r in recovered),
                freeze_outcomes={r['case_id']:r['status'] for r in recovered})
            for method in design['methods']:
                metric = result['methods'][method]['quality']['correctness']
                result['recovery'][method] = {
                    k:dict(correct=sum(v[cid] is True for cid in ids), unresolved=sum(v[cid] is None for cid in ids))
                    for k,v in metric.items()}
            rt.write_json(out/'report-combined.json',result)
        return 0

    llm,jev = final_settings(),rt.DecisionModelSettings(DECISION_MAX_RETRIES=0)
    if rt.record_settings(llm)!=original['llm'] or rt.record_settings(jev)!=original['decision']:
        parser.error('Model settings differ from the original round')

    base = study.JournalTransport
    original_work_for = study.work_for

    def recovery_work(round_number, sample, selected, design):
        for task in original_work_for(round_number,sample,selected,design):
            if task.mode == 'end-to-end':
                yield task
    failures = 0

    class RecoveryTransport(base):
        async def handle_async_request(self,request):
            nonlocal failures
            task = study.CURRENT.get()
            if '/freeze/' not in task['task_id']:
                return await super().handle_async_request(request)
            phase = task['phase']
            if phase not in ('classification','initial_extraction'):
                raise LLMError('Recovery does not issue additional extraction or repair requests')
            body = await request.aread()
            digest = hashlib.sha256(body).hexdigest()
            archived = stages[task['id']] if phase=='classification' else None
            if archived:
                if (archived['body_sha256'],archived['url']) != (digest,str(request.url)):
                    raise ValueError('Archived classification request differs')
                task['ordinal'] += 1
                task['reused_calls'] += 1
                return restored_response(request,archived['response'])

            marker = task['directory']/f'recovery-{phase}.json'
            if marker.exists():
                task['ordinal'] += 1
                path = task['directory']/f"{task['ordinal']:03d}-1.json"
                if path.exists():
                    old = read_attempt(path)
                    if (old['body_sha256'],old['url'],old['phase']) != (digest,str(request.url),phase):
                        raise ValueError('Recovery request differs from the saved attempt')
                    if old['response'] is not None:
                        return restored_response(request,old['response'])
                raise LLMError('Recovery attempt already spent for this stage')
            if failures >= protocol['stop_after_consecutive_failures']:
                raise ProviderStop('Consecutive freeze transport failures')
            return await super().handle_async_request(request)

    class FreezeGate(rt.httpx2.AsyncHTTPTransport):
        async def handle_async_request(self, request):
            nonlocal failures
            task = study.CURRENT.get()
            if '/freeze/' not in task['task_id']:
                return await super().handle_async_request(request)
            if failures >= protocol['stop_after_consecutive_failures']:
                raise ProviderStop('Consecutive freeze transport failures')
            path = task['directory']
            phase = task['phase']
            marker = path/f'recovery-{phase}.json'
            if marker.exists():
                raise LLMError('Recovery attempt already spent for this stage')
            rt.write_json(marker,{'status':'started'})
            try:
                response = await super().handle_async_request(request)
                try:
                    await response.aread()
                except BaseException:
                    await response.aclose()
                    raise
            except rt.httpx2.TransportError as exc:
                failures += 1
                rt.write_json(marker,{'status':'transport_error','exception':type(exc).__name__,'message':str(exc)})
                raise LLMError(f'Recovery transport failure: {type(exc).__name__}') from exc
            failures = 0
            return response

    cfg = dict(protocol=sha(PROTOCOL),runner=sha(Path(__file__)),original=sha(SOURCE/'config.json'))
    out.mkdir(parents=True,exist_ok=args.resume)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path = out/'recovery-config.json'
        if path.exists() and (not args.resume or json.loads(path.read_text())!=cfg):
            parser.error('Recovery configuration differs')
        if not path.exists():
            rt.write_json(path,cfg)
        study.JournalTransport = RecoveryTransport
        study.work_for = recovery_work
        try:
            execution = SimpleNamespace(round=1,concurrency=2,luna_concurrency=2,jev_concurrency=2)
            result = asyncio.run(rt.execute_round(out,execution,(llm,jev),design,{'natural':jobs},
                delegates={'luna':FreezeGate(retries=0),'jev':rt.httpx2.AsyncHTTPTransport(retries=0)},
                extractor_cls=FinalExtractor))
        finally:
            study.JournalTransport = base
            study.work_for = original_work_for
    print(result)
    return 0 if result=='complete' else 2


if __name__=='__main__':
    raise SystemExit(main())
