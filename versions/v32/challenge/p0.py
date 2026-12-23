"""P0-only paired dev runner. Default is dry-run; --live is required for paid HTTP."""
import argparse
import asyncio
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUNTIME = ROOT / '.scratch/v32-final-low-strict-r2'
HERE = Path(__file__).resolve().parent
RELEASE = '7d22ebf9bbd5dbc1729355a9888a9e9aa96cc13ea988e89337e0cf5c6b8e7981'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def verify_manifest(directory):
    names = []
    for line in (directory/'manifest.sha256').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        target = (directory/name).resolve()
        if directory.resolve() not in target.parents or sha(target) != digest:
            raise ValueError(f'Manifest mismatch: {name}')
        names.append(name)
    return names


def bootstrap(runtime):
    if sha(runtime/'versions/v32/release.sha256') != RELEASE:
        raise ValueError('Expected the frozen v3.2 low/strict release')
    # Patched runtime files have their own digest list below, separate from the release sources.
    for line in (runtime/'versions/v32/release.sha256').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if sha(runtime/name) != digest:
            raise ValueError(f'Runtime release entry changed: {name}')
    for line in (HERE/'runtime.sha256').read_text().splitlines():
        digest,name=line.split(maxsplit=1)
        if sha(runtime/name)!=digest:
            raise ValueError(f'Patched runtime changed: {name}')
    sys.path.insert(0,str(runtime))
    from src.field_rules import CONTRACT_VERSION
    import src.field_rules
    if CONTRACT_VERSION != '3.2' or runtime.resolve() not in Path(src.field_rules.__file__).resolve().parents:
        raise ValueError('A different src runtime is already imported; use a fresh Python process')
    import httpx2
    from scripts.run_final_study import execute_round, record_settings, CURRENT
    from scripts.run_research import Job
    from src.main import InputCase
    from src.settings import LLMSettings, DecisionModelSettings
    from src.research_journal import ResearchExtractor, write_json
    from src.extraction import prepare_fields
    from src.schemas.extraction_schemas import ExtractionError
    return SimpleNamespace(**locals())


def profile_extractor(rt, profile):
    class ProfileExtractor(rt.ResearchExtractor):
        async def _complete_json(self,*args,**kwargs):
            try:
                return await super()._complete_json(*args,**kwargs)
            except Exception as error:
                task=rt.CURRENT.get()
                path=task['directory']/f"response-error-{task['ordinal']:03d}.json"
                data={'code':getattr(error,'code',type(error).__name__),
                      'phase':task['phase'],'error_type':type(error).__name__}
                if path.exists() and json.loads(path.read_text())!=data:
                    raise ValueError('Different response error on replay')
                if not path.exists():rt.write_json(path,data)
                replies=sorted(task['directory'].glob(f"{task['ordinal']:03d}-*.response.json"))
                if replies and json.loads(replies[-1].read_text()).get('status_code') in (400,404,422):
                    from scripts.final_study_transport import ProviderStop
                    raise ProviderStop('Incompatible route/request/schema profile; inspect the saved HTTP response') from error
                raise

        async def _send(self, payload):
            # Transport-only adaptation; system/user prompts and schemas are unchanged.
            return await super()._send({**payload, **profile['extra_body']})

        async def extract(self, messages, document_type, *args, **kwargs):
            result = await super().extract(messages, document_type, *args, **kwargs)
            if kwargs.get('previous_proposal') is None:
                try:
                    rt.prepare_fields(result, messages, document_type)
                except rt.ExtractionError as error:
                    task=rt.CURRENT.get()
                    path=task['directory']/f"python-initial-{task['ordinal']:03d}.json"
                    data={'code':error.code,'message':str(error),'note':'Diagnostic only; pipeline applies the same validator independently.'}
                    if path.exists() and json.loads(path.read_text()) != data:
                        raise ValueError('Different Python audit on replay')
                    if not path.exists():rt.write_json(path,data)
            return result
    return ProfileExtractor


def settings(rt, profile, key):
    return rt.LLMSettings(_env_file=None,LLM_API_KEY=key,LLM_MODEL=profile['model'],
        LLM_BASE_URL='https://routerai.ru/api/v1',LLM_API_PROTOCOL='openai',
        LLM_PROMPT_LANGUAGE='ru',LLM_RESPONSE_FORMAT='json_schema',LLM_JSON_MODE=False,
        LLM_TOKEN_LIMIT_PARAMETER='max_tokens',LLM_MAX_OUTPUT_TOKENS=16384,
        LLM_TIMEOUT_SECONDS=240,LLM_TEMPERATURE=None,LLM_MAX_RETRIES=0,
        LLM_RATE_LIMIT_RETRIES=0,LLM_MIN_REQUEST_INTERVAL_SECONDS=0,
        LLM_INPUT_PRICE_PER_MILLION=None,LLM_OUTPUT_PRICE_PER_MILLION=None)


def inputs(rt, sample, dataset):
    verify_manifest(dataset)
    if sample=='challenge':
        path=dataset/'cases.jsonl'
        annotations={x['case_id']:x for x in rows(dataset/'annotations.jsonl')}
        if len(annotations)!=30:raise ValueError('Expected exactly 30 challenge-dev rows')
        expected=set(annotations)
    else:
        path=ROOT/'data/v3.2/cases_dev.jsonl'
        pilot=json.loads((HERE/'pilot17.json').read_text())
        if sha(path)!=pilot['dialogues_sha256']:raise ValueError('Historical dev changed')
        expected=set(pilot['ids'])
    selected=[rt.InputCase.model_validate(x) for x in rows(path) if x['case_id'] in expected]
    if {c.case_id for c in selected} != expected or any(c.split!='dev' for c in selected):
        raise ValueError('Only the locked dev cohort is permitted; test is not a runner option')
    return selected,path


def runtime_hashes(runtime):
    files=[*sorted((runtime/'src').rglob('*.py')),*sorted((runtime/'scripts').rglob('*.py')),
           runtime/'data/form_templates.json',runtime/'uv.lock']
    return {str(p.relative_to(runtime)):sha(p) for p in files}


def public_config(rt,args,profile,cases,path):
    labelpath=args.dataset/'labels.jsonl' if args.sample=='challenge' else ROOT/'data/v3.2/labels_dev.jsonl'
    return {'experiment':'challenge-extractor-P0-v1','sample':args.sample,'contract':'3.2',
            'methods':['P0'],'verification':False,'threshold_reserved_for_future':.8,
            'profile':profile,'case_ids':[c.case_id for c in cases], 'input_sha256':sha(path),
            'llm':rt.record_settings(settings(rt,profile,'offline-placeholder')),
            'dataset_manifest_sha256':sha(args.dataset/'manifest.sha256'),
            'runtime_release_sha256':RELEASE,'runtime_files':runtime_hashes(args.runtime),
            'runner_sha256':sha(Path(__file__)), 'profiles_sha256':sha(HERE/'profiles.json'),
            'scoring_sha256':sha(HERE/'scoring.py'),'comparison_sha256':sha(HERE/'comparison.py'),
            'labels_sha256':sha(labelpath),
            'concurrency':args.concurrency,'classification_attempts':args.pipeline_attempts,
            'extraction_attempts':args.pipeline_attempts,'pipeline_attempts':args.pipeline_attempts,
            'transport_attempts':2,'maximum_http_attempts':4*args.pipeline_attempts*len(cases),
            'resume':'Successful HTTP responses and finalized case checkpoints are replayed; no quality retries.',
            'python':platform.python_version(),
            'packages':{n:importlib.metadata.version(n) for n in ('pydantic','pydantic-settings','httpx2','typesafe-sdk')}}


async def execute(rt,args,profile,cases,path,key,delegates=None):
    folder=args.output/profile['id']
    folder.mkdir(parents=True,exist_ok=True)
    cfg=public_config(rt,args,profile,cases,path)
    with (folder/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfgfile=folder/'config.json'
        if cfgfile.exists():
            if not args.resume:raise ValueError('Existing run requires --resume')
            if json.loads(cfgfile.read_text())!=cfg:raise ValueError('Incompatible resume configuration')
        else:
            if any(x.name!='.lock' for x in folder.iterdir()):
                raise ValueError('Refusing to attach a new config to orphaned run files')
            rt.write_json(cfgfile,cfg)
        class NoJev(rt.httpx2.AsyncBaseTransport):
            async def handle_async_request(self,request):
                raise AssertionError('P0 must never call Jev')
        transports={'luna':rt.httpx2.AsyncHTTPTransport(retries=0),'jev':NoJev()} if delegates is None else delegates
        llm=settings(rt,profile,key)
        dummy=rt.DecisionModelSettings(_env_file=None,DECISION_API_KEY='unused-in-P0',
            DECISION_MODEL='typesafe/jev-1.14',DECISION_BASE_URL='https://routerai.ru/api',
            DECISION_MAX_RETRIES=0)
        design={'methods':['P0'],'architectures':[],'luna_first_verdict':'reuse'}
        cohorts={'natural':[rt.Job(c,None) for c in cases]}
        execution=SimpleNamespace(round=1,concurrency=args.concurrency,
                                  luna_concurrency=args.concurrency,jev_concurrency=1)
        study_module = sys.modules['scripts.run_final_study']
        original_run_trial = study_module.run_trial
        async def run_with_attempt_limit(*call_args, **call_kwargs):
            call_kwargs['attempts'] = args.pipeline_attempts
            return await original_run_trial(*call_args, **call_kwargs)
        study_module.run_trial = run_with_attempt_limit
        try:
            result=await rt.execute_round(folder,execution,(llm,dummy),design,cohorts,
                               delegates=transports,extractor_cls=profile_extractor(rt,profile))
        finally:
            study_module.run_trial = original_run_trial
        if result!='complete':return result
        # No labels enter execute_round. Scoring happens only after candidates are frozen.
        from versions.v32.challenge.scoring import score
        report=score(rt,folder,args.dataset,args.sample)
        if report['provider_mismatches']:
            return 'provider_profile_mismatch'
        return result


def capture_payloads(rt,profile,cases,doctype):
    """Serialize real prompts without network; expected type is used only for planning."""
    from src.llm import AsyncLLMExtractor
    class Captured(Exception):pass
    class Capture(AsyncLLMExtractor):
        async def _request(self,payload):
            self.payload={**payload,**profile['extra_body']};raise Captured()
    async def collect():
        result=[]
        llm=Capture(settings(rt,profile,'offline-placeholder'))
        for case in cases:
            try:await llm.classify(case.messages)
            except Captured:result.append({'case_id':case.case_id,'role':'classification','payload':llm.payload})
            if doctype[case.case_id]!='none':
                try:await llm.extract(case.messages,doctype[case.case_id])
                except Captured:result.append({'case_id':case.case_id,'role':'initial_extraction','payload':llm.payload})
        return result
    return asyncio.run(collect())


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group();mode.add_argument('--live',action='store_true');mode.add_argument('--dry-run',action='store_true')
    p.add_argument('--sample',choices=['pilot17','challenge'],default='challenge')
    p.add_argument('--models',nargs='+',choices=['deepseek','qwen','qwen-no-reasoning-param','qwen27','qwen38-27b-chutes'],default=['deepseek','qwen'])
    p.add_argument('--runtime',type=Path,default=DEFAULT_RUNTIME)
    p.add_argument('--dataset',type=Path,default=ROOT/'data/challenge-v3.2-dev')
    p.add_argument('--output',type=Path,default=ROOT/'experiments/challenge-v32/p0-dev-01')
    p.add_argument('--concurrency',type=int,default=4)
    p.add_argument('--pipeline-attempts',type=int,choices=[1,2],default=2,
                   help='LLM pipeline attempts; 1 isolates first extraction without an LLM repair retry')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--capture-prompts',type=Path)
    args=p.parse_args(argv)
    if args.concurrency<1 or len(args.models)!=len(set(args.models)):p.error('Invalid concurrency/models')
    rt=bootstrap(args.runtime);cases,path=inputs(rt,args.sample,args.dataset)
    profiles=json.loads((HERE/'profiles.json').read_text())
    if not args.live:
        labelpath=args.dataset/'labels.jsonl' if args.sample=='challenge' else ROOT/'data/v3.2/labels_dev.jsonl'
        types={x['case_id']:x['document_type'] for x in rows(labelpath)}
        expected=sum(1+(types[c.case_id]!='none') for c in cases)
        summary={'paid_calls_sent':0,'sample':args.sample,'cases':len(cases),'models':{},'concurrency':args.concurrency}
        if args.capture_prompts:args.capture_prompts.mkdir(parents=True,exist_ok=True)
        for model in args.models:
            payloads=capture_payloads(rt,profiles[model],cases,types)
            summary['models'][model]={'expected_no_retry_http':expected,
                 'conservative_http_ceiling':4*args.pipeline_attempts*len(cases),
                 'serialized_request_bytes':sum(len(json.dumps(x['payload'],ensure_ascii=False).encode()) for x in payloads),
                 'profile':profiles[model],'prompts_identical_to_frozen_runtime':True}
            if args.capture_prompts:
                target=args.capture_prompts/f'{args.sample}-{model}.jsonl'
                if target.exists():raise ValueError('Do not overwrite prior prompt captures')
                target.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in payloads))
        print(json.dumps(summary,ensure_ascii=False,indent=2));return 0
    if args.capture_prompts:p.error('Capture planning requests only in dry-run')
    key=os.environ.get('ROUTERAI_API_KEY')
    if not key:p.error('Export ROUTERAI_API_KEY; .env is not read or modified')
    for model in args.models:
        status=asyncio.run(execute(rt,args,profiles[model],cases,path,key))
        print(model,status,flush=True)
        if status!='complete':return 2
    from versions.v32.challenge.comparison import compare
    compare(args.output)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
