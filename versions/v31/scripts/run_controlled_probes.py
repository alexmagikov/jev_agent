"""Controlled Jev experiment. Local preflight by default; --live permits paid calls.
One prepared clean draft and one single-mutation draft per pair. No LLM
classification, extraction, repair, gold labels or mutation metadata in requests.
"""
import argparse
import asyncio
from collections import Counter
from contextlib import AsyncExitStack
from copy import deepcopy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from src.cases.document_type import DocumentMessage
from src.extraction import ExtractionProposal, typed_proposal, prepare_fields
from src.metrics import exact_document, field_matches, target_path_matches
from src.verification import VERIFIER_ARCHITECTURES, VERIFIER_VARIANT, build_verification_questions, verify_fields
from src.audit_scoring import NOUL_SEMANTICS, round_error_scores
from src.field_rules import CONTRACT_VERSION

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/v3'


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def index(rows):
    result = {r['case_id']:r for r in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate case_id')
    return result


def preflight(cases, labels, plan, pairs):
    """Use repository Pydantic models and Python validation before spending money."""
    cases, labels, plan = map(index, (cases, labels, plan))
    index(pairs)
    if not pairs:
        raise ValueError('Empty probe set')
    result=[]
    for i, pair in enumerate(pairs):
        cid=pair['case_id']; gold=labels[cid]; dt=gold['document_type']; info=plan[cid]['jev_probe']
        path=info['path']; root=path.split('[',1)[0].split('.',1)[0]
        if dt not in ('invoice_draft','transfer_draft') or root not in pair['correct']:
            raise ValueError(f'Unsupported target: {cid}/{path}')
        messages=[DocumentMessage.model_validate(m) for m in cases[cid]['messages']]
        raw=deepcopy(pair['correct']); wrong=deepcopy(raw); wrong[root]=pair['replacement']
        candidates=[]
        for variant, fields in (('correct',raw),('wrong',wrong)):
            proposal=typed_proposal(ExtractionProposal.model_validate({'fields':fields}),dt)
            prepared=prepare_fields(proposal,messages,dt)
            actual=prepared.model_dump(mode='json')
            target_ok=target_path_matches(dt,path,gold['fields'],actual)
            if target_ok != (variant=='correct'):
                raise ValueError(f'Invalid controlled mutation: {cid}/{variant}/{path}')
            if variant=='correct' and not exact_document(gold,{'document_type':dt,'fields':actual},allow_aliases=True):
                raise ValueError(f'Clean candidate differs from gold: {cid}')
            if variant=='wrong' and any(not field_matches(dt,n,g,actual.get(n),allow_aliases=True)
                                        for n,g in gold['fields'].items() if n!=root):
                raise ValueError(f'Mutation changes unrelated field: {cid}')
            if '[' in path and variant=='wrong':
                # Current pairs are root mutations. For attribute probes, require same
                # line order/length and exact preservation of all other attributes.
                clean=candidates[0]['prepared'].model_dump(mode='json')[root]
                changed=deepcopy(actual[root]); j,attribute=path.split('[',1)[1].split('].',1); j=int(j)
                if clean['status']!=changed['status'] or len(clean['value'])!=len(changed['value']):
                    raise ValueError(f'Attribute mutation changes list structure: {cid}')
                changed['value'][j][attribute]=clean['value'][j][attribute]
                if clean['value'] != changed['value']:
                    raise ValueError(f'Mutation changes another attribute: {cid}')
            candidates.append(dict(case_id=cid,variant=variant,document_type=dt,path=path,root=root,
                                   mechanism=info['kind'],messages=messages,proposal=proposal,prepared=prepared))
        # Counterbalance order without disclosing variant labels to the model.
        result.extend(candidates if i%2==0 else reversed(candidates))
    return result


class Capture:
    def __init__(self, client):
        self.client=client; self.name=getattr(client,'name','Jev');self.entry=None
    async def ainvoke(self,state,questions,response_model):
        response=await self.client.ainvoke(state,questions,response_model)
        self.entry={"state":state.model_dump(mode="json"), "model":self.name,
                    "raw_response":getattr(self.client,"raw_response",None),'questions':questions.model_dump(mode='json'), 'answers':response.model_dump(mode='json')['answers'],
                    'noul_semantics':NOUL_SEMANTICS}
        return response


async def evaluate_candidate(candidate, client, threshold, architecture=VERIFIER_VARIANT):
    c=candidate; capture=Capture(client)
    remarks=await verify_fields(c['messages'],c['document_type'],c['proposal'],c['prepared'],capture,threshold,architecture=architecture)
    prepared=c['prepared'].model_dump(mode='json')
    scores=round_error_scores(capture.entry,prepared)
    root=c['root']; path=c['path']; checks=scores[root]
    target_checks={k:v for k,v in checks.items() if k.split('::',1)[0]==path} if path!=root else checks
    if not target_checks:
        raise ValueError(f'No checks for target {path}')
    target=max(target_checks.values()); root_score=max(checks.values())
    # Check that the independent report uses exactly the verifier's repair threshold.
    marked={f'{r.path}::{r.check}' for r in remarks}
    if marked!={k for group in scores.values() for k,v in group.items() if v>=threshold}:
        raise ValueError('Verifier and audit score polarity disagree')
    capture.entry["error_scores"] = {key: value for group in scores.values() for key, value in group.items()}
    capture.entry["root_error_scores"] = {name: max(group.values()) for name, group in scores.items()}
    return {**{k:c[k] for k in ('case_id','variant','document_type','path','root','mechanism')},
            'threshold':threshold,'target_error_probability':target,'root_error_probability':root_score,
            'target_flagged':target>=threshold,'any_flagged':bool(remarks),
            'non_target_root_flags':[n for n,group in scores.items() if n!=root and max(group.values())>=threshold],
            'architecture':architecture, 'prepared_fields':prepared, 'verdict':capture.entry}


def ranking_metrics(scored):
    """ROC-AUC with half-credit for ties and non-interpolated average precision."""
    groups = {}
    for score, error in scored:
        group = groups.setdefault(score, [0, 0])
        group[0 if error else 1] += 1
    positives = sum(group[0] for group in groups.values())
    negatives = sum(group[1] for group in groups.values())
    tp = fp = area = ap = 0
    for positive, negative in (groups[score] for score in sorted(groups, reverse=True)):
        area += negative * (tp + positive / 2)
        tp += positive
        fp += negative
        ap += positive * tp / (tp + fp)
    return {
        "roc_auc": area / (positives * negatives) if positives and negatives else None,
        "average_precision": ap / positives if positives else None,
    }


def summarize(results, planned):
    architectures = {r.get("architecture", "c-split-original") for r in results if "error_type" not in r}
    if len(architectures) > 1:
        raise ValueError("Cannot pool controlled verdicts from different architectures")
    by_id={}
    for r in results:
        if 'error_type' not in r:
            by_id.setdefault(r['case_id'],{})[r['variant']]=r
    complete=[(x['correct'],x['wrong']) for x in by_id.values() if set(x)=={'correct','wrong'}]
    tp=sum(w['target_flagged'] for _,w in complete);fp=sum(c['target_flagged'] for c,_ in complete)
    n=len(complete);fn=n-tp;tn=n-fp
    ratio=lambda a,b:a/b if b else None
    details=[{'case_id':c['case_id'],'mechanism':c['mechanism'],'correct_score':c['target_error_probability'],
              'wrong_score':w['target_error_probability'],'delta':w['target_error_probability']-c['target_error_probability'],
              'pair_success':not c['target_flagged'] and w['target_flagged'],
              'clean_draft_passed':not c['any_flagged']} for c,w in complete]
    root_counts = Counter()
    root_ranking = []
    clean_counts = Counter()
    total_roots = 0
    successful = [row for row in results if "error_type" not in row]
    for row in successful:
        fields = row["prepared_fields"]
        scores = round_error_scores(row["verdict"], fields)
        total_roots += len(fields)
        for name, group in scores.items():
            score = max(group.values())
            flagged = score >= row["threshold"]
            error = row["variant"] == "wrong" and name == row["root"]
            root_ranking.append((score, error))
            outcome = ("tp" if flagged else "fn") if error else ("fp" if flagged else "tn")
            root_counts[outcome] += 1
            if row["variant"] == "correct":
                clean_counts[outcome] += 1
    clean_documents = [row for row in successful if row["variant"] == "correct"]
    root_tp, root_fp, root_fn, root_tn = (root_counts[k] for k in ("tp", "fp", "fn", "tn"))
    return {'planned_pairs':planned,'complete_pairs':n,'attempted_candidates':len(results),
            'successful_candidates':len(successful), 'target_candidate_coverage':ratio(len(successful),2*planned),
            'tp':tp,'fp':fp,'fn':fn,'tn':tn,'recall':ratio(tp,n),'precision':ratio(tp,tp+fp),'fpr':ratio(fp,n),
            'f1':ratio(2*tp,2*tp+fp+fn),
            **ranking_metrics((r['target_error_probability'], r['variant']=='wrong') for pair in complete for r in pair),
            'roots':{**ranking_metrics(root_ranking),'tp':root_tp,'fp':root_fp,'fn':root_fn,'tn':root_tn,
                     'recall':ratio(root_tp,root_tp+root_fn),'precision':ratio(root_tp,root_tp+root_fp),
                     'f1':ratio(2*root_tp,2*root_tp+root_fp+root_fn),'fpr':ratio(root_fp,root_fp+root_tn),
                     'evaluated_fields':sum(root_counts.values()),'total_fields':total_roots,
                     'field_coverage':ratio(sum(root_counts.values()),total_roots),
                     'clean_document_root_fp':clean_counts['fp'],'clean_document_root_tn':clean_counts['tn']},
            'pair_successes':sum(r['pair_success'] for r in details),
            'pair_success_rate':ratio(sum(r['pair_success'] for r in details),n),
            'pair_success_all_planned':ratio(sum(r['pair_success'] for r in details),planned),
            'clean_document_pass_rate':ratio(sum(r['clean_draft_passed'] for r in details),n),
            'all_checked_clean_documents':{
                'total':len(clean_documents),
                'passed_without_remarks':sum(not row['any_flagged'] for row in clean_documents),
                'pass_rate':ratio(sum(not row['any_flagged'] for row in clean_documents),len(clean_documents)),
            },
            'positive_delta_rate':ratio(sum(r['delta']>0 for r in details),n),
            'mean_delta':ratio(sum(r['delta'] for r in details),n),'pairs':details,
            'note':'Target pair metrics use complete pairs. Root and all-checked clean-document metrics use every successful candidate.'}


def load_jev_reference(directory, candidates, architecture, threshold):
    """Reuse recorded scores only for identical prepared candidates and verifier questions."""
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    rows = load_jsonl(directory / "trace.jsonl")
    config = report["config"]
    if (config.get("verifier", "jev") != "jev" or config["architecture"] != architecture
            or config["contract_version"] != CONTRACT_VERSION or config["noul_semantics"] != NOUL_SEMANTICS
            or config["threshold"] != threshold or len(rows) != len(candidates)):
        raise ValueError("Incompatible Jev reference")
    # Older traces did not store state. Its generator and input must match too.
    for verification_path in (ROOT / "src/verification.py", ROOT / "src/field_rules.py"):
        if not any(Path(path).name == verification_path.name
                   and digest == hashlib.sha256(verification_path.read_bytes()).hexdigest()
                   for path, digest in config["sha256"].items()):
            raise ValueError(f"Jev reference used a different state generator: {verification_path.name}")
    for row, candidate in zip(rows, candidates, strict=True):
        expected = build_verification_questions(
            candidate["prepared"], proposal=candidate["proposal"], messages=candidate["messages"],
            architecture=architecture,
        ).model_dump(mode="json")
        if (row["case_id"], row["variant"], row["path"], row["prepared_fields"], row["verdict"]["questions"]) != (
            candidate["case_id"], candidate["variant"], candidate["path"],
            candidate["prepared"].model_dump(mode="json"), expected,
        ):
            raise ValueError("Jev reference candidate/questions mismatch")
    return {
        "config": config,
        "usage": report["usage"],
        "elapsed_seconds": report["elapsed_seconds"],
        "cost_estimate": report["cost_estimate"],
        **summarize(rows, len(candidates) // 2),
    }


async def run_live(args,candidates):
    from typesafe_sdk import AsyncTypeSafeClient
    from src.client import decision_sdk_options
    from src.main import estimate_usage_costs
    from src.settings import DecisionModelSettings, LLMSettings
    from src.request_budget import APICallBudget, budgeted_llm_verifier
    from src.run_artifacts import public_settings
    from src.llm import LLMResponseError
    from scripts.audit_jev import AuditDecisionModel
    from dataclasses import asdict
    is_llm = args.verifier == "llm"
    settings = (LLMSettings() if is_llm else DecisionModelSettings()).model_copy(update={
        "max_retries": 0, **({"rate_limit_retries": 0} if is_llm else {}),
    })
    budget = APICallBudget(args.max_verifier_calls)
    reference = (load_jev_reference(args.jev_reference, candidates, args.architecture, args.threshold)
                 if args.jev_reference else None)
    if reference is not None:
        for path in (args.input, args.pairs, args.labels, args.plan):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if not any(Path(name).name == path.name and recorded == digest
                       for name, recorded in reference["config"]["sha256"].items()):
                raise ValueError(f"Jev reference input differs: {path.name}")
    directory=args.output_dir or ROOT/'experiments'/('controlled-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    directory.mkdir(parents=True,exist_ok=False)
    def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    config={'architecture':args.architecture,'contract_version':CONTRACT_VERSION,'noul_semantics':NOUL_SEMANTICS,'threshold':args.threshold,
            'model':settings.model,'verifier':args.verifier,'verifier_settings':public_settings(settings),
            'endpoint_sha256':hashlib.sha256(settings.base_url.encode()).hexdigest(),'max_verifier_calls':args.max_verifier_calls,'api_retries':0,
            'sha256':{str(p):digest(p) for p in (args.input,args.labels,args.plan,args.pairs,ROOT/'src/verification.py',ROOT/'src/llm_verifier.py',ROOT/'src/llm.py',ROOT/'src/request_budget.py',ROOT/'src/field_rules.py',ROOT/'src/extraction.py',ROOT/'src/verifier_scores.py',ROOT/'src/audit_scoring.py',ROOT/'src/schemas/document_schemas.py',ROOT/'src/schemas/extraction_schemas.py',ROOT/'data/form_templates.json',Path(__file__))}}
    if reference is not None:
        config["jev_reference"] = {"directory": str(args.jev_reference),
                                   **{name + "_sha256": digest(args.jev_reference / name)
                                      for name in ("report.json", "trace.jsonl")}}
    (directory/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    results=[]
    started=perf_counter()
    async with AsyncExitStack() as stack:
        if is_llm:
            client = budgeted_llm_verifier(settings, budget, retries=0)
            await stack.enter_async_context(client.llm)
        else:
            sdk = await stack.enter_async_context(AsyncTypeSafeClient(**decision_sdk_options(settings,max_retries=0)))
            client = AuditDecisionModel(sdk)
            client.name = settings.model
        with (directory/'trace.jsonl').open('x',encoding='utf-8') as stream:
            try:
                for c in candidates:
                    if len(results)>=args.max_verifier_calls:break
                    try:
                        result=await evaluate_candidate(c,client,args.threshold,args.architecture)
                    except Exception as error:
                        result={'case_id':c['case_id'],'variant':c['variant'],'error_type':type(error).__name__,
                                'raw_response':getattr(client,'raw_response',None)}
                    result['verifier'] = args.verifier
                    results.append(result);stream.write(json.dumps(result,ensure_ascii=False)+'\n');stream.flush()
                    # Fail fast: do not burn the remaining paid budget on unknown errors.
                    if 'error_type' in result and result['error_type'] != LLMResponseError.__name__:break
            finally:
                report={**summarize(results,len(candidates)//2),'usage':asdict(client.usage),'config':config,
                        'elapsed_seconds':perf_counter()-started,
                        'cost_estimate':estimate_usage_costs(client.usage, None) if is_llm else
                        estimate_usage_costs(None,client.usage,decision_settings=settings,include_decision=True)}
                if reference is not None:
                    report['jev_reference'] = reference
                (directory/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'Отчёт: {directory / "report.json"}')
    print(json.dumps({k:v for k,v in report.items() if k not in ('pairs','config','usage','jev_reference')},ensure_ascii=False,indent=2))
    return report['complete_pairs']==len(candidates)//2


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for arg,name in [('input','cases_v3.jsonl'),('labels','labels_v3.jsonl'),('pairs','jev_probe_pairs_dev.jsonl'),('plan','v3.plan.jsonl')]:
        parser.add_argument('--'+arg,type=Path,default=DATA/name)
    parser.add_argument('--verifier',choices=('jev','llm'),default='jev')
    parser.add_argument('--architecture',choices=VERIFIER_ARCHITECTURES,default=VERIFIER_VARIANT)
    parser.add_argument('--threshold',type=float,default=.8);parser.add_argument('--max-verifier-calls',type=int,default=30)
    parser.add_argument('--jev-reference',type=Path,help='Каталог готового прогона Jev для сравнения без API')
    parser.add_argument('--output-dir',type=Path);parser.add_argument('--live',action='store_true')
    args=parser.parse_args(argv)
    if not 0<args.threshold<1 or args.max_verifier_calls<1:parser.error('Invalid threshold or budget')
    candidates=preflight(*(load_jsonl(getattr(args,name)) for name in ('input','labels','plan','pairs')))
    for c in candidates:
        questions = build_verification_questions(c["prepared"], proposal=c["proposal"], messages=c["messages"],
                                                 architecture=args.architecture)
        if not any(key.startswith(c["path"]+"::") for key in questions.root):
            raise ValueError(f"No checks for {c['case_id']}/{c['path']}")
    print(f'Python preflight ({args.architecture}): {len(candidates)} кандидатов / {len(candidates)//2} пар.')
    if not args.live:
        if args.jev_reference:
            load_jev_reference(args.jev_reference,candidates,args.architecture,args.threshold)
        print('Без API. Для запросов добавьте --live.');return 0
    return 0 if asyncio.run(run_live(args,candidates)) else 1


if __name__=='__main__':raise SystemExit(main())
