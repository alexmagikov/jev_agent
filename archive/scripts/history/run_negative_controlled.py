"""Controlled Jev experiment. Local preflight by default; --live permits paid calls.
One prepared clean draft and one single-mutation draft per pair. No LLM
classification, extraction, repair, gold labels or mutation metadata in requests.
"""
import argparse
import asyncio
from collections import Counter
from copy import deepcopy
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from scripts.shared.audit_jev import file_sha256
from scripts.shared.paths import ROOT
from src.cases.document_type import DocumentMessage
from src.extraction.fields import ExtractionProposal, typed_proposal, prepare_fields
from src.evaluation.metrics import exact_document, field_matches, target_path_matches
from src.verification.checks import build_verification_questions, verify_fields, verifier_noul_semantics
from archive.scripts.history.run_controlled_probes import preflight
from src.research.journal import load_jsonl
from archive.scripts.history.run_first_verdict import Capture as PreflightCapture, assert_polarity_only
VERIFIER_VARIANT = "c-split-negative"
VERIFIER_ARCHITECTURES = (VERIFIER_VARIANT,)
from src.evaluation.audit import NOUL_SEMANTICS, round_error_scores
from src.extraction.rules import CONTRACT_VERSION

DATA = ROOT / 'data/v3'


class Capture:
    def __init__(self, client, architecture):
        self.architecture=architecture; self.client=client; self.name=getattr(client,'name','Jev');self.entry=None
    async def ainvoke(self,state,questions,response_model):
        response=await self.client.ainvoke(state,questions,response_model)
        self.entry={'questions':questions.model_dump(mode='json'), 'answers':response.model_dump(mode='json')['answers'],
                    'state':state.model_dump(mode='json'), 'noul_semantics':verifier_noul_semantics(self.architecture)}
        return response


async def evaluate_candidate(candidate, client, threshold, architecture=VERIFIER_VARIANT):
    c=candidate; capture=Capture(client, architecture)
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
    return {**{k:c[k] for k in ('case_id','variant','document_type','path','root','mechanism')},
            'threshold':threshold,'target_error_probability':target,'root_error_probability':root_score,
            'target_flagged':target>=threshold,'any_flagged':bool(remarks),
            'non_target_root_flags':[n for n,group in scores.items() if n!=root and max(group.values())>=threshold],
            'architecture':architecture, 'prepared_fields':prepared, 'verdict':capture.entry}


def ranking(pairs):
    groups = {}
    for score, error in pairs:
        group = groups.setdefault(score, [0, 0])
        group[0 if error else 1] += 1
    p = sum(g[0] for g in groups.values()); n = sum(g[1] for g in groups.values())
    tp = fp = ap = auc = 0
    for pos, neg in (groups[s] for s in sorted(groups, reverse=True)):
        tp += pos; fp += neg
        if p: ap += pos / p * tp / (tp + fp)
        auc += pos * (n - fp + neg / 2)
    return {'roc_auc': auc / (p*n) if p and n else None, 'average_precision': ap if p else None}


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
    root_rank = []
    root_counts = Counter()
    clean_counts = Counter()
    total_roots = 0
    successful = [row for row in results if "error_type" not in row]
    for row in successful:
        fields = row["prepared_fields"]
        scores = round_error_scores(row["verdict"], fields)
        total_roots += len(fields)
        for name, group in scores.items():
            flagged = max(group.values()) >= row["threshold"]
            error = row["variant"] == "wrong" and name == row["root"]
            root_rank.append((max(group.values()), error))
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
            **ranking([(r['correct_score'], False) for r in details] + [(r['wrong_score'], True) for r in details]),
            'roots':{**ranking(root_rank),'tp':root_tp,'fp':root_fp,'fn':root_fn,'tn':root_tn,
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


async def run_live(args,candidates):
    from typesafe_sdk import AsyncTypeSafeClient
    from src.providers.jev import decision_sdk_options
    from src.main import estimate_usage_costs
    from src.settings import DecisionModelSettings
    from scripts.shared.audit_jev import AuditDecisionModel
    from dataclasses import asdict
    settings=DecisionModelSettings()
    if settings.model != 'typesafe/jev-1.14':
        raise ValueError('Configured DECISION_MODEL differs from expected model')
    directory=args.output_dir or ROOT/'experiments'/('controlled-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    directory.mkdir(parents=True,exist_ok=False)
    config={'architecture':args.architecture,'contract_version':CONTRACT_VERSION,'noul_semantics':verifier_noul_semantics(args.architecture),'threshold':args.threshold,
            'model':settings.model,'max_verifier_calls':args.max_verifier_calls,'api_retries':0,
            'sha256':{str(p):file_sha256(p) for p in (args.input,args.labels,args.plan,args.pairs,ROOT/'src/verification/checks.py',ROOT/'src/extraction/rules.py',ROOT/'src/extraction/fields.py',ROOT/'src/verification/scores.py',ROOT/'src/evaluation/audit.py',ROOT/'src/schemas/document_schemas.py',ROOT/'src/schemas/extraction_schemas.py',ROOT/'data/form_templates.json',ROOT/'archive/scripts/history/run_controlled_probes.py',ROOT/'archive/scripts/history/run_first_verdict.py',ROOT/'src/providers/jev.py',ROOT/'scripts/shared/audit_jev.py',Path(__file__))}}
    (directory/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    results=[]
    started=perf_counter()
    async with AsyncTypeSafeClient(**decision_sdk_options(settings,max_retries=0)) as sdk:
        client=AuditDecisionModel(sdk)
        client.name=settings.model
        with (directory/'trace.jsonl').open('x',encoding='utf-8') as stream:
            try:
                for c in candidates:
                    if len(results)>=args.max_verifier_calls:break
                    try:
                        result=await evaluate_candidate(c,client,args.threshold,args.architecture)
                    except Exception as error:
                        result={'case_id':c['case_id'],'variant':c['variant'],'error_type':type(error).__name__}
                    results.append(result);stream.write(json.dumps(result,ensure_ascii=False)+'\n');stream.flush()
                    # Fail fast: do not burn the remaining paid budget on unknown errors.
                    if 'error_type' in result:break
            finally:
                report={**summarize(results,len(candidates)//2),'usage':asdict(client.usage),'config':config,
                        'elapsed_seconds':perf_counter()-started,
                        'cost_estimate':estimate_usage_costs(None,client.usage,decision_settings=settings,
                                                            include_decision=True)}
                (directory/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'Отчёт: {directory / "report.json"}')
    print(json.dumps({k:v for k,v in report.items() if k not in ('pairs','config','usage')},ensure_ascii=False,indent=2))
    return report['complete_pairs']==len(candidates)//2


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for arg,name in [('input','cases_v3.jsonl'),('labels','labels_v3.jsonl'),('pairs','jev_probe_pairs_dev.jsonl'),('plan','v3.plan.jsonl')]:
        parser.add_argument('--'+arg,type=Path,default=DATA/name)
    parser.add_argument('--architecture',choices=VERIFIER_ARCHITECTURES,default=VERIFIER_VARIANT)
    parser.add_argument('--threshold',type=float,default=.8);parser.add_argument('--max-verifier-calls',type=int,default=30)
    parser.add_argument('--output-dir',type=Path);parser.add_argument('--live',action='store_true')
    args=parser.parse_args(argv)
    if not 0<args.threshold<1 or args.max_verifier_calls<1:parser.error('Invalid threshold or budget')
    candidates=preflight(*(load_jsonl(getattr(args,name)) for name in ('input','labels','plan','pairs')))
    if len(candidates) != 30 or args.max_verifier_calls < 30:
        raise ValueError('Expected 30 dev candidates and sufficient budget')
    async def check_payloads():
        count = 0
        for c in candidates:
            entries = []
            for arch in ('c-split', args.architecture):
                capture = PreflightCapture()
                await verify_fields(c['messages'], c['document_type'], c['proposal'], c['prepared'],
                                    capture, args.threshold, architecture=arch)
                entries.append(capture.entry)
            count += assert_polarity_only(*entries)
            if not any(k.startswith(c['path']+'::') for k in entries[1]['questions']):
                raise ValueError(f"No checks for {c['case_id']}/{c['path']}")
        if count != 716:
            raise ValueError('Reference question count changed')
        print(f'Polarity-only preflight: {count} questions')
    asyncio.run(check_payloads())
    print(f'Python preflight ({args.architecture}): {len(candidates)} кандидатов / {len(candidates)//2} пар.')
    if not args.live:
        print('Без API. Для Jev-запросов добавьте --live.');return 0
    return 0 if asyncio.run(run_live(args,candidates)) else 1


if __name__=='__main__':raise SystemExit(main())
