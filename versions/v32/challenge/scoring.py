"""Offline P0 scoring; only this module loads gold, after the freeze is complete."""
import argparse
import collections
import json
import math
from statistics import median
from pathlib import Path


def score(rt,folder,dataset,sample,reviews=(),output=None):
    from src.research_scoring import quality_report as generic_quality_report, matching_reviews
    from src.semantic_metrics import compare_field,snapshot
    from scripts.final_study_transport import receipts
    from versions.v32.challenge.p0 import ROOT,rows,sha,verify_manifest
    cfg=json.loads((folder/'config.json').read_text())
    def quality_report(*args):
        result=generic_quality_report(*args)
        result['metrics']['contract_version']='3.2'
        return result
    if cfg['contract']!='3.2' or cfg['sample']!=sample:raise ValueError('Wrong scoring contract/cohort')
    if cfg['dataset_manifest_sha256'] != sha(dataset/'manifest.sha256'):raise ValueError('Dataset changed')
    labelpath=dataset/'labels.jsonl' if sample=='challenge' else ROOT/'data/v3.2/labels_dev.jsonl'
    verify_manifest(dataset)
    if sha(labelpath)!=cfg['labels_sha256']:raise ValueError('Labels changed since registration')
    gold={x['case_id']:x for x in rows(labelpath) if x['case_id'] in cfg['case_ids']}
    annotations={x['case_id']:x for x in rows(dataset/'annotations.jsonl')} if sample=='challenge' else {}
    frozen=rows(folder/'candidates.jsonl');assert len(frozen)==len(gold)
    # The operational P0 result after the shared-freeze boundary determines availability.
    checked={p.stem:json.loads(p.read_text()) for p in (folder/'checkpoints/natural/end-to-end').glob('*P0.json')}
    outputs={x['case_id']:x['prediction'] for x in checked.values() if x.get('prediction') is not None}
    audit=quality_report(gold,outputs,reviews)
    overrides={(r['case_id'],r['field']):r['equivalent'] for r in matching_reviews(gold,outputs,reviews)}
    case_rows=[];pending=[];field_rows=[]
    for r in frozen:
        cid=r['case_id'];expected=gold[cid];pred=outputs.get(cid)
        available=bool(r.get('seed_proposal') and r.get('initial') and r['initial']['document_type']!='none')
        truth=audit['correctness']['semantic'][cid]
        actual_type=pred['document_type'] if pred else (r.get('decision') or {}).get('document_type')
        diagnostics=[]
        trace=folder/'traces/natural/freeze'/r['key']
        for p in trace.glob('python-initial-*.json'):diagnostics.append(json.loads(p.read_text()))
        response_events=[json.loads(p.read_text()) for p in trace.glob('response-error-*.json')]
        evidence=sum(x['code']=='invalid_source' or 'source' in x['code'] or 'неподтвержд' in x.get('message','').lower() for x in diagnostics)
        contract=len(diagnostics)-evidence
        if pred and pred['document_type']==expected['document_type']:
            for field,value in expected['fields'].items():
                candidate=pred['fields'].get(field)
                sem=overrides.get((cid,field),compare_field(expected['document_type'],field,value,candidate)[-1])
                row=dict(case_id=cid,field=field,expected=snapshot(value),predicted=snapshot(candidate),semantic_correct=sem)
                row['error_kind']=('pending' if sem is None else 'correct' if sem else
                                   'status' if candidate is None or value['status']!=candidate['status'] else 'value_or_completeness')
                field_rows.append(row)
                if sem is None:pending.append({**row,'equivalent':None,'reason':''})
        entry={'case_id':cid,'difficulty':annotations.get(cid,{}).get('difficulty'),'mechanisms':annotations.get(cid,{}).get('mechanisms',[]),
               'complexity_axes':annotations.get(cid,{}).get('complexity_axes'),
               'complexity_score':annotations.get(cid,{}).get('complexity_score'),
               'expected_type':expected['document_type'],'predicted_type':actual_type,'candidate_available_to_verifier':available,
               'semantic_document_correct':truth,'wrong_document_type':actual_type is not None and actual_type!=expected['document_type'],
               'final_unavailable':expected['document_type']!='none' and not available,'freeze_status':r['status'],
               'failure_code':r.get('failure_code'),'diagnostic_evidence_events':evidence,'diagnostic_other_python_events':contract,
               'freeze_elapsed_seconds':r.get('elapsed_seconds'),
               'queue_seconds':r.get('queue_seconds'),'provider_wait_seconds':r.get('provider_wait_seconds'),
               'diagnostics':diagnostics,'response_error_events':response_events}
        final_issues=(r.get('initial') or {}).get('validation',{}).get('issues',[])
        if entry['wrong_document_type']:
            outcome='classification_error'
        elif available:
            outcome='semantic_error' if truth is False else 'pending_arbitration' if truth is None else 'correct_document'
        elif expected['document_type']=='none' and actual_type=='none':
            outcome='correct_no_document'
        elif final_issues or diagnostics:
            outcome='evidence_nonissuance' if evidence or any('source' in x.get('code','') for x in final_issues) else 'other_contract_nonissuance'
        elif any(x['code'] in ('schema_validation','invalid_response','empty_response') for x in response_events):
            outcome='structure_nonissuance'
        else:
            outcome='technical_nonissuance'
        entry['final_outcome_category']=outcome
        case_rows.append(entry)
    usage=collections.Counter();model_counts=collections.Counter();returned_models=collections.Counter();providers=collections.Counter();latencies=[];http_errors=[];finish=collections.Counter();raw_errors=[];rub=0.;unpriced=0
    for r in receipts(folder/'traces'):
        usage['http_attempts']+=1;model_counts[json.loads(r['request_body'])['model']]+=1
        reply=r.get('response')
        if reply is None:usage['no_response']+=1;continue
        usage['http_responses']+=1;latencies.append(reply['elapsed_seconds'])
        if reply['status_code']!=200:http_errors.append({'task':r['task_id'],'http_status':reply['status_code']})
        try:x=json.loads(reply['body'])
        except (ValueError,KeyError):raw_errors.append({'task':r['task_id'],'code':'invalid_json_envelope'});unpriced+=1;continue
        if not isinstance(x,dict):
            raw_errors.append({'task':r['task_id'],'code':'invalid_envelope_type'});unpriced+=1;continue
        providers[x.get('provider','not_reported')]+=1;u=x.get('usage',{})
        if not isinstance(u,dict):u={}
        returned_models[x.get('model','not_reported')]+=1
        for k in ('prompt_tokens','completion_tokens','total_tokens'):
            value=u.get(k)
            if type(value) is int and value>=0:usage[k]+=value
        for key,detail,target in [('completion_tokens_details','reasoning_tokens','reasoning_tokens'),('prompt_tokens_details','cached_tokens','cached_prompt_tokens')]:
            sub=u.get(key);value=sub.get(detail) if isinstance(sub,dict) else None
            if type(value) is int and value>=0:usage[target]+=value
        if type(u.get('cost')) in (int,float) and math.isfinite(u['cost']) and u['cost']>=0:rub+=u['cost']
        else:unpriced+=1
        for ch in x.get('choices',[]):
            finish[ch.get('finish_reason','unknown')]+=1
            if ch.get('finish_reason')=='length':raw_errors.append({'task':r['task_id'],'code':'output_token_limit'})
    groups={}
    def group(name,selected):
        support=[x for x in selected if x['expected_type']!='none'];avail=[x for x in support if x['candidate_available_to_verifier']]
        g={x['case_id']:gold[x['case_id']] for x in selected};p={k:v for k,v in outputs.items() if k in g}
        q=quality_report(g,p,[r for r in reviews if r['case_id'] in g]) if g else None
        groups[name]={'planned':len(selected),'expected_supported_documents':len(support),'available_candidates':len(avail),
            'availability_among_expected_documents':len(avail)/len(support) if support else None,
            'confirmed_semantic_errors_among_available':sum(x['semantic_document_correct'] is False for x in avail),
            'unresolved_among_available':sum(x['semantic_document_correct'] is None for x in avail),
            'semantic_error_frequency_bounds':([sum(x['semantic_document_correct'] is False for x in avail)/len(avail),sum(x['semantic_document_correct'] is not True for x in avail)/len(avail)] if avail else None),
            'quality':q}
    group('all',case_rows)
    if sample=='challenge':
        for level in ('moderate','hard','very_hard'):group(level,[x for x in case_rows if x['difficulty']==level])
        for k in range(1,11):group('M'+str(k),[x for x in case_rows if k in x['mechanisms']])
        for axis in ('T','S','D'):
            for value in range(4):group(f'{axis}={value}',[x for x in case_rows if x['complexity_axes'][axis]==value])
        for value in range(3,10):group(f'score={value}',[x for x in case_rows if x['complexity_score']==value])
    latencies.sort()
    result={'contract':'3.2','sample':sample,'model':cfg['profile']['model'],'candidate_sha256':sha(folder/'candidates.jsonl'),
        'metrics':audit,'case_rows':case_rows,'field_rows':field_rows,'groups':groups,'manual_review_required':pending,
        'usage':dict(usage),'usage_cost_rub':rub if usage['http_responses']>unpriced else None,'responses_without_cost':unpriced,
        'usage_cost_complete':unpriced==0 and usage['no_response']==0,
        'usage_cost_scope':'Known response usage.cost subtotal; unpriced/no-response attempts remain unknown.',
        'active_wall_seconds':sum(s['wall_seconds'] for s in json.loads((folder/'execution.json').read_text())['sessions']),
        'models_requested':dict(model_counts),'models_returned':dict(returned_models),'providers_reported':dict(providers),'http_errors':http_errors,
        'provider_mismatches':[k for k in providers if k not in ('not_reported',cfg['profile']['provider_expected'])],
        'provider_attribution_complete':'not_reported' not in providers,
        'final_outcome_counts':dict(collections.Counter(x['final_outcome_category'] for x in case_rows)),
        'raw_response_errors':raw_errors,'finish_reasons':dict(finish),
        'http_median_seconds':median(latencies) if latencies else None,
        'http_p95_seconds':latencies[(95*len(latencies)+99)//100-1] if latencies else None,
        'notes':['Gold and annotations are loaded only after freeze, never used by inference.',
                 'Mechanism groups overlap; they describe error incidence, not causal error attribution.',
                 'Unavailable candidates are failures in full-plan quality but not semantic positives for a verifier.',
                 'Evidence events may be recovered by ordinary Python repair; events are not final-failure counts.',
                 'Adapter labels generic metric metadata as contract 3.2 after verifying the actual runtime; historical reports are not modified.']}
    target=output or folder/'report.json';rt.write_json(target,result)
    if output is None:
        (folder/'manual-review-required.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in pending))
    return result


def main():
    from versions.v32.challenge.p0 import ROOT,bootstrap,rows,DEFAULT_RUNTIME
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--dataset',type=Path,default=ROOT/'data/challenge-v3.2-dev');p.add_argument('--runtime',type=Path,default=DEFAULT_RUNTIME)
    p.add_argument('--reviews',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();rt=bootstrap(a.runtime)
    if a.output.exists():p.error('Use a new report path; raw results remain unchanged')
    cfg=json.loads((a.run/'config.json').read_text())
    score(rt,a.run,a.dataset,cfg['sample'],reviews=rows(a.reviews) if a.reviews else (),output=a.output)

if __name__=='__main__':main()
