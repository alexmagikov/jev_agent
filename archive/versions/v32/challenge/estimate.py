"""Reproducible planning estimate from public tariff snapshots and historical dev only."""
import collections
import json
from pathlib import Path
from statistics import median,mean

from versions.v32.challenge.p0 import ROOT,HERE,DEFAULT_RUNTIME,bootstrap,rows,inputs,capture_payloads
from types import SimpleNamespace


def main():
    rt=bootstrap(DEFAULT_RUNTIME);profiles=json.loads((HERE/'profiles.json').read_text())
    source=ROOT/'experiments/v32-network/final-profile-reasoning-04/full-low-schema/traces/natural/freeze'
    empirical=collections.defaultdict(list)
    for p in source.rglob('*.json'):
        if p.name.endswith('.response.json'):continue
        r=json.loads(p.read_text());rp=p.with_name(p.stem+'.response.json')
        if not rp.exists():continue
        reply=json.loads(rp.read_text())
        if reply.get('status_code')!=200:continue
        x=json.loads(reply['body']);u=x.get('usage',{})
        if not all(type(u.get(k)) is int for k in ('prompt_tokens','completion_tokens')):continue
        # First extraction only; Python repair feedback has a different request distribution.
        body=json.loads(r['request_body']);user=json.loads(body['messages'][1]['content'])
        if user.get('previous_proposal') or user.get('feedback'):continue
        role='initial_extraction' if 'document_type' in user else 'classification'
        size=len(r['request_body'].encode())
        empirical[role].append({'input_per_request_byte':u['prompt_tokens']/size,'output':u['completion_tokens'],
              'reasoning':(u.get('completion_tokens_details') or {}).get('reasoning_tokens',0),
              'latency':reply['elapsed_seconds']})
    measured={role:{'observations':len(v),'median_input_per_request_byte':median(x['input_per_request_byte'] for x in v),
                   'mean_output':mean(x['output'] for x in v),'mean_reasoning':mean(x['reasoning'] for x in v),
                   'mean_latency':mean(x['latency'] for x in v)} for role,v in empirical.items()}
    result={'currency':'RUB','tariffs_sources':['qwen-endpoints.json','deepseek-endpoints.json'],
            'empirical_source':str(source.relative_to(ROOT)),'empirical_summary':measured,
            'assumptions':['No cache savings in point estimates; reasoning is included in completion, not added twice.',
            'Qwen tokenization/output/latency are unmeasured; point uses DeepSeek dev proxy, scenarios are not confidence intervals.',
            'Expected request counts assume correct classification/no retry. Ceiling includes 2 pipeline attempts and 2 transport attempts.',
            'No paid requests, models, or final/challenge-test cases used for this estimate.'], 'stages':{}}
    for sample,models in [('pilot17',['qwen']),('challenge',['deepseek','qwen'])]:
        args=SimpleNamespace(sample=sample,dataset=ROOT/'data/challenge-v3.2-dev')
        cases,path=inputs(rt,sample,args.dataset)
        labelpath=args.dataset/'labels.jsonl' if sample=='challenge' else ROOT/'data/v3.2/labels_dev.jsonl'
        types={x['case_id']:x['document_type'] for x in rows(labelpath)}
        for model in models:
            profile=profiles[model];payloads=capture_payloads(rt,profile,cases,types)
            inp=out=reasoning=seconds=0.;maximum_bytes=0
            for row in payloads:
                # Match AsyncLLMExtractor._send's actual UTF-8 serializer, including spaces.
                count=len(json.dumps(row['payload'],ensure_ascii=False).encode());maximum_bytes=max(maximum_bytes,count)
                facts=measured[row['role']];inp+=count*facts['median_input_per_request_byte']
                out+=facts['mean_output'];reasoning+=facts['mean_reasoning'];seconds+=facts['mean_latency']
            price=profile['prices_rub_per_token'];rates=[price,*profile['variable_pricings']]
            lo=min((r['prompt'],r['completion']) for r in rates);hi=max((r['prompt'],r['completion']) for r in rates)
            n=len(payloads);ceiling=8*len(cases)
            cost=lambda i,o,p:i*p[0]+o*p[1]
            result['stages'][sample+'/'+model]={'dialogues':len(cases),'expected_http':n,'http_by_role':dict(collections.Counter(x['role'] for x in payloads)),
                'http_ceiling':ceiling,'input_token_proxy':round(inp),'output_token_proxy':round(out),'reasoning_token_proxy_in_output':round(reasoning),
                'cost_no_cache_low_tariff_rub':cost(inp,out,lo),'cost_no_cache_peak_tariff_rub':cost(inp,out,hi),
                'qwen_proxy_range_rub':([cost(inp*.75,out*.5,lo),cost(inp*1.5,out*3,hi)] if model=='qwen' else None),
                'stress_not_a_budget_cap_rub':cost(ceiling*(2*maximum_bytes+8192),ceiling*16384,hi),
                'deepseek_observed_latency_proxy_seconds_at_concurrency':{str(k):round(seconds/k,1) for k in (1,4)},
                'qwen_hypothetical_seconds_at_concurrency4':{f'{v}s_per_call':n*v/4 for v in (5,15,30)} if model=='qwen' else None,
                'notes':'Stress input assumes 2*largest planned request bytes+8192 tokens per attempt; later repair context may differ. Wall estimates omit queue/provider overhead.'}
    (HERE/'estimate.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result['stages'],ensure_ascii=False,indent=2))

if __name__=='__main__':main()
