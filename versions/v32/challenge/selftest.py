"""Network-free integration checks with explicit synthetic responses in temp directories."""
import asyncio
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

from versions.v32.challenge.p0 import ROOT,HERE,DEFAULT_RUNTIME,bootstrap,rows,execute,capture_payloads


def main():
    rt=bootstrap(DEFAULT_RUNTIME)
    all_cases={x['case_id']:rt.InputCase.model_validate(x) for x in rows(ROOT/'data/challenge-v3.2-dev/cases.jsonl')}
    gold={x['case_id']:x for x in rows(ROOT/'data/challenge-v3.2-dev/labels.jsonl')}
    notes={x['case_id']:x for x in rows(ROOT/'data/challenge-v3.2-dev/annotations.jsonl')}
    profiles=json.loads((HERE/'profiles.json').read_text())
    selected=[all_cases['CH32-D001'],all_cases['CH32-D016']]
    types={k:v['document_type'] for k,v in gold.items()}
    a=capture_payloads(rt,profiles['deepseek'],selected,types);b=capture_payloads(rt,profiles['qwen'],selected,types)
    assert len(a)==len(b)==3
    for x,y in zip(a,b):
        left,right=x['payload'],y['payload']
        assert left['messages']==right['messages'] and left['response_format']==right['response_format']
        assert left['response_format']['json_schema']['strict'] is True
        assert left['max_tokens']==right['max_tokens']==16384
        user=json.loads(left['messages'][1]['content'])
        assert not {'gold','expected','labels','difficulty','mechanisms','family'} & user.keys()
    async def test():
        with tempfile.TemporaryDirectory(prefix='jev-challenge-mock-') as tmp:
            base=Path(tmp);calls=[];mode={'kind':'correct'};cancel={'pending':True}
            class NoJev(rt.httpx2.AsyncBaseTransport):
                async def handle_async_request(self,request):raise AssertionError('Unexpected Jev call')
            async def handler(request):
                body=json.loads(request.content);calls.append(body)
                user=json.loads(body['messages'][1]['content'])
                text=user['messages'][0]['text']
                cid=next(c.case_id for c in selected if c.messages[0].text==text)
                schema=body['response_format']['json_schema']['name']
                assert body['provider']['only']==['primeintellect']
                assert body['reasoning']=={'effort':'low'}
                assert 'expected' not in user and 'gold' not in user
                if not user.get('feedback') and not user.get('previous_proposal'):
                    role='initial_extraction' if 'document_type' in user else 'classification'
                    reference=next(x['payload'] for x in b if x['case_id']==cid and x['role']==role)
                    assert body['messages']==reference['messages']
                    assert body['response_format']==reference['response_format']
                if mode['kind'] in ('400','402'):
                    return rt.httpx2.Response(int(mode['kind']),json={'error':{'message':'fixture provider rejection'}})
                if 'document_type' not in user:
                    obj={'document_type':gold[cid]['document_type'],'confidence':.99,'none_reason':'other_document' if gold[cid]['document_type']=='none' else None}
                else:
                    if mode['kind']=='cancel' and cancel['pending']:
                        cancel['pending']=False;raise RuntimeError('fixture process interruption')
                    fields={k:{'status':v['status'],'value':v['value'],'evidence':notes[cid]['sources'].get(k,[]),'calculation':None} for k,v in gold[cid]['fields'].items()}
                    if mode['kind']=='semantic':fields['amount_rub']['value']=12000.0;fields['amount_rub']['evidence']=notes[cid]['sources']['amount_rub']
                    obj={'fields':fields}
                    if mode['kind']=='invalid_evidence':
                        obj['fields']['amount_rub']['evidence']=[{'message_id':'m5','quote':'несуществующая цитата'}]
                content='{' if mode['kind']=='bad_json' else json.dumps(obj,ensure_ascii=False)
                finish='length' if mode['kind']=='truncate' else 'stop'
                return rt.httpx2.Response(200,json={'model':'qwen/qwen3.5-9b','provider':'WrongProvider' if mode['kind']=='wrong_route' else 'PrimeIntellect','choices':[{'finish_reason':finish,'message':{'role':'assistant','content':content}}],'usage':{'prompt_tokens':100,'completion_tokens':20,'completion_tokens_details':{'reasoning_tokens':5},'cost':.001}})
            def args(name,resume=False):return SimpleNamespace(output=base/name,sample='challenge',dataset=ROOT/'data/challenge-v3.2-dev',runtime=DEFAULT_RUNTIME,concurrency=2,resume=resume,pipeline_attempts=1)
            def delegates():return {'luna':rt.httpx2.MockTransport(handler),'jev':NoJev()}
            path=ROOT/'data/challenge-v3.2-dev/cases.jsonl'
            assert await execute(rt,args('ok'),profiles['qwen'],selected,path,'mock',delegates())=='complete'
            assert len(calls)==3
            report=json.loads((base/'ok/qwen/report.json').read_text())
            assert report['groups']['all']['available_candidates']==1
            assert report['groups']['all']['confirmed_semantic_errors_among_available']==0
            assert report['usage']['http_attempts']==3 and abs(report['usage_cost_rub']-.003)<1e-12
            # Complete resume: no repeated payment-capable requests.
            assert await execute(rt,args('ok',True),profiles['qwen'],selected,path,'mock',delegates())=='complete'
            assert len(calls)==3
            changed=copy.deepcopy(profiles['qwen']);changed['extra_body']['reasoning']={'effort':'high'}
            try:await execute(rt,args('ok',True),changed,selected,path,'mock',delegates())
            except ValueError:pass
            else:raise AssertionError('Incompatible resume accepted')
            # Wrong numeric value present in the dialogue: valid evidence, genuine semantic error.
            mode['kind']='semantic';one=[selected[0]]
            assert await execute(rt,args('wrong'),profiles['qwen'],one,path,'mock',delegates())=='complete'
            bad=json.loads((base/'wrong/qwen/report.json').read_text())
            assert bad['groups']['all']['available_candidates']==1
            assert bad['groups']['all']['confirmed_semantic_errors_among_available']==1
            assert bad['metrics']['metrics']['semantic']['documents_correct']==0
            # Interrupt after successful classification; the same response is replayed on resume.
            mode['kind']='cancel';before=len(calls)
            try:await execute(rt,args('partial'),profiles['qwen'],one,path,'mock',delegates())
            except BaseException as e:
                if not isinstance(e,(asyncio.CancelledError,BaseExceptionGroup)):raise
            else:raise AssertionError('Cancellation fixture did not interrupt')
            assert len(calls)==before+2
            mode['kind']='correct'
            assert await execute(rt,args('partial',True),profiles['qwen'],one,path,'mock',delegates())=='complete'
            assert len(calls)==before+3
            # Payment/provider stop is not a semantic error and is not retried across the cohort.
            mode['kind']='402';before=len(calls)
            assert await execute(rt,args('stop'),profiles['qwen'],selected,path,'mock',delegates())=='provider_stop'
            after=len(calls);assert after-before<=2
            assert await execute(rt,args('stop',True),profiles['qwen'],selected,path,'mock',delegates())=='provider_stop'
            assert len(calls)==after
            assert not (base/'stop/qwen/report.json').exists()
            mode['kind']='400';before=len(calls)
            assert await execute(rt,args('schema-stop'),profiles['qwen'],one,path,'mock',delegates())=='provider_stop'
            assert len(calls)==before+1
            # Distinct kinds of nonissuance never become semantic positives.
            for kind,expected in [('bad_json','structure_nonissuance'),('truncate','technical_nonissuance'),('invalid_evidence','evidence_nonissuance')]:
                mode['kind']=kind
                assert await execute(rt,args(kind),profiles['qwen'],one,path,'mock',delegates())=='complete'
                failed=json.loads((base/kind/'qwen/report.json').read_text())
                assert failed['groups']['all']['available_candidates']==0
                assert failed['groups']['all']['confirmed_semantic_errors_among_available']==0
                assert failed['case_rows'][0]['final_outcome_category']==expected,failed['case_rows']
            mode['kind']='wrong_route'
            assert await execute(rt,args('route'),profiles['qwen'],one,path,'mock',delegates())=='provider_profile_mismatch'
            mode['kind']='correct';serial=args('serial');serial.concurrency=1
            assert await execute(rt,serial,profiles['qwen'],selected,path,'mock',delegates())=='complete'
            original=[x['prediction'] for x in rows(base/'ok/qwen/candidates.jsonl')]
            sequential=[x['prediction'] for x in rows(base/'serial/qwen/candidates.jsonl')]
            assert original==sequential
            from versions.v32.challenge.comparison import compare
            joined=compare(base/'ok')
            assert list(joined['models'])==['qwen/qwen3.5-9b']
    asyncio.run(test())
    print(json.dumps({'status':'passed','paid_http':0,'checks':['identical prompts/schema','no gold in request payloads','strict pinned routing/reasoning','P0 no Jev calls','usage/currency','semantic error among formally available candidates','complete resume no new calls','partial HTTP replay','incompatible config rejected','provider stop no cohort retries','unsupported schema profile stops cohort','malformed JSON nonissuance','truncation nonissuance','evidence nonissuance','provider mismatch','sequential/parallel equivalence']},ensure_ascii=False))

if __name__=='__main__':main()
