"""Offline structural checks for proposed challenge-dev demos; no model client imports."""
import collections
import hashlib
import json
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pydantic import TypeAdapter
from src.schemas.document_schemas import DocumentResult

HERE = Path(__file__).resolve().parent

def rows(name):
    return [json.loads(s) for s in (HERE/name).read_text().splitlines() if s.strip()]

def check():
    cases = rows('challenge-dev-demo-cases.jsonl')
    labels = rows('challenge-dev-demo-labels.jsonl')
    annotations = rows('challenge-dev-demo-annotations.jsonl')
    plan = rows('challenge-test-plan.jsonl')
    dev_plan = rows('challenge-dev-plan.jsonl')
    assert len(cases) == len(labels) == len(annotations) == 15
    assert len(plan) == 50 and len(dev_plan) == 10
    ids = {x['case_id'] for x in cases}
    assert len(ids) == 15 and ids == {x['case_id'] for x in labels}
    all_test = {cid for x in plan for cid in x['case_ids']}
    assert len(all_test) == 150 and not ids & all_test
    assert not {x['family'] for x in plan} & {x['family'] for x in dev_plan}
    assert collections.Counter(x['difficulty'] for x in plan) == {'moderate':10,'hard':20,'very_hard':20}
    assert collections.Counter(x['difficulty'] for x in annotations) == {'moderate':3,'hard':6,'very_hard':6}
    assert collections.Counter(x['difficulty'] for x in dev_plan) == {'moderate':2,'hard':4,'very_hard':4}
    validator = TypeAdapter(DocumentResult)
    status_counts = collections.Counter()
    canonical = lambda messages: re.sub(r'\s+', ' ', ' '.join(x['text'] for x in messages)).strip().casefold()
    texts = set()
    for c,g,n in zip(cases,labels,annotations):
        assert c['case_id'] == g['case_id'] == n['case_id']
        assert 3 <= len(c['messages']) <= 10
        assert c['split'] == 'dev'
        validator.validate_python(g)
        mid = {x['id']:x for x in c['messages']}
        assert len(mid) == len(c['messages'])
        assert canonical(c['messages']) not in texts
        texts.add(canonical(c['messages']))
        for f,v in g['fields'].items():
            status_counts[v['status']] += 1
            assert all(k in mid for k in v['evidence'])
            if v['status']=='missing': assert v['value'] is None and not v['evidence']
            else: assert v['evidence'],(c['case_id'],f)
            if v['status']!='fillable': assert v['value'] is None
            if f in ('recipient_account','recipient_bik','recipient_inn') and v['status']=='fillable':
                assert re.fullmatch(r'\d+',v['value'])
                assert len(v['value']) in {'recipient_account':[20],'recipient_bik':[9],'recipient_inn':[10,12]}[f]
            for source in n['sources'].get(f,[]):
                assert source['message_id'] in mid
                assert source['quote'] in mid[source['message_id']]['text']
        assert 10 in n['mechanisms'] and len(n['mechanisms'])>=3
        lo,hi={'moderate':(3,4),'hard':(5,6),'very_hard':(7,9)}[n['difficulty']]
        assert lo <= n['complexity_score'] <= hi
        assert n['complexity_score'] == sum(n['complexity_axes'].values())
        assert len(n['mechanism_dependencies']) >= 2
    for p in plan:
        t=p['score'];assert t==sum(p['axes'].values())
        lo,hi={'moderate':(3,4),'hard':(5,6),'very_hard':(7,9)}[p['difficulty']]
        assert lo<=t<=hi and len(p['case_ids'])==3
    # Independently recomputed gold numbers; never inferred from model predictions.
    D=Decimal
    cents=lambda x:str(x.quantize(D('0.01'),rounding=ROUND_HALF_UP))
    arithmetic={
        'CH32-D009': cents(D(4)*D(450)+D(6)*D(0)),
        'CH32-D010': cents(D(5)*D(1700)*D('.9')*D('1.2')),
        'CH32-D011': cents(D(6)*D(500)*D('.8')*D('1.2')+D(2000)*D('1.1')-D(1000)),
        'CH32-D012': cents((D(1000)*D('.95')+D(150))*D('1.2')),
        'CH32-D014': cents(D(5000)*D('1.2')),
    }
    by_id={x['case_id']:x for x in labels}
    for cid,value in arithmetic.items(): assert D(str(by_id[cid]['fields']['amount_rub']['value']))==D(value)
    assert D(str(by_id['CH32-D012']['fields']['items']['value'][0]['unit_price_rub']))==D(cents(D(1000)/D(3)))
    assert len('4070381090000000862')==19
    # Input-only duplicate scan: do not read prediction files or model responses.
    duplicates=[];nearest=[]
    def grams(text):
        tokens=re.findall(r'\w+',text)
        return set(zip(tokens,tokens[1:]))
    demo_grams={x['case_id']:grams(canonical(x['messages'])) for x in cases}
    best={x['case_id']:(0.0,None,None) for x in cases}
    historical=0
    for f in (ROOT/'data').rglob('*.jsonl'):
        if HERE in f.parents:continue
        for line in f.read_text().splitlines():
            try:r=json.loads(line)
            except ValueError:continue
            msgs=r.get('messages')
            if not isinstance(msgs,list) or not msgs or not all(isinstance(m,dict) and isinstance(m.get('text'),str) for m in msgs):continue
            historical+=1;s=canonical(msgs);g=grams(s)
            if s in texts:duplicates.append(dict(source=str(f.relative_to(ROOT)),case_id=r.get('case_id')))
            for cid,dg in demo_grams.items():
                score=len(g&dg)/len(g|dg) if g|dg else 0
                if score>best[cid][0]:best[cid]=(score,str(f.relative_to(ROOT)),r.get('case_id'))
    assert not duplicates,duplicates
    # These are screening statistics, not an independence guarantee.
    report=dict(status='passed',dev_demo_cases=15,test_plan_slots=150,test_dialogues_written=0,
                demo_message_counts=collections.Counter(len(c['messages']) for c in cases),
                root_status_counts=status_counts,arithmetic=arithmetic,
                source_ids_and_quotes='valid',historical_input_rows_scanned=historical,
                exact_normalized_duplicates=duplicates,
                maximum_historical_token_bigram_jaccard={k:dict(score=v[0],file=v[1],case_id=v[2]) for k,v in best.items()},
                note='Formal checks and arithmetic do not replace human content review or prove semantic independence. Labels remain proposed.')
    (HERE/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':
    check()
