"""Offline audit of the full challenge-dev, with no inference dependencies."""
import ast
import collections
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'.scratch/v32-final-low-strict-r2'))
from pydantic import TypeAdapter
from src.schemas.document_schemas import DocumentResult

DATA=ROOT/'data/challenge-v3.2-dev'

def rows(path):return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]

def decimal_expression(text):
    def evaluate(n):
        if isinstance(n,ast.Constant) and type(n.value) in (int,float):return Decimal(str(n.value))
        if isinstance(n,ast.BinOp):
            a,b=evaluate(n.left),evaluate(n.right)
            if isinstance(n.op,ast.Add):return a+b
            if isinstance(n.op,ast.Sub):return a-b
            if isinstance(n.op,ast.Mult):return a*b
            if isinstance(n.op,ast.Div):return a/b
        raise ValueError('Only finite arithmetic literals/operators are permitted')
    return evaluate(ast.parse(text,mode='eval').body).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)


def main():
    cases=rows(DATA/'cases.jsonl');labels=rows(DATA/'labels.jsonl');notes=rows(DATA/'annotations.jsonl');plan=rows(DATA/'plan.jsonl')
    assert len(cases)==len(labels)==len(notes)==30 and len(plan)==10
    ids={x['case_id'] for x in cases};assert len(ids)==30
    assert ids=={cid for x in plan for cid in x['case_ids']}
    assert collections.Counter(x['difficulty'] for x in notes)=={'moderate':6,'hard':12,'very_hard':12}
    assert collections.Counter(x['document_type'] for x in labels)=={'invoice_draft':18,'transfer_draft':9,'none':3}
    by_id={x['case_id']:x for x in cases};adapter=TypeAdapter(DocumentResult)
    status=collections.Counter();calculations=[];review=[]
    for c,g,n in zip(cases,labels,notes):
        assert c['case_id']==g['case_id']==n['case_id'] and c['split']=='dev'
        adapter.validate_python(g)
        mid={m['id']:m for m in c['messages']};assert len(mid)==len(c['messages']) and 3<=len(mid)<=10
        lo,hi={'moderate':(3,4),'hard':(5,6),'very_hard':(7,9)}[n['difficulty']]
        assert lo<=sum(n['complexity_axes'].values())==n['complexity_score']<=hi
        assert len(n['mechanism_dependencies'])>=2 and 10 in n['mechanisms']
        for f,v in g['fields'].items():
            status[v['status']]+=1
            if v['status']=='missing':assert v['value'] is None and not v['evidence']
            else:assert v['evidence']
            assert all(i in mid for i in v['evidence'])
            assert {s['message_id'] for s in n['sources'].get(f,[])}==set(v['evidence'])
            for s in n['sources'].get(f,[]):assert s['quote'] in mid[s['message_id']]['text']
            if v['status']=='fillable' and f in ['recipient_account','recipient_bik','recipient_inn']:
                assert re.fullmatch(r'\d+',v['value'])
                assert len(v['value']) in {'recipient_account':[20],'recipient_bik':[9],'recipient_inn':[10,12]}[f]
        for calc in n['calculations']:
            value=decimal_expression(calc['expression']);assert value==Decimal(calc['result'])
            actual=g['fields']['items']['value'][0]['unit_price_rub'] if calc['expression']=='1000 / 3' else g['fields']['amount_rub']['value']
            assert Decimal(str(actual))==value
            assert all(x in mid for x in calc['sources'])
            calculations.append({'case_id':c['case_id'],**calc})
        review.append({'case_id':c['case_id'],'difficulty':n['difficulty'],'score':n['complexity_score'],'axes':n['complexity_axes'],'messages':len(mid),'dependencies':n['mechanism_dependencies'],'status':'author_content_review_completed_human_review_not_claimed'})
    oldcases=rows(ROOT/'data/challenge-v3.2-proposal/challenge-dev-demo-cases.jsonl')
    oldlabels=rows(ROOT/'data/challenge-v3.2-proposal/challenge-dev-demo-labels.jsonl')
    assert all(c==by_id[c['case_id']] for c in oldcases)
    gold={g['case_id']:g for g in labels};assert all(g==gold[g['case_id']] for g in oldlabels)
    canonical=lambda ms:re.sub(r'\s+',' ',' '.join(x['text'] for x in ms)).casefold().strip()
    texts={canonical(c['messages']) for c in cases};assert len(texts)==30
    duplicates=[];old_count=0
    for path in (ROOT/'data').rglob('*.jsonl'):
        if DATA in path.parents or ROOT/'data/challenge-v3.2-proposal' in path.parents:continue
        for x in rows(path):
            ms=x.get('messages')
            if not isinstance(ms,list) or not ms or not all(isinstance(m,dict) and isinstance(m.get('text'),str) for m in ms):continue
            old_count+=1
            if canonical(ms) in texts:duplicates.append([str(path.relative_to(ROOT)),x.get('case_id')])
    assert not duplicates,duplicates
    result={'status':'passed','cases':30,'families':10,'document_types':dict(collections.Counter(g['document_type'] for g in labels)),
            'difficulty':dict(collections.Counter(n['difficulty'] for n in notes)),'root_statuses':dict(status),
            'message_counts':dict(collections.Counter(len(c['messages']) for c in cases)),
            'original_15_cases_and_labels_unchanged':True,'exact_normalized_duplicates':duplicates,
            'historical_input_rows_compared':old_count,'calculations':calculations,'case_review':review,
            'template_limitations':['Synthetic dialogues remain clearer and more explicit than typical client logs.','Many assistant summaries and explicit corrections are intentional but may cue models.','No empirical difficulty or model error frequency has been measured.']}
    (DATA/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('case_review','calculations')},ensure_ascii=False))

if __name__=='__main__':main()
