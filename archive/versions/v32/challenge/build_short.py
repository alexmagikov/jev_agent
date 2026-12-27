"""Write the selected, model blind Challenge-test and verify its gold."""
from collections import Counter
import json
from pathlib import Path
import re

from versions.v32.challenge.p0 import ROOT, DEFAULT_RUNTIME, bootstrap, sha, rows
from versions.v32.challenge.short_cases import records

DATA = ROOT / 'data/challenge-v3.2-short-test'


def build():
    rt = bootstrap(DEFAULT_RUNTIME)
    from src.main import LABEL_ADAPTER
    from src.extraction import validate_messages
    from versions.v32.study.build_independent_test import INVOICE, TRANSFER, item

    selection = json.loads((DATA / 'selection.json').read_text())
    plan = ROOT / 'data/challenge-v3.2-proposal/challenge-test-plan.jsonl'
    assert sha(plan) == selection['source_plan_sha256']
    families = {r['family']: r for r in selection['families']}
    designs = {r['family']: r for r in rows(plan)}
    output = {name: [] for name in ('cases', 'labels', 'annotations')}

    def add(family, start, question, variants, buyer=None, subject=None, extra=None, *, kind=None):
        meta = families[family]
        dt = meta['document_type']
        for cid, variant in zip(meta['case_ids'], variants, strict=True):
            text, *args = variant
            texts = [start, question, text]
            if kind in {'reprice','zero','orders','tax','lot','bank','shipping','transfer'}:
                texts += ['Что ещё меняется?', args.pop(0), 'Как зафиксировать окончательный вариант?', args.pop(0)]
            last = len(texts)
            fields = {}
            def put(key, value, ids=1, status='fillable', derivation=None):
                if isinstance(ids,int):
                    ids = [ids]
                fields[key] = dict(status=status, value=value, evidence=[f'm{i}' for i in ids], derivation=derivation)

            def amount(value, actual, formula):
                assert actual == value, (cid, actual, value)
                put('amount_rub', value, list(range(1,last+1,2)), derivation=formula)

            if buyer:
                put('recipient_name',buyer)
            if extra:
                for key, spec in extra.items():
                    put(key,*spec)
            lines = None
            if kind is None:
                for key, spec in args[0].items():
                    put(key,*spec)
            elif kind == 'packs':
                q,p = args[0]
                lines = [item('панель',q,'шт',p)]
                if q is not None:
                    amount(q*700,q*p,f'{q} * {p}')
            elif kind == 'discount':
                q,r,d,e,value = args[0]
                lines = [item('рама',q,'шт',1000), item('держатель',r,'шт',400)]
                amount(value,(q*1000*(100-d)+r*400*(100-e))//100,f'{q}*1000*(100-{d})/100 + {r}*400*(100-{e})/100')
            elif kind == 'balance':
                q,value = args[0]
                advance = (4000,0,2000)[meta['case_ids'].index(cid)]
                lines = [item('экран',q,'шт',2000)]
                amount(value,q*2000-advance,f'{q}*2000 - {advance}')
            elif kind == 'basis':
                number,date,source = args
                put('basis_number',number,[1,3])
                if date:
                    put('basis_date',date,[source] if source==3 else [1,3])
            elif kind == 'split':
                q,r,value = args[0]
                lines = [item('стойка',q,'шт',3000),item('трос',r,'м',200)]
                amount(value,q*3000+r*200,f'{q}*3000 + {r}*200')
            elif kind == 'service':
                service,value = args[0]
                service = 'доставка' if service is True else service
                lines = [item('печать'),item(service)]
                subject = 'печать и ' + service
                if value is not None:
                    put('amount_rub',value,[1,3])
            elif kind == 'budget':
                q,p,value = args[0]
                lines = [item('кронштейн',q,'шт',p)]
                subject = 'кронштейны'
                if value is None:
                    lines.append(item('покрытие'))
                    subject += ' и покрытие'
                else:
                    amount(value,q*p,f'{q}*{p}')
            elif kind == 'reprice':
                q,p,r,d,value = args
                lines = [item('фильтр',q,'шт',p)]
                subject = 'фильтры'
                if r:
                    lines.append(item('рамка',r,'шт',800))
                    subject += ' и рамки'
                amount(value,q*p*(100-d)//100+r*800,f'{q}*{p}*(100-{d})/100 + {r}*800')
            elif kind == 'zero':
                q,service,value = args
                lines = [item('датчик',q,'шт',2000),item(service)]
                subject = 'датчики и ' + service
                put('vat_mode','rate',5)
                put('vat_rate_percent',0,5)
                amount(value,q*2000,f'{q}*2000')
            elif kind == 'orders':
                idx,service,other,source = args
                put('recipient_name',('ООО «Теплица»','ООО «Полюс»')[idx],[1,7])
                put('basis_number', 'Н-53' if source==7 else ('К-11','Н-52')[idx],source if source==7 else [1,7])
                put('basis_date',('2027-01-15','2027-02-16')[idx],[1,7])
                subject = service + (' и '+other if other else '')
                lines = [item(service)] + ([item(other)] if other else [])
            elif kind == 'tax':
                subject,q,p,value = args
                rate = 10 if q==4 else 20
                factor = 100 if q==10 else 100+rate
                lines = [item(subject,q,'шт',p)]
                put('vat_mode','rate',5)
                put('vat_rate_percent',rate,5)
                amount(value,q*p*factor//100,f'{q}*{p}*{factor}/100')
            elif kind == 'lot':
                q,p,value = args
                base = 16000 if q==4 else 15000
                assert base//10 == p
                lines = [item('лист',q,'шт',p)]
                amount(value,q*base//10,f'{q}*{base}/10')
            elif kind == 'bank':
                name, specs = args
                put('recipient_name',name,3)
                for key,spec in specs.items():
                    put(key,*spec)
            elif kind == 'shipping':
                q,r,delivery,fee,d,value = args
                lines = [item('стойка',q,'шт',1500),item('стяжка',r,'шт',200),item(delivery)]
                subject = 'стойки, стяжки и '+delivery
                amount(value,(q*1500+r*200)*(100-d)//100+fee,f'({q}*1500 + {r}*200)*(100-{d})/100 + {fee}')
            elif kind == 'transfer':
                account,card,bank,value = args
                put('source_account_kind',account,5)
                put('recipient_relation','self',[1,5,7])
                for key,v in (('destination_card_masked',card),('destination_bank',bank)):
                    put(key,v,[1,3,7] if v is None or value=='missing' else [1,5,7],'ambiguous' if v is None else 'fillable')
                if value!='missing':
                    put('amount_rub',value,[1,7] if value is None else [1,5,7],'ambiguous' if value is None else 'fillable')
            if kind in {'discount','balance','split','service','budget','reprice','lot','shipping'}:
                put('vat_mode','no_vat')
            if kind=='tax':
                subject = args[0]
            if subject:
                ids = list(range(1,last+1,2))
                put('subject',subject,ids)
                put('items',lines or [item(subject)],ids)
            expected = INVOICE if dt=='invoice_draft' else TRANSFER if dt=='transfer_draft' else []
            assert set(fields)<=set(expected),cid
            fields = {k:fields.get(k,dict(status='missing',value=None,evidence=[],derivation=None)) for k in expected}
            messages = [dict(id=f'm{i}',role='user' if i%2 else 'assistant',text=t) for i,t in enumerate(texts,1)]
            case = dict(case_id=cid,split='test',messages=messages)
            validate_messages(rt.InputCase.model_validate(case).messages)
            label = dict(case_id=cid,document_type=dt,fields=fields)
            if dt=='none':
                label['reason'] = 'Запрошена выписка.'
            LABEL_ADAPTER.validate_python(label)
            for f in fields.values():
                assert (f['status']=='fillable') == (f['value'] is not None)
                assert bool(f['evidence']) == (f['status']!='missing')
                assert set(f['evidence']) <= {m['id'] for m in messages if m['role']=='user'}
            annotation = {k:meta[k] for k in ('family','difficulty','mechanisms')}
            axes = designs[family]['axes']
            annotation.update(case_id=cid,complexity_axes=axes,complexity_score=sum(axes.values()))
            output['cases'].append(case)
            output['labels'].append(label)
            output['annotations'].append(annotation)

    records(add)
    assert Counter(a['family'] for a in output['annotations']) == dict.fromkeys(families,3)
    assert Counter(a['difficulty'] for a in output['annotations']) == dict(moderate=12,hard=24,very_hard=24)
    def signature(case):
        return re.sub(r'\W+', '', ' '.join(m['text'] for m in case['messages']).casefold())
    signatures = {signature(c) for c in output['cases']}
    assert len(signatures)==60
    for name in ('challenge-v3.2-dev','v3.2-independent-test-r2'):
        assert signatures.isdisjoint(map(signature,rows(ROOT/'data'/name/'cases.jsonl')))
    manifest = DATA/'manifest.sha256'
    if manifest.exists():
        raise FileExistsError(manifest)
    for name, entries in output.items():
        (DATA/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in entries))
    paths = [DATA/f'{key}.jsonl' for key in output]+[DATA/'selection.json']
    manifest.write_text(''.join(f'{sha(p)}  {p.name}\n' for p in paths))
    print(sha(manifest))


if __name__ == '__main__':
    build()
