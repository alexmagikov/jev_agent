"""Model blind fixtures for the natural wording follow-up."""
import json
from pathlib import Path
import re
from versions.v32.challenge.p0 import ROOT, DEFAULT_RUNTIME, bootstrap, rows, sha

DATA = ROOT/'data/wording-natural-v3.2-dev'

SERVICES = [
    ('поверка весов на месте','Нужен счёт за поверку весов на месте. Само оборудование покупать не будем.'),
    ('термографический осмотр щита','Подготовьте счёт за термографический осмотр щита. Обычный визуальный осмотр не заказываем.'),
    ('перевод инструкции с заверением','Сделайте счёт за перевод инструкции с заверением. Перевод без заверения не подходит.'),
    ('испытание шланга под давлением','Счёт нужен за испытание шланга под давлением. Шланг уже наш.'),
    ('выездная юстировка проектора','Закройте черновик счёта на выездную юстировку проектора. В мастерскую проектор не повезём.'),
]
ROLES = [
    ('чистка воздуховода', 8400, 350,'Прислали цену целиком за работу: {a} ₽. {b} ₽ — расходники мастера, отдельно их не выставляем.'),
    ('замена прокладки насоса', 6700, 900,'Заказчик платит {a} ₽ за всю замену. {b} ₽ — наш внутренний лимит на прокладку.'),
    ('съёмка интерьера', 12400, 3000,'За всю съёмку {a} ₽. {b} ₽ указан как ориентир затрат на дорогу, к счёту его не прибавляйте.'),
    ('печать пробного плаката', 1750, 240,'Вся пробная печать стоит {a} ₽. {b} ₽ — цена листа в магазине, клиенту бумагу отдельно не продаём.'),
    ('оцифровка плёнки', 5360, 420,'{a} ₽ за всю оцифровку. {b} ₽ — стоимость доставки в старом заказе. Доставки сейчас нет.'),
]
CORRECTIONS = [
    ('ремни', '****7821','ВТБ','Сбербанк','расчётного', 5600, 4800),
    ('резерв','****3496','Т-Банк','ВТБ','накопительного', 7200, 6150),
    ('покупка','****6075','Сбербанк','Т-Банк','текущего', 9450, 9970),
    ('подписка','****5302','ВТБ','Сбербанк','накопительного', 4130, 2740),
    ('личные расходы','****8659','Сбербанк','ВТБ','расчётного', 3830, 3360),
]
CANCEL = [
    ('сушку досок','подбор покрытия','сушка досок','Пропитку обсудим позже, сейчас её тоже не надо.'),
    ('настройку реле','выезд специалиста','настройка реле','Настройку выполним в мастерской.'),
    ('заточку фрез','тест реза','заточка фрез','Результат тестировать будем сами.'),
    ('ремонт пульта','доставку','ремонт пульта','Пульт заберу самостоятельно.'),
    ('замер проёма','подготовку визуализации','замер проёма','Визуализация пойдёт другим заказом.'),
]
OWNERS = [
    ('ООО Маяк Севера','инвентаризация стеллажей','pay-mayak@example.org','sell-mayak@example.org'),
    ('АО Линия Сада','разработка схемы полива','calc-linia@example.org','sell-linia@example.org'),
    ('ООО Литая форма','проточка вала','buh-lito@example.org','sell-lito@example.org'),
    ('ООО Парусный зал','проверка вентиляции','pay-zal@example.org','sell-zal@example.org'),
    ('ИП Савин Олег','верстка инструкции','chet-savin@example.org','sell-savin@example.org'),
]
CALC = [
    ('балка','балки',6,1700,10,'Скидка {d}% на все балки.'),
    ('муфта','муфты',8,340,15,'Согласовали скидку {d}%, её вычтите с этой позиции.'),
    ('кожух','кожухи',5,2400,20,'К согласованной цене кожухов примените скидку {d}%.'),
    ('рамка','рамки',12,680,25,'Рамки идут со скидкой {d}%.'),
    ('контейнер','контейнеры',9,1200,5,'Проведите скидку {d}% на контейнеры, тариф в строке оставьте исходный.'),
]


def build():
    rt = bootstrap(DEFAULT_RUNTIME)
    from src.main import LABEL_ADAPTER
    from src.extraction import validate_messages
    from versions.v32.study.build_independent_test import INVOICE, TRANSFER, item, prepare, raw
    cases,labels,annotations = [],[],[]

    def add(family,texts,fields,*,transfer=False,calc=None):
        cid=f'WN-{len(cases)+1:02d}'
        messages=[dict(id=f'm{i}',role='assistant' if i%2==0 else 'user',text=t) for i,t in enumerate(texts,1)]
        dt='transfer_draft' if transfer else 'invoice_draft'
        proposal={k:raw() for k in (TRANSFER if transfer else INVOICE)}
        for key,(value,ids) in fields.items():
            proposal[key]=raw(value,[(i,texts[i-1]) for i in ids])
        if calc:
            q,p,d=calc
            operands=[(1,q,'qty'),(1,p,'price'),(3,d,'discount')]
            proposal['amount_rub']={**raw(evidence=[(1,texts[0]),(3,texts[2])],status='fillable'),
                'calculation':{'expression':'qty * price * (100 - discount) / 100',
                               'operands':[dict(name=k,source=dict(message_id=f'm{i}',quote=str(v))) for i,v,k in operands]}}
        case=dict(case_id=cid,split='dev',messages=messages)
        parsed=rt.InputCase.model_validate(case)
        validate_messages(parsed.messages)
        result=prepare(dt,proposal,parsed.messages)
        for k,(v,_) in fields.items():
            assert result[k]['value']==v,(cid,k,result[k]['value'],v)
        if calc:
            assert result['amount_rub']['value']==q*p*(100-d)/100
        label=dict(case_id=cid,document_type=dt,fields=result)
        LABEL_ADAPTER.validate_python(label)
        cases.append(case); labels.append(label)
        annotations.append(dict(case_id=cid,family=f'{family}-{cid}',mechanisms=[family],
                                difficulty='moderate',complexity_axes={'T':0,'S':0,'D':0},complexity_score=0))

    for name,text in SERVICES:
        add('completeness',[text],{'subject':(name,[1]),'items':([item(name)],[1])})
    for name,a,b,text in ROLES:
        add('numeric_role',[f'Нужен счёт за {name}. '+text.format(a=a,b=b)],
            {'subject':(name,[1]),'items':([item(name)],[1]),'amount_rub':(a,[1])})
    for _,card,bank,other,account,old,new in CORRECTIONS:
        add('correction',[f'Переведи себе {old} рублей с {account} счёта на мою карту {card}; банк карты {other}.',
                          'Карту и сумму оставляем?',
                          f'Карта та же, но её банк — {bank}. Сумму исправь на {new} рублей. Счёт списания прежний.'],
            {'amount_rub':(new,[3]),'destination_card_masked':(card,[1,3]),'destination_bank':(bank,[3]),
             'source_account_kind':({'расчётного':'расчётный счёт','накопительного':'накопительный счёт','текущего':'текущий счёт'}[account],[1,3]),
             'recipient_relation':('self',[1])},transfer=True)
    for service,extra,name,note in CANCEL:
        add('cancellation',[f'Делаем счёт на {service} и {extra}.','Обе услуги оставить?',
                            f'Оставляем только {service}. Вторую услугу исключите. {note}'],
            {'subject':(name,[1,3]),'items':([item(name)],[1,3])})
    for buyer,name,buy,sell in OWNERS:
        add('ownership',[f'Покупатель {buyer}. Счёт за {name}. Адрес продавца {sell}.',
                         'Какой адрес указать для получения счёта?',
                         f'Для текущего покупателя используйте {buy}. Первый ящик принадлежит продавцу.'],
            {'recipient_name':(buyer,[1]),'recipient_email':(buy,[3]),'subject':(name,[1]),'items':([item(name)],[1])})
    for name,plural,q,price,discount,closing in CALC:
        add('calculation',[f'Счёт за {plural}: {q} шт. по {price} рублей за штуку. Без НДС.',
                           'Есть отдельная скидка?',closing.format(d=discount)],
            {'subject':(plural,[1]),'items':([item(name,q,'шт',price)],[1]),
             'vat_mode':('no_vat',[1])},calc=(q,price,discount))
    def sig(row):
        return re.sub(r'\W+','',' '.join(m['text'] for m in row['messages']).casefold())
    unique={sig(c) for c in cases}
    assert len(unique)==len(cases)==30
    for p in (ROOT/'data').rglob('cases*.jsonl'):
        if DATA in p.parents:
            continue
        assert not unique.intersection(sig(r) for r in rows(p) if 'messages' in r),p
    DATA.mkdir(parents=True,exist_ok=True)
    files={'cases':cases,'labels':labels,'annotations':annotations}
    if (DATA/'manifest.sha256').exists():
        raise FileExistsError('Dataset already frozen')
    for name,records in files.items():
        (DATA/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    (DATA/'manifest.sha256').write_text(''.join(f"{sha(DATA/f'{k}.jsonl')}  {k}.jsonl\n" for k in files))
    print(sha(DATA/'manifest.sha256'))


if __name__=='__main__':
    build()
