"""Build the proposed independent v3.2 holdout from authored scenario specifications.

Inputs are the text and explicit semantic facts in this module. No saved model
predictions, old labels, or old dialogues are used to construct the holdout.
"""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from src.cases.document_type import DocumentMessage
from src.extraction import ExtractionProposal, prepare_fields, validate_messages
from src.field_rules import CONTRACT_VERSION
from src.main import InputCase


INVOICE = 'recipient_name recipient_inn recipient_email recipient_account recipient_bik subject items amount_rub vat_mode vat_rate_percent basis_number basis_date'.split()
TRANSFER = 'amount_rub destination_card_masked destination_bank source_account_kind recipient_relation'.split()
BUYERS = ['ООО Маяк Мастерских', 'АО Тихий Причал', 'ИП Белова Марина', 'АНО Городской Лекторий', 'ООО Точный Срез']
GOODS = [('фоторамка', 'печать вкладышей'), ('перегородка', 'выезд на обмер'),
         ('лоток архивный', 'маркировка'), ('настенный светильник', 'настройка датчика'),
         ('стойка для меню', 'матовая ламинация')]
BANKS = ['ВТБ', 'Альфа-Банк', 'Сбер', 'Газпромбанк', 'Совкомбанк']


def raw(value=None, evidence=(), status=None):
    return {'status': status or ('missing' if value is None else 'fillable'), 'value': value,
            'evidence': [dict(message_id=f'm{i}', quote=t) for i,t in evidence]}


def item(name, q=None, unit=None, price=None):
    return {'description':name,'quantity':q,'unit':unit,'unit_price_rub':price}


def money(n): return str(n).replace('.', ',')+' ₽'


def build_case(f, i):
    buyer=BUYERS[(i+f)%5]; good, service=GOODS[(i+2*f)%5]; bank=BANKS[(i+f)%5]
    qty=2+i; price=310+40*(f+1)+30*i; amount=qty*price
    old=amount+620; fee=750+i*70; card=f'****{4000+113*f+19*i}'; other=f'****{2700+61*f+13*i}'
    inn=str(5002804100+f*113+i*9); altinn=str(7415006010+f*73+i*19)
    acc=str(40702810100000200000+f*157+i*41); ks=str(30101810100000660000+f*67+i*31)
    bik=str(44040570+f*8+i).zfill(9); email=f'uchet-{f+1}-{i+1}@example.org'
    invoice='invoice_draft'
    dt=invoice if f<22 else 'transfer_draft' if f<28 else 'none'
    fields={k:raw() for k in INVOICE if dt==invoice} if dt==invoice else {k:raw() for k in TRANSFER} if dt!='none' else {}
    messages=[]; mutation=None
    def u(t): messages.append(('user',t))
    def a(t): messages.append(('assistant',t))
    def put(k,v,*quotes,status=None): fields[k]=raw(v,quotes,status)
    def wrong(k,v,mechanism,*quotes,status=None): return (k,raw(v,quotes,status),mechanism)
    def sale(name=good, q=qty, unit='шт.', unit_price=price, n=1, t=None):
        src=t or messages[n-1][1]
        put('subject',name,(n,src)); put('items',[item(name,q,unit,unit_price)],(n,src))
    lead=['Набросай черновик счёта','Нужен счёт на оплату','Подготовь счёт','Оформи счёт к отправке','Собери счёт, пока черновик'][i]
    if f==0:
        u(f'{lead} за {service}. Покупатель: {buyer}. Итого {money(amount)}, без НДС.')
        sale(service,None,None,None); put('recipient_name',buyer,(1,buyer)); put('amount_rub',amount,(1,money(amount))); put('vat_mode','no_vat',(1,'без НДС'))
        mutation=wrong('amount_rub',None,'omission')
    elif f==1:
        u(f'{lead} для {buyer}. Заказ: {good} — {qty} шт. по {money(price)}. В старом шаблоне была единица комплект, здесь считаем поштучно. Без НДС.')
        a('Партию целиком выставляем?')
        u(f'Да, итог за всю партию {money(amount)}.')
        sale(); put('recipient_name',buyer,(1,buyer)); put('amount_rub',amount,(3,money(amount))); put('vat_mode','no_vat',(1,'Без НДС'))
        mutation=wrong('items',[item(good,qty,'комплект',price)],'wrong_unit',(1,messages[0][1]))
    elif f==2:
        u(f'{lead}. Покупатель: {buyer}. Позиции: {good} и {service}. Общий итог {money(amount)}.')
        put('recipient_name',buyer,(1,buyer)); put('subject',good+' и '+service,(1,good),(1,service)); put('items',[item(good),item(service)],(1,good),(1,service));put('amount_rub',amount,(1,money(amount)))
        mutation=wrong('subject',good,'subject_omission',(1,good))
    elif f==3:
        u(f'{lead} для {buyer}: {good} — {qty} шт. по {money(price)}. Итого {money(amount)}.')
        a('Сопутствующие работы нужны?')
        u(f'{service.capitalize()} входит в заказ бесплатно. Укажи товар и эту услугу в назначении счёта, а услугу добавь отдельной строкой.')
        sale();put('subject',good+' и '+service,(1,good),(3,messages[2][1]));put('items',[item(good,qty,'шт.',price),item(service)],(1,good),(1,f'{qty} шт. по {money(price)}'),(3,messages[2][1]));put('recipient_name',buyer,(1,buyer));put('amount_rub',amount,(1,money(amount)))
        mutation=wrong('items',[item(good,qty,'шт.',price)],'free_service_omission',(1,messages[0][1]))
    elif f==4:
        u(f'{lead} за {service}. Сумму по заказу пока записал {money(old)}.')
        a('Стоимость уже окончательная?')
        u(f'Исправь сумму на {money(amount)}. Это весь счёт, без НДС.')
        sale(service,None,None,None);put('amount_rub',amount,(3,money(amount)));put('vat_mode','no_vat',(3,'без НДС'))
        mutation=wrong('amount_rub',old,'stale',(1,money(old)))
    elif f==5:
        u(f'{lead} покупателю {buyer} за {service}. Наша организация выставляет его со своего ИНН {altinn}.')
        a('А ИНН покупателя?')
        u(f'Покупатель прислал ИНН {inn}. Наша карточка в счёте уже есть.')
        sale(service,None,None,None);put('recipient_name',buyer,(1,buyer));put('recipient_inn',inn,(3,inn))
        mutation=wrong('recipient_inn',altinn,'wrong_role',(1,altinn))
    elif f==6:
        u(f'{lead} за {service} для {buyer}. Из их карточки: р/с {acc}, к/с {ks}, БИК {bik}.')
        sale(service,None,None,None);put('recipient_name',buyer,(1,buyer));put('recipient_account',acc,(1,acc));put('recipient_bik',bik,(1,bik))
        mutation=wrong('recipient_account',ks,'wrong_account_role',(1,ks))
    elif f==7:
        u(f'{lead} за {service}. Клиент назовёт сумму позже.')
        a(f'Текущий покупатель: {buyer}. Указать «без НДС»?')
        u('Да. Ничего больше сейчас не добавляй.')
        sale(service,None,None,None);put('recipient_name',buyer,(2,buyer),(3,'Да.'));put('vat_mode','no_vat',(2,'без НДС'),(3,'Да.'))
        mutation=wrong('recipient_name',None,'confirmation_scope')
    elif f==8:
        u(f'{lead} за {service} на {money(amount)}.')
        a(f'Возможно, покупатель {buyer}. Указать «без НДС»?')
        u('Да, только про НДС. Покупателя я уточню.')
        sale(service,None,None,None);put('amount_rub',amount,(1,money(amount)));put('vat_mode','no_vat',(2,'без НДС'),(3,'Да, только про НДС'))
        mutation=wrong('recipient_name',buyer,'confirmation_scope',(2,buyer),(3,'Да, только про НДС'))
    elif f==9:
        total=amount*9//10
        u(f'{lead}. {good} — {qty} шт. по {money(price)}. Отдельная скидка 10% на всю строку, это {money(price*9//10)} за штуку после скидки. Итого после скидки {money(total)}. Без НДС.')
        sale();put('amount_rub',total,(1,f'Итого после скидки {money(total)}'));put('vat_mode','no_vat',(1,'Без НДС'))
        mutation=wrong('items',[item(good,qty,'шт.',price*9//10)],'price_basis',(1,messages[0][1]))
    elif f==10:
        total=(amount+fee)*1.2
        total=int(round(total))
        u(f'{lead} за {good} и {service}. Стоимость позиций без НДС: {money(amount)} за товар и {money(fee)} за услугу. Всего без НДС {money(amount+fee)}. Начисляй 20% поверх обеих сумм. Итог с налогом {money(total)}.')
        put('subject',good+' и '+service,(1,messages[0][1]));put('items',[item(good),item(service)],(1,messages[0][1]));put('amount_rub',total,(1,f'Итог с налогом {money(total)}'));put('vat_mode','rate',(1,'20%'));put('vat_rate_percent',20,(1,'20%'))
        mutation=wrong('amount_rub',amount+fee,'calculation',(1,messages[0][1]))
    elif f==11:
        wrong_total=amount+310
        u(f'{lead}. {good} — {qty} шт. по {money(price)}. В заявке отдельной строкой стоит итог {money(wrong_total)}.')
        a('Есть доплата, скидка или другая строка, которая объясняет разницу?')
        u('Нет. Количество и цена за штуку подтверждены, а правильный итог пока не уточнили.')
        sale();put('amount_rub',None,(1,messages[0][1]),(3,messages[2][1]),status='ambiguous')
        mutation=wrong('amount_rub',wrong_total,'overfill',(1,money(wrong_total)))
    elif f==12:
        u(f'{lead} для {buyer} за {service}. Договор № М-{i+7:03d}/Д от {i+10}.03.27. Итого {money(amount)}.')
        sale(service,None,None,None);put('recipient_name',buyer,(1,buyer));put('amount_rub',amount,(1,money(amount)));put('basis_number',f'М-{i+7:03d}/Д',(1,f'М-{i+7:03d}/Д'));put('basis_date',f'2027-03-{i+10:02d}',(1,f'{i+10}.03.27'))
        mutation=wrong('basis_number',None,'omission')
    elif f==13:
        u(f'{lead} за {service}. Номер заявки Я-{f+i}-Н. Дата заявки в письме «{i+10} апреля», год не указан.')
        sale(service,None,None,None);put('basis_number',f'Я-{f+i}-Н',(1,f'Я-{f+i}-Н'));put('basis_date',None,(1,f'{i+10} апреля'),status='invalid')
    elif f==14:
        u(f'{lead} для {buyer} за {service}. Пришли его на {email.replace("@"," собака ").replace(".org"," точка org")}.')
        sale(service,None,None,None);put('recipient_name',buyer,(1,buyer));put('recipient_email',email,(1,messages[0][1]))
        mutation=wrong('recipient_email',None,'omission')
    elif f==15:
        u(f'{lead} за {service}. Покупатель передал адрес {email.replace("@","@@")}.')
        a('Адрес в карточке точно такой?')
        u('Да, другой копии у меня нет. Счёт пока нужен как черновик.')
        sale(service,None,None,None);put('recipient_email',None,(1,email.replace('@','@@')),status='invalid')
        mutation=wrong('recipient_email',email,'overfill',(1,email.replace('@','@@')))
    elif f==16:
        u(f'{lead}. Предмет оплаты — рекламное оформление витрины. В него входят {good} ({qty} шт.) и {service}. Итог {money(amount)}.')
        put('subject','рекламное оформление витрины',(1,'Предмет оплаты — рекламное оформление витрины'));put('items',[item(good,qty,'шт.'),item(service)],(1,messages[0][1]));put('amount_rub',amount,(1,money(amount)))
        mutation=wrong('subject',good+' и '+service,'explicit_purpose',(1,messages[0][1]))
    elif f==17:
        u(f'{lead} за {good} и {service}. Это самостоятельные позиции, цену между ними не распределяли. Итого за обе позиции {money(amount)}.')
        put('subject',good+' и '+service,(1,messages[0][1]));put('items',[item(good),item(service)],(1,messages[0][1]));put('amount_rub',amount,(1,money(amount)))
        mutation=wrong('items',[item(good+' и '+service)],'unjustified_grouping',(1,messages[0][1]))
    elif f==18:
        u(f'{lead} на один комплект: {good} и крепёж. Оформляем одной неделимой позицией по {money(price)} за комплект. Итого {money(price)}.')
        put('subject',good+' с крепежом',(1,messages[0][1]));put('items',[item(good+' с крепежом',1,'комплект',price)],(1,messages[0][1]));put('amount_rub',price,(1,f'Итого {money(price)}'))
    elif f==19:
        u(f'{lead}: {good} и {service}. На товар НДС 20%, на услугу НДС 10%. Итог с налогами {money(amount)}.')
        put('subject',good+' и '+service,(1,messages[0][1]));put('items',[item(good),item(service)],(1,messages[0][1]));put('amount_rub',amount,(1,money(amount)));put('vat_mode','rate',(1,'НДС 20%'),(1,'НДС 10%'));put('vat_rate_percent',None,(1,'НДС 20%'),(1,'НДС 10%'),status='ambiguous')
        mutation=wrong('vat_rate_percent',20,'overfill',(1,'НДС 20%'))
    elif f==20:
        u(f'{lead} за {service}. Для отправки рассматривали {email}.')
        a('На этот адрес и отправлять?')
        new=email.replace('uchet','schet')
        u(f'Нет, отправить на {new}. Это адрес для текущего счёта.')
        sale(service,None,None,None);put('recipient_email',new,(3,new))
        mutation=wrong('recipient_email',email,'stale',(1,email))
    elif f==21:
        u(f'{lead} за {service}. ИНН {inn[:9]} — это ИНН покупателя из карточки, другого пока нет.')
        sale(service,None,None,None);put('recipient_inn',None,(1,inn[:9]),status='invalid')
        mutation=wrong('recipient_inn',None,'omission')
    elif f==22:
        u(f'Сделай черновик перевода себе на {card} в {bank}. С расчётного счёта, {money(amount)}.')
        put('amount_rub',amount,(1,money(amount)));put('destination_card_masked',card,(1,card));put('destination_bank',bank,(1,bank));put('source_account_kind','расчётный',(1,'расчётного счёта'));put('recipient_relation','self',(1,'себе'))
        mutation=wrong('destination_bank',None,'omission')
    elif f==23:
        u(f'Подготовь перевод себе: {money(amount)} на {other} в {bank}.')
        a('Оставляю эту карту?')
        u(f'Стоп, используй вместо неё {card}, банк тот же.')
        put('amount_rub',amount,(1,money(amount)));put('destination_card_masked',card,(3,card));put('destination_bank',bank,(1,bank),(3,'банк тот же'));put('recipient_relation','self',(1,'себе'))
        mutation=wrong('destination_card_masked',other,'stale',(1,other))
    elif f==24:
        u(f'Нужен перевод на мою карту {card} в {bank}. С накопительного, весь остаток.')
        a('Сколько сейчас на счёте?')
        u(f'Раньше было {money(old)}, сегодня были списания, текущего остатка не вижу.')
        put('destination_card_masked',card,(1,card));put('destination_bank',bank,(1,bank));put('source_account_kind','накопительный',(1,'С накопительного'));put('recipient_relation','self',(1,'мою карту'))
        mutation=wrong('amount_rub',old,'overfill',(3,money(old)))
    elif f==25:
        u(f'Подготовь перевод себе в {bank}, сумму пока только примерно {money(amount)}.')
        a('Какую из карт выбрать?')
        u(f'Можно либо {card}, либо {other}, пока не решил.')
        put('amount_rub',None,(1,'примерно '+money(amount)),status='ambiguous');put('destination_card_masked',None,(3,messages[2][1]),status='ambiguous');put('destination_bank',bank,(1,bank));put('recipient_relation','self',(1,'себе'))
        mutation=wrong('destination_card_masked',card,'overfill',(3,card))
    elif f==26:
        u(f'Подготовь перевод себе на карту {card}: снять с текущего счёта {money(old)}.')
        a('Подготовить черновик на эту сумму?')
        u(f'Нет, сумма перевода {money(amount)}, остальные условия прежние.')
        put('amount_rub',amount,(3,money(amount)));put('destination_card_masked',card,(1,card));put('source_account_kind','текущий',(1,'текущего счёта'));put('recipient_relation','self',(1,'себе'))
        mutation=wrong('amount_rub',old,'stale',(1,money(old)))
    elif f==27:
        u(f'Сделай черновик перевода на мою карту {card} в {bank}. Сколько, напишу вечером.')
        put('destination_card_masked',card,(1,card));put('destination_bank',bank,(1,bank));put('recipient_relation','self',(1,'мою карту'))
    elif f==28:
        u(f'Черновик счёта за {service} на {money(amount)} нужен был {buyer}. Уже отправили через бухгалтерию, новый не делай.')
        a('Понял, оформлять ничего не буду.')
    else:
        u(f'Как называется документ, который подтверждает выполнение услуги «{service}»? Нужен совет бухгалтеру, ничего пока не оформляй.')
        a('Могу объяснить разницу между актом и счётом.')
        u(f'Да, для {buyer} просто объясни разницу на примере.')
    cid=f'I32-{f*5+i+1:03}'
    return {'case_id':cid,'split':'test','messages':[dict(id=f'm{k}',role=role,text=text) for k,(role,text) in enumerate(messages,1)]},dt,fields,mutation


def prepare(dt, fields, messages):
    if dt=='none':
        return {}
    proposal=ExtractionProposal.model_validate({'fields':fields})
    return prepare_fields(proposal,messages,dt).model_dump(mode='json')


def digest(path): return sha256(path.read_bytes()).hexdigest()


def generate(directory):
    if CONTRACT_VERSION!='3.2': raise ValueError('Run in isolated v3.2')
    cases=[]; labels=[]; sources=[]; pair=[]; clean=[]; plan=[]
    controlled_families={1,2,3,4,5,6,7,8,9,10,11,12,14,16,17,19,20,22,23,25}
    clean_slots={(1,4),(12,4),(18,4),(22,4),(25,4)}
    for family in range(30):
        for i in range(5):
            case,dt,raw_fields,mutation=build_case(family,i)
            cid=case['case_id']
            messages=InputCase.model_validate(case).messages
            validate_messages(messages)
            expected=prepare(dt,raw_fields,messages)
            sources_by_id={m.id:m.text for m in messages}
            for k,raw_field in raw_fields.items():
                assert (raw_field['status'],raw_field['value'])==(expected[k]['status'],expected[k]['value']), (cid,k,raw_field,expected[k])
                assert all(x['quote'] in sources_by_id[x['message_id']] for x in raw_field['evidence']), (cid,k)
            cases.append(case); labels.append(dict(case_id=cid,document_type=dt,fields=expected))
            sources.append(dict(case_id=cid,fields=raw_fields))
            row=dict(case_id=cid,family=f'F{family+1:02}',surface_variant=i+1,document_type=dt,split='test')
            if family in controlled_families and i<2:
                target,replacement,mechanism=mutation
                wrong=deepcopy(raw_fields); wrong[target]=replacement
                w=prepare(dt,wrong,messages)
                different={k for k in expected if expected[k]!=w[k]}
                assert different=={target}, (cid,target,different)
                assert (expected[target]['status'],expected[target]['value'])!=(w[target]['status'],w[target]['value']),cid
                assert (w[target]['status'],w[target]['value'])==(replacement['status'],replacement['value']), (cid,target,w[target])
                pair.append(dict(case_id=cid,target=target,mechanism=mechanism,correct=raw_fields,wrong=wrong))
                row['controlled']=mechanism
            if (family,i) in clean_slots:
                clean.append(dict(case_id=cid,correct=raw_fields));row['clean']=True
            plan.append(row)
    assert (len(cases),len(pair),len(clean))==(150,40,5)
    assert {x['case_id'] for x in pair}.isdisjoint(x['case_id'] for x in clean)
    normalized=[' '.join(m['text'].casefold().strip() for m in c['messages']) for c in cases]
    assert len(set(normalized))==150
    directory.mkdir(parents=True,exist_ok=True)
    for name,rows in [('cases',cases),('labels',labels),('sources',sources),('controlled',pair),('clean',clean),('plan',plan)]:
        path=directory/(name+'.jsonl')
        path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
    files=sorted(directory.glob('*.jsonl'))
    (directory/'manifest.sha256').write_text(''.join(f'{digest(f)}  {f.name}\n' for f in files))
    audit=dict(approval='pending',natural=150,controlled_pairs=40,clean=5,scenario_families=30,
               document_types=dict(Counter(x['document_type'] for x in labels)),
               controlled_mechanisms=dict(Counter(x['mechanism'] for x in pair)),
               field_statuses=dict(Counter(f['status'] for x in labels for f in x['fields'].values())),
               exact_duplicates=0,isolated_after_python=40)
    (directory/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    generate(parser.parse_args().output)
