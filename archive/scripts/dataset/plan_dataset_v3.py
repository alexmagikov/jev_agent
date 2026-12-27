"""Проверка плана набора v3: 200 карточек кейсов по таксономии data/archive/v3/taxonomy-v2.md (раздел 7).

Карточка задаёт канал, тип документа, разбиение, тип кейса, классы явлений с целевыми полями,
ожидаемые Python-пометки, длину диалога и контрастную пару. По карточкам пишутся диалоги
и эталоны. План составлен вручную (2026-11-24; первая версия была получена генератором):
правится точечно, а этот скрипт проверяет правила раздела 7 и совместимость классов с каналами.

Запуск: python -m archive.scripts.dataset.plan_dataset_v3 [--check]. API и .env не используются.
"""

import argparse
from collections import Counter
from itertools import combinations
import json
import re
from scripts.shared.paths import ROOT

TAXONOMY = ROOT / "data/archive/v3/taxonomy-v2.md"
PLAN = ROOT / "data/archive/v3/v3.plan.jsonl"
# Дата обработки набора: по ней размечаются кейсы П8.3; в прогоне задаётся как REFERENCE_DATE.
REFERENCE_DATE = "2026-12-01"

# Только в test (утверждено 2026-11-24): новые классы без правил промптов и два канала.
HELD_OUT = frozenset({"П2.8", "П3.9", "П4.4", "П5.17", "П5.18", "П8.7", "П9.8", "Д16", "Д20", "Д21",
                      "К2.13", "К2.14"})
EXCLUDED = frozenset({"Д14"})  # несколько документов в диалоге — исключено (Р8, Р22)

# После сокращения контролей классификации доли К1–К4 составляют 41%, 37%, 15% и 7%.
CHANNELS = {
    "К1.1": 26, "К1.2": 30, "К1.5": 18, "К1.6": 8,
    "К2.1": 5, "К2.2": 5, "К2.3": 7, "К2.4": 4, "К2.5": 4, "К2.7": 9, "К2.8": 4, "К2.10": 7,
    "К2.11": 6, "К2.12": 3, "К2.13": 6, "К2.14": 7, "К2.15": 4, "К2.16": 3,
    "К3.1": 30,
    "К4.1": 7, "К4.2": 3, "К4.3": 2, "К4.5": 2,
}
# Семейства пересланных документов: варианты по 4–9 кейсов слишком малы для сравнения,
# поэтому результаты К2 показываются по семействам (таксономия, раздел 1).
K2_FAMILIES = {
    "документ продавца": ("К2.1", "К2.2", "К2.4"),
    "текст от покупателя": ("К2.3", "К2.8", "К2.11"),
    "поручение поверх документа": ("К2.7", "К2.10", "К2.12", "К2.15"),
    "форма текста": ("К2.5", "К2.13", "К2.14"),
    "контроль": ("К2.16",),
}
# Из них в dev (всего 50); отложенные каналы — только в test.
DEV = {
    "К1.1": 6, "К1.2": 9, "К1.5": 4, "К1.6": 2,
    "К2.1": 1, "К2.2": 1, "К2.3": 3, "К2.4": 1, "К2.5": 1, "К2.7": 2, "К2.8": 1, "К2.10": 1,
    "К2.11": 1, "К2.12": 1, "К2.15": 1, "К2.16": 1,
    "К3.1": 8,
    "К4.1": 3, "К4.2": 1, "К4.3": 1, "К4.5": 1,
}
# Переводы себе (~20%) — только переписка, голос и одна реплика.
TRANSFERS = {"К1.1": 8, "К1.2": 10, "К1.5": 6, "К1.6": 3, "К3.1": 11, "К4.1": 3}
NONE_REASONS = {"К2.16": "other_document", "К4.2": "no_request", "К4.3": "other_document", "К4.5": "other_document"}
# Длина диалога в репликах: короткие ~55%, средние ~30%, длинные ~15% (раздел 7).
LENGTHS = {"К1.1": ("2–4", "5–8"), "К1.2": ("5–8", "5–8", "9–16"), "К1.5": ("9–16",), "К1.6": ("2–4",),
           "К2.7": ("5–8", "2–4"), "К2": ("2–4", "5–8"), "К3": ("2–4",), "К4": ("1",)}

GROUP_FIELDS = {"П1": ("recipient_name",), "П2": ("recipient_inn",), "П3": ("recipient_account", "recipient_bik"),
                "П4": ("recipient_email",), "П5": ("items",), "П6": ("amount_rub",),
                "П7": ("vat_mode", "vat_rate_percent"), "П8": ("basis_number", "basis_date")}
CLASS_FIELDS = {
    "П3.3": ("recipient_account",), "П3.4": ("recipient_bik",), "П3.9": ("recipient_account",),
    "П5.10": ("amount_rub",), "П5.16": ("subject", "items"), "П5.18": ("subject", "items"),
    "П7.1": ("vat_mode",), "П7.6": ("amount_rub", "vat_rate_percent"), "П7.7": ("amount_rub",),
    "П7.10": ("vat_rate_percent",),
    "П8.1": ("basis_number",), "П8.2": ("basis_date",), "П8.3": ("basis_date",), "П8.4": ("basis_date",),
    "П8.5": ("basis_date",),
    "П9.1": ("amount_rub",), "П9.2": ("destination_card_masked",), "П9.3": ("destination_card_masked",),
    "П9.5": ("destination_bank",), "П9.6": ("source_account_kind",),
    "П9.7": ("destination_card_masked", "destination_bank"), "П9.8": ("destination_bank", "destination_card_masked"),
}
# Явление диалога меняет поле, которое выбирается в кейсе: варианты для счёта.
DIALOGUE_FIELDS = {
    "Д1": ("items", "amount_rub", "recipient_name"), "Д2": ("items", "amount_rub"), "Д3": ("items", "amount_rub"),
    "Д4": ("items",), "Д5": ("items",), "Д9": ("recipient_inn", "recipient_account"), "Д10": ("amount_rub",),
    "Д11": ("recipient_inn", "recipient_account"), "Д12": ("recipient_name", "amount_rub"),
    "Д13": ("amount_rub", "subject"), "Д15": ("items", "amount_rub"), "Д16": ("items",), "Д17": ("items", "amount_rub"),
    "Д18": ("items", "recipient_inn"), "Д19": ("document_type",), "Д20": ("recipient_inn", "amount_rub"),
    "Д21": ("recipient_name", "items"), "Д22": ("items", "amount_rub"), "Д23": ("document_type", "amount_rub"),
    "Д24": ("amount_rub", "items"),
}
TRANSFER_DIALOGUE_FIELDS = ("amount_rub", "destination_card_masked", "destination_bank")
INVOICE_ONLY_DIALOGUE = frozenset({"Д4", "Д5", "Д9", "Д16", "Д21", "Д25"})
BOTH_DOCUMENTS = frozenset({"П6.1", "П6.2", "П6.3", "П6.6", "П6.7"})
# Явления, которые бывают только в пересланном документе или только в голосе.
NEEDS_DOCUMENT = frozenset({"П1.11", "П1.12", "П3.8", "П3.9", "П4.4", "П5.11", "П5.12", "П5.13", "П6.4",
                            "П6.5", "П6.16", "П7.10", "П8.6"})
VOICE_ONLY = frozenset({"П4.3"})
# Внутри К2 класс должен подходить к виду документа: таблица, собственный номер, реквизиты покупателя, письмо.
TABLES = ("К2.1", "К2.2", "К2.5", "К2.7", "К2.10", "К2.11", "К2.12", "К2.14", "К2.15")
DOCUMENT_KINDS = {
    "П5.11": TABLES, "П5.12": TABLES, "П5.13": TABLES,
    # Собственные номер и дата есть у счёта, счёта-договора, КП, их копии из PDF и письма с вложением.
    "П8.6": ("К2.1", "К2.2", "К2.5", "К2.7", "К2.10", "К2.12", "К2.13", "К2.15"),
    # Банковские реквизиты покупателя: в счёте 1С и счёте поставщика их нет, там реквизиты продавца.
    "П3.8": ("К2.2", "К2.3", "К2.4", "К2.8", "К2.11", "К2.13"),
    # Подпись отправителя и «счета присылайте на …» — только в письме покупателя.
    "П4.4": ("К2.3", "К2.8", "К2.11", "К2.13"),
}
# В расшифровке голоса нет кавычек, знаков, масок, групп цифр через дробь и регистра, нет таблиц;
# адрес почты приходит словами — это П4.3, а не П4.2.
NOT_IN_VOICE = frozenset({"П1.2", "П2.2", "П4.2", "П5.3", "П5.6", "П5.19", "П6.7", "П8.2", "П9.2"})
# Ответ на реплику ассистента: в серии сообщений К1.6 реплик ассистента нет.
NEEDS_ASSISTANT = frozenset({"Д12", "Д17", "Д19", "Д20"})
# Одиночных кейсов ~10% документов (2026-11-24, было 20%): различие ошибок по классам дают и сочетания,
# где классы стоят в разных полях; одиночные остаются там, где они естественны, — одна реплика,
# контрастные пары, короткий голос.
SINGLE_SHARE = .10
# Исход ambiguous или missing: во взаимодействии такой класс не даёт проверить второй класс того же поля.
NON_FILLABLE = frozenset({"П5.10", "П5.16", "П6.5", "П6.15", "П6.17", "П9.1", "Д11"})
# Исключение — класс диалога, который разрешает неопределённость: ассистент предлагает значение (КП10).
RESOLVING = frozenset({"Д12"})
PYTHON_FLAGS = {"П1.6": "recipient_legal_form_missing", "П4.3": "spoken_email", "П6.3": "spelled_amount",
                "П8.3": "basis_date_year_assumed"}
PROBE_PER_KIND = {"dev": 3, "test": 8}
PROBE_STATUSES = {
    "wrong_role": {("fillable", "fillable"), ("missing", "fillable")},
    "stale": {("fillable", "fillable")},
    "omission": {("fillable", "missing"), ("fillable", "fillable")},
    "overfill": {("missing", "fillable"), ("ambiguous", "fillable")},
    "calculation": {("fillable", "fillable")},
}
CALCULATION_PROBE_CHECKS = frozenset({
    "calculation_operands_wrong", "calculation_operation_wrong", "calculation_incomplete",
})
# Контрастные пары: небольшая правка меняет ответ. Варианты a и b — в одном разбиении.
CONTRAST = (
    ("КП1", "П3.8", "П3.8", "a: в письме сказано, какие реквизиты действуют — fillable; b: не сказано — ambiguous"),
    ("КП2", "П6.13", "П6.13", "a: скидка в той же реплике; b: скидка следующей репликой"),
    ("КП3", "П3.3", "П3.3", "a: р/с рядом с к/с — берётся р/с; b: только к/с — missing"),
    ("КП4", "П7.2", "П7.3", "a: «НДС 22%»; b: «НДС 20%» по привычке — как названо"),
    ("КП5", "Д19", "К4.2", "a: вопрос переходит в поручение — счёт; b: только вопрос — none"),
    ("КП6", "К2.1", "К2.16", "a: по пересланному счёту просят выставить счёт; b: просят акт — none"),
    ("КП7", "П1.6", "П1.13", "a: «выставь Ромашке» — пометка о правовой форме; b: «Иванову Ивану Ивановичу» — без пометки"),
    ("КП8", "П6.17", "П6.17", "a: разница итога и позиций не объяснена — ambiguous; b: её объясняет доставка — fillable"),
    ("КП9", "П8.3", "П8.2", "a: «от 12 мая» без года — подстановка года; b: «от 12 мая 2026» — полная дата"),
    ("КП10", "Д12", "Д12", "a: пользователь подтвердил предложение ассистента; b: отклонил и назвал своё"),
)


def taxonomy_rows():
    """ID → (описание, ожидаемое) для вариантов каналов и классов П, Д."""
    rows = {}
    for cells in taxonomy_cells():
        key = cells[0]
        if len(cells) == 5 and re.fullmatch(r"К\d+\.\d+", key):
            rows[key] = (cells[1], cells[3])
        elif len(cells) == 4 and re.fullmatch(r"П\d+\.\d+|Д\d+", key):
            rows[key] = (cells[1], cells[2])
    return rows


def taxonomy_cells():
    for line in TAXONOMY.read_text(encoding="utf-8").splitlines():
        if line.startswith("|") and line.endswith("|"):
            yield [cell.strip() for cell in line[1:-1].split("|")]


def class_origins():
    """ID класса → колонка «Откуда» таксономии."""
    return {cells[0]: cells[3] for cells in taxonomy_cells()
            if len(cells) == 4 and re.fullmatch(r"П\d+\.\d+|Д\d+", cells[0])}


def test_minimum(origin):
    """Появлений класса в test: 3; из прошлых ошибок — 4, при 4 ошибках и больше — 5 (2026-11-24).

    Ошибки П5.3 — регистр первой буквы — с метрик версии 7 ошибками не считаются.
    """
    errors = re.search(r"ошибки (\d+)", origin)
    if errors is None:
        return 3
    return 5 if int(errors[1]) >= 4 and "не ошибка" not in origin else 4


def planned_classes():
    return [cls for cls in taxonomy_rows() if cls[0] in "ПД" and cls not in EXCLUDED]


def doc_types(cls):
    if cls.startswith("П9"):
        return {"transfer_draft"}
    if cls in BOTH_DOCUMENTS or (cls.startswith("Д") and cls not in INVOICE_ONLY_DIALOGUE):
        return {"invoice_draft", "transfer_draft"}
    return {"invoice_draft"}


def channel_fits(cls, channel):
    group = channel.split(".")[0]
    if channel in NONE_REASONS:
        return False
    if cls in DOCUMENT_KINDS:
        return channel in DOCUMENT_KINDS[cls]
    if cls in NEEDS_DOCUMENT:
        return group == "К2"
    if cls in VOICE_ONLY:
        return group == "К3"
    if group == "К3" and cls in NOT_IN_VOICE:
        return False
    if channel == "К1.6" and cls in NEEDS_ASSISTANT:
        return False
    if cls.startswith("Д"):
        allowed = {"Д19": ("К1",), "Д23": ("К1", "К4"), "Д24": ("К1", "К3")}  # Д24 — самоисправление в одной реплике
        return group in allowed.get(cls, ("К1", "К2"))
    return True


def field_options(cls, document_type):
    if cls.startswith("П"):
        return [CLASS_FIELDS.get(cls) or GROUP_FIELDS[cls.split(".")[0]]]
    if cls == "Д25":
        return [("recipient_name", "recipient_inn"), ("recipient_name", "recipient_email"),
                ("recipient_name", "recipient_account", "recipient_bik")]
    fields = DIALOGUE_FIELDS[cls]
    if document_type == "transfer_draft":
        fields = ("document_type",) if "document_type" in fields else TRANSFER_DIALOGUE_FIELDS
        if cls == "Д1":
            fields += ("source_account_kind",)
    return [(field,) for field in fields]


def card_notes(card, rows=None):
    """Пояснения карточки — тексты канала и классов из таксономии."""
    rows = rows or taxonomy_rows()
    return {key: f"{rows[key][0]} → {rows[key][1]}" for key in [card["channel"], *(c["id"] for c in card["classes"])]}


def probe_problems(card):
    if "jev_probe" not in card:
        return []
    probe = card["jev_probe"]
    if not isinstance(probe, dict):
        return ["jev_probe: нужен объект с описанием проверки"]
    keys = {"class_id", "kind", "path", "correct_status", "error_status", "change"}
    calculation = probe.get("kind") == "calculation"
    if calculation:
        keys.add("check")
    if set(probe) != keys or not all(isinstance(value, str) and value.strip() for value in probe.values()):
        return ["jev_probe: нужны класс, механизм, путь, два статуса и описание ошибки"]
    if calculation and (probe["path"] != "amount_rub" or probe["check"] not in CALCULATION_PROBE_CHECKS):
        return ["jev_probe: для расчёта суммы нужен вопрос об операндах, операции или полноте формулы"]
    if card["document_type"] == "none" or card["contrast"]:
        return ["jev_probe: нужен самостоятельный диалог с полями документа"]
    path = probe["path"]
    if not re.fullmatch(r"[a-z_]+|items\[\d+\]\.(?:description|quantity|unit|unit_price_rub)", path):
        return ["jev_probe: неверный путь к полю"]
    root = path.split("[")[0]
    if not any(cls["id"] == probe["class_id"] and root in cls["fields"] for cls in card["classes"]):
        return ["jev_probe: путь должен принадлежать целевому полю указанного класса"]
    statuses = (probe["correct_status"], probe["error_status"])
    if (statuses not in PROBE_STATUSES.get(probe["kind"], ())
            or ("[" in path and statuses != ("fillable", "fillable"))
            or (probe["kind"] == "omission" and statuses[1] == "fillable" and root != "items")):
        return ["jev_probe: статусы поля не соответствуют механизму ошибки"]
    return []


def card_problems(card, rows):
    """Нарушения правил в одной карточке."""
    found = []
    ids = [c["id"] for c in card["classes"]]
    fields = [set(c["fields"]) for c in card["classes"]]
    channel, document_type = card["channel"], card["document_type"]
    group = channel.split(".")[0]
    if channel not in CHANNELS:
        return [f"неизвестный канал {channel}"]
    if (document_type == "none") != (channel in NONE_REASONS) or card["none_reason"] != NONE_REASONS.get(channel):
        found.append("тип none и его причина — только у каналов К2.16, К4.2, К4.3, К4.5")
    if card["length"] not in (LENGTHS.get(channel) or LENGTHS[group]):
        found.append(f"длина {card['length']} не для канала {channel}")
    if card["split"] == "dev" and channel in HELD_OUT:
        found.append(f"канал {channel} только в test")
    if sum(i.startswith("П") for i in ids) > 3 or sum(i.startswith("Д") for i in ids) > 2:
        found.append("больше 3 явлений в полях или 2 явлений диалога")
    if len(set(ids)) != len(ids):
        found.append("класс повторяется")
    case_type = card["case_type"]
    if case_type == "single" and len(ids) != 1:
        found.append("тип кейса: в одиночном — один класс")
    elif case_type == "interaction":
        if len(ids) != 2 or not fields[0] & fields[1]:
            found.append("тип кейса: во взаимодействии — два класса с общим полем")
        hidden = set(ids) & NON_FILLABLE
        if hidden and not set(ids) & RESOLVING:
            found.append(f"{', '.join(sorted(hidden))} скрывает второй класс того же поля")
    elif case_type == "combo" and (len(ids) < 2 or any(a & b for a, b in combinations(fields, 2))):
        found.append("тип кейса: в сочетании — не меньше двух классов в разных полях")
    elif case_type == "none" and (document_type != "none" or ids):
        found.append("тип кейса none — только у документа none, без классов")
    elif case_type == "contrast" and (len(ids) != 1 or (card["contrast"] or {}).get("variant") != "b"):
        found.append("копия варианта a: один класс пары, вариант b")
    elif case_type not in ("single", "interaction", "combo", "none", "contrast"):
        found.append(f"неизвестный тип кейса {case_type}")
    for cls in card["classes"]:
        if cls["id"] not in rows or cls["id"] in EXCLUDED:
            found.append(f"класса {cls['id']} нет в плане")
            continue
        if document_type not in doc_types(cls["id"]) or not channel_fits(cls["id"], channel):
            found.append(f"{cls['id']} не подходит к {document_type} в канале {channel}")
        if tuple(cls["fields"]) not in field_options(cls["id"], document_type):
            found.append(f"{cls['id']}: целевые поля {cls['fields']} не из правил класса")
        if card["split"] == "dev" and cls["id"] in HELD_OUT:
            found.append(f"{cls['id']} только в test")
    if card["python_flags"] != sorted({PYTHON_FLAGS[i] for i in ids if i in PYTHON_FLAGS}):
        found.append("python_flags не по классам")
    if card["family"] != next((name for name, group in K2_FAMILIES.items() if channel in group), None):
        found.append("семейство не по каналу")
    if card["notes"] != card_notes(card, rows):
        found.append("notes не совпадают с таксономией")
    found += probe_problems(card)
    return found


def problems(cards):
    """Нарушения правил плана (раздел 7 таксономии и решения 2026-11-24); пустой список — план в порядке."""
    rows = taxonomy_rows()
    found = [f"{card['case_id']}: {problem}" for card in cards for problem in card_problems(card, rows)]
    count = lambda key, selected=cards: Counter(card[key] for card in selected)
    if [card["case_id"] for card in cards] != [f"V{index:03d}" for index in range(1, 201)]:
        found.append("карточки V001–V200 по порядку")
    if count("split") != {"dev": 50, "test": 150}:
        found.append(f"разбиение {dict(count('split'))}, нужно dev 50, test 150")
    probes = Counter((card["split"], card["jev_probe"]["kind"]) for card in cards
                     if "jev_probe" in card and not probe_problems(card))
    for split, expected in PROBE_PER_KIND.items():
        for kind in PROBE_STATUSES:
            if probes[split, kind] != expected:
                found.append(f"jev_probe {split}/{kind}: {probes[split, kind]}, нужно {expected}")
        calculation_checks = {card["jev_probe"]["check"] for card in cards if card["split"] == split
                              and "jev_probe" in card and not probe_problems(card)
                              and card["jev_probe"]["kind"] == "calculation"}
        if calculation_checks != CALCULATION_PROBE_CHECKS:
            found.append(f"jev_probe {split}: нужны все три вопроса о формуле")
    if count("channel") != CHANNELS:
        found.append("кейсов по каналам не как в CHANNELS")
    if count("channel", [card for card in cards if card["split"] == "dev"]) != DEV:
        found.append("кейсов dev по каналам не как в DEV")
    if count("channel", [card for card in cards if card["document_type"] == "transfer_draft"]) != TRANSFERS:
        found.append("переводов по каналам не как в TRANSFERS")
    classes = planned_classes()
    test = Counter(c["id"] for card in cards if card["split"] == "test" for c in card["classes"])
    dev = Counter(c["id"] for card in cards if card["split"] == "dev" for c in card["classes"])
    origins = class_origins()
    found += [f"{cls}: в test меньше {test_minimum(origins[cls])} появлений ({test[cls]})"
              for cls in classes if test[cls] < test_minimum(origins[cls])]
    documents = [card for card in cards if card["document_type"] != "none"]
    singles = sum(card["case_type"] == "single" for card in documents)
    if abs(singles - SINGLE_SHARE * len(documents)) > 2:
        found.append(f"одиночных кейсов {singles} из {len(documents)}, нужно около {SINGLE_SHARE:.0%}")
    found += [f"{cls}: нет в dev" for cls in classes if cls not in HELD_OUT and not dev[cls]]
    # Класс без значения проверяется сам только вне взаимодействия: там его исход не скрыт вторым классом.
    alone = Counter(c["id"] for card in cards if card["split"] == "test" and card["case_type"] != "interaction"
                    for c in card["classes"])
    found += [f"{cls}: в test меньше 3 появлений вне взаимодействий ({alone[cls]})"
              for cls in sorted(NON_FILLABLE) if alone[cls] < 3]
    pairs = Counter(frozenset(pair) for card in cards for pair in combinations(sorted(c["id"] for c in card["classes"]), 2))
    found += [f"пара {' + '.join(sorted(pair))} в {n} кейсах, допустимо 2" for pair, n in pairs.items() if n > 2]
    found += contrast_problems(cards)
    return found


def contrast_problems(cards):
    found = []
    by_pair = {}
    for card in cards:
        if card["contrast"]:
            by_pair.setdefault(card["contrast"]["pair"], []).append(card)
    for pair, first, second, note in CONTRAST:
        group = sorted(by_pair.get(pair, []), key=lambda card: card["contrast"]["variant"])
        if [card["contrast"]["variant"] for card in group] != ["a", "b"]:
            found.append(f"{pair}: нужны варианты a и b")
            continue
        for card, selector in zip(group, (first, second)):
            if card["contrast"]["note"] != note:
                found.append(f"{card['case_id']}: пояснение пары {pair} не как в CONTRAST")
            if card["channel"] != selector and selector not in {c["id"] for c in card["classes"]}:
                found.append(f"{card['case_id']}: в варианте {card['contrast']['variant']} пары {pair} нет {selector}")
        if group[0]["split"] != group[1]["split"]:
            found.append(f"{pair}: варианты в разных разбиениях")
        # Вариант b — копия текста a с одной решающей правкой (2026-11-24); у пар с none канал свой.
        original, copy = group
        if copy["contrast"].get("copy_of") != original["case_id"]:
            found.append(f"{copy['case_id']}: копия должна ссылаться на {original['case_id']} (copy_of)")
        elif copy["document_type"] != "none":
            differs = [key for key in ("channel", "document_type", "length") if copy[key] != original[key]]
            if copy["case_type"] != "contrast" or differs:
                found.append(f"{copy['case_id']}: копия {original['case_id']} — тип contrast, тот же "
                             f"канал, документ и длина; отличается: {', '.join(differs) or 'тип кейса'}")
    if set(by_pair) - {pair for pair, *_ in CONTRAST}:
        found.append("неизвестная контрастная пара")
    return found


def summary(cards):
    count = lambda key: dict(sorted(Counter(card[key] for card in cards).items()))
    test = Counter(c["id"] for card in cards if card["split"] == "test" for c in card["classes"])
    print("разбиение:", count("split"), "| тип документа:", count("document_type"))
    print("тип кейса:", count("case_type"), "| длина:", count("length"))
    print("каналы:", dict(Counter(card["channel"].split(".")[0] for card in cards)))
    print(f"классов в test: {len(test)}, минимум появлений: {min(test.values())}, всего появлений: {sum(test.values())}")
    print("классов на кейс:", dict(sorted(Counter(len(card["classes"]) for card in cards).items())))
    print("контрастных пар:", len({card["contrast"]["pair"] for card in cards if card["contrast"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="только проверить план, без сводки")
    args = parser.parse_args()
    cards = [json.loads(line) for line in PLAN.read_text(encoding="utf-8").splitlines()]
    found = problems(cards)
    for problem in found:
        print(problem)
    if not args.check:
        summary(cards)
    if found:
        raise SystemExit(f"{PLAN.name}: замечаний {len(found)}")


if __name__ == "__main__":
    main()
