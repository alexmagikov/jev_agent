"""Проверка набора v3: написанные кейсы сверяются с карточками плана и контрактом; без API.

Кейсы и эталоны пишутся по карточкам data/archive/v3/v3.plan.jsonl пачками. Скрипт проверяет уже
написанную часть: разбиение и тип документа как в карточке, длину диалога, цитаты (реплики
пользователя или подтверждённое предложение ассистента, Р34), согласованность статуса, значения
и цитат, формат и подтверждение реквизитов и сумм в цитируемых репликах. С --manifest пишет
манифест с датой обработки и контрольными суммами.

Запуск: python -m archive.scripts.dataset.check_dataset_v3 [--manifest]
"""

import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path

from archive.scripts.dataset.plan_dataset_v3 import PLAN, REFERENCE_DATE
from src.extraction.fields import _CONFIRMATION, _FULL_CARD, _numbers_in, invalid_format, join_digit_groups
from src.main import LABEL_ADAPTER
from src.schemas.document_schemas import FIELDS_BY_TYPE

DATA = PLAN.parent
CASES, LABELS, MANIFEST = DATA / "cases_v3.jsonl", DATA / "labels_v3.jsonl", DATA / "v3.manifest.json"
OLD_INPUTS = ("original/cases.jsonl", "v2/cases_v2.jsonl", "tricky35/cases_tricky35.jsonl",
              "evaluation50/cases_evaluation50.jsonl", "challenge/cases_challenge.jsonl",
              "ru_invoice/cases_ru_invoice.jsonl", "coverage/cases_coverage.jsonl")
LENGTH_BOUNDS = {"1": (1, 1), "2–4": (2, 4), "5–8": (5, 8), "9–16": (9, 16)}
DIGIT_FIELDS = ("recipient_inn", "recipient_account", "recipient_bik")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def source_messages(messages, evidence):
    """Цитируемые реплики; реплика ассистента допустима только с подтверждением следующей (Р34)."""
    by_id = {message["id"]: message for message in messages}
    following = {m["id"]: after for m, after in zip(messages, messages[1:])}
    problems, cited = [], []
    for message_id in evidence:
        message = by_id.get(message_id)
        if message is None:
            problems.append(f"нет реплики {message_id}")
            continue
        if message["role"] != "user":
            after = following.get(message_id)
            if not (after and after["role"] == "user" and after["id"] in evidence
                    and _CONFIRMATION.match(after["text"])):
                problems.append(f"{message_id}: реплика ассистента без подтверждения пользователя")
        cited.append(message["text"])
    return cited, problems


def check_field(name, field, messages, *, allow_spelled_amount=False):
    problems = []
    status, value, evidence = field["status"], field.get("value"), field.get("evidence", [])
    if (status == "missing") != (not evidence):
        problems.append("missing тогда и только тогда, когда цитат нет")
    if status != "fillable" and value is not None:
        problems.append(f"у {status} значение должно быть null")
    cited, source_problems = source_messages(messages, evidence)
    problems += source_problems
    if status != "fillable" or value is None:
        return problems
    if invalid_format(name, value):
        problems.append(f"значение {value!r} не проходит формат поля")
    text = " ".join(cited)
    if name in DIGIT_FIELDS and value not in join_digit_groups(text):
        problems.append(f"{value} нет в цитируемых репликах")
    if name == "destination_card_masked" and value[-4:] not in text:
        problems.append(f"цифр маски {value} нет в цитируемых репликах")
    if name == "amount_rub" and not field.get("derivation") and Decimal(str(value)) not in _numbers_in([text]):
        if not (allow_spelled_amount and cited and not any(char.isdecimal() for char in text)):
            problems.append("сумма не названа числом в цитатах — нужна запись в derivation")
    return problems


def contrast_original(card, cards):
    variant = card.get("contrast") or {}
    pair = variant.get("pair")
    if not pair or variant.get("variant") != "b":
        return None
    original_id = variant.get("copy_of")
    original = cards.get(original_id, {})
    source = original.get("contrast") or {}
    if (source.get("variant") == "a" and pair == source.get("pair")
            and original.get("split") == card["split"]):
        return original_id
    return None


def check(cases, labels, plan):
    cards = {card["case_id"]: card for card in plan}
    targets = {label["case_id"]: label for label in labels}
    dialogues = {case["case_id"]: case["messages"] for case in cases}
    old = {case["messages"][0]["text"] for name in OLD_INPUTS for case in read_jsonl(DATA.parent / name)}
    openings = {}
    report = {}
    for case in cases:
        case_id, problems = case["case_id"], []
        card, label = cards.get(case_id), targets.get(case_id)
        if card is None or label is None:
            report[case_id] = ["нет карточки плана" if card is None else "нет эталона"]
            continue
        messages = case["messages"]
        if case["split"] != card["split"]:
            problems.append(f"разбиение {case['split']}, в карточке {card['split']}")
        if [m["id"] for m in messages] != [f"m{i}" for i in range(1, len(messages) + 1)] or messages[0]["role"] != "user":
            problems.append("реплики m1, m2, … по порядку, первая — пользователя")
        low, high = LENGTH_BOUNDS[card["length"]]
        if not low <= len(messages) <= high:
            problems.append(f"{len(messages)} реплик, в карточке {card['length']}")
        opening = messages[0]["text"]
        previous = openings.setdefault(opening, [])
        original = contrast_original(card, cards)
        shared_with_pair = len(previous) == 1 and (
            previous[0] == original or contrast_original(cards[previous[0]], cards) == case_id
        )
        if opening in old or (previous and not shared_with_pair):
            problems.append("первая реплика повторяет другой кейс")
        previous.append(case_id)
        if original in dialogues and card["contrast"]["pair"] == "КП10":
            source = dialogues[original]
            if (messages[:-1] != source[:-1] or messages[-1]["role"] != "user"
                    or source[-1]["role"] != "user" or messages[-1]["text"] == source[-1]["text"]):
                problems.append("КП10: может меняться только последний ответ пользователя")
        try:
            LABEL_ADAPTER.validate_python(label)
        except ValueError as error:
            problems.append(f"эталон не по схеме: {str(error)[:120]}")
        if label["document_type"] != card["document_type"]:
            problems.append(f"тип {label['document_type']}, в карточке {card['document_type']}")
        elif card["document_type"] != "none":
            if set(label["fields"]) != set(FIELDS_BY_TYPE[card["document_type"]].model_fields):
                problems.append("набор полей не совпадает с шаблоном")
            allow_spelled_amount = "spelled_amount" in card["python_flags"]
            for name, field in label["fields"].items():
                problems += [f"{name}: {problem}" for problem in check_field(
                    name, field, messages, allow_spelled_amount=allow_spelled_amount,
                )]
            if probe := card.get("jev_probe"):
                path = probe["path"]
                root, _, suffix = path.partition("[")
                gold = label["fields"].get(root, {})
                if gold.get("status") != probe["correct_status"]:
                    problems.append(f"jev_probe {path}: статус эталона должен быть {probe['correct_status']}")
                elif probe.get("kind") == "calculation" and not gold.get("derivation"):
                    problems.append(f"jev_probe {path}: в эталоне расчёта нужна формула")
                elif suffix:
                    index, attribute = suffix.split("].", 1)
                    values = gold.get("value") or []
                    if int(index) >= len(values) or values[int(index)].get(attribute) is None:
                        problems.append(f"jev_probe {path}: атрибут должен быть заполнен в эталоне")
        if problems:
            report[case_id] = problems
    for case_id in set(targets) - {case["case_id"] for case in cases}:
        report[case_id] = ["эталон без кейса"]
    return report


def manifest(cases, plan):
    cards = {card["case_id"]: card for card in plan}
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "name": "v3", "reference_date": REFERENCE_DATE, "synthetic": True, "human_reviewed": False,
        "plan_sha256": digest(PLAN), "input_sha256": digest(CASES), "labels_sha256": digest(LABELS),
        "case_count": len(cases),
        "cases": [{key: cards[case["case_id"]][key] for key in
                   ("case_id", "split", "channel", "family", "document_type", "case_type", "classes",
                    "python_flags", "contrast", "jev_probe", "failure_hypothesis")
                   if key in cards[case["case_id"]]} for case in cases],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", action="store_true", help="записать манифест, если ошибок нет")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--probe-pairs", type=Path, help="проверить все явные пары выбранного разбиения")
    parser.add_argument("--score-trace", type=Path, help="посчитать детекцию по целевым путям из трассы аудита")
    args = parser.parse_args()
    cases, labels, plan = read_jsonl(CASES), read_jsonl(LABELS), read_jsonl(PLAN)
    report = check(cases, labels, plan)
    for case_id, problems in sorted(report.items()):
        print(case_id, "; ".join(problems))
    print(f"кейсов: {len(cases)} из {len(plan)}, с замечаниями: {len(report)}")
    if report:
        raise SystemExit(1)
    if args.probe_pairs:
        from archive.scripts.dataset.jev_probe_pairs import prepare_probe_variants

        try:
            variants = prepare_probe_variants(read_jsonl(args.probe_pairs), cases, labels, plan, split=args.split)
        except (KeyError, TypeError, ValueError) as error:
            parser.exit(1, f"{error}\n")
        print(f"пар Jev ({args.split}): {len(variants) // 2}, оба кандидата проходят Python")
    if args.score_trace:
        from scripts.shared.audit_jev import read_latest
        from src.evaluation.detection import calculate_detection_metrics

        planned_paths = {card["case_id"]: card["failure_hypothesis"]["path"] for card in plan
                         if card["split"] == args.split and card.get("failure_hypothesis", {}).get("stage") == "jev_natural"}
        written = {label["case_id"] for label in labels}
        paths = {case_id: path for case_id, path in planned_paths.items() if case_id in written}
        latest = read_latest(args.score_trace)
        messages = {case["case_id"]: case["messages"] for case in cases}
        changed = sorted(case_id for case_id in paths.keys() & latest.keys()
                         if "messages" in latest[case_id] and latest[case_id]["messages"] != messages[case_id])
        for case_id in changed:
            paths.pop(case_id)
        if not paths.keys() & latest.keys():
            parser.exit(1, f"В трассе нет кейсов естественного среза {args.split}\n")
        records = [latest.get(case_id, {"case_id": case_id}) for case_id in sorted(paths)]
        result = calculate_detection_metrics(records, labels, target_paths=paths)
        if unwritten := sorted(planned_paths.keys() - written):
            result["unwritten_target_cases"] = unwritten
        if changed:
            result["changed_target_cases"] = changed
        print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.manifest:
        MANIFEST.write_text(json.dumps(manifest(cases, plan), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
