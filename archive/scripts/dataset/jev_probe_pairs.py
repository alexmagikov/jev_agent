"""Подготовка и проверка явных пар v3 перед измерением вердикта."""

from copy import deepcopy

from pydantic import ValidationError

from archive.scripts.dataset.plan_dataset_v3 import CALCULATION_PROBE_CHECKS
from src.cases.document_type import DocumentMessage
from src.extraction.fields import ExtractionError, ExtractionProposal, prepare_fields
from src.evaluation.metrics import exact_document, target_path_matches
from src.schemas.document_schemas import field_root
from src.verification.checks import build_verification_questions, parse_check_key


def _check_isolation(case_id, path, correct, incorrect):
    root, bracket, suffix = path.partition("[")
    neighbors = (name for name in correct if name != root)
    if any(correct[name] != incorrect[name] for name in neighbors):
        raise ValueError(f"{case_id}: изменилась разметка вне {root}")
    if not bracket:
        return

    index, attribute = suffix.split("].", 1)
    index = int(index)
    old_items, new_items = correct[root]["value"], deepcopy(incorrect[root]["value"])
    if not isinstance(new_items, list) or index >= len(new_items):
        raise ValueError(f"{case_id}: в подмене нет позиции {path}")
    new_items[index][attribute] = old_items[index][attribute]
    if old_items != new_items:
        raise ValueError(f"{case_id}: изменилась другая строка или атрибут помимо {path}")


def _prepare_variant(case_id, messages, document_type, fields, probe):
    try:
        proposal = ExtractionProposal.model_validate({"fields": fields})
        prepared = prepare_fields(proposal, messages, document_type)
    except (ExtractionError, ValidationError) as error:
        raise ValueError(f"{case_id}: кандидат отклонён Python. {error}") from error
    questions = build_verification_questions(prepared, proposal=proposal, messages=messages).root
    path = probe["path"]
    if not any(parse_check_key(key)[0] == path for key in questions):
        raise ValueError(f"{case_id}: нет вопроса к {path}")
    check = probe.get("check")
    if check and f"{path}::{check}" not in questions:
        # Общий вопрос к значению теперь проверяет и смысл расчёта.
        value_question = questions.get(f"{path}::value_wrong")
        if (probe["kind"] != "calculation" or check not in CALCULATION_PROBE_CHECKS
                or value_question is None or value_question.instructions["field"]["calculation"] is None):
            raise ValueError(f"{case_id}: нет вопроса {check} к {path}")
    return proposal.model_dump(mode="json"), prepared.model_dump(mode="json")


def prepare_probe_variants(pairs, cases, labels, plan, *, split):
    """Проверяет полный список карточек split и возвращает одинаковые входы для обоих проверяющих.

    В JSONL correct содержит поля исходного предложения. replacement задаёт полное
    содержимое одного изменённого поля вместе с цитатами и формулой при необходимости.
    """
    planned = {card["case_id"]: card for card in plan if "jev_probe" in card}
    cases = {row["case_id"]: row for row in cases}
    labels = {row["case_id"]: row for row in labels}
    required = {case_id for case_id, card in planned.items() if card["split"] == split}
    by_id = {}
    for pair in pairs:
        case_id = pair["case_id"]
        if case_id not in planned or case_id in by_id:
            raise ValueError(f"Неизвестная или повторная пара {case_id}")
        by_id[case_id] = pair
    missing_cases = required - (cases.keys() & labels.keys())
    if missing_cases:
        raise ValueError(f"Нет диалога или эталона для {', '.join(sorted(missing_cases))}")
    missing_pairs = required - by_id.keys()
    if missing_pairs:
        raise ValueError(f"Не хватает пар {', '.join(sorted(missing_pairs))}")

    variants = []
    for case_id in sorted(required):
        pair, probe = by_id[case_id], planned[case_id]["jev_probe"]
        path = probe["path"]
        root = field_root(path)
        case, label = cases[case_id], labels[case_id]
        messages = [DocumentMessage.model_validate(message) for message in case["messages"]]
        document_type = label["document_type"]
        old = pair["correct"]
        new = {**old, root: pair["replacement"]}
        correct, correct_values = _prepare_variant(case_id, messages, document_type, old, probe)
        incorrect, incorrect_values = _prepare_variant(case_id, messages, document_type, new, probe)
        if not exact_document(label, {"document_type": document_type, "fields": correct_values}):
            raise ValueError(f"{case_id}: исходный кандидат расходится с эталоном")
        if (correct_values[root]["status"], incorrect_values[root]["status"]) != (
            probe["correct_status"], probe["error_status"],
        ):
            raise ValueError(f"{case_id}: статусы цели не совпадают с карточкой")
        _check_isolation(case_id, path, correct_values, incorrect_values)
        if target_path_matches(document_type, path, correct_values, incorrect_values):
            raise ValueError(f"{case_id}: подмена {path} не сохранилась после Python")
        common = {"case_id": case_id, "field": root, "target_path": path,
                  "document_type": document_type, "messages": case["messages"]}
        variants.extend([
            {**common, "variant_id": f"{case_id}:clean", "kind": "clean", "errors": [], "proposal": correct},
            {**common, "variant_id": f"{case_id}:{probe['kind']}", "kind": probe["kind"],
             "errors": [root], "proposal": incorrect},
        ])
    return variants
