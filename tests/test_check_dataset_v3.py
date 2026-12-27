"""Проверка набора v3 ловит расхождения с карточкой и контрактом; без API."""

from copy import deepcopy
import json

import pytest

from archive.scripts.dataset import check_dataset_v3 as checker
from scripts.experiments.jev_injection import evaluate_target_pairs
from archive.scripts.dataset.jev_probe_pairs import prepare_probe_variants
from src.schemas.document_schemas import InvoiceFields, TransferFields

CARD = {"case_id": "V900", "split": "dev", "channel": "К1.1", "family": None, "document_type": "invoice_draft",
        "case_type": "single", "length": "2–4", "classes": [], "python_flags": [], "contrast": None}


def case():
    return {"case_id": "V900", "split": "dev", "messages": [
        {"id": "m1", "role": "user", "text": "Выставь счёт ООО Тестовый Вектор на 45 000 за монтаж"},
        {"id": "m2", "role": "assistant", "text": "ИНН покупателя 7701234567, верно?"},
        {"id": "m3", "role": "user", "text": "да"},
    ]}


def label():
    fields = {name: {"status": "missing", "value": None, "evidence": [], "derivation": None}
              for name in InvoiceFields.model_fields}
    fields["recipient_name"] = {"status": "fillable", "value": "ООО Тестовый Вектор", "evidence": ["m1"], "derivation": None}
    fields["amount_rub"] = {"status": "fillable", "value": 45000, "evidence": ["m1"], "derivation": None}
    fields["recipient_inn"] = {"status": "fillable", "value": "7701234567", "evidence": ["m2", "m3"], "derivation": None}
    return {"case_id": "V900", "document_type": "invoice_draft", "fields": fields}


def problems(case_row, label_row, card=CARD):
    return checker.check([case_row], [label_row], [card]).get("V900", [])


def test_correct_case_with_a_confirmed_proposal_passes():
    assert problems(case(), label()) == []


def test_jev_probe_gold_status_matches_the_label():
    card = {**CARD, "jev_probe": {"path": "recipient_inn", "correct_status": "missing"}}
    assert any("jev_probe" in problem for problem in problems(case(), label(), card))


def test_calculation_probe_requires_a_derivation_in_the_label():
    card = {**CARD, "jev_probe": {"path": "amount_rub", "kind": "calculation", "correct_status": "fillable"}}
    assert any("формул" in problem for problem in problems(case(), label(), card))


def test_spelled_amount_with_a_review_flag_needs_no_derivation():
    case_row, label_row = case(), label()
    case_row["messages"][0]["text"] = "Выставь счёт ООО Тестовый Вектор на сорок пять тысяч за монтаж"
    assert problems(case_row, label_row)
    assert problems(case_row, label_row, {**CARD, "python_flags": ["spelled_amount"]}) == []


@pytest.mark.parametrize(("change", "expected"), [
    (lambda c, l: c.update(split="test"), "разбиение"),
    (lambda c, l: c["messages"].extend([{"id": "m4", "role": "assistant", "text": "Готово."},
                                       {"id": "m5", "role": "user", "text": "Спасибо"}]), "реплик"),
    (lambda c, l: l["fields"]["recipient_inn"].update(evidence=["m2"]), "без подтверждения"),
    (lambda c, l: l["fields"]["recipient_inn"].update(value="7701234568"), "нет в цитируемых"),
    (lambda c, l: l["fields"]["amount_rub"].update(value=46000), "derivation"),
    (lambda c, l: l["fields"]["basis_number"].update(evidence=["m1"]), "missing"),
    (lambda c, l: l.update(document_type="transfer_draft"), "тип"),
])
def test_typical_mistakes_are_reported(change, expected):
    case_row, label_row = case(), label()
    change(case_row, label_row)
    assert any(expected in problem for problem in problems(case_row, label_row))


def test_case_without_a_plan_card_is_reported():
    assert checker.check([case()], [label()], []) == {"V900": ["нет карточки плана"]}


def test_score_trace_reports_unwritten_and_revised_targets_separately(monkeypatch, tmp_path, capsys):
    hypothesis = {"stage": "jev_natural", "path": "recipient_inn"}
    planned = [{**CARD, "failure_hypothesis": hypothesis},
               {**CARD, "case_id": "V901", "failure_hypothesis": hypothesis},
               {**CARD, "case_id": "V902", "failure_hypothesis": hypothesis}]
    revised = {**case(), "case_id": "V902"}
    revised["messages"][0]["text"] += " в рублях"
    datasets = {checker.CASES: [case(), revised], checker.LABELS: [label(), {**label(), "case_id": "V902"}],
                checker.PLAN: planned}
    monkeypatch.setattr(checker, "read_jsonl", lambda path: datasets.get(path, []))
    trace = tmp_path / "trace.jsonl"
    trace.write_text(json.dumps({"case_id": "V900"}) + "\n"
                     + json.dumps({**case(), "case_id": "V902"}) + "\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["check_dataset_v3", "--score-trace", str(trace)])

    checker.main()

    result = json.loads(capsys.readouterr().out.partition("\n")[2])
    assert result["total_cases"] == 1
    assert result["skipped_cases"] == [{"case_id": "V900", "reason": "no_baseline"}]
    assert result["unwritten_target_cases"] == ["V901"]
    assert result["changed_target_cases"] == ["V902"]


def contrast_transfers():
    cards = [card for card in checker.read_jsonl(checker.PLAN) if card["case_id"] in {"V021", "V024"}]
    base = [{"id": "m1", "role": "user", "text": "С накопительного переведи половину на мою карту."},
            {"id": "m2", "role": "assistant", "text": "Подготовить перевод на 20 000 ₽?"}]
    cases, labels = [], []
    for key, amount, reply, evidence in (("V021", 20000, "Да.", ["m2", "m3"]),
                                         ("V024", 23000, "Нет, переведи 23 000 ₽.", ["m3"])):
        cases.append({"case_id": key, "split": "test", "messages": [
            *deepcopy(base), {"id": "m3", "role": "user", "text": reply},
        ]})
        fields = {name: {"status": "missing", "value": None, "evidence": [], "derivation": None}
                  for name in TransferFields.model_fields}
        fields["amount_rub"].update(status="fillable", value=amount, evidence=evidence)
        labels.append({"case_id": key, "document_type": "transfer_draft", "fields": fields})
    return cases, labels, cards


def test_contrast_copy_may_share_its_opening_but_kp10_only_changes_the_final_reply():
    cases, labels, cards = contrast_transfers()
    assert checker.check(cases, labels, cards) == {}
    assert checker.check(cases[::-1], labels, cards) == {}

    cases[1]["messages"][1]["text"] = "Подготовить перевод на 21 000 ₽?"
    assert checker.check(cases, labels, cards) == {"V024": ["КП10: может меняться только последний ответ пользователя"]}


def test_unrelated_case_cannot_reuse_an_opening_of_a_contrast_pair():
    cases, labels, cards = contrast_transfers()
    cases.append({**cases[0], "case_id": "V902"})
    labels.append({**labels[0], "case_id": "V902"})
    cards.append({**cards[0], "case_id": "V902", "contrast": None})
    assert checker.check(cases, labels, cards) == {"V902": ["первая реплика повторяет другой кейс"]}


def test_all_dev_probes_are_prepared_and_a_malformed_replacement_is_rejected():
    cases, labels, cards = map(checker.read_jsonl, (checker.CASES, checker.LABELS, checker.PLAN))
    pairs = checker.read_jsonl(checker.DATA / "jev_probe_pairs_dev.jsonl")
    variants = prepare_probe_variants(pairs, cases, labels, cards, split="dev")
    assert sum(variant["kind"] == "clean" for variant in variants) == 15
    assert len(variants) == 30
    malformed = deepcopy(pairs)
    probe = next(pair for pair in malformed if pair["case_id"] == "V001")
    probe["replacement"]["value"] = "1" + probe["replacement"]["value"][1:]
    with pytest.raises(ValueError, match="V001: кандидат отклонён Python"):
        prepare_probe_variants(malformed, cases, labels, cards, split="dev")
    with pytest.raises(ValueError, match="Не хватает пар V001"):
        prepare_probe_variants([pair for pair in pairs if pair["case_id"] != "V001"],
                               cases, labels, cards, split="dev")


def test_target_pairs_require_both_verdicts_and_use_only_the_target_scores():
    rows = [
        {"case_id": "A", "kind": "clean", "target": {"score": .1}},
        {"case_id": "A", "kind": "omission", "target": {"score": .8}},
        {"case_id": "B", "kind": "clean", "target": {"score": .9}},
        {"case_id": "B", "kind": "stale", "target": {"score": .7}},
        {"case_id": "C", "kind": "clean", "target": {"score": .1}},
    ]
    result = evaluate_target_pairs(rows, threshold=.8, planned=3)
    assert (result["planned"], result["complete"], result["success"]) == (3, 2, 1)
    assert result["clean_flagged"] == result["missed"] == 1
    assert result["pair_success_rate"] == .5
