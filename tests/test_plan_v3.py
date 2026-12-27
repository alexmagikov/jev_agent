"""План набора v3 соблюдает правила раздела 7 таксономии; без API.

План составлен вручную (2026-11-24): правила проверяет planner.problems, тесты ниже — что проверка
их ловит.
"""

from collections import Counter
from copy import deepcopy
from itertools import combinations
import json

import pytest

from archive.scripts.dataset import plan_dataset_v3 as planner


@pytest.fixture(scope="module")
def cards():
    return [json.loads(line) for line in planner.PLAN.read_text(encoding="utf-8").splitlines()]


def problems_after(cards, case_id, change):
    """Замечания проверки к одной карточке после правки."""
    cards = deepcopy(cards)
    change(next(card for card in cards if card["case_id"] == case_id))
    return [problem for problem in planner.problems(cards) if problem.startswith(case_id)]


def first(cards, **conditions):
    return next(card["case_id"] for card in cards if all(card[key] == value for key, value in conditions.items()))


def test_plan_follows_the_rules(cards):
    assert planner.problems(cards) == []


def test_account_does_not_count_toward_missing_bik_coverage(cards):
    def add_account(card):
        tag = next(tag for tag in card["classes"] if tag["id"] == "П3.4")
        tag["fields"] = ["recipient_account", "recipient_bik"]
    assert any("П3.4: целевые поля" in problem for problem in problems_after(cards, "V133", add_account))


def test_jev_probe_targets_the_declared_class_field(cards):
    def retarget(card):
        card["jev_probe"] = {
            "class_id": "Д9", "kind": "wrong_role", "path": "amount_rub",
            "correct_status": "missing", "error_status": "fillable", "change": "Взять число из чужого заказа.",
        }
    assert any("jev_probe" in problem for problem in problems_after(cards, "V001", retarget))


def test_calculation_probe_requires_a_question_about_the_formula(cards):
    def retarget(card):
        card["jev_probe"] = {
            "class_id": "П6.13", "kind": "calculation", "path": "amount_rub",
            "correct_status": "fillable", "error_status": "fillable",
            "change": "Применить скидку ко всему заказу.", "check": "unsupported",
        }
    assert any("вопрос" in problem for problem in problems_after(cards, "V096", retarget))


def test_interaction_may_not_hide_a_class(cards):
    # Класс с исходом ambiguous или missing не даёт проверить второй класс того же поля (раздел 7).
    case_id = first(cards, case_type="interaction", document_type="invoice_draft")

    def hide(card):
        card["classes"] = [{"id": "П5.10", "fields": ["amount_rub"]}, {"id": "П6.12", "fields": ["amount_rub"]}]
        card["notes"] = planner.card_notes(card)
    assert any("скрывает" in problem for problem in problems_after(cards, case_id, hide))


def test_resolving_dialogue_class_may_pair_with_a_non_fillable_one(cards):
    # «Переведи всё» и предложение ассистента с суммой: подтверждение даёт значение (КП10).
    case_id = first(cards, case_type="interaction", document_type="transfer_draft")

    def resolve(card):
        card["classes"] = [{"id": "П9.1", "fields": ["amount_rub"]}, {"id": "Д12", "fields": ["amount_rub"]}]
        card["notes"] = planner.card_notes(card)
    assert not any("скрывает" in problem for problem in problems_after(cards, case_id, resolve))


@pytest.mark.parametrize("cls, channel", [
    ("П8.6", "К2.3"),   # в карточке реквизитов нет собственного номера счёта
    ("П5.11", "К2.3"), ("П5.12", "К2.8"),  # колонки и строки итога — только в таблице
    ("П3.8", "К2.1"),   # в счёте 1С банковские реквизиты продавца, не покупателя
    ("П4.4", "К2.7"),   # подпись письма и адрес для счетов — только в письме
    ("П4.2", "К3.1"), ("П9.2", "К3.1"), ("П1.2", "К3.1"), ("П6.7", "К3.1"),  # в расшифровке голоса нет знаков
    ("П5.6", "К3.1"),   # длинное название из таблицы
    ("Д12", "К1.6"), ("Д17", "К1.6"),  # в серии сообщений нет реплик ассистента
])
def test_class_does_not_fit_channel(cls, channel):
    assert not planner.channel_fits(cls, channel)


@pytest.mark.parametrize("cls, channel", [
    ("П8.6", "К2.10"), ("П5.12", "К2.14"), ("П3.8", "К2.11"), ("П4.4", "К2.8"),
    ("П4.3", "К3.1"), ("П9.3", "К3.1"), ("Д12", "К1.1"), ("Д24", "К3.1"), ("Д3", "К1.6"),
])
def test_class_fits_channel(cls, channel):
    assert planner.channel_fits(cls, channel)


def test_wrong_channel_is_reported(cards):
    case_id = first(cards, channel="К3.1", case_type="single", document_type="invoice_draft")

    def voice_mask(card):
        card["classes"] = [{"id": "П4.2", "fields": ["recipient_email"]}]
        card["notes"] = planner.card_notes(card)
    assert any("не подходит" in problem for problem in problems_after(cards, case_id, voice_mask))


def test_notes_follow_the_taxonomy(cards):
    case_id = first(cards, case_type="single")

    def edit(card):
        card["notes"][card["classes"][0]["id"]] = "своя формулировка"
    assert any("notes" in problem for problem in problems_after(cards, case_id, edit))


@pytest.mark.parametrize("origin, minimum", [
    ("контракт", 3), ("coverage A1, A2", 3), ("новое", 3),
    ("ошибки 1, coverage B6", 4), ("ошибки 3", 4),
    ("ошибки 4", 5), ("coverage I2, ошибки 7", 5),
    ("ошибки 31 — все в первой букве, с метрик версии 7 не ошибка", 4),
])
def test_classes_from_past_errors_get_more_test_cases(origin, minimum):
    # Решение 2026-11-24: где система ошибалась, трёх кейсов мало; где ошибок 4 и больше — нужно 5.
    assert planner.test_minimum(origin) == minimum


def test_too_few_test_cases_of_an_error_class_are_reported(cards):
    origins = planner.class_origins()
    cls = next(cls for cls in planner.planned_classes() if planner.test_minimum(origins[cls]) == 5)
    case_id = next(card["case_id"] for card in cards if card["split"] == "test"
                   and any(c["id"] == cls for c in card["classes"]))

    def drop(card):
        card["classes"] = [c for c in card["classes"] if c["id"] != cls]
    cards = deepcopy(cards)
    drop(next(card for card in cards if card["case_id"] == case_id))
    remaining = sum(c["id"] == cls for card in cards if card["split"] == "test" for c in card["classes"])
    if remaining < 5:
        assert any(problem.startswith(f"{cls}: в test меньше") for problem in planner.problems(cards))


def test_single_cases_are_about_a_tenth_of_documents(cards):
    documents = [card for card in cards if card["document_type"] != "none"]
    singles = sum(card["case_type"] == "single" for card in documents)
    assert abs(singles - planner.SINGLE_SHARE * len(documents)) <= 2


def test_target_fields_follow_the_class(cards):
    case_id = first(cards, case_type="single", document_type="invoice_draft")

    def retarget(card):
        card["classes"][0]["fields"] = ["basis_number"]
    assert any("целевые поля" in problem for problem in problems_after(cards, case_id, retarget))


def test_sizes_shares_and_splits(cards):
    assert len(cards) == 200
    assert Counter(card["split"] for card in cards) == {"dev": 50, "test": 150}
    assert Counter(card["channel"] for card in cards) == planner.CHANNELS
    assert Counter(card["document_type"] for card in cards) == {
        "invoice_draft": 149, "transfer_draft": 41, "none": 10}
    assert len({card["case_id"] for card in cards}) == 200


def test_every_class_appears_three_times_in_test_and_held_out_classes_only_there(cards):
    classes = planner.planned_classes()
    test = Counter(c["id"] for card in cards if card["split"] == "test" for c in card["classes"])
    dev = Counter(c["id"] for card in cards if card["split"] == "dev" for c in card["classes"])
    assert set(test) == set(classes) and min(test.values()) >= 3
    assert not set(dev) & planner.HELD_OUT
    assert {cls for cls in classes if cls not in planner.HELD_OUT} <= set(dev)
    assert not {card["channel"] for card in cards if card["split"] == "dev"} & planner.HELD_OUT


def test_combination_rules(cards):
    pairs = Counter()
    for card in cards:
        ids = [c["id"] for c in card["classes"]]
        assert sum(i.startswith("П") for i in ids) <= 3 and sum(i.startswith("Д") for i in ids) <= 2
        fields = [set(c["fields"]) for c in card["classes"]]
        if card["case_type"] in ("single", "contrast"):
            assert len(ids) == 1
        elif card["case_type"] == "interaction":
            assert len(ids) == 2 and fields[0] & fields[1]
        elif card["case_type"] == "combo":
            assert len(ids) >= 2 and all(not a & b for a, b in combinations(fields, 2))
        else:
            assert card["case_type"] == "none" and card["document_type"] == "none" and not ids
        pairs.update(frozenset(pair) for pair in combinations(sorted(ids), 2))
    assert max(pairs.values()) <= 2


def test_classes_fit_document_type_and_channel(cards):
    for card in cards:
        for cls in card["classes"]:
            assert card["document_type"] in planner.doc_types(cls["id"]), (card["case_id"], cls)
            assert planner.channel_fits(cls["id"], card["channel"]), (card["case_id"], cls)


def test_python_flags_follow_classes(cards):
    for card in cards:
        expected = sorted({planner.PYTHON_FLAGS[c["id"]] for c in card["classes"] if c["id"] in planner.PYTHON_FLAGS})
        assert card["python_flags"] == expected


def test_forwarded_document_variants_fall_into_reporting_families(cards):
    # Варианты К2 по 4–9 кейсов слишком малы для сравнения: результаты показываются по семействам.
    variants = [variant for group in planner.K2_FAMILIES.values() for variant in group]
    assert sorted(variants) == sorted(channel for channel in planner.CHANNELS if channel.startswith("К2"))
    for card in cards:
        expected = next((name for name, group in planner.K2_FAMILIES.items() if card["channel"] in group), None)
        assert card["family"] == expected


def test_contrast_pairs_share_a_split(cards):
    members = [card for card in cards if card["contrast"]]
    by_pair = {}
    for card in members:
        by_pair.setdefault(card["contrast"]["pair"], []).append(card)
    assert len(by_pair) == len(planner.CONTRAST)
    for group in by_pair.values():
        assert sorted(card["contrast"]["variant"] for card in group) == ["a", "b"]
        assert len({card["split"] for card in group}) == 1


def test_contrast_variant_b_is_a_copy_of_a(cards):
    # Вариант b — текст a с одной решающей правкой (2026-11-24): иначе пара не отличает понимание
    # правила от шаблона. У копии тот же канал, тип документа и длина, кроме пар с none.
    for card in cards:
        contrast = card["contrast"]
        if not contrast or contrast["variant"] != "b":
            continue
        original = next(other for other in cards if other["case_id"] == contrast["copy_of"])
        assert original["contrast"]["pair"] == contrast["pair"] and original["contrast"]["variant"] == "a"
        if card["document_type"] != "none":
            assert card["case_type"] == "contrast" and len(card["classes"]) == 1
            assert [card[key] for key in ("channel", "document_type", "length")] == \
                   [original[key] for key in ("channel", "document_type", "length")]


def test_changed_copy_is_reported(cards):
    case_id = next(card["case_id"] for card in cards if card["case_type"] == "contrast")

    def drift(card):
        card["length"] = "9–16" if card["length"] != "9–16" else "5–8"
    assert any("копия" in problem for problem in problems_after(cards, case_id, drift))

    def extra(card):
        card["classes"].append({"id": "П4.1", "fields": ["recipient_email"]})
        card["notes"] = planner.card_notes(card)
    assert any("копи" in problem for problem in problems_after(cards, case_id, extra))
