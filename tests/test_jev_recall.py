"""Вопросы и подсказки Jev после разбора пропусков 2026-11-20; оценки реального Jev здесь не проверяются."""

import pytest

from src.cases.document_type import DocumentMessage
from src.extraction.fields import ExtractionProposal, prepare_fields, requisite_source_candidates, unaccounted_user_numbers
from src.extraction.rules import APPROXIMATE_VALUE_RULE, RECIPIENT_NAME_RULE
from src.providers.llm import build_extraction_prompt
from src.schemas.document_schemas import InvoiceFields
from src.verification.checks import build_verification_questions

# K024 coverage dev: скидка в той же реплике, модель её не учла, Jev не заметил (0,48–0,61).
DISCOUNT = ("Счёт ООО Золотое поле: палатки — 3 шт. по 12 400 руб., мониторы — 1 шт. по 15 800 руб. "
            "Назначение: Обустройство склада. Без НДС. На весь заказ скидка 10%, цены в строках не меняй.")


def operand(name, quote):
    return {"name": name, "source": {"message_id": "m1", "quote": quote}}


def discount_case(with_discount):
    messages = [DocumentMessage(id="m1", role="user", text=DISCOUNT)]
    fields = {name: {"status": "missing", "value": None, "evidence": []} for name in InvoiceFields.model_fields}
    fields["recipient_name"] = {"status": "fillable", "value": "ООО Золотое поле",
                                "evidence": [{"message_id": "m1", "quote": "ООО Золотое поле"}]}
    fields["items"] = {"status": "fillable", "value": [
        {"description": "палатка", "quantity": 3, "unit": "шт.", "unit_price_rub": 12400},
        {"description": "монитор", "quantity": 1, "unit": "шт.", "unit_price_rub": 15800},
    ], "evidence": [{"message_id": "m1", "quote": DISCOUNT}]}
    operands = [operand("q1", "3"), operand("p1", "12 400"), operand("q2", "1"), operand("p2", "15 800")]
    expression = "q1 * p1 + q2 * p2"
    if with_discount:
        operands.append(operand("d", "10"))
        expression = f"({expression}) * (100 - d) / 100"
    fields["amount_rub"] = {"status": "fillable", "value": None, "evidence": [{"message_id": "m1", "quote": DISCOUNT}],
                            "calculation": {"expression": expression, "operands": operands}}
    proposal = ExtractionProposal.model_validate({"fields": fields})
    return messages, proposal, prepare_fields(proposal, messages, "invoice_draft")


def questions_for(with_discount, *, architecture="c-split"):
    messages, proposal, fields = discount_case(with_discount)
    return build_verification_questions(fields, proposal=proposal, messages=messages, architecture=architecture).root


def test_formula_gets_a_question_about_an_omitted_requested_adjustment():
    assert "amount_rub::calculation_complete" not in questions_for(with_discount=False)
    question = questions_for(with_discount=False, architecture="c-split-calc")["amount_rub::calculation_complete"]
    assert "every applicable component" in question.instructions["question"]
    assert "left out" in question.criteria["false"]


def test_unused_user_numbers_point_jev_at_the_forgotten_discount():
    messages, proposal, fields = discount_case(with_discount=False)
    hints = unaccounted_user_numbers(proposal, fields, messages)
    assert [hint["number"] for hint in hints] == ["10"]
    assert hints[0]["message_id"] == "m1" and "скидка 10%" in hints[0]["context"]
    questions = build_verification_questions(fields, proposal=proposal, messages=messages).root
    for key in ("amount_rub::value_wrong", "items::value_wrong", "amount_rub::status_wrong"):
        assert questions[key].instructions["field"]["unaccounted_user_numbers"] == hints
    for key in ("recipient_name::value_wrong", "basis_number::missing_supported"):
        assert "unaccounted_user_numbers" not in questions[key].instructions["field"]


def test_no_hints_when_every_number_is_used_or_is_not_an_amount():
    messages, proposal, fields = discount_case(with_discount=True)
    assert unaccounted_user_numbers(proposal, fields, messages) == []
    assert "unaccounted_user_numbers" not in questions_for(with_discount=True)["amount_rub::value_wrong"].instructions["field"]
    text = ("Счёт ООО Икс, ИНН 7707083893, р/с 40702810400722201959, БИК 044525225, договор № 61/26 "
            "от 16.04.2026, оплатить до 5 декабря 2026 года, карта ****4831, монитор Lenovo IdeaPad 3.")
    messages = [DocumentMessage(id="m1", role="user", text=text)]
    empty = ExtractionProposal.model_validate({"fields": {
        name: {"status": "missing", "value": None, "evidence": []} for name in InvoiceFields.model_fields}})
    assert unaccounted_user_numbers(empty, prepare_fields(empty, messages, "invoice_draft"), messages) == []


def test_invoice_request_naming_marks_the_buyer_for_extractor_and_jev():
    # K012, K014, K061: «Счёт ООО X за …» — Jev принимал X за продавца (wrong_role до 0,82).
    assert "'счёт ООО X'" in RECIPIENT_NAME_RULE and "buyer" in RECIPIENT_NAME_RULE
    assert RECIPIENT_NAME_RULE in build_extraction_prompt("invoice_draft")
    assert RECIPIENT_NAME_RULE in questions_for(with_discount=True)["recipient_name::value_wrong"].instructions["rules"]


@pytest.mark.parametrize("text, expected", [
    ("Отправь на почту buh client35@mail.example", []),
    ("Почта: ivan@mail.example", ["ivan@mail.example"]),
    ("Пиши на email ivan@mail.example", ["ivan@mail.example"]),
    ("e-mail: ivan@mail.example", ["ivan@mail.example"]),
])
def test_email_candidate_is_not_cut_out_of_a_split_address(text, expected):
    # K068: из «buh client35@mail.example» вариантом для Jev становилась корректная часть адреса.
    candidates = requisite_source_candidates("recipient_email", [DocumentMessage(id="m1", role="user", text=text)])
    assert [candidate["quote"] for candidate in candidates] == expected


def test_approximate_values_are_ambiguous_for_extractor_and_jev():
    for document_type in ("invoice_draft", "transfer_draft"):
        assert APPROXIMATE_VALUE_RULE in build_extraction_prompt(document_type)
    assert "ambiguous" in APPROXIMATE_VALUE_RULE and "later exact value" in APPROXIMATE_VALUE_RULE
    questions = questions_for(with_discount=True)
    assert any(APPROXIMATE_VALUE_RULE in rule for rule in questions["amount_rub::status_wrong"].instructions["rules"])
    assert "provisional" in questions["basis_number::missing_supported"].instructions["question"]
