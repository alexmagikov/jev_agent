"""Решение Р34: значение, которое предложил ассистент и подтвердил пользователь, — источник.

В цитатах поля — реплика ассистента и подтверждение пользователя следующей репликой («да», «верно»).
Без подтверждения реплика ассистента источником не считается.
"""

import pytest

from src.cases.document_type import DocumentMessage
from src.extraction.fields import ExtractionError, ExtractionProposal, prepare_fields
from src.extraction.rules import CONFIRMED_PROPOSAL_RULE
from src.providers.llm import build_extraction_prompt
from src.schemas.document_schemas import InvoiceFields
import src.verification.checks as verification


def dialogue(*replies):
    roles = ("user", "assistant") * len(replies)
    return [DocumentMessage(id=f"m{i}", role=role, text=text) for i, (role, text) in enumerate(zip(roles, replies), 1)]


def invoice(name, value, *sources):
    fields = {field: {"status": "missing", "value": None, "evidence": []} for field in InvoiceFields.model_fields}
    fields[name] = {"status": "fillable", "value": value,
                    "evidence": [{"message_id": message_id, "quote": quote} for message_id, quote in sources]}
    return ExtractionProposal.model_validate({"fields": fields})


def test_confirmed_buyer_from_the_assistant_is_accepted():
    messages = dialogue("Счёт Ромашке за доставку", "Покупатель — ООО «Ромашка»?", "да")
    proposal = invoice("recipient_name", "ООО Ромашка", ("m2", "ООО «Ромашка»"), ("m3", "да"))
    assert prepare_fields(proposal, messages, "invoice_draft").recipient_name.value == "ООО Ромашка"


def test_both_models_get_the_buyer_confirmation_example_for_the_current_draft():
    example = "Покупатель X. Добавить НДС?"
    assert example in build_extraction_prompt("invoice_draft")
    assert example in verification._COMMON_RULES


def test_confirmed_amount_from_the_assistant_is_accepted():
    messages = dialogue("Счёт ООО Вектор за монтаж", "Сумма 45 000 рублей?", "Да, верно")
    proposal = invoice("amount_rub", 45000, ("m2", "45 000 рублей"), ("m3", "Да, верно"))
    assert prepare_fields(proposal, messages, "invoice_draft").amount_rub.value == 45000


@pytest.mark.parametrize(("reply", "sources"), [
    ("да", [("m2", "45 000 рублей")]),                       # подтверждение не процитировано
    ("нет, 40 тысяч", [("m2", "45 000 рублей"), ("m3", "нет, 40 тысяч")]),  # это отказ, а не подтверждение
    ("давай без НДС", [("m2", "45 000 рублей"), ("m3", "давай без НДС")]),  # ответ о другом
])
def test_unconfirmed_assistant_text_is_not_a_source(reply, sources):
    messages = dialogue("Счёт ООО Вектор за монтаж", "Сумма 45 000 рублей?", reply)
    with pytest.raises(ExtractionError):
        prepare_fields(invoice("amount_rub", 45000, *sources), messages, "invoice_draft")


def test_confirmation_must_directly_follow_the_proposal():
    messages = dialogue("Счёт ООО Вектор за монтаж", "Сумма 45 000 рублей?", "подожди", "Жду.", "да")
    proposal = invoice("amount_rub", 45000, ("m2", "45 000 рублей"), ("m5", "да"))
    with pytest.raises(ExtractionError):
        prepare_fields(proposal, messages, "invoice_draft")


def test_rule_reaches_the_model_and_jev():
    assert CONFIRMED_PROPOSAL_RULE in build_extraction_prompt("invoice_draft")
    assert CONFIRMED_PROPOSAL_RULE in build_extraction_prompt("transfer_draft")
    # Общие правила Jev передаются один раз в состоянии запроса, для счёта и для перевода.
    assert CONFIRMED_PROPOSAL_RULE in verification._COMMON_RULES
