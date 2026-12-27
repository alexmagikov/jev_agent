"""Реквизит группами цифр через пробел или дефис — тот же реквизит, value — цифры подряд (решение Р3)."""

import pytest

from src.cases.document_type import DocumentMessage
from src.extraction.fields import ExtractionError, ExtractionProposal, prepare_fields, requisite_source_candidates
from src.schemas.document_schemas import InvoiceFields

ACCOUNT = "40702810400722201959"


def invoice(name, value, quote):
    fields = {field: {"status": "missing", "value": None, "evidence": []} for field in InvoiceFields.model_fields}
    fields[name] = {"status": "fillable", "value": value, "evidence": [{"message_id": "m1", "quote": quote}]}
    return ExtractionProposal.model_validate({"fields": fields})


def dialogue(text):
    return [DocumentMessage(id="m1", role="user", text=text)]


@pytest.mark.parametrize("name, value, shown", [
    ("recipient_account", ACCOUNT, "4070 2810 4007 2220 1959"),
    ("recipient_account", ACCOUNT, "40702-810-4-0072-2201959"),
    ("recipient_bik", "044525225", "044 525 225"),
    ("recipient_bik", "044525225", "04-45-25-225"),
    ("recipient_inn", "7707083893", "7707 083 893"),
])
def test_grouped_requisite_is_accepted_as_joined_digits(name, value, shown):
    text = f"Выставь счёт, реквизит {shown}, без НДС."
    prepared = prepare_fields(invoice(name, value, shown), dialogue(text), "invoice_draft")
    assert (getattr(prepared, name).status, getattr(prepared, name).value) == ("fillable", value)


def test_digits_cut_from_a_grouped_requisite_are_still_rejected():
    text = "Выставь счёт, р/с 4070 2810 4007 2220 1959, без НДС."
    with pytest.raises(ExtractionError):
        prepare_fields(invoice("recipient_account", ACCOUNT[:-1] + "1", "4070 2810 4007 2220 1959"),
                       dialogue(text), "invoice_draft")
    with pytest.raises(ExtractionError):
        prepare_fields(invoice("recipient_bik", "044525225", "044 525 22"), dialogue("БИК 044 525 225 2"),
                       "invoice_draft")


def test_digits_from_separate_numbers_are_not_joined_into_a_requisite_outside_the_quote():
    text = "ИНН 7707083893 770101001, без НДС."
    prepared = prepare_fields(invoice("recipient_inn", "7707083893", "7707083893"), dialogue(text), "invoice_draft")
    assert prepared.recipient_inn.value == "7707083893"


def test_grouped_requisite_is_offered_to_the_verifier_as_a_source_candidate():
    messages = dialogue("р/с 4070 2810 4007 2220 1959, БИК 044 525 225")
    assert requisite_source_candidates("recipient_account", messages) == [
        {"message_id": "m1", "quote": "4070 2810 4007 2220 1959"}]
    assert requisite_source_candidates("recipient_bik", messages) == [{"message_id": "m1", "quote": "044 525 225"}]
