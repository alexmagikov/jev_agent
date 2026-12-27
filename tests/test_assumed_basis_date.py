"""Дата основания без года (П8.3, вариант «а», 2026-11-24).

Модель и Jev видят исходный invalid. После проверки Python подставляет ближайшую дату не позже даты
обработки REFERENCE_DATE и ставит пометку для человека. Без даты обработки — invalid, как раньше.
"""

import asyncio
from datetime import date
import json

import pytest

from scripts.shared.audit_jev import audit_cases, validate_resume_records
from src.cases.document_type import DocumentMessage
from src.extraction.fields import ExtractionProposal, assumed_basis_date
from src.main import InputCase
from src.pipeline import DocumentTypeDecision, process_selected_document
from src.schemas.document_schemas import InvoiceFields
from tests.test_paired_audit import Extractor, Jev
from tests.test_spelled_amount import NoRepair, QuietVerifier

REFERENCE = date(2026, 11, 24)
TEXT = "Выставь счёт ООО Вектор по договору № 15 от 12 мая"


def invoice(quote, status="invalid"):
    fields = {name: {"status": "missing", "value": None, "evidence": []} for name in InvoiceFields.model_fields}
    fields["basis_number"] = {"status": "fillable", "value": "15", "evidence": [{"message_id": "m1", "quote": "№ 15"}]}
    fields["basis_date"] = {"status": status, "value": None, "evidence": [{"message_id": "m1", "quote": quote}]}
    return ExtractionProposal.model_validate({"fields": fields})


@pytest.mark.parametrize(("quote", "expected"), [
    ("от 12 мая", "2026-05-12"),
    ("от 12 Мая", "2026-05-12"),
    ("от 24 ноября", "2026-11-24"),
    ("от 15 декабря", "2025-12-15"),
    ("от 12.05", "2026-05-12"),
])
def test_nearest_past_date_is_assumed_for_a_day_and_month(quote, expected):
    assert assumed_basis_date(invoice(quote), REFERENCE) == expected


@pytest.mark.parametrize("quote", [
    "от прошлого понедельника", "от 12 мая 2025", "от 12 мая 25 г.", "от 12.05.2025", "от 31.02", "от 12 мая или 14 мая",
])
def test_no_assumption_without_a_single_day_and_month(quote):
    assert assumed_basis_date(invoice(quote), REFERENCE) is None


def test_no_assumption_without_a_reference_date_or_for_other_statuses():
    assert assumed_basis_date(invoice("от 12 мая"), None) is None
    assert assumed_basis_date(invoice("от 12 мая", status="ambiguous"), REFERENCE) is None


def run(reference_date, verifier=None):
    return asyncio.run(process_selected_document(
        "basis_year", [DocumentMessage(id="m1", role="user", text=TEXT)],
        DocumentTypeDecision(document_type="invoice_draft", confidence=0.9),
        verifier, NoRepair(), use_verifier=verifier is not None,
        initial_proposal=invoice("от 12 мая"), reference_date=reference_date,
    ))


@pytest.mark.parametrize("with_verifier", [False, True])
def test_year_is_assumed_after_jev_and_marked_for_a_person(with_verifier):
    verifier = QuietVerifier() if with_verifier else None
    result = run(REFERENCE, verifier)
    field = result.fields.basis_date
    assert (field.status, field.value, field.validation_status) == ("fillable", "2026-05-12", "needs_review")
    assert [(issue.path, issue.stage, issue.code) for issue in result.validation.issues] == [
        ("basis_date", "python", "basis_date_year_assumed")]
    assert result.validation.status == result.validation.python_status == "needs_review"
    if verifier is not None:  # Jev видел исходный invalid, а не подставленную дату.
        seen = json.dumps([question.model_dump(mode="json") for key, question in verifier.questions[0].root.items()
                           if key.startswith("basis_date::")], ensure_ascii=False)
        assert seen != "[]" and "2026-05-12" not in seen


def test_without_reference_date_the_date_stays_invalid():
    result = run(None)
    assert (result.fields.basis_date.status, result.fields.basis_date.value) == ("invalid", None)
    assert result.validation.issues == []


def test_resume_accepts_a_saved_pair_with_an_assumed_year():
    named = InputCase.model_validate({"case_id": "C1", "split": "test", "messages": [
        {"id": "m1", "role": "user", "text": TEXT}]})

    class InvoiceExtractor(Extractor):
        async def classify(self, messages, feedback=None):
            classification = await super().classify(messages, feedback)
            return classification.model_copy(update={"document_type": "invoice_draft"})

        async def extract(self, messages, document_type, feedback=None, **kwargs):
            return invoice("от 12 мая")

    complete = asyncio.run(audit_cases([named], InvoiceExtractor(), Jev(), reference_date=REFERENCE))[0]
    assert complete["before"]["fields"]["basis_date"]["value"] == "2026-05-12"
    assert validate_resume_records({"C1": complete}, [named])["C1"]["status"] == "complete"
