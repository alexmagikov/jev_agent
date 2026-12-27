"""Покупатель без правовой формы: значение сохраняется, но счёт уходит человеку (вариант А к решению Р29)."""

import asyncio

import pytest

from scripts.shared.audit_jev import audit_cases, validate_resume_records
from src.cases.document_type import DocumentMessage
from src.extraction.fields import ExtractionProposal, recipient_legal_form_issue
from src.main import InputCase
from src.pipeline import DocumentTypeDecision, process_selected_document
from src.schemas.document_schemas import InvoiceFields
from tests.test_paired_audit import Extractor, Jev
from tests.test_spelled_amount import NoRepair, QuietVerifier


def invoice(name, quote=None, status="fillable"):
    fields = {field: {"status": "missing", "value": None, "evidence": []} for field in InvoiceFields.model_fields}
    fields["recipient_name"] = {"status": status, "value": name if status == "fillable" else None,
                                "evidence": [{"message_id": "m1", "quote": quote or name}]}
    return ExtractionProposal.model_validate({"fields": fields})


def run(proposal, text, verifier=None):
    extractor = NoRepair()
    result = asyncio.run(process_selected_document(
        "legal_form", [DocumentMessage(id="m1", role="user", text=text)],
        DocumentTypeDecision(document_type="invoice_draft", confidence=0.9),
        verifier, extractor, use_verifier=verifier is not None, initial_proposal=proposal,
    ))
    return result, extractor


@pytest.mark.parametrize("name", ["Ромашка", "Северная звезда", "Иван Петров"])
def test_name_without_legal_form_is_marked_for_a_person(name):
    issue = recipient_legal_form_issue(invoice(name))
    assert (issue.path, issue.stage, issue.code) == ("recipient_name", "python", "recipient_legal_form_missing")


@pytest.mark.parametrize("name", [
    "ООО Ромашка", "«ООО Ромашка»", "ИП Петров", "АНО Центр городской среды Новая линия",
    "ГБПОУ Колледж прикладных технологий", "OOO Cеверная звезда", "Иванов Иван Иванович",
    "Петрова Анна Сергеевна", "Индивидуальный предприниматель Петров Пётр",
    "Общество с ограниченной ответственностью «Вектор»", "ооо северная звезда", "ип петров",
])
def test_legal_form_or_person_name_is_not_marked(name):
    assert recipient_legal_form_issue(invoice(name)) is None


def test_name_that_is_not_filled_is_not_marked():
    assert recipient_legal_form_issue(invoice(None, quote="Ромашке", status="ambiguous")) is None


@pytest.mark.parametrize("with_verifier", [False, True])
def test_value_is_kept_and_the_draft_goes_to_a_person_without_repair(with_verifier):
    verifier = QuietVerifier() if with_verifier else None
    result, extractor = run(invoice("Ромашка", quote="Ромашке"), "Выставь счёт Ромашке", verifier)
    assert extractor.calls == 0
    assert result.validation.status == result.validation.python_status == "needs_review"
    assert [(issue.path, issue.stage, issue.code) for issue in result.validation.issues] == [
        ("recipient_name", "python", "recipient_legal_form_missing")]
    assert result.fields.recipient_name.value == "Ромашка"
    assert result.fields.recipient_name.validation_status == "needs_review"
    assert "recipient_name" in result.validation.unverified_fields


def test_review_marker_does_not_reach_the_verifier_questions():
    verifier = QuietVerifier()
    run(invoice("Ромашка", quote="Ромашке"), "Выставь счёт Ромашке", verifier)
    for question in verifier.questions[0].root.values():
        field = question.instructions.get("field")
        assert not isinstance(field, dict) or "validation_status" not in field


def test_name_with_legal_form_passes_without_review():
    result, _ = run(invoice("ООО Ромашка"), "Выставь счёт ООО Ромашка")
    assert result.validation.status == "passed"
    assert result.fields.recipient_name.validation_status is None


def test_resume_accepts_a_saved_pair_whose_buyer_was_marked_for_review():
    # Как K045 для суммы словами: проверка трассы при продолжении пересчитывает ту же пометку.
    named = InputCase.model_validate({"case_id": "C1", "split": "test", "messages": [
        {"id": "m1", "role": "user", "text": "Выставь счёт Ромашке"}]})

    class InvoiceExtractor(Extractor):
        async def classify(self, messages, feedback=None):
            classification = await super().classify(messages, feedback)
            return classification.model_copy(update={"document_type": "invoice_draft"})

        async def extract(self, messages, document_type, feedback=None, **kwargs):
            return invoice("Ромашка", quote="Ромашке")

    complete = asyncio.run(audit_cases([named], InvoiceExtractor(), Jev()))[0]
    assert complete["before"]["fields"]["recipient_name"]["validation_status"] == "needs_review"
    assert validate_resume_records({"C1": complete}, [named])["C1"]["status"] == "complete"
