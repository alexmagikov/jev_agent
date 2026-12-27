"""Почта, продиктованная словами (решение Р24 в редакции 2026-11-24).

Адрес пишет модель, цитата — сами слова. Python не сверяет адрес с цитатой, проверяет только
формат и отдаёт адрес на подтверждение человеку. Набранная текстом почта проверяется строго.
"""

import asyncio

import pytest

from src.cases.document_type import DocumentMessage
from src.extraction.fields import ExtractionError, ExtractionProposal, prepare_fields
from src.extraction.rules import SPOKEN_EMAIL_RULE
from src.providers.llm import build_extraction_prompt
from src.pipeline import DocumentTypeDecision, process_selected_document
from src.schemas.document_schemas import InvoiceFields
from src.verification.checks import build_verification_questions
from tests.test_spelled_amount import NoRepair, QuietVerifier

SPOKEN = "ivan собака mail точка ru"
TEXT = f"Счёт отправь на {SPOKEN}"


def invoice(value, quote=SPOKEN):
    fields = {name: {"status": "missing", "value": None, "evidence": []} for name in InvoiceFields.model_fields}
    fields["recipient_email"] = {"status": "fillable", "value": value,
                                 "evidence": [{"message_id": "m1", "quote": quote}]}
    return ExtractionProposal.model_validate({"fields": fields})


def dialogue(text=TEXT):
    return [DocumentMessage(id="m1", role="user", text=text)]


def test_spoken_address_is_accepted_without_verbatim_match():
    prepared = prepare_fields(invoice("ivan@mail.ru"), dialogue(), "invoice_draft")
    assert (prepared.recipient_email.status, prepared.recipient_email.value) == ("fillable", "ivan@mail.ru")


def test_spoken_address_still_needs_a_valid_format():
    prepared = prepare_fields(invoice("ivan@mail"), dialogue(), "invoice_draft")
    assert (prepared.recipient_email.status, prepared.recipient_email.value) == ("invalid", None)


@pytest.mark.parametrize(("text", "quote", "value"), [
    ("Счёт отправь на ivan@mail.ru", "ivan@mail.ru", "ivan@mail.com"),
    ("Счёт отправь на ivan mail ru", "ivan mail ru", "ivan@mail.ru"),
])
def test_typed_or_unmarked_address_is_still_checked_verbatim(text, quote, value):
    with pytest.raises(ExtractionError):
        prepare_fields(invoice(value, quote=quote), dialogue(text), "invoice_draft")


@pytest.mark.parametrize("with_verifier", [False, True])
def test_spoken_address_goes_to_a_person_without_repair(with_verifier):
    verifier = QuietVerifier() if with_verifier else None
    extractor = NoRepair()
    result = asyncio.run(process_selected_document(
        "spoken_email", dialogue(), DocumentTypeDecision(document_type="invoice_draft", confidence=0.9),
        verifier, extractor, use_verifier=with_verifier, initial_proposal=invoice("ivan@mail.ru"),
    ))
    assert extractor.calls == 0
    assert result.validation.status == result.validation.python_status == "needs_review"
    assert [(issue.path, issue.stage, issue.code) for issue in result.validation.issues] == [
        ("recipient_email", "python", "spoken_email")]
    assert result.fields.recipient_email.value == "ivan@mail.ru"
    assert result.fields.recipient_email.validation_status == "needs_review"


def test_rule_reaches_the_model_and_jev():
    assert "'ivan собака mail точка ru'" in SPOKEN_EMAIL_RULE
    assert SPOKEN_EMAIL_RULE in build_extraction_prompt("invoice_draft")
    prepared = prepare_fields(invoice("ivan@mail.ru"), dialogue(), "invoice_draft")
    questions = build_verification_questions(prepared).root
    email_questions = [question for key, question in questions.items() if key.startswith("recipient_email::")]
    assert email_questions
    assert all(SPOKEN_EMAIL_RULE in question.instructions["rules"] for question in email_questions)
