"""Сумма, названная только словами: Python не разбирает числительные и отдаёт её человеку (решение Р2)."""

import asyncio

import pytest

from src.cases.document_type import DocumentMessage
from src.extraction.fields import ExtractionError, ExtractionProposal, prepare_fields
from src.pipeline import DocumentTypeDecision, process_selected_document
from src.schemas.document_schemas import TransferFields


def transfer(quote, value=15000):
    fields = {name: {"status": "missing", "value": None, "evidence": []} for name in TransferFields.model_fields}
    fields["amount_rub"] = {"status": "fillable", "value": value,
                            "evidence": [{"message_id": "m1", "quote": quote}]}
    return ExtractionProposal.model_validate({"fields": fields})


def dialogue(text):
    return [DocumentMessage(id="m1", role="user", text=text)]


class NoRepair:
    def __init__(self):
        self.calls = 0

    async def extract(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("Сумма словами не должна отправляться на ремонт")


class QuietVerifier:
    def __init__(self):
        self.questions = []

    async def ainvoke(self, state, questions, response_model):
        self.questions.append(questions)
        return response_model.model_validate({"answers": {key: {"noul": 0.01} for key in questions.root}})


def run(proposal, messages, verifier=None):
    extractor = NoRepair()
    result = asyncio.run(process_selected_document(
        "spelled", messages, DocumentTypeDecision(document_type="transfer_draft", confidence=0.9),
        verifier, extractor, use_verifier=verifier is not None, initial_proposal=proposal,
    ))
    return result, extractor


def test_amount_named_only_in_words_passes_python_with_its_value():
    text = "Переведи себе пятнадцать тысяч рублей"
    prepared = prepare_fields(transfer("пятнадцать тысяч рублей"), dialogue(text), "transfer_draft")
    assert (prepared.amount_rub.status, prepared.amount_rub.value) == ("fillable", 15000)


def test_amount_with_digits_in_the_quote_is_still_checked_strictly():
    text = "Переведи себе 15 000 рублей"
    with pytest.raises(ExtractionError) as error:
        prepare_fields(transfer("15 000 рублей", value=16000), dialogue(text), "transfer_draft")
    assert error.value.code == "unsupported_numeric_value"


@pytest.mark.parametrize("with_verifier", [False, True])
def test_spelled_amount_goes_to_a_person_with_the_value_and_without_repair(with_verifier):
    text = "Переведи себе пятнадцать тысяч рублей"
    verifier = QuietVerifier() if with_verifier else None
    result, extractor = run(transfer("пятнадцать тысяч рублей"), dialogue(text), verifier)
    assert extractor.calls == 0
    assert result.validation.status == result.validation.python_status == "needs_review"
    assert [(issue.path, issue.stage, issue.code) for issue in result.validation.issues] == [
        ("amount_rub", "python", "spelled_amount")]
    assert result.fields.amount_rub.value == 15000
    assert result.fields.amount_rub.validation_status == "needs_review"
    assert "amount_rub" in result.validation.unverified_fields


def test_review_marker_does_not_reach_the_verifier_questions():
    text = "Переведи себе пятнадцать тысяч рублей"
    verifier = QuietVerifier()
    run(transfer("пятнадцать тысяч рублей"), dialogue(text), verifier)
    for question in verifier.questions[0].root.values():
        field = question.instructions.get("field")
        assert not isinstance(field, dict) or "validation_status" not in field


def test_amount_with_digits_still_passes_without_review():
    text = "Переведи себе 15 000 рублей"
    result, _ = run(transfer("15 000 рублей"), dialogue(text))
    assert result.validation.status == "passed"
    assert result.fields.amount_rub.validation_status is None
