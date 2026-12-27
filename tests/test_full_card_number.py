"""Полный номер карты в запросе (решение Р25): в поле только маска ****NNNN, полный номер не хранится."""

import pytest

from src.cases.document_type import DocumentMessage
from src.extraction.fields import ExtractionError, ExtractionProposal, prepare_fields
from src.extraction.rules import FULL_CARD_NUMBER_RULE
from src.providers.llm import build_extraction_prompt
from src.schemas.document_schemas import TransferFields
from src.verification.checks import build_verification_questions

FULL = "2202 2012 3456 1234"
TEXT = f"Переведи себе 5000 на карту {FULL}"


def transfer(value, quote=FULL, text=TEXT):
    fields = {name: {"status": "missing", "value": None, "evidence": []} for name in TransferFields.model_fields}
    fields["destination_card_masked"] = {"status": "fillable", "value": value,
                                         "evidence": [{"message_id": "m1", "quote": quote}]}
    return ExtractionProposal.model_validate({"fields": fields}), [DocumentMessage(id="m1", role="user", text=text)]


@pytest.mark.parametrize("text", [TEXT, "Переведи себе 5000 на карту 2202-2012-3456-1234", "на 2202201234561234"])
def test_mask_of_the_last_four_digits_of_a_full_number_is_accepted(text):
    quote = text.split("карту ")[-1].split("на ")[-1]
    proposal, messages = transfer("****1234", quote=quote, text=text)
    assert prepare_fields(proposal, messages, "transfer_draft").destination_card_masked.value == "****1234"


@pytest.mark.parametrize("value", [FULL, "2202201234561234", "****9999", "**1234"])
def test_full_number_or_other_digits_are_rejected(value):
    proposal, messages = transfer(value)
    with pytest.raises(ExtractionError):
        prepare_fields(proposal, messages, "transfer_draft")


def test_full_number_gets_feedback_about_the_mask():
    proposal, messages = transfer(FULL)
    with pytest.raises(ExtractionError) as error:
        prepare_fields(proposal, messages, "transfer_draft")
    assert error.value.code == "invalid_source" and "****1234" in str(error.value)


def test_given_mask_is_still_copied_verbatim():
    proposal, messages = transfer("****1234", quote="****1234", text="Переведи себе 5000 на карту ****1234")
    assert prepare_fields(proposal, messages, "transfer_draft").destination_card_masked.value == "****1234"


def test_rule_reaches_the_model_and_jev():
    assert "'****1234'" in FULL_CARD_NUMBER_RULE
    assert FULL_CARD_NUMBER_RULE in build_extraction_prompt("transfer_draft")
    proposal, messages = transfer("****1234")
    questions = build_verification_questions(prepare_fields(proposal, messages, "transfer_draft")).root
    card = [question for key, question in questions.items() if key.startswith("destination_card_masked::")]
    assert card and all(FULL_CARD_NUMBER_RULE in question.instructions["rules"] for question in card)
