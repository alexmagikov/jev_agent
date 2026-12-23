import pytest
from pydantic import ValidationError

from src.cases.document_type import (
    DocumentMessage,
    DocumentTypeCase,
    DocumentTypeState,
    RequestTypeAnswer,
    resolve_request,
    reason_text,
)


def test_serializes_state_and_questions_for_typesafe() -> None:
    case = DocumentTypeCase(
        state=DocumentTypeState(
            messages=[
                DocumentMessage(
                    id="m1",
                    role="user",
                    text="Выставь счёт ООО Ромашка.",
                )
            ]
        )
    )

    state = case.state.model_dump(mode="json")
    questions = case.questions.model_dump(mode="json")

    assert state["messages"][0]["id"] == "m1"
    assert set(questions) == {"request_type"}
    assert questions["request_type"]["type"] == "choice"
    assert set(questions["request_type"]["criteria"]) == {
        "invoice_draft",
        "transfer_draft",
        "no_request",
        "other_document",
        "cancelled",
    }


def test_rejects_unknown_message_role() -> None:
    with pytest.raises(ValidationError):
        DocumentMessage(id="m1", role="system", text="internal")


def test_maps_none_reason_to_output_text() -> None:
    answer = RequestTypeAnswer(
        choice="cancelled",
        confidence=1.0,
        probabilities={
            "invoice_draft": 0.0,
            "transfer_draft": 0.0,
            "no_request": 0.0,
            "other_document": 0.0,
            "cancelled": 1.0,
        },
    )

    assert reason_text(answer) == (
        "Пользователь отменил или отложил подготовку ранее запрошенного черновика."
    )


def test_has_no_none_reason_for_selected_document() -> None:
    answer = RequestTypeAnswer(
        choice="invoice_draft",
        confidence=1.0,
        probabilities={
            "invoice_draft": 1.0,
            "transfer_draft": 0.0,
            "no_request": 0.0,
            "other_document": 0.0,
            "cancelled": 0.0,
        },
    )

    assert reason_text(answer) is None


@pytest.mark.parametrize("reason", ["no_request", "other_document", "cancelled"])
def test_maps_non_draft_categories_to_none(reason) -> None:
    assert resolve_request(reason) == ("none", reason)
