import asyncio
import json
from contextlib import nullcontext

import pytest

from archive.scripts.history.run_decision_architectures import StudyBudget
from src.cases.document_type import DocumentMessage
from src.verification.architectures import ARCHITECTURES, evaluate, prepared_plan
from src.extraction.fields import get_template, prepare_fields
from src.providers.budget import APICallBudgetError
from src.schemas.extraction_schemas import ExtractionProposal
from src.verification.checks import VerificationError, build_verification_questions


@pytest.fixture
def invoice():
    dt = "invoice_draft"
    messages = [DocumentMessage(id="m1", role="user", text="Тут сервировка. Стакан. Или выставьте на Парус. Сумма не согласована.")]
    raw = {key: {"status": "missing", "value": None, "evidence": []} for key in get_template(dt)["fields"]}
    raw["items"] = {"status": "fillable", "value": [{"description": "Стакан", "quantity": None,
                                                       "unit": None, "unit_price_rub": None}],
                    "evidence": [{"message_id": "m1", "quote": "Стакан"}]}
    raw["amount_rub"]["status"] = "ambiguous"
    raw["amount_rub"]["evidence"] = [{"message_id": "m1", "quote": "Сумма не согласована."}]
    proposal = ExtractionProposal.model_validate({"fields": raw})
    return messages, dt, proposal, prepare_fields(proposal, messages, dt)


class MockDecision:
    name = "mock"

    def __init__(self, *, break_answers=False):
        self.payloads = []
        self.break_answers = break_answers

    async def ainvoke(self, state, questions, response_model):
        qs = questions.model_dump(mode="json")
        self.payloads.append((state.model_dump(mode="json"), qs))
        answers = {}
        for key, q in qs.items():
            if q["type"] == "noul":
                answers[key] = {"noul": .2 if key.startswith("items[0].quantity") else .99}
            else:
                criteria = q["criteria"]
                if "correct" in criteria:
                    winner = "content_error" if key.endswith(".quantity") else "correct"
                else:
                    winner = {"items": "fillable", "amount_rub": "ambiguous"}.get(key, "missing")
                answers[key] = {"probabilities": {k: .8 if k == winner else .2 / (len(criteria) - 1)
                                                   for k in criteria}}
        if self.break_answers:
            answers.pop(next(iter(answers)))
        return response_model.model_validate({"answers": answers})


@pytest.mark.parametrize("method,stages", [
    ("A0", ("joint",)), ("A1", ("verification",)), ("A2", ("status", "value")), ("A3", ("diagnostic",)),
])
def test_shared_roots_and_nested_attributes(method, stages, invoice):
    messages, dt, proposal, prepared = invoice
    mock = MockDecision()
    scores, raw = asyncio.run(evaluate(method, *invoice, mock, nullcontext))
    assert tuple(raw) == stages
    assert set(prepared.model_dump()) <= set(scores)
    assert scores["items[0].quantity"] == pytest.approx(.8)
    if method == "A1":
        original = build_verification_questions(prepared, proposal=proposal, messages=messages,
                                                document_type=dt).model_dump(mode="json")
        assert mock.payloads[0][1] == original
    if method == "A2":
        assert set(raw["status"]["questions"]) == set(prepared.model_dump())
        assert not any(key.startswith("amount_rub") for key in raw["value"]["questions"])
    if method == "A3":
        root = raw["diagnostic"]["questions"]["amount_rub"]
        attr = raw["diagnostic"]["questions"]["items[0].quantity"]
        assert set(root["criteria"]) == {"correct", "status_error", "content_error", "both_errors"}
        assert set(attr["criteria"]) == {"correct", "content_error"}


def test_blind_request_invariant_to_candidate_mutation(invoice):
    messages, dt, proposal, _ = invoice
    altered = proposal.model_copy(deep=True)
    altered.fields["items"].status = "missing"
    altered.fields["items"].evidence = []
    altered.fields["items"].value = None
    other = (messages, dt, altered, prepare_fields(altered, messages, dt))
    a, b = prepared_plan("A2", *invoice), prepared_plan("A2", *other)
    assert a["status"] == b["status"]
    assert a["value"] != b.get("value")
    for question in a["status"][1].values():
        assert "evidence" not in json.loads("{" + question["instructions"].split("{", 1)[1])


@pytest.mark.parametrize("method", ARCHITECTURES)
def test_incomplete_mock_answers_are_never_passes(method, invoice):
    with pytest.raises(VerificationError):
        asyncio.run(evaluate(method, *invoice, MockDecision(break_answers=True), nullcontext))


def test_budget_does_not_send_unaffordable_request(tmp_path):
    async def run():
        b = StudyBudget(tmp_path / "budget.json", {"reported_usd": .29999})
        with pytest.raises(APICallBudgetError):
            await b.admit({"state": {}, "questions": {"a": {}}})
        assert b.pending == 0
    asyncio.run(run())
