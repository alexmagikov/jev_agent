import asyncio
import json
from decimal import Decimal

import pytest

from archive.scripts.history.analyze_live_verifier_comparison import classify_request, diagnostics
from archive.scripts.history.resume_live_verifier_comparison import RecoveryBudget, decode_luna_answers
from src.providers.budget import APICallBudgetError
from src.verification.checks import VerificationError


def test_response_aliases_preserve_numbers_and_probabilities():
    q = {"a": {"type": "choice", "criteria": {"keep": "k", "unknown": "u"}},
         "b": {"type": "noul"}}
    payload = {"answers": [
        {"question_id": "a", "values": {"keep": .12, "unknown": .88}},
        {"id": "b", "values": [{"option": "noul", "probability": .21}]},
    ]}
    assert decode_luna_answers(json.dumps(payload), q) == {
        "a": {"probabilities": {"keep": .12, "unknown": .88}}, "b": {"noul": .21}}
    payload["answers"][0]["values"].pop("unknown")
    with pytest.raises(VerificationError):
        decode_luna_answers(json.dumps(payload), q)


def test_duplicate_labels_cannot_be_recovered():
    q = {"a": {"type": "choice", "criteria": {"keep": "k", "unknown": "u"}}}
    with pytest.raises(ValueError, match="Duplicate"):
        decode_luna_answers('{"a":{"values":{"keep":0.2,"keep":0.6,"unknown":0.4}}}', q)


def test_phase_classification_uses_the_wire_shape():
    q = {"state": {}, "questions": {"amount_rub::total_consistent": {}}}
    assert classify_request({"request_body": json.dumps(q)}) == "calc"
    q["questions"] = {"line0.component": {}, "term1.authorized": {}}
    wrapped = {"messages": [{"role": "system", "content": "fixed"},
                            {"role": "user", "content": json.dumps(q)}]}
    assert classify_request({"request_body": json.dumps(wrapped)}) == "lines"


def test_recovery_budget_retains_previous_unanswered_reserve(tmp_path):
    async def check():
        budget = RecoveryBudget(tmp_path / "budget.json",
                                {"luna": (Decimal(".0000001"), Decimal(".0000005"))},
                                {"reported_usd": .7, "reserved_or_unknown_usd": .28})
        reserved = await budget.wait_reserve("luna", {"max_completion_tokens": 20480}, 400)
        budget.unavailable(reserved)
        with pytest.raises(APICallBudgetError):
            await budget.wait_reserve("luna", {"max_completion_tokens": 20480}, 400)
        assert budget.reported + budget.uncertain < 1

    asyncio.run(check())


def test_report_at_fixed_thresholds_never_produces_a_sweep():
    gold = {"X": {"case_id": "X", "document_type": "transfer_draft",
                  "fields": {"amount_rub": {"status": "fillable", "value": 112}}}}
    trial = {"case_id": "X", "target": "amount_rub", "variant": "wrong", "mechanism": "stale",
             "prediction": None, "verdicts": [{"scores": {"amount_rub": .79}}]}
    a = diagnostics("controlled", [trial], gold, [], .8)
    b = diagnostics("controlled", [trial], gold, [], .78)
    assert a["roots"]["fn"] == b["roots"]["tp"] == 1
    assert "dev_threshold_sweep" not in a["roots"] and "dev_selected_threshold" not in b["roots"]
