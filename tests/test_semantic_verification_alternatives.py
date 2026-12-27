import asyncio
import json
from contextlib import contextmanager, nullcontext

import pytest

from archive.scripts.history.semantic_verification_alternatives import METHODS, build_request, estimate, evaluate
from src.verification.architectures import prepared_plan
from src.verification.checks import VerificationError
from test_decision_architectures import invoice  # noqa: F401


class MockDecision:
    def __init__(self, answer_for):
        self.answer_for = answer_for
        self.calls = []

    async def ainvoke(self, state, questions, response_model):
        args = state.model_dump(mode="json"), questions.model_dump(mode="json")
        self.calls.append(args)
        return response_model.model_validate({"answers": self.answer_for(args[1])})


def test_requests_share_candidate_context_but_have_different_semantic_axes(invoice):
    b1_state, b1 = build_request("B1", *invoice)
    b2_state, b2 = build_request("B2", *invoice)
    _, original = prepared_plan("A1", *invoice)["baseline"]
    paths = {key.split("::", 1)[0] for key in original}

    assert b1_state["messages"] == b2_state["messages"]
    assert set(b1) == paths
    assert set(b2) == {f"{path}::{kind}" for path in paths for kind in ("soundness", "completeness")}
    for path in paths:
        context = json.loads("{" + b1[path]["instructions"].split("{", 1)[1])
        assert set(b1[path]["criteria"]) == {"entailment", "contradiction", "insufficient_evidence"}
        for direction in ("soundness", "completeness"):
            source = b2[f"{path}::{direction}"]["instructions"]
            assert source["field"] == context["field"]
            assert source["rules"] == context["rules"]
            assert not {"format_check", "valid_source_candidates", "unaccounted_user_numbers",
                        "python_requisite_facts"} & source["field"].keys()

    ambiguous = b2["amount_rub::soundness"]["instructions"]["field"]
    assert ambiguous["status"] == "ambiguous" and ambiguous["value"] is None
    attribute = b2["items[0].quantity::completeness"]["instructions"]["field"]
    assert "status" not in attribute and attribute["parent_status"] == "fillable"
    assert attribute["value"] is None
    assert "missing assertions" in b2["items::soundness"]["instructions"]["question"]
    assert "even when a value or collection is already" in b2["items::completeness"]["instructions"]["question"]


def test_b1_preserves_contradiction_and_insufficient_evidence_separately(invoice):
    distributions = {
        "subject": {"entailment": .1, "contradiction": .8, "insufficient_evidence": .1},
        "recipient_name": {"entailment": .1, "contradiction": .1, "insufficient_evidence": .8},
    }

    def answers(questions):
        fallback = {"entailment": .9, "contradiction": .05, "insufficient_evidence": .05}
        return {key: {"probabilities": distributions.get(key, fallback)} for key in questions}

    mock = MockDecision(answers)
    scores, trace = asyncio.run(evaluate("B1", *invoice, mock, nullcontext))
    assert len(mock.calls) == 1
    assert scores["subject"] == scores["recipient_name"] == .9
    for key, distribution in distributions.items():
        assert trace["B1"]["answers"][key]["probabilities"] == distribution
    assert scores["amount_rub"] == .1


def test_b2_both_directions_affect_score_in_one_batch(invoice):
    scored = {"items::completeness": .15, "subject::soundness": .2,
              "items[0].quantity::completeness": .05}
    mock = MockDecision(lambda questions: {key: {"noul": scored.get(key, .95)} for key in questions})
    phases = []

    @contextmanager
    def phase(name):
        phases.append(name)
        yield

    scores, raw = asyncio.run(evaluate("B2", *invoice, mock, phase))
    assert len(mock.calls) == 1 and phases == ["B2"]
    assert scores["items"] == .85
    assert scores["subject"] == .8
    assert scores["items[0].quantity"] == .95
    assert scores["amount_rub"] == .05
    assert raw["B2"]["answers"]["items::soundness"]["noul"] == .95


@pytest.mark.parametrize("method", METHODS)
def test_incomplete_judgments_are_rejected(method, invoice):
    with pytest.raises(VerificationError):
        asyncio.run(evaluate(method, *invoice, MockDecision(lambda _: {}), nullcontext))


def test_dev_preflight_exact_request_volume():
    estimates = estimate()
    assert sum(estimates[k]["B1"]["requests"] for k in estimates) == 76
    for by_method in estimates.values():
        assert by_method["B2"]["requests"] == by_method["B1"]["requests"]
        assert by_method["B2"]["questions"] == 2 * by_method["B1"]["questions"]
