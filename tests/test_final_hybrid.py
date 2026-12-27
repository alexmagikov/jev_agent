import asyncio
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from archive.experiments import run_final_verifier
from archive.scripts.history.jev_contrastive_study import reassign_adjustment
from archive.scripts.history.jev_improvement_study import expression_tree
from archive.scripts.history.jev_scope_study import CALC_KEY, component_ledger
from archive.scripts.history.run_research import load_inputs as load_research_inputs, parser
from archive.scripts.history.t_decision_experiment import ROOT, load_inputs
from src.cases.document_type import DocumentMessage
from src.extraction.fields import ExtractionProposal, prepare_fields
from src.verification.hybrid import (HybridVerifier, JevTypedClient, LunaTypedClient, TypedEnvelope,
                                 checked_answers, specialist_requests)
from src.pipeline import DocumentTypeDecision
from src.research.methods import run_trial
from src.schemas.document_schemas import InvoiceFields
from src.verification.checks import VerificationError


def invoice(expression, *, missing=False):
    message = DocumentMessage(id="m1", role="user", text=(
        "Счёт за датчики, 4 шт по 800 ₽, монтаж всей партии 500 ₽. "
        "Скидка 12% только на датчики. Монтаж без скидки. Без НДС."))
    evidence = [{"message_id": message.id, "quote": message.text}]
    fields = {k: {"status": "missing", "value": None, "evidence": []} for k in InvoiceFields.model_fields}
    fields["items"] = {"status": "fillable", "value": [
        {"description": "датчик", "quantity": 4, "unit": "шт.", "unit_price_rub": 800},
        {"description": "монтаж всей партии", "quantity": None, "unit": None, "unit_price_rub": None},
    ], "evidence": evidence}
    names = (("n", "4"), ("p", "800"), ("fee", "500"), ("discount", "12"))
    if not missing:
        fields["amount_rub"] = {"status": "fillable", "value": None, "evidence": evidence, "calculation": {
            "expression": expression, "operands": [{"name": k, "source": {"message_id": "m1", "quote": v}}
                                                   for k, v in names if k in expression]},
        }
    proposal = ExtractionProposal.model_validate({"fields": fields})
    return [message], proposal, prepare_fields(proposal, [message], "invoice_draft")


def fixture_answers(state, questions):
    answers = {}
    for key, q in questions.items():
        if q["type"] == "choice":
            if key == "comparison":
                picked = "keep"
            else:
                index = int(key[4:key.index(".")])
                picked = f"term{index}"
            answers[key] = {"probabilities": {name: float(name == picked) for name in q["criteria"]}}
        else:
            p = .05 if key.startswith("line1.") and key.endswith(".eligible") else .98
            answers[key] = {"noul": p}
    return answers


class Baseline:
    name = "mock"

    def __init__(self):
        self.payloads = []

    async def ainvoke(self, state, questions, response_model):
        s, q = state.model_dump(mode="json"), questions.model_dump(mode="json")
        self.payloads.append((s, q))
        if response_model is TypedEnvelope:
            return response_model.model_validate({"answers": fixture_answers(s, q)})
        return response_model.model_validate({"answers": {key: {"noul": .98} for key in q}})


class MockLuna:
    def __init__(self):
        self.payloads = []

    async def complete_json(self, system, user, model, schema, schema_name):
        self.payloads.append((user["state"], user["questions"]))
        assert schema_name == "hybrid_typed_verification"
        assert set(schema["$defs"]["_TypedRow"]["properties"]["key"]["enum"]) == user["questions"].keys()
        replies = fixture_answers(user["state"], user["questions"])
        return model.model_validate({"answers": [
            {"key": key, "values": [{"label": label, "probability": p}
                                    for label, p in answer.get("probabilities", answer).items()]}
            for key, answer in replies.items()
        ]})


@pytest.mark.parametrize(("formula", "flag"), [
    ("(n * p + fee) * (100 - discount) / 100", True),
    ("n * p * (100 - discount) / 100 + fee", False),
])
def test_synthetic_flat_charge_with_both_backends(formula, flag):
    messages, proposal, prepared = invoice(formula)
    jev, baseline, luna = Baseline(), Baseline(), MockLuna()
    run = lambda client: asyncio.run(client.evaluate(messages, "invoice_draft", proposal, prepared, .8))
    native = run(HybridVerifier(jev, JevTypedClient(jev)))
    emulated = run(HybridVerifier(baseline, LunaTypedClient(luna)))
    assert jev.payloads == baseline.payloads + luna.payloads
    assert native.scores == emulated.scores
    assert bool(native.remarks) is flag
    assert {r.path for r in native.remarks} == ({"amount_rub"} if flag else set())
    assert len(jev.payloads) == 4


def test_synthetic_missing_total_and_unavailable_scope_never_invent_candidates():
    messages, proposal, prepared = invoice(None, missing=True)
    jt = Baseline()
    result = asyncio.run(HybridVerifier(jt, JevTypedClient(jt)).evaluate(
        messages, "invoice_draft", proposal, prepared, .78))
    assert list(result.raw["specialists"]) == ["choice"]
    assert jt.payloads[-1][0]["candidate"]["amount"]["value"] is None
    assert not result.remarks
    sources = [{"name": "tax", "source": {"message_id": "m1", "quote": "18"}}]
    supported = expression_tree("(goods + delivery) * (100 + tax) / 100")
    ops, terms = component_ledger(supported, sources)
    assert ops["op0"]["direction"] == "increase"
    assert all(t["applied_percent_operations"] == ["op0"] for t in terms.values())
    assert len(reassign_adjustment(supported)) == 2
    unsupported = expression_tree("(goods + delivery) * (1 + tax / 100)")
    assert component_ledger(unsupported, sources)[0] == {}


@pytest.mark.parametrize("answers", [{}, {"x": {"noul": "0.5"}}, {"x": {"noul": float("nan")}},
                                     {"x": {"noul": 1.1}}, {"x": {"noul": False}}])
def test_incomplete_or_invalid_replies_are_not_passes(answers):
    with pytest.raises(VerificationError):
        checked_answers({"x": {"type": "noul"}}, answers)


def test_current_hybrid_requests_match_entire_archived_dev_series():
    jobs, *_ = load_inputs(ROOT)
    datasets = [load_research_inputs(parser().parse_args(["--sample", arm]))[0]
                for arm in ("controlled", "natural")]
    seeds = {(job.case.case_id, job.variant): job for dataset in datasets for job in dataset}
    directory = ROOT / "experiments/jev-contrastive-scope-r1"
    if not directory.is_dir():
        pytest.skip("Local research archive is absent")
    generated = {}
    for i, job in enumerate(jobs):
        seed = seeds[job["case_id"], job.get("variant", "natural")]
        case = seed.case
        decision, proposal = seed.seed
        fields = prepare_fields(proposal, case.messages, decision.document_type)
        generated[i] = specialist_requests(case.messages, decision.document_type, proposal, fields, job)
    counts = {}
    for stage in ("choice", "calc", "lines"):
        raw = {int(p.stem): json.loads(p.read_text()) for p in (directory / f"initial-trace-{stage}").glob("[0-9]*.json")}
        assert raw.keys() == {i for i in generated if stage in generated[i]}
        for i, record in raw.items():
            state, qs = generated[i][stage]
            assert record["request"] == {"state": state, "questions": qs}
        counts[stage] = len(raw)
    assert counts == {"choice": 56, "calc": 21, "lines": 12}


def test_final_describe_does_not_open_any_test_files(monkeypatch, capsys):
    import sys

    def unexpected(*args):
        pytest.fail("Test inputs must stay sealed in --describe mode")

    monkeypatch.setattr(run_final_verifier, "load_job_inputs", unexpected)
    monkeypatch.setattr(sys, "argv", ["final", "--describe"])
    assert run_final_verifier.main() == 0
    assert json.loads(capsys.readouterr().out)["thresholds"] == {"primary": .8, "dev_secondary": .78}


def test_synthetic_calc_flags_incompatible_direct_amount():
    messages, proposal, _ = invoice(None, missing=True)
    raw = proposal.model_dump()
    raw["fields"]["amount_rub"] = {"status": "fillable", "value": 500,
                                   "evidence": [{"message_id": "m1", "quote": "500 ₽"}]}
    proposal = ExtractionProposal.model_validate(raw)
    fields = prepare_fields(proposal, messages, "invoice_draft")

    class CalcMock:
        async def evaluate(self, state, questions):
            if CALC_KEY in questions:
                claim = questions[CALC_KEY]["instructions"]["field"]
                facts = claim["python_line_facts"]
                assert claim["value"] == 500
                assert facts["quantity_times_unit_price_by_line"] == ["3200.00", None]
                assert facts["sum_if_all_candidate_lines_priced"] is None
                return {CALC_KEY: {"noul": .2}}
            return fixture_answers(state, questions)

    result = asyncio.run(HybridVerifier(Baseline(), CalcMock()).evaluate(messages, "invoice_draft", proposal, fields, .8))
    assert {r.path for r in result.remarks} == {"amount_rub"}
    assert result.scores["amount_rub"] == .8


def test_synthetic_transfer_only_uses_unchanged_c_split():
    from src.schemas.document_schemas import TransferFields
    messages = [DocumentMessage(id="m1", role="user", text="Нужен перевод на 1700 ₽.")]
    fields = {k: {"status": "missing", "value": None, "evidence": []} for k in TransferFields.model_fields}
    proposal = ExtractionProposal.model_validate({"fields": fields})
    checked = prepare_fields(proposal, messages, "transfer_draft")
    mock = Baseline()
    result = asyncio.run(HybridVerifier(mock, JevTypedClient(mock)).evaluate(
        messages, "transfer_draft", proposal, checked, .8))
    assert len(mock.payloads) == 1
    assert result.raw["specialists"] == {}


def test_clean_coverage_does_not_count_absent_verdict_as_passed():
    config = {"methods": ["HJ"], "repeats": 1, "threshold": .80}
    row = {"method": "HJ", "repeat": 1, "verdicts": [{"scores": {"amount_rub": .79}}]}
    results = run_final_verifier.clean_report([row, {**row, "verdicts": []}], config, 2)
    assert results["HJ"]["1"] == {"planned": 2, "scored": 1, "scored_without_remarks": 1,
                                  "false_positive_documents": 0}


def test_synthetic_end_to_end_repairs_amount_and_rechecks_in_hybrid():
    messages, wrong, _ = invoice("(n * p + fee) * (100 - discount) / 100")
    _, correct, _ = invoice("n * p * (100 - discount) / 100 + fee")
    case = SimpleNamespace(case_id="synthetic", messages=messages)
    seed = (DocumentTypeDecision(document_type="invoice_draft", confidence=1), wrong)
    mock = Baseline()

    class Repair:
        async def extract(self, *args, **kwargs):
            assert kwargs["repair_paths"] == ["amount_rub"]
            assert kwargs["repair_fields"] == ["amount_rub"]
            return correct

    result = asyncio.run(run_trial("HJ", "end-to-end", case, seed, Repair(),
                                   HybridVerifier(mock, JevTypedClient(mock)), nullcontext))
    assert len(result.verdicts) == 2
    assert result.initial["fields"]["amount_rub"]["value"] == 3256
    assert result.prediction["fields"]["amount_rub"]["value"] == 3316
    assert result.prediction["validation"]["status"] == "passed"
