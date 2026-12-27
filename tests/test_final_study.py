import asyncio
import json
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace

import httpx2
import pytest

from archive.experiments.final_study_analysis import group_delta
from archive.experiments.final_study_transport import Budget, CURRENT, JournalTransport, receipts
from archive.experiments.run_final_study import definition, execute_round, parser
from archive.scripts.history.run_research import load_inputs
from src.providers.budget import APICallBudgetError
from src.settings import DecisionModelSettings, LLMSettings


def params(n=1, concurrency=4, budget=1):
    return SimpleNamespace(round=n, concurrency=concurrency, luna_concurrency=2, jev_concurrency=2, budget_usd=budget)


def settings():
    return (LLMSettings(_env_file=None, LLM_API_KEY="do-not-store-luna", LLM_MODEL="fake-luna",
                        LLM_BASE_URL="https://luna.invalid/v1", LLM_MAX_RETRIES=0, LLM_RATE_LIMIT_RETRIES=0,
                        LLM_INPUT_PRICE_PER_MILLION=.1, LLM_OUTPUT_PRICE_PER_MILLION=.5),
            DecisionModelSettings(_env_file=None, DECISION_API_KEY="do-not-store-jev", DECISION_MODEL="fake-jev",
                                  DECISION_INPUT_PRICE_PER_MILLION=.052, DECISION_OUTPUT_PRICE_PER_MILLION=0))


@pytest.fixture
def test_case():
    jobs, _, _ = load_inputs(SimpleNamespace(sample="controlled"))
    return next(j for j in jobs if j.variant == "correct")


def mock_delegates(job, sent):
    decision, proposal = job.seed
    async def answer(request):
        task = CURRENT.get()
        body = json.loads(request.content)
        assert not {"case_id", "variant", "target", "gold", "mechanism"} & body.keys()
        sent.append((task["task_id"], task["phase"], body))
        await asyncio.sleep(0)
        if "questions" in body:
            answers = {}
            for q, spec in body["questions"].items():
                if spec["type"] == "noul":
                    answers[q] = {"type": "noul", "noul": .99}
                else:
                    options = list(spec["criteria"])
                    answers[q] = {"type": "choice", "choice": "correct", "confidence": 1.0,
                                  "probabilities": {k: float(k == "correct") for k in options}}
            return httpx2.Response(200, json={"answers": answers, "model": "fake-jev",
                                            "usage": {"input_tokens": 10, "output_tokens": 2}})
        user = json.loads(body["messages"][1]["content"])
        assert "gold" not in user and "variant" not in user
        if task["phase"] == "classification":
            content = {"document_type": decision.document_type, "confidence": 1, "none_reason": None}
        elif "questions" in user:
            content = {"answers": [{"key": q, "noul": .99} for q in user["questions"]]}
        elif task["id"].endswith("-P3"):
            content = {"errors": []}
        else:
            if task["phase"] == "independent_extraction":
                assert set(user) == {"document_type", "template", "messages", "output_schema", "feedback"}
                assert not user["feedback"]
            content = proposal.model_dump(mode="json")
        return httpx2.Response(200, json={"choices": [{"message": {"content": json.dumps(content)},
                                                      "finish_reason": "stop"}],
                                          "usage": {"prompt_tokens": 10, "completion_tokens": 2}})
    return {k: httpx2.MockTransport(answer) for k in ("luna", "jev")}


def test_parallel_rounds_and_reuse(tmp_path, test_case):
    design = definition(parser().parse_args(["--smoke-test"]), None)
    if not design["architectures"]:
        pytest.fail("Default A matrix missing")
    source = {"natural": [replace(test_case, seed=None, variant="natural", target=None, mechanism=None)]}
    sent = []
    left, right, serial = (tmp_path / d for d in ("first", "second", "serial"))
    for d in (left, right, serial):
        d.mkdir()
    def execute(root, n, width):
        return asyncio.run(execute_round(root, params(n, width), settings(), design, source,
                                         mock_delegates(test_case, sent)))
    assert execute(left, 1, 4) == "complete"
    checkpoints = {str(f.relative_to(left)): json.loads(f.read_bytes()) for f in (left/"checkpoints").rglob("*.json")}
    assert len(checkpoints) == 16
    assert all(r["status"] == "complete" for r in checkpoints.values())
    originals = [r["seed_proposal"] for r in checkpoints.values() if r["mode"] == "end-to-end"]
    assert len(originals) == 6 and all(o == originals[0] for o in originals)
    assert sum(phase == "independent_extraction" for _, phase, _ in sent) == 1
    assert all(r["reused_calls"] == 1 for r in checkpoints.values() if r["mode"] == "first-verdict-derived")
    live_jev = [task for task, _, body in sent if "questions" in body]
    assert len(live_jev) == 5 and len(set(live_jev)) == 5
    assert execute(left, 1, 4) == "complete"
    assert len([task for task, _, body in sent if "questions" in body]) == 5
    assert execute(right, 2, 4) == "complete"
    assert sum(p == "classification" for _, p, _ in sent) == 2
    assert len({task for task, _, body in sent if "questions" in body}) == 10
    assert execute(serial, 1, 1) == "complete"
    for name, previous in checkpoints.items():
        current = json.loads((serial/name).read_bytes())
        assert {k: v for k, v in current.items() if not k.endswith("seconds")} == {
            k: v for k, v in previous.items() if not k.endswith("seconds")}
        assert json.loads((left/name).read_bytes()) == previous


def test_atomic_money_guard(tmp_path):
    async def run():
        b = Budget(tmp_path/"usage.json", .03, {"luna": (Decimal(".1"), Decimal(".5"))})
        await b.admit(Decimal(".02"))
        waiting = asyncio.create_task(b.admit(Decimal(".02")))
        await asyncio.sleep(0)
        assert not waiting.done() and b.pending == Decimal(".02")
        await b.settle(Decimal(".02"), {"reserve_usd": ".02", "response": None})
        with pytest.raises(APICallBudgetError):
            await waiting
        assert b.uncertain == Decimal(".02") and not b.pending
    asyncio.run(run())


def test_successful_receipt_replayed_after_crash_before_task_checkpoint(tmp_path):
    prices = {"luna": (Decimal(".1"), Decimal(".5"))}
    called = []
    def answer(request):
        called.append(request)
        return httpx2.Response(200, json={"usage": {"prompt_tokens": 100, "completion_tokens": 50}})
    async def run():
        for i in range(2):
            b = Budget(tmp_path/"usage.json", .1, prices, receipts(tmp_path))
            transport = JournalTransport("luna", httpx2.MockTransport(answer), b, 1)
            token = CURRENT.set({"id": "r001-X-P2", "phase": "independent_extraction",
                                 "ordinal": 0, "directory": tmp_path, "reused_calls": 0, "provider_wait_seconds": 0.})
            async with httpx2.AsyncClient(transport=transport) as client:
                try:
                    r = await client.post("https://luna.invalid/v1/chat/completions", json={"max_tokens": 100})
                    assert r.status_code == 200 and b.confirmed == Decimal(".000035")
                finally:
                    CURRENT.reset(token)
    asyncio.run(run())
    assert len(called) == len(receipts(tmp_path)) == 1


def test_clustered_delta_preserves_fractional_round_means():
    d = group_delta({"a": 0.5, "b": 1.0}, {"a": 1.0, "b": 1.0}, {"contrast": {"a": "a", "b": "b"}}, 10)
    assert d["clusters"] == 1 and d["delta"] == .25


def test_registration_rejects_policy_change():
    previous = definition(parser().parse_args(["--dry-run"]), None)
    with pytest.raises(ValueError, match="Frozen study option"):
        definition(parser().parse_args(["--dry-run", "--luna-first-verdict", "independent"]), previous)


def test_budget_stop_resume_and_independent_luna(tmp_path, test_case):
    design = definition(parser().parse_args(["--smoke-test", "--luna-first-verdict", "independent",
                                            "--methods", "P2", "P5", "--no-architectures"]), None)
    cohort = {"controlled": [test_case]}
    sent = []
    first = asyncio.run(execute_round(tmp_path, params(budget=.0001), settings(), design, cohort,
                                      mock_delegates(test_case, sent)))
    assert first == "budget_stop" and not sent
    last = asyncio.run(execute_round(tmp_path, params(), settings(), design, cohort,
                                     mock_delegates(test_case, sent)))
    assert last == "complete"
    assert sum(phase == "independent_extraction" for _, phase, _ in sent) == 2
    assert len({task for task, _, body in sent if "questions" in body}) == 2


def test_receipt_recovery_attempt_is_unknown_cost_and_reuses_response(tmp_path):
    prices = {"luna": (Decimal(".1"), Decimal(".5"))}
    called = []
    async def answer(request):
        called.append(request)
        if len(called) == 1:
            raise httpx2.ReadTimeout("mock", request=request)
        return httpx2.Response(200, json={"usage": {"prompt_tokens": 10, "completion_tokens": 2}})
    async def run():
        b = Budget(tmp_path/"usage.json", .01, prices)
        transport = JournalTransport("luna", httpx2.MockTransport(answer), b, 1)
        async with httpx2.AsyncClient(transport=transport) as client:
            for _ in range(2):
                token = CURRENT.set({"id": "r001-X-P2", "phase": "classification", "ordinal": 0,
                                     "directory": tmp_path, "reused_calls": 0, "provider_wait_seconds": 0.})
                try:
                    assert (await client.post("https://luna.invalid/v1/chat/completions",
                                              json={"max_tokens": 100})).status_code == 200
                finally:
                    CURRENT.reset(token)
        assert b.uncertain > 0 and b.confirmed == Decimal(".000002")
    asyncio.run(run())
    assert len(called) == 2 and receipts(tmp_path)[0]["response"] is None


def test_offline_round_reports_and_aggregate(tmp_path, test_case, monkeypatch):
    from archive.experiments import final_study_analysis as analysis
    from archive.experiments import run_final_study as runner
    from src.research.journal import write_json

    card = next(row for row in load_inputs(SimpleNamespace(sample="controlled"))[1]
                if row["case_id"] == test_case.case.case_id)
    labels = tmp_path / "labels.jsonl"
    labels.write_text(json.dumps(card) + "\n")
    monkeypatch.setitem(analysis.FILES, "labels", labels)
    monkeypatch.setitem(analysis.SIZE, "natural", 1)
    monkeypatch.setattr(runner, "contrasts", lambda: {})
    design = definition(parser().parse_args(["--dry-run"]), None)
    study = {**design, "slices": ["natural"], "llm": runner.record_settings(settings()[0]),
             "decision": runner.record_settings(settings()[1])}
    write_json(tmp_path/"protocol.json", study)
    source = {"natural": [replace(test_case, seed=None, variant="natural", target=None, mechanism=None)]}
    for n in (1, 2):
        root = tmp_path/f"round_{n:02}"
        root.mkdir()
        write_json(root/"config.json", {"round": n, "study": study})
        assert asyncio.run(execute_round(root, params(n), settings(), design, source,
                                         mock_delegates(test_case, []))) == "complete"
        assert analysis.score_round(root, study, None) == 0
        report = json.loads((root/"report.json").read_bytes())
        assert report["slices"]["natural"]["jev_stability"]["compatible_candidates"] == 1
        assert report["slices"]["natural"]["first-verdict"]["verdict_sources"]["P4"] == "end-to-end-replay"
        assert analysis.aggregate(tmp_path) == 0
        summary = json.loads((tmp_path/"aggregate/report.json").read_bytes())["summary"]
        assert summary["natural/all/P5/document_accuracy"]["sample_sd"] == (None if n == 1 else 0)
    report = json.loads((root/"report.json").read_bytes())
    report["study"]["methods"] = ["P0"]
    write_json(root/"report.json", report)
    with pytest.raises(ValueError, match="Incompatible round"):
        analysis.aggregate(tmp_path)


@pytest.mark.parametrize("backend", ["luna", "jev"])
def test_provider_stop_preserves_unfinished_task_and_resumes_once(tmp_path, test_case, backend):
    design = definition(parser().parse_args(["--smoke-test", "--methods", "P5", "--no-architectures"]), None)
    if backend == "luna":
        cohort = {"natural": [replace(test_case, seed=None, variant="natural", target=None, mechanism=None)]}
    else:
        cohort = {"controlled": [test_case]}
    sent = []
    bad = mock_delegates(test_case, sent)
    bad[backend] = httpx2.MockTransport(lambda request: httpx2.Response(401, json={"error": "mock"}))
    assert asyncio.run(execute_round(tmp_path, params(), settings(), design, cohort, bad)) == "provider_stop"
    declined = [r for r in receipts(tmp_path / "traces") if r["response"]["status_code"] == 401]
    assert declined and all(r["attempt"] == 1 for r in declined)
    assert not list((tmp_path / "checkpoints").rglob("*.json"))
    assert asyncio.run(execute_round(tmp_path, params(), settings(), design, cohort,
                                     mock_delegates(test_case, sent))) == "complete"
    active = receipts(tmp_path / "traces")
    for first in declined:
        recovered = [r for r in active if r["task_id"] == first["task_id"] and r["ordinal"] == first["ordinal"]]
        assert [r["response"]["status_code"] for r in recovered] == [401, 200]


def test_controlled_first_verdict_denominators_include_unscored_fields():
    from archive.experiments.final_study_analysis import controlled_denominators, verify_matrix
    metrics = {"roots": {"tp": 1, "fp": 0, "fn": 0, "tn": 1},
               "targets": {"tp": 1, "fp": 0, "fn": 0, "tn": 0},
               "mechanisms": {}, "final_pair_correct_all_planned": 0}
    labels = {"V001": {"fields": {"a": {}, "b": {}}}}
    rows = [{"case_id": "V001", "method": "A1", "mechanism": "fixture", "variant": variant}
            for variant in ("correct", "wrong")]
    controlled_denominators(metrics, rows, labels, detection_only=True)
    assert metrics["root_coverage"] == {"scored": 2, "planned": 4}
    assert metrics["target_coverage"] == {"scored": 1, "planned": 2}
    assert metrics["mechanisms"]["fixture"]["planned_pairs"] == 1
    assert "final_pair_correct_all_planned" not in metrics
    with pytest.raises(ValueError, match="checkpoint matrix"):
        verify_matrix([rows[0], rows[0]], ["A1"], {("V001", "wrong"), ("V001", "correct")})


def test_dev_smoke_uses_only_explicit_dev_cases():
    from archive.experiments.run_final_study_dev_smoke import DESIGN, IDS, dev_jobs
    assert len(IDS) == 4 and len(DESIGN["methods"]) == 6 and len(DESIGN["architectures"]) == 3
    assert all(j.case.split == "dev" and j.seed is None for j in dev_jobs())
