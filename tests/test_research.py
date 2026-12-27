import asyncio
import json
from dataclasses import asdict
from types import SimpleNamespace

import httpx2
import pytest
from typesafe_sdk import AsyncTypeSafeClient

from scripts.shared.audit_jev import AuditDecisionModel
from archive.scripts.history.run_research import load_inputs, locked_run, parser, request_ceiling
from src.providers.jev import decision_sdk_options
from src.verification.llm import LLMDecisionClient
from src.providers.budget import APICallBudgetError
from src.research.journal import ResearchExtractor, ResearchJournal
from src.research.methods import run_trial
from src.research.scoring import build_reports, calibration, paired_statistics, probability_metrics, quality_report
from src.settings import DecisionModelSettings, LLMSettings


@pytest.fixture(scope="module")
def prepared():
    args = parser().parse_args(["--sample", "controlled"])
    jobs, labels, _ = load_inputs(args)
    first = next(j for j in jobs if j.variant == "wrong" and "[" not in j.target)
    correct = next(j for j in jobs if j.case.case_id == first.case.case_id and j.variant == "correct")
    gold = next(label for label in labels if label["case_id"] == first.case.case_id)
    return first, correct, gold


def settings():
    return LLMSettings(_env_file=None, LLM_API_KEY="mock-auth", LLM_MODEL="fake-luna",
                       LLM_BASE_URL="https://llm.example/v1", LLM_PROMPT_LANGUAGE="ru", LLM_MAX_RETRIES=0,
                       LLM_RATE_LIMIT_RETRIES=0, LLM_RESPONSE_FORMAT="json_object")


def llm_response(value):
    return httpx2.Response(200, json={"choices": [{"message": {"content": json.dumps(value, ensure_ascii=False)},
                                                 "finish_reason": "stop"}],
                                      "usage": {"prompt_tokens": 10, "completion_tokens": 2}})


def respond_for(first, correct, requests, sentinels):
    clean = correct.seed[1].model_dump(mode="json")
    def respond(request):
        payload = json.loads(request.content)
        assert not any(key in request.content.decode() for key in sentinels)
        requests.append(payload)
        if "questions" in payload:  # TypeSafe SDK wire payload
            assert request.headers.get("Authorization")
            return httpx2.Response(200, json={
                "answers": {q: {"type": "noul", "noul": .01 if len(requests) == 1 and
                                q.split("::")[0] == first.target else .99} for q in payload["questions"]},
                "model": "fake-jev", "usage": {"input_tokens": 10, "output_tokens": 2},
            })
        system = payload["messages"][0]["content"]
        user = json.loads(payload["messages"][1]["content"])
        if "questions" in user:
            return llm_response({"answers": [
                {"key": q, "noul": .01 if len(requests) == 1 and q.split("::")[0] == first.target else .99}
                for q in user["questions"]]})
        if "judge_schema" in user:
            return llm_response({"errors": [{"path": first.target, "reason": "Проверь статус."}]
                                 if len(requests) == 1 else []})
        if "second_proposal" in user:
            assert user["repair_paths"] == [first.target]
            assert user["previous_proposal"] != user["second_proposal"]
        elif "previous_draft" not in user and "previous_proposal" not in user:
            assert set(user) == {"document_type", "template", "messages", "output_schema", "feedback"}
            assert not user["feedback"]
        assert system.strip()
        return llm_response(clean)
    return respond


@pytest.mark.parametrize(("method", "expected"), [
    ("P0", []), ("P1", ["self_refinement"]), ("P2", ["independent_extraction", "disagreement_resolution"]),
    ("P3", ["verification", "targeted_repair", "verification"]),
    ("P4", ["verification", "targeted_repair", "verification"]),
    ("P5", ["verification", "targeted_repair", "verification"]),
])
def test_methods_same_seed_contract_and_wire_trace(tmp_path, prepared, method, expected):
    first, correct, gold = prepared
    requests = []
    journal = ResearchJournal(tmp_path, maximum=3, independent_maximum=1)
    journal.trial = f"r001-{first.case.case_id}-wrong-{method}"
    sentinels = ("gold_do_not_send", "mock-auth", '"variant":', '"mechanism":', '"case_id":')
    transport = httpx2.MockTransport(respond_for(first, correct, requests, sentinels))
    async def execute():
        async with httpx2.AsyncClient(transport=transport, event_hooks=journal.hooks) as http:
            llm = ResearchExtractor(settings(), journal, client=http)
            jev = DecisionModelSettings(_env_file=None, DECISION_API_KEY="mock-jev", DECISION_MODEL="fake-jev")
            async with AsyncTypeSafeClient(**decision_sdk_options(jev, max_retries=0), http_client=http) as sdk:
                verifier = AuditDecisionModel(sdk) if method == "P5" else LLMDecisionClient(llm)
                return await run_trial(method, "end-to-end", first.case, first.seed, llm, verifier, journal.phase)
    trial = asyncio.run(execute())
    rows = list(journal.requests())
    assert [r["phase"] for r in rows] == expected
    assert [json.loads(r["request_body"]) for r in rows] == requests
    assert all(r["response"]["status_code"] == 200 and r["response"]["body"] for r in rows)
    assert "mock-auth" not in json.dumps(rows)
    assert trial.initial["fields"][first.target]["value"] != trial.prediction["fields"][first.target]["value"] or (
        trial.initial["fields"][first.target]["status"] != trial.prediction["fields"][first.target]["status"]) or method == "P0"
    assert (trial.prediction["fields"][first.target]["status"], trial.prediction["fields"][first.target]["value"]) == (
        (gold["fields"][first.target]["status"], gold["fields"][first.target]["value"]) if method != "P0" else
        (trial.initial["fields"][first.target]["status"], trial.initial["fields"][first.target]["value"]))


def test_first_verdict_does_not_apply_self_repair_and_can_score(tmp_path, prepared):
    first, correct, gold = prepared
    journal = ResearchJournal(tmp_path, maximum=1, independent_maximum=0)
    journal.trial = "r001-X-wrong-P1"
    transport = httpx2.MockTransport(respond_for(first, correct, [], ("gold_do_not_send",)))
    async def execute():
        async with httpx2.AsyncClient(transport=transport, event_hooks=journal.hooks) as http:
            llm = ResearchExtractor(settings(), journal, client=http)
            return await run_trial("P1", "first-verdict", first.case, first.seed, llm, None, journal.phase)
    trial = asyncio.run(execute())
    assert trial.prediction["validation"]["status"] == "needs_review"
    assert trial.initial["fields"][first.target]["value"] == trial.prediction["fields"][first.target]["value"]
    rows = [{**asdict(trial), "method": "P1", "repeat": 1, "case_id": gold["case_id"],
             "variant": "wrong", "target": first.target, "mechanism": first.mechanism, "elapsed_seconds": .2}]
    config = {"methods": ["P1"], "repeats": 1, "sample": "controlled", "threshold": .8,
              "llm": {"api_protocol": "openai", "input_price_per_million": 1, "output_price_per_million": 2}}
    result = build_reports(rows, [gold], list(journal.requests()), config, [])["runs"]["P1"]["1"]
    assert result["detection"]["targets"]["tp"] == 1
    assert result["detection"]["pair_success"] is None
    assert result["detection"]["pair_success_all_planned"] == 0
    assert result["detection"]["final_pair_correct_all_planned"] == 0
    assert result["quality"]["wrong"]["metrics"]["total_cases"] == 1
    assert result["usage"]["by_phase"]["self_refinement"]["known_input_tokens"] == 10
    assert result["usage"]["usd_from_reported_usage"] == 14 / 1e6


def test_budget_resume_reserves_even_failed_attempt(tmp_path):
    directory = tmp_path / "run"
    reached = []
    def fail(request):
        reached.append(request)
        raise httpx2.ConnectError("mock offline")
    async def call(journal, phase):
        journal.trial = "r001-A-natural-P2"
        with journal.phase(phase):
            async with httpx2.AsyncClient(transport=httpx2.MockTransport(fail), event_hooks=journal.hooks) as http:
                await http.post("https://mock.example", json={"messages": []})
    config = {"contract": "3.1"}
    with locked_run(directory, config, False):
        journal = ResearchJournal(directory, maximum=1, independent_maximum=1)
        with pytest.raises(httpx2.ConnectError):
            asyncio.run(call(journal, "independent_extraction"))
    with locked_run(directory, config, True):
        journal = ResearchJournal(directory, maximum=1, independent_maximum=1)
        assert journal.used == journal.independent == 1
        assert list(journal.requests())[0]["response"] is None
        with pytest.raises(APICallBudgetError):
            asyncio.run(call(journal, "verification"))
        assert len(reached) == 1
    with pytest.raises(ValueError, match="config differs"), locked_run(directory, {"contract": "wrong"}, True):
        pass


def test_statistics_cluster_repeated_dialogue_and_keep_missing_in_denominator():
    a = {1: {"a": False, "b": True, "c": None}, 2: {"a": True, "b": True}}
    b = {1: {"a": True, "b": False, "c": True}, 2: {"a": True, "b": False}}
    result = paired_statistics(a, b, bootstrap=200)
    assert result["cluster_count"] == 2
    assert result["difference_b_minus_a"] == -.25
    assert result["by_repeat"]["1"]["mcnemar_exact_two_sided"] == 1
    assert result["by_repeat"]["1"]["unknown_or_unpaired"] == 1
    label = {"case_id": "a", "document_type": "none", "fields": {}}
    report = quality_report({"a": label}, {}, [])
    assert report["metrics"]["exact_document_accuracy"] == 0
    assert report["acceptance"]["semantic"]["coverage"] == 0
    assert report["acceptance"]["semantic"]["missing_or_failed_predictions"] == 1


def test_detection_metrics_and_calibration():
    points = [(1., True), (.7, True), (.4, False), (.0, False)]
    result = probability_metrics(points, .8, True)
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (1, 0, 1, 2)
    assert result["roc_auc"] == result["average_precision"] == 1
    assert result["dev_selected_threshold"] == .7
    assert result["calibration"]["brier"] == pytest.approx((.3**2 + .4**2) / 4)
    assert result["calibration"]["ece"] == pytest.approx(.7 / 4)
    assert calibration([])["brier"] is None


def test_planned_ceiling(prepared):
    first, correct, _ = prepared
    args = SimpleNamespace(methods=["P0", "P1", "P2", "P3", "P4", "P5"], fresh=False, scope="end-to-end",
                           attempts=2, repeats=3)
    assert request_ceiling(args, [first, correct]) == 72


def test_execute_skips_finished_trial_after_transport_failure(tmp_path, prepared, monkeypatch):
    from dataclasses import replace
    from archive.scripts.history.run_research import execute
    from src.research.journal import read_json

    first, correct, gold = prepared
    jobs = [replace(first, variant="natural", target=None, mechanism=None)]
    args = SimpleNamespace(methods=["P0", "P1"], scope="end-to-end", repeats=1, attempts=2, threshold=.8,
                           max_calls=2, max_independent_calls=0, output_dir=tmp_path / "run", resume=False)
    config = {"methods": args.methods, "repeats": 1, "sample": "natural", "threshold": .8,
              "llm": {"api_protocol": "openai", "input_price_per_million": 1, "output_price_per_million": 2}}
    requests = []
    real_client = httpx2.AsyncClient

    def fail_once(request):
        if not requests:
            requests.append(None)
            raise httpx2.ConnectError("mock offline")
        return respond_for(first, correct, requests, ('"case_id":', "gold_do_not_send"))(request)

    def fake_client(**kwargs):
        return real_client(transport=httpx2.MockTransport(fail_once), **kwargs)

    monkeypatch.setattr(httpx2, "AsyncClient", fake_client)
    labels = [{**gold, "label_only_metadata": "gold_do_not_send"}]
    assert asyncio.run(execute(args, jobs, labels, config, settings(), None)) == 1
    trial_dir = args.output_dir / "trials"
    original = next(trial_dir.glob("*P0.json"))
    unchanged = original.stat().st_mtime_ns
    assert len(list(trial_dir.glob("*.json"))) == 1
    args.resume = True
    assert asyncio.run(execute(args, jobs, labels, config, settings(), None)) == 0
    assert original.stat().st_mtime_ns == unchanged
    assert len(list(trial_dir.glob("*.json"))) == 2
    report = read_json(args.output_dir / "report.json")
    assert report["runs"]["P1"]["1"]["usage"]["calls"] == 2
    assert report["runs"]["P1"]["1"]["usage"]["cost_is_lower_bound"] is True


def test_last_verdict_preserves_review_instead_of_accepting_wrong_draft(tmp_path, prepared):
    first, _, _ = prepared
    journal = ResearchJournal(tmp_path, maximum=1, independent_maximum=0)
    journal.trial = "r001-X-wrong-P3"
    transport = httpx2.MockTransport(lambda _: llm_response({"errors": [{"path": first.target, "reason": "Проверь."}]}))
    async def execute():
        async with httpx2.AsyncClient(transport=transport, event_hooks=journal.hooks) as http:
            llm = ResearchExtractor(settings(), journal, client=http)
            return await run_trial("P3", "end-to-end", first.case, first.seed, llm, None, journal.phase, attempts=1)
    trial = asyncio.run(execute())
    assert trial.prediction["validation"]["status"] == "needs_review"
    assert journal.used == 1


def test_saved_frozen_p0_can_be_rescored_without_transport(tmp_path, monkeypatch):
    from archive.scripts.history.run_research import config_for, execute, score_saved_run
    from src.research.journal import read_json

    args = parser().parse_args(["--methods", "P0", "--repeats", "1",
                                "--output-dir", str(tmp_path / "run")])
    jobs, labels, paths = load_inputs(args)
    cfg = config_for(args, paths, settings(), None)
    client = httpx2.AsyncClient

    def unexpected(request):
        pytest.fail("A frozen P0 run must never reach the transport")

    monkeypatch.setattr(httpx2, "AsyncClient", lambda **kw: client(transport=httpx2.MockTransport(unexpected), **kw))
    assert asyncio.run(execute(args, jobs, labels, cfg, settings(), None)) == 0
    assert score_saved_run(args.output_dir, tmp_path / "scored", None) == 0
    report = read_json(tmp_path / "scored" / "report.json")
    run = report["runs"]["P0"]["1"]
    assert run["complete_checkpoints"]
    assert run["quality"]["all"]["metrics"]["total_cases"] == 50
    assert run["detection"]["fields"] == 454
    assert run["detection"]["semantic_reviewed"]["fn"] == 4
    assert run["usage"]["calls"] == 0


def test_frozen_c_split_matches_historical_wire_for_both_verifiers():
    from contextlib import nullcontext

    from archive.scripts.history.run_research import DEFAULT_SEED, ROOT
    from archive.scripts.history.t_decision_experiment import load_inputs as load_archived_inputs

    jobs, _, _ = load_inputs(parser().parse_args(["--seed-trace", str(DEFAULT_SEED)]))
    archived, *_ = load_archived_inputs(ROOT)
    natural = {row["case_id"]: row for row in archived if row["kind"] == "natural"}

    class MockDecision:
        name = "offline"

        async def ainvoke(self, state, questions, response_model):
            payload = questions.model_dump(mode="json")
            assert state.model_dump(mode="json") == self.reference["state"]
            assert list(payload) == list(self.reference["questions"])
            assert payload == self.reference["questions"]
            return response_model.model_validate({"answers": {key: {"noul": .2} for key in payload}})

    async def verify():
        verifier = MockDecision()
        for job in jobs:
            for method in ("P4", "P5"):
                verifier.reference = natural.get(job.case.case_id)
                trial = await run_trial(method, "first-verdict", job.case, job.seed, None, verifier, nullcontext)
                if verifier.reference is None:
                    assert not trial.verdicts and trial.initial["document_type"] == "none"
                else:
                    assert trial.initial["document_type"] == verifier.reference["document_type"]
                    assert {
                        name: {k: v for k, v in field.items() if k != "validation_status"}
                        for name, field in trial.initial["fields"].items()
                    } == verifier.reference["prepared"]
                    assert all(p == .8 for p in trial.verdicts[0]["scores"].values())

    assert len(natural) == 46 and sum(len(r["questions"]) for r in natural.values()) == 1004
    asyncio.run(verify())


def test_calibration_keeps_unadjudicated_fields_visible():
    from src.research.scoring import natural_detection

    label = {"case_id": "x", "document_type": "invoice_draft", "fields": {
        "subject": {"status": "fillable", "value": "Монтаж и настройка"},
        "amount_rub": {"status": "fillable", "value": 20},
    }}
    candidate = {**label, "fields": {**label["fields"], "subject": {
        "status": "fillable", "value": "Инсталляция",
    }}, "validation": {"status": "passed"}}
    trial = {"case_id": "x", "initial": candidate, "verdicts": [{"scores": {"subject": .9, "amount_rub": .1}}]}
    report = natural_detection([trial], {"x": label}, [], .8, True)
    assert report["fields"] == 2
    assert report["semantic_reviewed"]["unreviewed"] == 1
    assert report["semantic_reviewed"]["coverage"] == .5
    assert report["semantic_reviewed"]["calibration"]["n"] == 1


def test_controlled_pair_coverage_includes_missing_verdicts():
    from src.research.scoring import controlled_report

    gold = {"case_id": "x", "document_type": "transfer_draft",
            "fields": {"amount_rub": {"status": "fillable", "value": 20}}}
    template = {"case_id": "x", "target": "amount_rub", "mechanism": "calculation", "prediction": gold}
    clean = {**template, "variant": "correct", "verdicts": [{"scores": {"amount_rub": 0.0}}]}
    wrong = {**template, "variant": "wrong", "verdicts": []}
    report = controlled_report([clean, wrong], {"x": gold}, .8, True)
    assert report["complete_pairs"] == 0 and report["planned_pairs"] == 1
    assert report["pair_success"] is None and report["pair_success_all_planned"] == 0
    assert report["final_pair_correct_all_planned"] == 1
    wrong["prediction"] = {**gold, "document_type": "invoice_draft"}
    assert controlled_report([clean, wrong], {"x": gold}, .8, True)["final_pair_correct_all_planned"] == 0
