"""Regression tests for the final CLI's freeze boundary and HTTP profile."""
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx2
from scripts.run_final_study import Task, execute_round, frozen_candidates
from scripts.run_research import Job
from src.main import InputCase
from src.settings import DecisionModelSettings
from versions.v32.study import run_independent_final
from versions.v32.study.run_independent_final import DESIGN, FinalExtractor, final_settings


DATA = Path("data/v3.2")


def fixture(name):
    return next(row for line in (DATA / name).read_text().splitlines()
                if (row := json.loads(line))["case_id"] == "V001")


def settings(monkeypatch):
    monkeypatch.setenv("ROUTERAI_API_KEY", "mock-only")
    return final_settings(), DecisionModelSettings(
        _env_file=None, DECISION_API_KEY="mock-only",
        DECISION_BASE_URL="https://routerai.ru/api", DECISION_MODEL="typesafe/jev-1.14",
    )


def args():
    return SimpleNamespace(round=1, concurrency=2, luna_concurrency=2, jev_concurrency=2)


def freeze_checkpoint(root, job, document_type):
    task = Task(1, "natural", "freeze", "P0", job)
    path = task.location(root / "checkpoints").with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "key": task.key, "round": 1, "sample": "natural", "mode": "freeze",
        "method": "P0", "case_id": job.case.case_id, "variant": job.variant,
        "decision": {"document_type": document_type, "confidence": 1.0,
                     "none_reason": "no_request" if document_type == "none" else None},
        "initial": {"document_type": document_type}, "seed_proposal": None,
    }))
    return task


def reject_http(request):
    raise AssertionError(f"Unexpected model call to {request.url.host}")


def test_partial_freeze_propagates_one_nonissuance_to_every_method(tmp_path, monkeypatch):
    job = Job(InputCase.model_validate(fixture("cases_dev.jsonl")), None)
    task = freeze_checkpoint(tmp_path, job, "invoice_draft")
    assert frozen_candidates([task], tmp_path)[0].unavailable_seed
    transport = httpx2.MockTransport(reject_http)
    state = asyncio.run(execute_round(
        tmp_path, args(), settings(monkeypatch), DESIGN, {"natural": [job]},
        delegates={"luna": transport, "jev": transport}, extractor_cls=FinalExtractor,
    ))
    assert state == "complete"
    checkpoints = [json.loads(p.read_text()) for p in (tmp_path / "checkpoints/natural/end-to-end").glob("*.json")]
    assert {row["method"] for row in checkpoints} == set(DESIGN["methods"])
    assert all(row["status"] == "unavailable_seed" and row["failure_code"] == "shared_initial_failure"
               and row["prediction"] is None for row in checkpoints)
    assert not list((tmp_path / "traces").rglob("*.response.json"))


def test_no_document_without_proposal_remains_a_valid_classification(tmp_path):
    job = Job(InputCase.model_validate(fixture("cases_dev.jsonl")), None)
    task = freeze_checkpoint(tmp_path, job, "none")
    result = frozen_candidates([task], tmp_path)[0]
    assert not result.unavailable_seed
    assert result.seed[0].document_type == "none"
    assert result.seed[1] is None


def test_final_http_profile_keeps_p2_independent_and_replays_its_verdict(tmp_path, monkeypatch):
    case = InputCase.model_validate(fixture("cases_dev.jsonl"))
    correct = fixture("controlled_dev.jsonl")["correct"]
    seen = []

    def llm(request):
        assert str(request.url) == "https://routerai.ru/api/v1/chat/completions"
        assert request.extensions["timeout"] == {"connect": 10, "read": 240, "write": 240, "pool": 240}
        body = json.loads(request.content)
        assert body["model"] == "deepseek/deepseek-v4.1-flash"
        assert body["max_tokens"] == 16_384 and body["reasoning_effort"] == "low"
        assert body["provider"] == {"only": ["BytePlus"], "allow_fallbacks": False, "require_parameters": True}
        assert body["response_format"]["type"] == "json_schema"
        schema = body["response_format"]["json_schema"]
        assert schema["strict"] is True
        user = json.loads(body["messages"][-1]["content"])
        assert schema["schema"] == user["output_schema"]
        assert not {"cache", "cache_control", "temperature"} & body.keys()
        seen.append(request.content)
        reply = ({"fields": correct} if "document_type" in user else
                 {"document_type": "invoice_draft", "confidence": 1, "none_reason": None})
        return httpx2.Response(200, json={
            "choices": [{"message": {"content": json.dumps(reply)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 25, "completion_tokens": 4,
                      "prompt_tokens_details": {"cached_tokens": 20 if len(seen) == 3 else 0}},
        })

    async def work():
        for _ in range(2):
            assert await execute_round(
                tmp_path, args(), settings(monkeypatch), {**DESIGN, "methods": ["P0", "P2"]},
                {"natural": [Job(case, None)]},
                delegates={"luna": httpx2.MockTransport(llm), "jev": httpx2.MockTransport(reject_http)},
                extractor_cls=FinalExtractor,
            ) == "complete"

    asyncio.run(work())
    assert len(seen) == 3  # classification, shared extraction, independent P2 extraction
    assert seen[1] == seen[2]
    derived = next((tmp_path / "checkpoints/natural/first-verdict-derived").glob("*-P2.json"))
    assert json.loads(derived.read_text())["reused_calls"] == 1


def test_final_cli_uses_same_profile_in_dry_run_and_execution(tmp_path, monkeypatch, capsys):
    settings(monkeypatch)
    monkeypatch.setenv("DECISION_API_KEY", "mock-only")
    monkeypatch.setenv("DECISION_MODEL", "typesafe/jev-1.14")
    monkeypatch.setenv("DECISION_BASE_URL", "https://routerai.ru/api")
    manifest = tmp_path / "manifest.sha256"
    manifest.write_text("fixture manifest\n")
    cohorts = {"natural": []}
    monkeypatch.setattr(run_independent_final, "inputs", lambda _: (manifest, cohorts))
    entry = ["run_independent_final", "--dataset", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*entry, "--dry-run"])
    assert run_independent_final.main() == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["deepseek_request"]["response_format"] == {"type": "json_schema", "strict": True}
    approval = tmp_path / "approval.json"
    approval.write_text(json.dumps({**plan, "status": "approved"}))

    async def execute(output, execution, configured, design, inputs, *, extractor_cls):
        assert inputs is cohorts and design is DESIGN
        assert execution.concurrency == 4 and extractor_cls is FinalExtractor
        assert configured[0].response_format == "json_schema"
        assert configured[0].max_output_tokens == 16_384 and configured[0].timeout_seconds == 240
        return "complete"

    monkeypatch.setattr(run_independent_final, "execute_round", execute)
    output = tmp_path / "result"
    monkeypatch.setattr(sys, "argv", [*entry, "--live", "--approval", str(approval), "--output", str(output)])
    assert run_independent_final.main() == 0
    stored = (output / "config.json").read_text()
    assert json.loads(stored)["deepseek_request"] == plan["deepseek_request"]
    assert "mock-only" not in stored
