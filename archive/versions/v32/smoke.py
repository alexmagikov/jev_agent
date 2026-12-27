"""Offline dev smoke through the parallel P0–P5 / A0,A1,A3 orchestrator."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import httpx2

from scripts.final_study_transport import CURRENT, receipts
from scripts.run_final_study import definition, execute_round, parser
from scripts.run_research import Job
from src.field_rules import CONTRACT_VERSION
from src.main import InputCase
from src.settings import DecisionModelSettings

from versions.v32.data_migration import ROOT, by_id, rows
from versions.v32.gateway import MODEL, deepseek_settings


def dev_fixtures():
    data = ROOT / "data/v3.2"
    cases = by_id(rows(data / "cases_dev.jsonl"))
    pair = by_id(rows(data / "controlled_dev.jsonl"))["V001"]
    result = {}
    source = InputCase.model_validate(cases["V001"])
    for cid in ("mock-a", "mock-b"):
        case = source.model_copy(update={"case_id": cid}, deep=True)
        result[cid] = (case, {"fields": pair["correct"]})
    return result


async def mock_smoke(root):
    if CONTRACT_VERSION != "3.2":
        raise ValueError("Materialize the v3.2 runtime first")
    fixtures = dev_fixtures()
    sent = []
    active = dict(deepseek=0, jev=0)
    peaks = active.copy()

    async def answer(request):
        task = CURRENT.get()
        body = json.loads(request.content)
        assert not {"case_id", "variant", "target", "gold", "mechanism"} & body.keys()
        if "questions" in body:
            provider = "jev"
            answers = {}
            for key, spec in body["questions"].items():
                if spec["type"] == "noul":
                    answers[key] = {"type": "noul", "noul": .99}
                else:
                    options = list(spec["criteria"])
                    answers[key] = {"type": "choice", "choice": "correct", "confidence": 1.0,
                                    "probabilities": {k: float(k == "correct") for k in options}}
            reply = {"answers": answers, "model": "mock-jev"}
        else:
            provider = "deepseek"
            assert request.url.path == "/v1/messages" and request.headers["anthropic-version"] == "2023-06-01"
            assert body["model"] == MODEL and body["system"] and len(body["messages"]) == 1
            assert not body["stream"] and "response_format" not in body and "temperature" not in body
            user = json.loads(body["messages"][0]["content"])
            assert not {"gold", "case_id", "variant", "target", "mechanism"} & user.keys()
            if task["phase"] == "classification":
                content = {"document_type": "invoice_draft", "confidence": 1, "none_reason": None}
            elif "questions" in user:
                content = {"answers": [{"key": q, "noul": .99} for q in user["questions"]]}
            elif task["id"].endswith("-P3"):
                content = {"errors": []}
            else:
                if task["phase"] == "independent_extraction":
                    assert not user["feedback"] and "previous_proposal" not in user
                cid = next(i for i in fixtures if i in task["id"])
                content = fixtures[cid][1]
            data = json.dumps(content, ensure_ascii=False)
            middle = len(data) // 2
            reply = {"model": MODEL, "stop_reason": "end_turn", "content": [
                {"type": "thinking", "thinking": "mock"},
                {"type": "text", "text": data[:middle]}, {"type": "text", "text": data[middle:]}]}
        active[provider] += 1
        peaks[provider] = max(peaks[provider], active[provider])
        await asyncio.sleep(.002)
        active[provider] -= 1
        sent.append((provider, task["task_id"], task["phase"]))
        reply["usage"] = {"input_tokens": 15, "output_tokens": 8}
        return httpx2.Response(200, json=reply)

    settings = (
        deepseek_settings({"DEEPSEEK_API_KEY": "mock-placeholder", "DEEPSEEK_OPENCODE_SESSION": "offline"},
                          rates=(.1, .2)).model_copy(update={"min_request_interval_seconds": 0}),
        DecisionModelSettings(_env_file=None, DECISION_API_KEY="mock-placeholder", DECISION_MODEL="mock-jev",
                              DECISION_INPUT_PRICE_PER_MILLION=.05, DECISION_OUTPUT_PRICE_PER_MILLION=0),
    )
    design = definition(parser().parse_args(["--smoke-test"]), None)
    args = SimpleNamespace(round=1, concurrency=4, luna_concurrency=2, jev_concurrency=2, budget_usd=1.)
    jobs = {"natural": [Job(case, None) for case, _ in fixtures.values()]}
    async def run():
        delegates = {name: httpx2.MockTransport(answer) for name in ("luna", "jev")}
        return await execute_round(root, args, settings, design, jobs, delegates)
    assert await run() == "complete"
    checkpoints = [json.loads(p.read_bytes()) for p in (root / "checkpoints").rglob("*.json")]
    assert len(checkpoints) == 32 and all(r["status"] == "complete" for r in checkpoints)
    for cid in fixtures:
        seeds = [r["seed_proposal"] for r in checkpoints if r["case_id"] == cid and r["mode"] == "end-to-end"]
        assert len(seeds) == 6 and all(s == seeds[0] for s in seeds)
    assert sum(phase == "independent_extraction" for _, _, phase in sent) == len(fixtures)
    jev_tasks = [task for provider, task, _ in sent if provider == "jev"]
    assert len(jev_tasks) == len(set(jev_tasks)) == 10
    assert peaks == {"deepseek": 2, "jev": 2}
    assert all(r["reused_calls"] > 0 for r in checkpoints if r["mode"] == "first-verdict-derived")
    count = len(sent)
    assert len(receipts(root / "traces")) == count
    assert await run() == "complete" and len(sent) == count
    lost = next(p for p in (root / "checkpoints/natural/end-to-end").glob("*-P2.json"))
    lost.unlink()
    assert await run() == "complete" and lost.exists() and len(sent) == count
    for p in root.rglob("*.json"):
        assert "mock-placeholder" not in p.read_text(), p
    usage = json.loads((root / "usage.json").read_text())
    assert float(usage["usage_priced_usd"]) > 0 and float(usage["unknown_upper_estimate_usd"]) == 0
    return {"checkpoints": len(checkpoints), "calls": count, "fresh_jev": len(jev_tasks), "peak": peaks,
            "resume_new_calls": 0, "offline": True}


if __name__ == "__main__":
    with TemporaryDirectory() as temporary:
        print(json.dumps(asyncio.run(mock_smoke(Path(temporary))), indent=2))
