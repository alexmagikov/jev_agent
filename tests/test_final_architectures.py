import asyncio
import json
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import httpx2
import pytest

from archive.experiments import run_final_architectures as final
from src.verification.architectures import evaluate
from src.research.journal import read_json
from src.settings import DecisionModelSettings
from test_decision_architectures import MockDecision, invoice  # noqa: F401


def saved_p5(invoice):
    messages, dt, proposal, fields = invoice
    job = SimpleNamespace(case=SimpleNamespace(case_id="synthetic", messages=messages))
    scores, stages = asyncio.run(evaluate("A1", *invoice, MockDecision(), nullcontext))
    raw = stages["verification"]
    row = {"key": "r001-synthetic-natural-P5", "repeat": 1, "case_id": "synthetic", "variant": "natural",
           "status": "complete", "seed_proposal": proposal.model_dump(mode="json"),
           "initial": {"document_type": dt, "fields": fields.model_dump(mode="json")},
           "verdicts": [{"scores": scores, "raw": raw}]}
    record = {"trial": row["key"], "phase": "verification",
              "request_body": json.dumps({k: raw[k] for k in ("state", "questions")}),
              "response": {"status_code": 200, "body": json.dumps({"model": "mock", "answers": raw["answers"]})}}
    return job, row, record


def test_describe_is_offline(monkeypatch, capsys):
    def unexpected(*args):
        pytest.fail("Test inputs must stay sealed")

    monkeypatch.setattr(final, "source_run", unexpected)
    monkeypatch.setattr(final, "verify_registration", unexpected)
    assert final.main(["--describe"]) == 0
    registration = json.loads(capsys.readouterr().out)["architecture_supplement"]
    assert registration["methods"] == ["A0", "A1", "A3"]
    assert registration["live_methods"] == ["A0", "A3"]


@pytest.mark.parametrize("modification", ["none", "payload", "probability", "repeat_after_repair"])
def test_a1_requires_exact_p5_conditions(invoice, modification):
    job, row, request = saved_p5(invoice)
    if modification == "payload":
        body = json.loads(request["request_body"])
        body["state"]["rules"] = "altered"
        request["request_body"] = json.dumps(body)
    elif modification == "probability":
        row["verdicts"][0]["scores"]["items"] = .9
    elif modification == "repeat_after_repair":
        row["verdicts"].append(deepcopy(row["verdicts"][0]))
    args = (row, request, job, *invoice[1:], "mock")
    if modification == "none":
        assert final.reuse_verdict(*args)["scores"] == row["verdicts"][0]["scores"]
    else:
        with pytest.raises(ValueError):
            final.reuse_verdict(*args)


def test_live_and_resume_submit_only_a0_a3(tmp_path, invoice, monkeypatch):
    job, row, request = saved_p5(invoice)
    dt, proposal, fields = invoice[1:]
    ref = {**row, "method": "A1", "sample": "natural", "key": "r001-natural-synthetic-natural-A1",
           "verdicts": [final.reuse_verdict(row, request, job, dt, proposal, fields, "mock")]}
    work = [(f"r001-natural-synthetic-natural-{m}", ref, job, dt, proposal, fields, m) for m in final.LIVE]
    wire = []

    def respond(request):
        body = json.loads(request.content)
        wire.append(body)
        answers = {}
        for key, question in body["questions"].items():
            if question["type"] == "noul":
                answers[key] = {"type": "noul", "noul": .99}
            else:
                answers[key] = {"type": "choice", "choice": "correct", "confidence": 1.,
                                "probabilities": {name: float(name == "correct") for name in question["criteria"]}}
        return httpx2.Response(200, json={"answers": answers, "model": "mock",
                                        "usage": {"input_tokens": 10, "output_tokens": 2}})

    client = httpx2.AsyncClient
    monkeypatch.setattr(final.httpx2, "AsyncClient",
                        lambda **kwargs: client(transport=httpx2.MockTransport(respond), **kwargs))
    settings = DecisionModelSettings(_env_file=None, DECISION_API_KEY="mock", DECISION_MODEL="mock",
                                     DECISION_BASE_URL="https://example.invalid", DECISION_MAX_RETRIES=0)
    args = SimpleNamespace(output_dir=tmp_path / "run", max_calls=2, resume=False)
    assert asyncio.run(final.run_live(args, {}, [ref], work, settings)) == 0
    args.resume = True
    assert asyncio.run(final.run_live(args, {}, [ref], work, settings)) == 0
    assert len(wire) == 2
    assert read_json(args.output_dir / "report.json")["http_attempts"] == 2
    assert read_json(args.output_dir / "trials" / (ref["key"] + ".json")) == ref
