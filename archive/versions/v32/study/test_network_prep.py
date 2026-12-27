import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest

from src.settings import DecisionModelSettings
from versions.v32.data_migration import by_id, rows
from versions.v32.dev import definition, execute
from versions.v32.gateway import deepseek_settings
from versions.v32.study.joint_smoke import run as joint
from versions.v32.study.run_architectures import export_natural, run as comparison

DATA = Path("data/v3.2")


def _jev():
    return DecisionModelSettings(_env_file=None, DECISION_API_KEY="mock",
                                DECISION_MODEL="typesafe/jev-1.14",
                                DECISION_INPUT_PRICE_PER_MILLION=.052,
                                DECISION_OUTPUT_PRICE_PER_MILLION=0)


def _answer_jev(request):
    body = json.loads(request.content)
    assert not {"expected", "labels", "target", "variant"} & body.keys()
    answers = {}
    for key, question in body["questions"].items():
        if question["type"] == "noul":
            answers[key] = {"type": "noul", "noul": .99}
        else:
            options = list(question["criteria"])
            selected = "fillable" if "fillable" in options else options[0]
            answers[key] = {"type": "choice", "choice": selected, "confidence": 1.0,
                            "probabilities": {option: float(option == selected) for option in options}}
    return httpx2.Response(200, json={"answers": answers, "model": "typesafe/jev-1.14",
                                     "usage": {"input_tokens": 10, "output_tokens": 2}})


def test_joint_with_real_clients_mock_http_and_resume(tmp_path):
    pair = by_id(rows(DATA / "controlled_dev.jsonl"))["V001"]
    def llm(request):
        body = json.loads(request.content)
        user = json.loads(body["messages"][0]["content"])
        reply = ({"fields": pair["correct"]} if "document_type" in user else
                 {"document_type": "invoice_draft", "confidence": 1, "none_reason": None})
        return httpx2.Response(200, json={"stop_reason": "end_turn", "content": [
            {"type": "text", "text": json.dumps(reply)}
        ], "usage": {"input_tokens": 20, "output_tokens": 5}})
    async def work():
        settings = deepseek_settings({"DEEPSEEK_API_KEY": "mock"}, rates=(.3, 1.2)).model_copy(update={"min_request_interval_seconds": 0}), _jev()
        for resume in (False, True):
            result = await joint(tmp_path / "smoke", settings, resume=resume,
                                 delegates={"luna": httpx2.MockTransport(llm), "jev": httpx2.MockTransport(_answer_jev)})
            assert result["jev_bound_verdict"] and result["attempts"] == 3
            assert "cap_usd" not in result["usage"]
    asyncio.run(work())


def test_comparison_uses_all_six_and_resumes(tmp_path):
    pair = by_id(rows(DATA / "controlled_dev.jsonl"))["V001"]
    case = by_id(rows(DATA / "cases_dev.jsonl"))["V001"]
    candidates = [{"case_id": "V001", "candidate_id": "natural:V001", "slice": "natural",
                   "document_type": "invoice_draft", "messages": case["messages"],
                   "proposal": {"fields": pair["correct"]}}]
    async def work():
        seen = []
        def answer(request):
            seen.append(request)
            return _answer_jev(request)
        for resume in (False, True):
            result = await comparison(tmp_path / "comp", candidates, _jev(), "native", 2, {},
                                      resume=resume, delegate=httpx2.MockTransport(answer))
            assert result["http_attempts"] == len(seen) == 7
            assert result["tasks"] == ({"present": 6} if resume else {"complete": 6})
    asyncio.run(work())


def test_e4_freeze_exports_all_dialogues_and_resumes(tmp_path):
    pair = by_id(rows(DATA / "controlled_dev.jsonl"))["V001"]
    calls = []

    def llm_response(request):
        body = json.loads(request.content)
        user = json.loads(body["messages"][0]["content"])
        calls.append(request)
        if "document_type" in user:
            answer = {"fields": pair["correct"]}
        elif len(calls) == 1:
            answer = {"document_type": "invoice_draft", "confidence": 1, "none_reason": None}
        else:
            answer = {"document_type": "none", "confidence": 1, "none_reason": "no_request"}
        return httpx2.Response(200, json={"stop_reason": "end_turn", "content": [
            {"type": "text", "text": json.dumps(answer)}
        ], "usage": {"input_tokens": 20, "output_tokens": 5}})

    def unexpected_jev(request):
        pytest.fail("The E4 primary extraction cell must not call Jev")

    async def work():
        llm = deepseek_settings({"DEEPSEEK_API_KEY": "mock"}, rates=(.3, 1.2)).model_copy(update={"min_request_interval_seconds": 0})
        jev = _jev()
        cfg = definition("E4", llm=llm, jev=jev)
        cfg["live"] = True
        for resume in (False, True):
            args = SimpleNamespace(round=1, concurrency=1, luna_concurrency=1, jev_concurrency=1,
                                   resume=resume)
            assert await execute(tmp_path / "E4", cfg, (llm, jev), args, delegates={
                "luna": httpx2.MockTransport(llm_response), "jev": httpx2.MockTransport(unexpected_jev),
            }) == "complete"
            assert len(calls) == 51
        out = tmp_path / "natural.jsonl"
        export_natural(tmp_path / "E4", out)
        frozen = by_id(rows(out))
        assert frozen.keys() == by_id(rows(DATA / "cases_dev.jsonl")).keys()
        assert frozen["V001"]["proposal"] is not None
        assert all(row["proposal"] is None for cid, row in frozen.items() if cid != "V001")

    asyncio.run(work())
