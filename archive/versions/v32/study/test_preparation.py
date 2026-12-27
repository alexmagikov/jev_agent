import asyncio
import json
from decimal import Decimal
from pathlib import Path

import httpx2
import pytest

from versions.v32.data_migration import by_id, rows
from versions.v32.gateway import deepseek_settings
from versions.v32.study.architectures import ALL, to_root, workload
from versions.v32.study.factorial import evaluate
from versions.v32.study.network_smoke import forced_repair, observations
from versions.v32.prepare import sha256

DATA = Path("data/v3.2")


def test_factorial_fingerprints_and_denominator(tmp_path):
    cfg = {"cell": "E4", "provider": "deepseek", "contract": "3.2",
           "dialogues_sha256": sha256(DATA / "cases_dev.jsonl"),
           "release_sha256": sha256(Path("versions/v32/release.sha256"))}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "execution.json").write_text('{"status":"complete"}')
    lines = [{"case_id": row["case_id"], "initial": row} for row in rows(DATA / "labels_dev.jsonl")]
    lines[0]["initial"] = None
    (tmp_path / "candidates.jsonl").write_text("".join(json.dumps(row) + "\n" for row in lines))
    result = evaluate("E4", tmp_path)
    assert result["generation_contract"] == "3.2"
    assert result["dialogues"] == 50 and result["technical_failures"] == 1
    assert result["evaluation"]["metrics"]["semantic"]["document_accuracy"] == .98
    with pytest.raises(ValueError, match="another experimental cell"):
        evaluate("E3", tmp_path)


def test_architecture_workload_has_no_truth_in_requests(tmp_path):
    case = by_id(rows(DATA / "cases_dev.jsonl"))["V001"]
    candidate = by_id(rows(DATA / "controlled_dev.jsonl"))["V001"]["correct"]
    path = tmp_path / "fixture.jsonl"
    row = {"slice": "natural", "candidate_id": "n1", "document_type": "invoice_draft",
           "messages": case["messages"], "proposal": {"fields": candidate}}
    path.write_text(json.dumps(row) + "\n")
    result = workload(path)["natural"]
    assert set(result) == set(ALL)
    assert result["A2"]["minimum_calls"] == 1 and result["A2"]["maximum_calls"] == 2
    assert all(result[m]["minimum_calls"] == 1 for m in ALL)
    assert result["B2"]["questions_upper"] == 2 * result["B1"]["questions_upper"]
    assert to_root({"items[0].unit": .9, "items": .7, "subject": .2}) == {"items": .9, "subject": .2}


def test_forced_repair_and_cached_usage_written_and_replayed(tmp_path):
    fixture = by_id(rows(DATA / "controlled_dev.jsonl"))["V001"]["correct"]
    decision = {"document_type": "invoice_draft", "confidence": 1, "reason": ""}
    (tmp_path / "candidates.jsonl").write_text(json.dumps({"case_id": "V001", "decision": decision,
                                                          "seed_proposal": {"fields": fixture}}) + "\n")
    llm = deepseek_settings({"DEEPSEEK_API_KEY": "mock-only"}, rates=(.1, .2))
    hits = []
    def answer(request):
        hits.append(request)
        params = json.loads(request.content)
        user = json.loads(params["messages"][0]["content"])
        assert user["repair_fields"] == ["recipient_inn"]
        assert not {"gold", "expected", "case_id", "variant"} & user.keys()
        return httpx2.Response(200, json={
            "stop_reason": "end_turn", "content": [
                {"type": "thinking", "thinking": "fixture"},
                {"type": "text", "text": json.dumps({"fields": {"recipient_inn": fixture["recipient_inn"]}})},
            ],
            "usage": {"input_tokens": 25, "output_tokens": 20, "cache_read_input_tokens": 5},
        })
    async def run():
        for _ in range(2):
            report = await forced_repair(tmp_path, {"llm": llm},
                                         {"luna": (Decimal(".1"), Decimal(".2"))},
                                         delegate_factory=lambda: httpx2.MockTransport(answer))
            assert report["changed_candidate"] and report["recipient_inn_status"] == "missing"
    asyncio.run(run())
    assert len(hits) == 1
    report = observations(tmp_path)
    assert report["usage"]["cache_read_input_tokens"] == 5
    assert report["stop_reasons"] == {"end_turn": 1}
    assert report["content_types"] == {"thinking": 1, "text": 1}
    assert json.loads((tmp_path / "usage.json").read_text())["unpriced_attempts"] == 1
    assert all("mock-only" not in p.read_text() for p in tmp_path.rglob("*.json"))
