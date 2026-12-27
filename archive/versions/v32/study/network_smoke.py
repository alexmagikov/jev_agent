"""Opt-in DeepSeek dev smoke. Default planning path never creates an HTTP client."""
import argparse
import asyncio
import fcntl
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import httpx2

from scripts.final_study_transport import UsageLedger, CURRENT, JournalTransport, receipts
from scripts.run_final_study import execute_round, record_settings
from scripts.run_research import Job
from src.field_rules import CONTRACT_VERSION
from src.llm import AsyncLLMExtractor
from src.main import load_cases
from src.research_journal import read_json, write_json
from src.settings import DecisionModelSettings

from versions.v32.data_migration import ROOT, by_id, rows
from versions.v32.gateway import deepseek_settings
from versions.v32.prepare import sha256

IDS = ("V001", "V003")
DESIGN = {"methods": ["P0", "P1", "P2", "P3", "P4"], "architectures": [],
          "luna_first_verdict": "reuse"}
REQUEST_CAP = {"base_logical": 13, "maximum_logical": 27, "maximum_http_attempts": 54,
               "base_output_tokens": 13 * 4096, "maximum_reserved_output_tokens": 54 * 4096}
DATA = ROOT / "data/v3.2/cases_dev.jsonl"


async def forced_repair(output, config, prices, *, delegate_factory=None):
    """Use a separate receipt task so a clean live matrix still exercises repair."""
    from scripts.run_final_study import seed_from
    from src.extraction import prepare_fields

    task_id = "forced-inn-repair"
    selected = by_id(rows(output / "candidates.jsonl"))[IDS[0]]
    if not selected.get("seed_proposal") or (selected.get("decision") or {}).get("document_type") != "invoice_draft":
        return {"status": "blocked_by_freeze"}
    decision, proposal = seed_from(selected)
    done = output / "forced-repair-checkpoint.json"
    if done.exists():
        return read_json(done)
    source = next(c for c in load_cases(DATA, "dev") if c.case_id == IDS[0])
    mutated = proposal.model_copy(deep=True)
    field = mutated.fields["recipient_inn"]
    mutated.fields["recipient_inn"] = type(field).model_validate({
        "status": "fillable", "value": "7728463190",
        "evidence": [{"message_id": "m1", "quote": "7728463190"}], "calculation": None,
    })
    prepared = prepare_fields(mutated, source.messages, decision.document_type)
    budget = UsageLedger(output / "usage.json", prices, receipts(output / "traces"))
    directory = output / "traces" / "forced-repair"
    directory.mkdir(parents=True, exist_ok=True)
    token = CURRENT.set({"id": task_id, "task_id": task_id, "directory": directory, "phase": "targeted_repair",
                         "ordinal": 0, "offline": False, "reused_calls": 0, "provider_wait_seconds": 0.})
    try:
        delegate = delegate_factory() if delegate_factory else httpx2.AsyncHTTPTransport(retries=0)
        async with httpx2.AsyncClient(transport=JournalTransport("luna", delegate, budget, 1, config["llm"].min_request_interval_seconds)) as http:
            llm = AsyncLLMExtractor(config["llm"], client=http)
            result = await llm.extract(
                source.messages, decision.document_type, feedback=["Перепроверь принадлежность ИНН."],
                previous_proposal=mutated, previous_checked_fields=prepared,
                repair_fields=["recipient_inn"], repair_paths=["recipient_inn"],
            )
            after = prepare_fields(result, source.messages, decision.document_type)
            field = after.model_dump()["recipient_inn"]
            report = {"status": "parsed", "changed_candidate": not (result == mutated),
                      "recipient_inn_status": field["status"], "recipient_inn_value": field["value"]}
            write_json(done, report)
            return report
    finally:
        CURRENT.reset(token)


def observations(output):
    report = {"phases": {}, "http_statuses": {}, "stop_reasons": {}, "content_types": {},
              "usage": {}, "errors": {}}
    phases, statuses, reasons, blocks, usage, errors = (Counter() for _ in range(6))
    for row in receipts(output / "traces"):
        phases[row["phase"]] += 1
        response = row.get("response") or {}
        statuses[str(response.get("status_code", "no_response"))] += 1
        try:
            body = json.loads(response.get("body", "null"))
        except (ValueError, TypeError):
            body = None
        if not isinstance(body, dict):
            continue
        if body.get("stop_reason"):
            reasons[body["stop_reason"]] += 1
        content = body.get("content")
        if isinstance(content, list):
            blocks.update(str(b.get("type")) for b in content if isinstance(b, dict))
        provider_usage = body.get("usage")
        for key in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens",
                    "reasoning_tokens"):
            if isinstance(provider_usage, dict) and type(provider_usage.get(key)) is int:
                usage[key + "_reports"] += 1
                usage[key] += provider_usage[key]
    for path in (output / "checkpoints").rglob("*.json"):
        row = read_json(path)
        if row.get("failure_code"):
            errors[str(row["failure_code"])] += 1
    for key, counts in zip(report, (phases, statuses, reasons, blocks, usage, errors), strict=True):
        report[key] = dict(counts)
    return report


async def run(output, llm, resume):
    prices = tuple(Decimal(str(value)) if value is not None else None
                   for value in (llm.input_price_per_million, llm.output_price_per_million))
    jev = DecisionModelSettings(_env_file=None, DECISION_API_KEY="unused", DECISION_MODEL="not-used",
                               DECISION_INPUT_PRICE_PER_MILLION=0, DECISION_OUTPUT_PRICE_PER_MILLION=0)
    args = SimpleNamespace(round=1, concurrency=2, luna_concurrency=2, jev_concurrency=1)
    cases = {c.case_id: c for c in load_cases(DATA, "dev")}
    cfg = {"design": DESIGN, "ids": list(IDS), "data_sha256": sha256(DATA),
           "release_sha256": sha256(ROOT / "versions/v32/release.sha256"),
           "smoke_sha256": sha256(Path(__file__)), "llm": record_settings(llm)}
    output.mkdir(parents=True, exist_ok=resume)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / "config.json"
        if resume:
            if read_json(path) != cfg:
                raise ValueError("Smoke configuration changed")
        else:
            write_json(path, cfg)
        status = await execute_round(output, args, (llm, jev), DESIGN,
                                     {"natural": [Job(cases[cid], None) for cid in IDS]})
        from src.llm import LLMError
        from src.extraction import ExtractionError
        from src.request_budget import APICallBudgetError
        try:
            repair = await forced_repair(output, {"llm": llm},
                                         {"luna": prices, "jev": (Decimal(0), Decimal(0))}) if status == "complete" else None
        except (LLMError, ExtractionError, APICallBudgetError, httpx2.HTTPError) as error:
            repair = {"status": "failure", "class": type(error).__name__, "code": getattr(error, "code", None)}
        report = {"matrix_status": status, "forced_repair": repair, **observations(output)}
        write_json(output / "checks.json", report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if CONTRACT_VERSION != "3.2":
        parser.error("Use an isolated v3.2 runtime")
    if not args.live:
        print(json.dumps({"ids": IDS, **REQUEST_CAP, "dollars": None,
                          "policy": "Network requests require --live."}))
        return
    if not args.output:
        parser.error("Live needs --output")
    scope = Path(__file__).resolve().parents[3] / "experiments/dev-smoke"
    if scope.resolve() not in args.output.resolve().parents:
        parser.error("Use a new child of experiments/dev-smoke")
    settings = deepseek_settings()
    if settings.max_output_tokens != 4096:
        parser.error("The smoke uses a 4096-token response cap")
    print(json.dumps(asyncio.run(run(args.output, settings, args.resume))))


if __name__ == "__main__":
    main()
