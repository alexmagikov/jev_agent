"""Minimal paid-path smoke for DeepSeek classification/extraction and a Jev A1 verdict."""
import argparse
import asyncio
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.final_study_transport import receipts
from scripts.run_final_study import execute_round, record_settings
from scripts.run_research import Job
from src.field_rules import CONTRACT_VERSION
from src.main import load_cases
from src.research_journal import read_json, write_json

from versions.v32.data_migration import ROOT
from versions.v32.gateway import deepseek_settings
from src.settings import DecisionModelSettings
from versions.v32.prepare import sha256

DATA = ROOT / "data/v3.2/cases_dev.jsonl"
DESIGN = {"methods": ["P0"], "architectures": ["A1"], "luna_first_verdict": "reuse"}
CASE = "V001"


async def run(output, settings, *, resume=False, delegates=None):
    output.mkdir(parents=True, exist_ok=resume)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        llm, jev = settings
        cfg = {"case_id": CASE,
               "data_sha256": sha256(DATA), "llm": record_settings(llm), "decision": record_settings(jev)}
        path = output / "config.json"
        if resume:
            if read_json(path) != cfg:
                raise ValueError("Smoke configuration changed")
        else:
            write_json(path, cfg)
        args = SimpleNamespace(round=1, concurrency=1, luna_concurrency=1, jev_concurrency=1)
        case = next(row for row in load_cases(DATA, "dev") if row.case_id == CASE)
        status = await execute_round(output, args, settings, DESIGN, {"natural": [Job(case, None)]}, delegates)
        calls = receipts(output / "traces")
        checkpoints = [read_json(p) for p in (output / "checkpoints" / "natural" / "architectures").glob("*.json")]
        result = {"status": status, "attempts": len(calls),
                  "jev_bound_verdict": any(x.get("bound_verdict", {}).get("status") == "complete" for x in checkpoints),
                  "deepseek_phases": sorted({r["phase"] for r in calls if r["backend"] == "luna"}),
                  "usage": read_json(output / "usage.json")}
        write_json(output / "checks.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if CONTRACT_VERSION != "3.2":
        parser.error("Use an isolated v3.2 runtime")
    if not args.live:
        print(json.dumps({"case_id": CASE, "deepseek": 2, "jev": 1,
                          "logical_ceiling": 5, "http_ceiling": 10, "data_sha256": sha256(DATA),
                          "release_sha256": sha256(ROOT / "versions/v32/release.sha256")}))
        return 0
    if not args.output:
        parser.error("--live requires --output")
    llm = deepseek_settings()
    jev = DecisionModelSettings(DECISION_MAX_RETRIES=0)
    if jev.model != "typesafe/jev-1.14" or not jev.base_url.startswith("https://"):
        parser.error("Use the registered Jev 1.14 HTTPS route")
    if llm.max_output_tokens != 4096:
        parser.error("The smoke uses a 4096-token response cap")
    result = asyncio.run(run(args.output, (llm, jev), resume=args.resume))
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "complete" and result["jev_bound_verdict"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
