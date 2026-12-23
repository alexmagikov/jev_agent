"""Registered E1–E4 dev runs. The draft protocol exposes planning and reproducibility checks."""

import argparse
import asyncio
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.run_final_study import THRESHOLD, execute_round, record_settings
from scripts.run_research import Job
from src.field_rules import CONTRACT_VERSION
from src.main import load_cases
from src.research_journal import write_json
from src.settings import DecisionModelSettings, LLMSettings

from versions.v32.data_migration import ROOT
from versions.v32.estimate import CELLS, estimate, measure_nominal_wire
from versions.v32.gateway import deepseek_settings
from versions.v32.prepare import sha256

DEV = ROOT / "data/v3.2/cases_dev.jsonl"


def definition(cell, *, llm=None, jev=None, methods=("P0",), architectures=()):
    provider, contract = CELLS[cell]
    if contract != CONTRACT_VERSION:
        raise ValueError(f"{cell} requires a contract {contract} runtime; loaded {CONTRACT_VERSION}")
    if not methods or len(methods) != len(set(methods)) or len(architectures) != len(set(architectures)):
        raise ValueError("Duplicated or missing methods")
    if cell != "E4" and (methods != ("P0",) or architectures):
        raise ValueError("E1–E3 compare only primary extraction")
    return {"cell": cell, "provider": provider, "contract": contract, "methods": list(methods),
            "architectures": list(architectures), "luna_first_verdict": "reuse", "threshold": THRESHOLD,
            "dialogues_sha256": sha256(DEV), "protocol_sha256": sha256(ROOT / "versions/v32/protocol.json"),
            "source_sha256": sha256(ROOT / "versions/v32/base-source.sha256"),
            "release_sha256": sha256(ROOT / "versions/v32/release.sha256"),
            "llm": record_settings(llm) if llm else None, "decision": record_settings(jev) if jev else None}


async def execute(output, cfg, settings, args, delegates=None):
    """Reuse the legacy orchestrator's task-local sessions, receipts."""
    jobs = [Job(case, None) for case in load_cases(DEV, "dev")]
    if len(jobs) != 50:
        raise ValueError("Expected the identical 50 development cases")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / "config.json"
        if path.exists():
            if not args.resume or json.loads(path.read_text()) != cfg:
                raise ValueError("Use --resume only with the matching registered run")
        elif args.resume:
            raise ValueError("No matching run to resume")
        else:
            write_json(path, cfg)
        return await execute_round(output, args, settings, cfg, {"natural": jobs}, delegates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--dry-run", action="store_true")
    actions.add_argument("--live", action="store_true")
    parser.add_argument("--cell", choices=CELLS, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rates", type=Path)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--methods", nargs="+", choices=("P0", "P1", "P2", "P3", "P4", "P5"), default=["P0"])
    parser.add_argument("--architectures", nargs="*", choices=("A0", "A1", "A3"), default=[])
    args = parser.parse_args()
    provider, expected = CELLS[args.cell]
    if CONTRACT_VERSION != expected:
        parser.error(f"{args.cell} requires contract {expected}")
    rates = json.loads(args.rates.read_text()) if args.rates else {}
    if args.dry_run:
        cfg = definition(args.cell, methods=tuple(args.methods), architectures=tuple(args.architectures))
        wire = asyncio.run(measure_nominal_wire(args.cell))
        print(json.dumps({"design": cfg, "nominal_wire": wire,
                          "extraction_estimate": estimate(rates, {args.cell: wire})[args.cell]}, indent=2))
        return
    if not args.output or args.concurrency < 1 or args.rates:
        parser.error("Use --output and positive concurrency. --rates is for dry-run estimates.")
    if provider == "deepseek":
        llm = deepseek_settings()
    else:
        llm = LLMSettings(LLM_PROMPT_LANGUAGE="ru", LLM_MAX_RETRIES=0, LLM_RATE_LIMIT_RETRIES=0,
                          LLM_MAX_OUTPUT_TOKENS=4096, LLM_TIMEOUT_SECONDS=120, LLM_TEMPERATURE=None,
                          LLM_RESPONSE_FORMAT="json_object", LLM_API_PROTOCOL="openai")
    if llm.max_output_tokens != 4096:
        parser.error("E1–E4 register the same 4096-token response cap")
    if provider == "luna" and (llm.model, llm.base_url) != ("gpt-6-luna", "https://api.openai.com/v1"):
        parser.error("E1/E3 require the pinned historical model and route")
    uses_jev = "P5" in args.methods or bool(args.architectures)
    jev = DecisionModelSettings(DECISION_MAX_RETRIES=0) if uses_jev else DecisionModelSettings(
        DECISION_API_KEY="unused", DECISION_MAX_RETRIES=0,
        DECISION_INPUT_PRICE_PER_MILLION=0, DECISION_OUTPUT_PRICE_PER_MILLION=0,
    )
    cfg = definition(args.cell, llm=llm, jev=jev, methods=tuple(args.methods), architectures=tuple(args.architectures))
    cfg["live"] = True
    execution = SimpleNamespace(round=1, concurrency=args.concurrency, luna_concurrency=args.concurrency,
                                jev_concurrency=args.concurrency, resume=args.resume)
    status = asyncio.run(execute(args.output, cfg, (llm, jev), execution))
    print(status)
    return 0 if status == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
