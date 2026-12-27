"""One v3.2 architectural comparison on a frozen dev bundle."""
import argparse
import asyncio
import fcntl
import json
from collections import Counter
from decimal import Decimal
from itertools import product
from pathlib import Path

import httpx2
from typesafe_sdk import AsyncTypeSafeClient

from scripts.audit_jev import AuditDecisionModel
from scripts.final_study_transport import UsageLedger, CURRENT, JournalTransport, receipts
from scripts.run_final_study import StudyJournal, parallel, record_settings
from src.client import decision_sdk_options
from src.field_rules import CONTRACT_VERSION
from src.request_budget import APICallBudgetError
from src.research_journal import read_json, write_json

from versions.v32.data_migration import ROOT, by_id, rows
from src.settings import DecisionModelSettings
from versions.v32.prepare import sha256
from versions.v32.study.architectures import ALL, PROFILES, workload
from versions.v32.study.bound_report import checkpoint_candidate, verdict_path


def export_natural(e4, output):
    if output.exists():
        raise ValueError("Choose a new output file")
    cfg = read_json(e4 / "config.json")
    dev = ROOT / "data/v3.2/cases_dev.jsonl"
    if (cfg["cell"], cfg["provider"], cfg["contract"], cfg["dialogues_sha256"]) != (
            "E4", "deepseek", "3.2", sha256(dev)) or read_json(e4 / "execution.json")["status"] != "complete":
        raise ValueError("Expected the complete registered E4 run")
    if not cfg.get("live"):
        raise ValueError("Expected a live E4 freeze")
    seeds = by_id(rows(e4 / "candidates.jsonl"))
    cases = by_id(rows(dev))
    if seeds.keys() != cases.keys():
        raise ValueError("E4 freeze must account for all 50 dev dialogues")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        for cid, source in cases.items():
            seed = seeds[cid]
            stream.write(json.dumps({"case_id": cid, "candidate_id": f"natural:{cid}", "slice": "natural",
                                     "messages": source["messages"], "document_type": (seed["decision"] or {}).get(
                                         "document_type", "none"), "proposal": seed["seed_proposal"]},
                                    ensure_ascii=False) + "\n")


def validate_live(candidates):
    dev = by_id(rows(ROOT / "data/v3.2/cases_dev.jsonl"))
    diagnostic = by_id(rows(ROOT / "data/v3.2/cases_diagnostic.jsonl"))
    natural = by_id([r for r in candidates if r["slice"] == "natural"])
    if natural.keys() != dev.keys() or any(r["messages"] != dev[cid]["messages"] for cid, r in natural.items()):
        raise ValueError("Live architecture comparison needs the registered 50 natural dev dialogues")
    ids = {row["candidate_id"] for row in candidates}
    if len(ids) != len(candidates) or any(row["case_id"] in diagnostic for row in candidates):
        raise ValueError("Duplicate candidate ID or historical diagnostic case")
    controlled = {}
    for row in candidates:
        if row["slice"] == "controlled":
            controlled.setdefault(row["case_id"], []).append(row)
    if len(controlled) != 15 or any(
        len(pair) != 2 or {r["variant"] for r in pair} != {"correct", "wrong"}
        or pair[0]["messages"] != pair[1]["messages"]
        or (pair[0]["target"], pair[0]["mechanism"]) != (pair[1]["target"], pair[1]["mechanism"])
        or any(r["proposal"] is None for r in pair)
        for pair in controlled.values()
    ):
        raise ValueError("Live comparison requires 15 complete locked controlled pairs")
    clean = [r for r in candidates if r["slice"] == "clean"]
    if len(clean) != 5 or any(row["proposal"] is None for row in clean):
        raise ValueError("Live comparison requires five independently approved clean candidates")


async def run(output, candidates, settings, profile, concurrency, cfg, *, resume=False, delegate=None, methods=None, checkpoint=None):
    output.mkdir(parents=True, exist_ok=resume)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / "config.json"
        if resume:
            if read_json(path) != cfg:
                raise ValueError("Architecture run configuration changed")
        else:
            write_json(path, cfg)
        ledger = output / "receipts"
        prices = {"jev": tuple(Decimal(str(value)) if (value := getattr(settings, key)) is not None else None for key in
                               ("input_price_per_million", "output_price_per_million"))}
        budget = UsageLedger(output / "usage.json", prices, receipts(ledger))
        backend = delegate if delegate is not None else httpx2.AsyncHTTPTransport(retries=0)
        allowed = ALL if profile == "native" else tuple(m for m in ALL if m != "A2")
        methods = allowed if methods is None else tuple(methods)
        if not methods or len(set(methods)) != len(methods) or (checkpoint is None and not set(methods) <= set(allowed)):
            raise ValueError("Invalid architecture subset")
        progress = Counter()
        async with (
            httpx2.AsyncClient(transport=JournalTransport("jev", backend, budget, concurrency)) as http,
            AsyncTypeSafeClient(**decision_sdk_options(settings, max_retries=0), http_client=http) as sdk,
        ):
            client = AuditDecisionModel(sdk)
            async def perform(job, queued):
                row, method = job
                results = output / "verdicts"
                key = verdict_path(results, row["candidate_id"], method, profile).stem
                directory = ledger / key
                directory.mkdir(parents=True, exist_ok=True)
                token = CURRENT.set({"id": key, "task_id": key, "directory": directory, "phase": None,
                                     "ordinal": 0, "offline": False, "reused_calls": 0, "provider_wait_seconds": 0.})
                try:
                    save_verdict = checkpoint or checkpoint_candidate
                    state = await save_verdict(row, method, results, client, StudyJournal().phase, profile=profile)
                    progress[state] += 1
                finally:
                    CURRENT.reset(token)
            try:
                await parallel(product(candidates, methods), concurrency, perform)
            except APICallBudgetError:
                progress["provider_stop"] += 1
        result = {"tasks": dict(progress), "usage": read_json(output / "usage.json"),
                  "http_attempts": len(receipts(ledger))}
        write_json(output / "execution.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--export-natural", type=Path, metavar="E4_RUN")
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--context-profile", choices=PROFILES, default="native")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if CONTRACT_VERSION != "3.2":
        parser.error("Use an isolated v3.2 runtime")
    if args.export_natural:
        if not args.output:
            parser.error("--export-natural requires --output")
        export_natural(args.export_natural, args.output)
        return 0
    if not args.candidates or args.concurrency < 1:
        parser.error("Supply --candidates and positive concurrency")
    identity = {"candidate_sha256": sha256(args.candidates), "profile": args.context_profile,
                "concurrency": args.concurrency}
    if args.dry_run:
        print(json.dumps({**identity, "release_sha256": sha256(ROOT / "versions/v32/release.sha256"),
                          "workload": workload(args.candidates, profile=args.context_profile)}, indent=2))
        return 0
    if not args.output:
        parser.error("--live requires --output")
    candidates = rows(args.candidates)
    validate_live(candidates)
    settings = DecisionModelSettings(DECISION_MAX_RETRIES=0)
    if settings.model != "typesafe/jev-1.14" or not settings.base_url.startswith("https://"):
        parser.error("Use the registered Jev 1.14 HTTPS route")
    cfg = {**identity, "release_sha256": sha256(ROOT / "versions/v32/release.sha256"),
           "decision": record_settings(settings)}
    result = asyncio.run(run(args.output, candidates, settings, args.context_profile,
                             args.concurrency, cfg, resume=args.resume))
    print(json.dumps(result, indent=2))
    return 2 if "provider_stop" in result["tasks"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
