"""Run P0–P5 on the approved E4 freeze and its controlled and clean slices."""
import argparse
import asyncio
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.run_final_study import THRESHOLD, execute_round, record_settings
from scripts.run_research import Job
from src.pipeline import DocumentTypeDecision
from src.main import load_cases
from src.research_journal import write_json
from src.schemas.extraction_schemas import ExtractionProposal
from src.settings import DecisionModelSettings
from versions.v32.gateway import deepseek_settings, routerai_settings
from versions.v32.prepare import ROOT, sha256
from versions.v32.study.run_architectures import validate_live

METHODS = list(f"P{i}" for i in range(6))
DESIGN = {"methods": METHODS, "architectures": [], "luna_first_verdict": "reuse"}


def inputs(source):
    approved = source / "approved-arbitration"
    bundle = approved / "architecture-inputs-proposed.jsonl"
    record = json.loads((approved / "jev-native-01/approved-inputs.json").read_text())
    freeze = source / "E4/candidates.jsonl"
    fingerprint = (source / "E4/candidates.sha256").read_text().split()[0]
    if sha256(freeze) != fingerprint or sha256(bundle) != record["candidate_sha256"]:
        raise ValueError("Frozen sources differ from the approved snapshots")
    rows = list(map(json.loads, bundle.read_text().splitlines()))
    validate_live(rows)
    cases = {c.case_id: c for c in load_cases(ROOT / "data/v3.2/cases_dev.jsonl", "dev")}
    seeds = {row["case_id"]: row for row in map(json.loads, freeze.read_text().splitlines())}
    groups = {name: [] for name in ("natural", "controlled", "clean")}
    for row in rows:
        cid = row["case_id"]
        seed = seeds[cid]
        if row["messages"] != [m.model_dump(mode="json") for m in cases[cid].messages]:
            raise ValueError(f"{cid}: changed dialogue")
        proposal = row["proposal"]
        if row["slice"] in ("natural", "clean") or row.get("variant") == "correct":
            if proposal != seed["seed_proposal"]:
                raise ValueError(f"{cid}: changed original proposal")
        if row["slice"] == "natural":
            decision = seed["decision"]
        else:
            decision = {**seed["decision"], "document_type": row["document_type"]}
        unavailable = row["slice"] == "natural" and seed["initial"] is None
        parsed = None if unavailable else (
            DocumentTypeDecision.model_validate(decision),
            ExtractionProposal.model_validate(proposal) if proposal is not None else None,
        )
        groups[row["slice"]].append(Job(cases[cid], parsed, row.get("variant", row["slice"]),
                                        row.get("target"), row.get("mechanism"), unavailable))
    return groups, freeze, bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provider", choices=("gigaparsers", "routerai"), default="gigaparsers")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    groups, freeze, bundle = inputs(args.source)
    # This dedicated path already has its freeze. Score its natural jobs via the
    # standard work queue, skipping only the initial extraction stage.
    if args.dry_run:
        print(json.dumps({s: len(jobs) for s, jobs in groups.items()}))
        return 0
    llm = routerai_settings() if args.provider == "routerai" else deepseek_settings()
    jev = DecisionModelSettings(DECISION_MAX_RETRIES=0)
    expected_interval = 0 if args.provider == "routerai" else 7.5
    if (llm.min_request_interval_seconds, llm.max_output_tokens, jev.model, THRESHOLD) != (
            expected_interval, 4096, "typesafe/jev-1.14", .8):
        raise ValueError("Unexpected model, interval or threshold")
    cfg = {**DESIGN, "provider": args.provider, "threshold": THRESHOLD, "llm": record_settings(llm), "decision": record_settings(jev),
           "release_sha256": sha256(ROOT / "versions/v32/release.sha256"),
           "runner_sha256": sha256(Path(__file__)), "bundle_sha256": sha256(bundle), "freeze_sha256": sha256(freeze)}
    args.output.mkdir(parents=True, exist_ok=args.resume)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = args.output / "config.json"
        if args.resume:
            if json.loads(path.read_text()) != cfg:
                raise ValueError("Cannot resume a different configuration")
        else:
            write_json(path, cfg)
            (args.output / "candidates.jsonl").write_bytes(freeze.read_bytes())
        if sha256(args.output / "candidates.jsonl") != cfg["freeze_sha256"]:
            raise ValueError("Local copy of the E4 freeze differs")
        execution = SimpleNamespace(round=1, concurrency=4, luna_concurrency=4, jev_concurrency=4, frozen_input=True)
        status = asyncio.run(execute_round(args.output, execution, (llm, jev), DESIGN, groups))
    print(status)
    return 0 if status == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
