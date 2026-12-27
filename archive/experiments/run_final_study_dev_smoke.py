"""Small opt-in network smoke using only four preselected natural dev dialogues."""
import argparse
import asyncio
import fcntl
import json
import math
from pathlib import Path

from archive.experiments.final_study_analysis import estimate, score_round
from archive.experiments.final_study_transport import receipts
from archive.experiments.run_final_study import (
    ARCHITECTURES, BASE_METHODS, ROOT, execute_round, fingerprints, model_settings, record_settings,
)
from archive.scripts.history.run_research import DATA, Job
from src.main import load_cases, load_labels
from src.research.journal import read_json, write_json

IDS = ("V001", "V003", "V127", "V154")
OUTPUT_ROOT = ROOT / "experiments" / "dev-smoke"
DESIGN = {"methods": list(BASE_METHODS), "slices": ["natural"], "architectures": list(ARCHITECTURES),
          "luna_first_verdict": "reuse"}


def dev_jobs():
    cases = {c.case_id: c for c in load_cases(DATA / "cases_v3.jsonl", "dev")}
    return [Job(cases[cid], None) for cid in IDS]


def smoke_checks(output):
    results = {}
    for folder, methods in (("end-to-end", BASE_METHODS), ("architectures", ARCHITECTURES)):
        rows = [read_json(p) for p in (output / "checkpoints" / "natural" / folder).glob("*.json")]
        results[folder] = {m: sum(bool(r["verdicts"]) for r in rows if r["method"] == m) for m in methods}
    first = ("first-verdict", "first-verdict-derived")
    rows = [read_json(p) for branch in first
            for p in (output / "checkpoints" / "natural" / branch).glob("*.json")]
    results["first-verdict"] = {m: sum(bool(r["verdicts"]) for r in rows if r["method"] == m) for m in BASE_METHODS}
    jev_success = set()
    prefix = output / "traces" / "natural"
    for mode, method in (("end-to-end", "P5"), ("first-verdict", "P5"), ("architectures", "A1")):
        jev_success.add((mode, method, frozenset(r["trial"].removesuffix("-" + method)
                        for r in receipts(prefix / mode) if r["backend"] == "jev" and r["ordinal"] == 1
                        and r["trial"].endswith("-" + method) and (r["response"] or {}).get("status_code") == 200)))
    shared = set.intersection(*(set(ids) for _, _, ids in jev_success))
    results["jev_candidates_with_three_separate_http_answers"] = len(shared)
    results["passed"] = bool(shared) and all(n for k in ("end-to-end", "architectures", "first-verdict")
                                             for n in results[k].values())
    write_json(output / "smoke-checks.json", results)
    print(json.dumps(results, indent=2))
    return 0 if results["passed"] else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--budget-usd", type=float)
    args = parser.parse_args()
    args.round = 1
    args.concurrency = 2
    args.luna_concurrency = 2
    args.jev_concurrency = 2
    if args.resume and not args.live:
        parser.error("--resume requires --live")
    if args.live and (args.output is None or args.budget_usd is None or not math.isfinite(args.budget_usd)
                      or args.budget_usd <= 0):
        parser.error("--live requires --output and an approved positive --budget-usd")
    output = args.output.resolve() if args.output else None
    if output is not None and OUTPUT_ROOT not in output.parents:
        parser.error("Use a new child of experiments/dev-smoke")
    jobs = dev_jobs()
    llm, jev = model_settings()
    files = [DATA / name for name in ("cases_v3.jsonl", "labels_v3.jsonl", "dev-semantic-reviews.jsonl")]
    files += [ROOT / path for path in ("src/research/methods.py", "src/verification/checks.py", "src/providers/llm.py",
                                      "archive/experiments/run_final_study.py", "archive/experiments/final_study_transport.py",
                                      "archive/experiments/final_study_analysis.py")]
    study = {**DESIGN, "split": "dev-smoke", "case_ids": list(IDS), "llm": record_settings(llm),
             "decision": record_settings(jev), "fingerprints": fingerprints(files)}
    forecast = estimate(DESIGN, study, args, sizes={"natural": len(jobs)}, natural_yield=1.)["per_round"]
    forecast["case_ids"] = list(IDS)
    if args.dry_run:
        if output is not None:
            output.mkdir(parents=True, exist_ok=False)
            write_json(output / "dry-run.json", forecast)
        print(json.dumps(forecast, indent=2))
        return 0
    output.mkdir(parents=True, exist_ok=args.resume)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = {"study": study, "round": 1}
        if args.resume:
            if read_json(output / "config.json") != config:
                raise ValueError("Incompatible smoke configuration")
        else:
            write_json(output / "config.json", config)
            write_json(output / "dry-run.json", forecast)
        status = asyncio.run(execute_round(output, args, (llm, jev), DESIGN, {"natural": jobs}))
        if status != "complete":
            print(f"Smoke status: {status}")
            return 2
        labels = load_labels(files[1], set(IDS))
        score_round(output, study, files[2], dev_labels=labels)
        return smoke_checks(output)


if __name__ == "__main__":
    raise SystemExit(main())
