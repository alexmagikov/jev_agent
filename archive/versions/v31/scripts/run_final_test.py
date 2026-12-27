"""Registered P0–P5 test protocol. --describe reads only the protocol profile."""
import argparse
import asyncio
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.run_final_verifier import (
    FILES, clean_report, contrast_report, load_job_inputs, pinned_settings, verify_release,
)
from scripts.run_research import ROOT, config_for, execute, request_ceiling, result_rows, schedule
from src.field_rules import CONTRACT_VERSION
from src.main import load_labels
from src.research_journal import load_jsonl, read_json, write_json
from src.research_methods import BASE_METHODS, SCOPES
from src.research_scoring import build_reports, merge_review_catalogue, usage_report
from src.run_artifacts import input_fingerprint

PROFILE = ROOT / "configs/final-test-p0-p5-v2.json"
SOURCE_MANIFEST = PROFILE.with_suffix(".sha256")
PROBABILITY_METHODS = ("P4", "P5")


def verify_source_lock():
    for line in SOURCE_MANIFEST.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if input_fingerprint(ROOT / name)["sha256"] != digest:
            raise ValueError(f"Registered source fingerprint mismatch: {name}")


def secondary_report(rows, labels, config, reviews, profile, sample_size):
    methods = [m for m in config["methods"] if m in PROBABILITY_METHODS]
    if not methods:
        return None
    secondary = {**config, "methods": methods, "threshold": profile["thresholds"]["secondary_offline"]}
    scores = build_reports([r for r in rows if r["method"] in methods], labels, [], secondary, reviews)
    result = {"threshold": secondary["threshold"], "runs": {
        method: {repeat: row["detection"] for repeat, row in runs.items()}
        for method, runs in scores["runs"].items()
    }}
    if config["sample"] == "clean":
        result["clean_controls"] = clean_report(rows, secondary, sample_size)
    return result


def score(args, profile):
    directory = args.score_run
    with (directory / ".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        config = read_json(directory / "config.json")
        if (config["split"] != "test" or config["sample"] == "freeze"
                or config["contract_version"] != CONTRACT_VERSION
                or config["threshold"] != profile["thresholds"]["primary"]
                or not config["methods"] or set(config["methods"]) - set(BASE_METHODS)
                or config["repeats"] != profile["test_repeats"]
                or config.get("final_profile") != input_fingerprint(PROFILE)
                or config.get("source_lock") != input_fingerprint(SOURCE_MANIFEST)):
            raise ValueError("Expected checkpoints from the registered primary P0–P5 protocol")
        frozen = Path(config["frozen"]) if config["frozen"] else None
        jobs, paths, contrasts = load_job_inputs(config["sample"], frozen)
        if [input_fingerprint(p) for p in paths] != config["inputs"]:
            raise ValueError("Final input fingerprint mismatch")
        verify_release(("labels",))
        labels = load_labels(FILES["labels"], {job.case.case_id for job in jobs})
        reviews = merge_review_catalogue(load_jsonl(args.reviews) if args.reviews else [])
        work = list(schedule(SimpleNamespace(**config), jobs))
        rows = list(result_rows(directory, work))
        requests = [read_json(p) for p in sorted((directory / "requests").glob("*.json"))]
    metrics = build_reports(rows, labels, requests, config, reviews)
    metrics.update(checkpointed_trials=len(rows), scheduled_trials=len(work), contrasts=contrast_report(metrics, contrasts),
                   labels=input_fingerprint(FILES["labels"]),
                   independent_reviews=input_fingerprint(args.reviews) if args.reviews else None)
    if config["sample"] == "clean":
        metrics["clean_controls"] = clean_report(rows, config, len(jobs))
    if config["sample"] == "natural":
        initial = [read_json(p) for p in sorted((frozen / "requests").glob("*.json"))]
        metrics["shared_initialization_usage"] = usage_report(initial, read_json(frozen / "config.json"))
    if config["scope"] == "first-verdict":
        secondary = secondary_report(rows, labels, config, reviews, profile, len(jobs))
        if secondary is not None:
            metrics["secondary_detection_only"] = secondary
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "report.json", metrics)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--confirm-final-test", action="store_true")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--live", action="store_true")
    actions.add_argument("--score-run", type=Path)
    parser.add_argument("--sample", choices=("freeze", "natural", "controlled", "clean"), default="natural")
    parser.add_argument("--scope", choices=SCOPES, default="first-verdict")
    parser.add_argument("--methods", nargs="+", choices=BASE_METHODS)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--max-calls", type=int, default=0)
    parser.add_argument("--max-independent-calls", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args(argv)
    profile = read_json(PROFILE)
    if (profile["contract_version"] != CONTRACT_VERSION or tuple(profile["methods"]) != BASE_METHODS
            or profile["baseline_architecture"] != "c-split"):
        parser.error("Protocol profile does not match the implementation")
    if args.describe:
        print(json.dumps(profile, indent=2))
        return 0
    if not args.confirm_final_test or args.output_dir is None or not (args.live or args.score_run):
        parser.error("Test requires explicit --confirm-final-test, --output-dir and an action")
    if args.score_run:
        verify_source_lock()
        score(args, profile)
        return 0
    args.fresh = args.sample == "freeze"
    args.methods = args.methods or (["P0"] if args.fresh else profile["methods"])
    if args.reviews or len(set(args.methods)) != len(args.methods) or (args.fresh and args.methods != ["P0"]):
        parser.error("Live runs require unique registered methods; freeze uses P0")
    if args.sample == "natural" and args.frozen is None:
        parser.error("Natural evaluation requires --frozen")
    if args.frozen is not None and args.sample != "natural":
        parser.error("--frozen applies to natural only")
    verify_source_lock()
    if args.frozen and read_json(args.frozen / "config.json").get("final_profile") != input_fingerprint(PROFILE):
        raise ValueError("Natural arm requires a common freeze from this protocol")
    args.attempts = profile["max_attempts"]
    args.repeats = 1 if args.fresh else profile["test_repeats"]
    args.threshold = profile["thresholds"]["primary"]
    if args.fresh:
        args.scope = "end-to-end"
    jobs, paths, contrasts = load_job_inputs(args.sample, args.frozen)
    if len(jobs) != profile["samples"][args.sample]:
        raise ValueError("Sample size differs from the registration")
    maximum = request_ceiling(args, jobs)
    if args.max_calls < maximum or args.max_independent_calls < (
            len(jobs) * args.repeats if "P2" in args.methods else 0):
        parser.error(f"Approved budgets must cover the planned ceiling ({maximum} API calls total)")
    llm, jev = pinned_settings(profile, args.methods)
    if jev is not None:
        jev = jev.model_copy(update=profile["jev_prices_per_million"])
    config = config_for(args, paths, llm, jev)
    if args.frozen and config["llm"] != read_json(args.frozen / "config.json")["llm"]:
        raise ValueError("Current Luna configuration differs from the blind initialization")
    config.update(split="test", final_profile=input_fingerprint(PROFILE), test_runner=input_fingerprint(Path(__file__)),
                  source_lock=input_fingerprint(SOURCE_MANIFEST),
                  frozen=str(args.frozen.resolve()) if args.frozen else None,
                  inferential_exclude=sorted(pair["b"] for pair in contrasts.values()))
    return asyncio.run(execute(args, jobs, None, config, llm, jev))


if __name__ == "__main__":
    raise SystemExit(main())
