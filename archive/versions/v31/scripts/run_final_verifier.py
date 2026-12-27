"""Sealed final protocol. --describe is offline and does not open test inputs."""
import argparse
import asyncio
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.jev_probe_pairs import prepare_probe_variants
from scripts.run_research import DATA, ROOT, Job, config_for, execute, request_ceiling, result_rows, schedule
from src.extraction import prepare_fields
from src.field_rules import CONTRACT_VERSION
from src.hybrid_verifier import HYBRID_ID
from src.main import load_cases, load_labels
from src.metrics import exact_document
from src.pipeline import DocumentTypeDecision
from src.research_journal import load_jsonl, read_json, write_json
from src.research_methods import METHODS, PROBABILISTIC, SCOPES
from src.research_scoring import build_reports, merge_review_catalogue, usage_report
from src.run_artifacts import input_fingerprint
from src.schemas.extraction_schemas import ExtractionProposal
from src.settings import DecisionModelSettings, LLMSettings

PROFILE = ROOT / "configs/final-verifier-v1.json"
FILES = {name: DATA / filename for name, filename in {
    "cases": "cases_v3_test.jsonl", "labels": "labels_v3_test.jsonl", "plan": "v3.plan.jsonl",
    "pairs": "jev_probe_pairs_test.jsonl", "clean": "jev_clean_controls_test.jsonl",
}.items()}
MANIFEST = DATA / "test-sha256.txt"
SOURCE_MANIFEST = ROOT / "configs/final-verifier-v1.sha256"


def verify_source_lock():
    for line in SOURCE_MANIFEST.read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            if input_fingerprint(ROOT / name)["sha256"] != digest:
                raise ValueError(f"Registered source fingerprint mismatch: {name}")


def verify_release(keys):
    declared = {name: digest for digest, name in
                (line.split(maxsplit=1) for line in MANIFEST.read_text().splitlines() if line.strip())}
    paths = [FILES[key] for key in keys]
    for path in paths:
        if declared[str(path.relative_to(ROOT))] != input_fingerprint(path)["sha256"]:
            raise ValueError(f"Released input fingerprint mismatch: {path.name}")
    return paths


def frozen_jobs(cases, frozen, *, expected_case_hash):
    index = {case.case_id: case for case in cases}
    config = read_json(frozen / "config.json")
    terminal = read_json(frozen / "report.json")
    if (config["split"] != "test" or config["sample"] != "freeze" or config["methods"] != ["P0"]
            or config["repeats"] != 1 or terminal.get("stop") is not None
            or terminal["checkpointed_trials"] != len(cases)
            or config["inputs"][0]["sha256"] != expected_case_hash):
        raise ValueError("Initial candidate run is incomplete or used different input")
    results, paths = [], [frozen / "config.json", frozen / "report.json"]
    for cid, case in index.items():
        path = frozen / "trials" / f"r001-{cid}-natural-P0.json"
        row = read_json(path)
        if (row["case_id"], row["repeat"], row["method"], row["variant"]) != (cid, 1, "P0", "natural"):
            raise ValueError(f"Frozen checkpoint identity differs: {cid}")
        paths.append(path)
        decision = DocumentTypeDecision.model_validate(row["decision"]) if row.get("decision") else None
        raw = row.get("seed_proposal")
        if decision and decision.document_type == "none":
            results.append(Job(case, (decision, None)))
        elif raw and decision:
            proposal = ExtractionProposal.model_validate(raw)
            fields = prepare_fields(proposal, case.messages, decision.document_type).model_dump(mode="json")
            initial = row["initial"]
            observed = {name: {k: v for k, v in field.items() if k != "validation_status"}
                        for name, field in initial["fields"].items()}
            if fields != observed or decision.document_type != initial["document_type"]:
                raise ValueError(f"Frozen prepared fields differ: {cid}")
            results.append(Job(case, (decision, proposal)))
        else:
            results.append(Job(case, None, unavailable_seed=True))
    return results, paths


def load_job_inputs(sample, frozen):
    keys = {"freeze": ("cases",), "natural": ("cases", "plan"),
            "controlled": ("cases", "labels", "plan", "pairs"),
            "clean": ("cases", "labels", "clean")}[sample]
    paths = verify_release(keys)
    cases = load_cases(FILES["cases"], "test")
    if len(cases) != 150:
        raise ValueError("Expected 150 frozen test dialogues")
    if sample == "freeze":
        return [Job(c, None) for c in cases], paths, {}
    if sample == "natural":
        jobs, trace = frozen_jobs(cases, frozen, expected_case_hash=input_fingerprint(FILES["cases"])["sha256"])
        plan = load_jsonl(FILES["plan"])
        contrasts = {}
        for row in plan:
            if row["split"] == "test" and (contrast := row.get("contrast")):
                contrasts.setdefault(contrast["pair"], {})[contrast["variant"]] = row["case_id"]
        if len(contrasts) != 10 or any(v.keys() != {"a", "b"} for v in contrasts.values()):
            raise ValueError("Expected 10 paired dialogue contrasts")
        return jobs, [*paths, *trace], contrasts

    by_id = {c.case_id: c for c in cases}
    labels = load_labels(FILES["labels"], set(by_id))
    gold = {label["case_id"]: label for label in labels}
    if sample == "controlled":
        plans = [row for row in load_jsonl(FILES["plan"]) if row["split"] == "test"]
        variants = prepare_probe_variants(load_jsonl(FILES["pairs"]),
                                           [c.model_dump(mode="json") for c in cases], labels, plans, split="test")
        if len(variants) != 80:
            raise ValueError("Expected 40 controlled pairs")
        jobs = []
        for i in range(0, len(variants), 2):
            clean, wrong = variants[i:i+2]
            for row in ((clean, wrong) if (i // 2) % 2 == 0 else (wrong, clean)):
                jobs.append(Job(by_id[row["case_id"]],
                                (DocumentTypeDecision(document_type=row["document_type"], confidence=1),
                                 ExtractionProposal.model_validate(row["proposal"])),
                                "correct" if row is clean else "wrong", row["target_path"], wrong["kind"]))
        return jobs, paths, {}

    jobs = []
    for row in load_jsonl(FILES["clean"]):
        cid = row["case_id"]
        label, case = gold[cid], by_id[cid]
        dt = label["document_type"]
        proposal = ExtractionProposal.model_validate({"fields": row["correct"]})
        checked = prepare_fields(proposal, case.messages, dt).model_dump(mode="json")
        if not exact_document(label, {"document_type": dt, "fields": checked}, allow_aliases=True):
            raise ValueError(f"Clean control differs from reference: {cid}")
        jobs.append(Job(case, (DocumentTypeDecision(document_type=dt, confidence=1), proposal)))
    if len(jobs) != 5 or len({job.case.case_id for job in jobs}) != 5:
        raise ValueError("Expected five independent correct controls")
    return jobs, paths, {}


def pinned_settings(profile, methods):
    llm = LLMSettings().model_copy(update={
        **profile["luna_settings"], "max_retries": 0, "rate_limit_retries": 0,
        "opencode_session": None, "min_request_interval_seconds": 0,
    })
    jev = DecisionModelSettings().model_copy(update={
        "max_retries": 0, "timeout_seconds": profile["jev_timeout_seconds"],
    }) if set(methods) & {"P5", "HJ"} else None
    if (llm.model != profile["models"]["luna"] or llm.prompt_language != profile["prompt_language"]
            or jev is not None and jev.model != profile["models"]["jev"]):
        raise ValueError("Model or extraction language does not match the protocol")
    return llm, jev


def contrast_report(reports, contrasts):
    if not contrasts:
        return {}
    result = {}
    for method, runs in reports["runs"].items():
        result[method] = {}
        for repeat, report in runs.items():
            correctness = report["quality"]["all"]["correctness"]
            comparisons = {}
            for mode, flags in correctness.items():
                rows = {}
                for group, pair in contrasts.items():
                    a, b = flags[pair["a"]], flags[pair["b"]]
                    rows[group] = False if False in (a, b) else None if None in (a, b) else True
                comparisons[mode] = {"both_correct": sum(v is True for v in rows.values()),
                                     "unresolved": sum(v is None for v in rows.values()),
                                     "false": sum(v is False for v in rows.values()), "pairs": rows}
            result[method][repeat] = comparisons
    return result


def clean_report(rows, config, planned):
    results = {}
    for method in config["methods"]:
        results[method] = {}
        for repeat in range(1, config["repeats"] + 1):
            scores = [row["verdicts"][0]["scores"] for row in rows
                      if (row["method"], row["repeat"]) == (method, repeat) and row["verdicts"]]
            flags = sum(any(p >= config["threshold"] for p in document.values()) for document in scores)
            results[method][str(repeat)] = {"planned": planned, "scored": len(scores),
                                            "scored_without_remarks": len(scores) - flags,
                                            "false_positive_documents": flags}
    return results


def score(args, profile):
    directory = args.score_run
    with (directory / ".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        config = read_json(directory / "config.json")
        if config["split"] != "test" or config["sample"] == "freeze" or config["contract_version"] != CONTRACT_VERSION:
            raise ValueError("Expected a final evaluation run, not the blind freeze")
        if config["final_profile"]["sha256"] != input_fingerprint(PROFILE)["sha256"]:
            raise ValueError("Study profile differs")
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
    if config["scope"] == "first-verdict" and config["threshold"] == profile["thresholds"]["primary"]:
        secondary = {**config, "threshold": profile["thresholds"]["dev_secondary"]}
        rescore = build_reports(rows, labels, [], secondary, reviews)
        metrics["secondary_detection_only"] = {
            "threshold": secondary["threshold"], "runs": {
                method: {repeat: row["detection"] for repeat, row in runs.items()}
                for method, runs in rescore["runs"].items()},
        }
        if config["sample"] == "clean":
            metrics["secondary_detection_only"]["clean_controls"] = clean_report(rows, secondary, len(jobs))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "report.json", metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--confirm-final-test", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--sample", choices=("freeze", "natural", "controlled", "clean"), default="natural")
    parser.add_argument("--scope", choices=SCOPES, default="first-verdict")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--secondary", action="store_true", help="Separate end-to-end arm at locked dev threshold")
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--max-calls", type=int, default=0)
    parser.add_argument("--max-independent-calls", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-run", type=Path)
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args()
    profile = read_json(PROFILE)
    if profile["architecture_id"] != HYBRID_ID or profile["contract_version"] != CONTRACT_VERSION:
        parser.error("Protocol profile does not match the implementation")
    if args.describe:
        print(json.dumps(profile, indent=2))
        return 0
    if not args.confirm_final_test or args.output_dir is None:
        parser.error("Final evaluation and scoring require explicit --confirm-final-test and --output-dir")
    verify_source_lock()
    if args.score_run:
        if args.live:
            parser.error("--score-run is offline")
        score(args, profile)
        return 0
    if not args.live or args.reviews or len(set(args.methods)) != len(args.methods):
        parser.error("Live final evaluation requires --live and unique methods")
    if args.sample == "natural" and args.frozen is None:
        parser.error("Natural evaluation requires --frozen")
    if args.secondary and (args.scope != "end-to-end" or args.sample == "freeze"
                           or set(args.methods) - set(PROBABILISTIC)):
        parser.error("Secondary threshold is a separate probabilistic end-to-end arm")
    args.attempts = profile["max_attempts"]
    args.fresh = args.sample == "freeze"
    args.repeats = 1 if args.fresh else profile["test_repeats"]
    args.threshold = profile["thresholds"]["dev_secondary" if args.secondary else "primary"]
    if args.fresh:
        args.methods, args.scope = ["P0"], "end-to-end"
    jobs, paths, contrasts = load_job_inputs(args.sample, args.frozen)
    maximum = request_ceiling(args, jobs)
    if args.max_calls < maximum or args.max_independent_calls < (
            len(jobs) * args.repeats if "P2" in args.methods else 0):
        parser.error(f"Approved budgets must cover the planned ceiling ({maximum} API calls total)")
    llm, jev = pinned_settings(profile, args.methods)
    config = config_for(args, paths, llm, jev)
    if args.sample == "natural" and config["llm"] != read_json(args.frozen / "config.json")["llm"]:
        raise ValueError("Current Luna configuration differs from the blind initialization")
    config.update(split="test", final_profile=input_fingerprint(PROFILE), test_runner=input_fingerprint(Path(__file__)),
                  source_lock=input_fingerprint(SOURCE_MANIFEST),
                  frozen=str(args.frozen.resolve()) if args.frozen else None,
                  inferential_exclude=sorted(pair["b"] for pair in contrasts.values()))
    return asyncio.run(execute(args, jobs, None, config, llm, jev))


if __name__ == "__main__":
    raise SystemExit(main())
