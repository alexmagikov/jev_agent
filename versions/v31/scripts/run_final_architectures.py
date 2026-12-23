"""Registered test supplement. A1 is linked from a verified P5 run, never queried."""
import argparse
import asyncio
import fcntl
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import httpx2
from typesafe_sdk import AsyncTypeSafeClient, TypeSafeError

from scripts import run_final_test as primary
from scripts.audit_jev import AuditDecisionModel
from scripts.run_decision_architectures import accounting, run_key
from scripts.run_final_verifier import FILES, load_job_inputs, pinned_settings, verify_release
from scripts.run_research import ROOT, locked_run, result_rows, schedule
from src.audit_scoring import round_error_scores
from src.client import decision_sdk_options
from src.decision_architectures import evaluate, prepared_plan
from src.extraction import prepare_fields
from src.main import load_labels
from src.request_budget import APICallBudgetError
from src.research_journal import ResearchJournal, load_jsonl, read_json, write_json
from src.research_scoring import controlled_report, merge_review_catalogue, natural_detection
from src.run_artifacts import input_fingerprint, public_settings
from src.verification import VerificationError, VerificationResponse

PROFILE = ROOT / "configs/final-study-v3.json"
MANIFEST = PROFILE.with_suffix(".sha256")
METHODS = ("A0", "A1", "A3")
LIVE = ("A0", "A3")
THRESHOLD = .8


def verify_registration():
    primary.verify_source_lock()
    for line in MANIFEST.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if input_fingerprint(ROOT / name)["sha256"] != digest:
            raise ValueError(f"Registered supplement fingerprint mismatch: {name}")


def reuse_verdict(row, record, job, dt, proposal, fields, model):
    if (row["status"] != "complete" or len(row["verdicts"]) != 1
            or row["seed_proposal"] != proposal.model_dump(mode="json")):
        raise ValueError(f"Invalid source P5 checkpoint: {row['key']}")
    prepared = fields.model_dump(mode="json")
    initial = row["initial"]
    if initial["document_type"] != dt or prepared != {
        name: {k: v for k, v in field.items() if k != "validation_status"}
        for name, field in initial["fields"].items()
    }:
        raise ValueError(f"P5 prepared candidate differs: {row['key']}")
    state, questions = prepared_plan("A1", job.case.messages, dt, proposal, fields)["baseline"]
    verdict = row["verdicts"][0]
    raw = verdict["raw"]
    body = json.loads(record["request_body"])
    response = json.loads(record["response"]["body"])
    if (record["trial"] != row["key"] or record["phase"] != "verification"
            or record["response"]["status_code"] != 200 or response["model"] != model
            or (body["state"], body["questions"]) != (state, questions)
            or (raw["state"], raw["questions"]) != (state, questions)
            or VerificationResponse.model_validate(response).model_dump(mode="json")["answers"] != raw["answers"]):
        raise ValueError(f"P5 request or response differs: {row['key']}")
    scores = {}
    for group in round_error_scores(raw, prepared).values():
        for key, probability in group.items():
            path = key.split("::", 1)[0]
            scores[path] = max(scores.get(path, 0), probability)
    if scores != verdict["scores"]:
        raise ValueError(f"P5 score mismatch: {row['key']}")
    return {"scores": scores, "raw": {"verification": raw}}


def source_run(directory, study, profile):
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        config_file, terminal_file = directory / "config.json", directory / "report.json"
        config, terminal = read_json(config_file), read_json(terminal_file)
        if (config["split"] != "test" or config["scope"] != "first-verdict" or config["fresh"]
                or config["sample"] not in study["samples"] or "P5" not in config["methods"]
                or config["threshold"] != study["threshold"] or config["repeats"] != study["repeats"]
                or config["contract_version"] != profile["contract_version"]
                or config["final_profile"] != input_fingerprint(primary.PROFILE)
                or config["source_lock"] != input_fingerprint(primary.SOURCE_MANIFEST)
                or terminal["config"] != config or terminal["stop"] is not None
                or terminal["checkpointed_trials"] != terminal["scheduled_trials"]):
            raise ValueError("A completed first-verdict P5 arm from the registered primary run is required")
        sample = config["sample"]
        frozen = Path(config["frozen"]) if config["frozen"] else None
        jobs, inputs, _ = load_job_inputs(sample, frozen)
        if config["inputs"] != [input_fingerprint(p) for p in inputs]:
            raise ValueError("Frozen input fingerprints differ from P5")
        if terminal["scheduled_trials"] != len(jobs) * len(config["methods"]) * config["repeats"]:
            raise ValueError("P5 parent matrix size differs")
        work = list(schedule(SimpleNamespace(methods=["P5"], repeats=config["repeats"]), jobs))
        rows = list(result_rows(directory, work))
        if len(rows) != len(work):
            raise ValueError("Missing P5 checkpoints")
        records = defaultdict(list)
        for path in sorted((directory / "requests").glob("*.json")):
            record = read_json(path)
            if (record["trial"].endswith("-P5") and record["response"]
                    and record["response"]["status_code"] == 200):
                records[record["trial"]].append((path, record))
        references, workload, reused = [], [], []
        fingerprints = [input_fingerprint(p) for p in (config_file, terminal_file)]
        for row, (_, repeat, job, _) in zip(rows, work, strict=True):
            fingerprints.append(input_fingerprint(directory / "trials" / (row["key"] + ".json")))
            key = run_key(sample, repeat, job, "A1")
            reference = {**row, "key": key, "sample": sample, "method": "A1", "verdicts": [],
                         "reuse_from": row["key"]}
            references.append(reference)
            if not row["verdicts"]:
                continue
            if len(records[row["key"]]) != 1 or job.seed is None or job.seed[1] is None:
                raise ValueError(f"Expected exactly one successful saved P5 request: {row['key']}")
            path, record = records[row["key"]][0]
            decision, proposal = job.seed
            dt = decision.document_type
            fields = prepare_fields(proposal, job.case.messages, dt)
            reference["verdicts"] = [reuse_verdict(row, record, job, dt, proposal, fields, profile["models"]["jev"])]
            reference["request_file"] = input_fingerprint(path)
            fingerprints.append(reference["request_file"])
            reused.append({**record, "trial": key})
            order = LIVE if (len(workload) // 2 + repeat) % 2 else LIVE[::-1]
            workload.extend((run_key(sample, repeat, job, method), reference, job, dt, proposal, fields, method)
                            for method in order)
    return config, jobs, references, workload, reused, fingerprints


async def run_live(args, config, references, work, settings):
    with locked_run(args.output_dir, config, args.resume):
        trials = args.output_dir / "trials"
        journal = ResearchJournal(args.output_dir, maximum=args.max_calls, independent_maximum=0)
        for row in references:
            file = trials / (row["key"] + ".json")
            if not file.exists():
                write_json(file, row)
            elif read_json(file) != row:
                raise ValueError("Altered A1 checkpoint")
        stop = None
        async with httpx2.AsyncClient(event_hooks=journal.hooks) as http:
            async with AsyncTypeSafeClient(**decision_sdk_options(settings, max_retries=0), http_client=http) as sdk:
                client = AuditDecisionModel(sdk)
                client.name = settings.model
                for key, ref, job, dt, proposal, fields, method in work:
                    file = trials / (key + ".json")
                    if file.exists():
                        continue
                    journal.trial = key
                    started = perf_counter()
                    row = {k: v for k, v in ref.items() if k not in ("reuse_from", "request_file")}
                    row.update(key=key, method=method, verdicts=[])
                    try:
                        scores, raw = await evaluate(method, job.case.messages, dt, proposal, fields, client, journal.phase)
                        row.update(status="complete", verdicts=[{"scores": scores, "raw": raw}])
                    except VerificationError:
                        row.update(status="failed_verdict")
                    except (TypeSafeError, httpx2.HTTPError, APICallBudgetError) as error:
                        stop = {"error": type(error).__name__, "trial": key}
                        break
                    row["elapsed_seconds"] = perf_counter() - started
                    write_json(file, row)
                    print(key, row["status"], flush=True)
        completed = sum((trials / (item[0] + ".json")).is_file() for item in work)
        write_json(args.output_dir / "report.json", {"scheduled_live": len(work), "completed_live": completed,
                                                    "http_attempts": journal.used, "stop": stop})
    return int(stop is not None)


def identity(row):
    return row["case_id"], row["variant"]


def comparison(rows, config, labels, reviews, all_requests, reused):
    models = {json.loads(r["response"]["body"])["model"] for r in all_requests
              if r["response"] and r["response"]["status_code"] == 200}
    if models - {config["decision"]["model"]}:
        raise ValueError(f"Provider returned an unregistered model: {models}")
    result = {}
    for repeat in range(1, config["repeats"] + 1):
        group = {m: [r for r in rows if r["repeat"] == repeat and r["method"] == m] for m in METHODS}
        valid = {m: {identity(r) for r in entries if r["verdicts"]} for m, entries in group.items()}
        common = set.intersection(*valid.values())
        result[str(repeat)] = {}
        for method, entries in group.items():
            paired = [r for r in entries if identity(r) in common]
            source = reused if method == "A1" else all_requests
            key_prefix = f"r{repeat:03d}-"
            usage = accounting([r for r in source if r["trial"].startswith(key_prefix)
                                and r["trial"].endswith("-" + method)])
            if config["sample"] == "controlled":
                metrics = controlled_report(paired, labels, THRESHOLD, True, sweep=False)
            else:
                metrics = natural_detection(paired, labels, reviews, THRESHOLD, True, sweep=False)
                if config["sample"] == "clean":
                    metrics["clean_documents_without_flags"] = sum(
                        max(r["verdicts"][0]["scores"].values(), default=0) < THRESHOLD for r in paired)
            result[str(repeat)][method] = {"planned_candidates": len(group["A1"]),
                                           "valid_verdicts": len(valid[method]), "paired_candidates": len(paired),
                                           "usage": usage, "incremental_usd": 0 if method == "A1" else usage["usd"],
                                           "paired_candidate_seconds_median": median(
                                               r["elapsed_seconds"] for r in paired) if paired else None,
                                           "metrics": metrics}
    return result


def score(args, config, jobs, references, work, reused):
    with (args.score_run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        if read_json(args.score_run / "config.json") != config:
            raise ValueError("Supplement configuration or P5 archive changed")
        terminal = read_json(args.score_run / "report.json")
        if terminal["stop"] is not None or terminal["completed_live"] != len(work):
            raise ValueError("Resume the supplementary run before scoring")
        checkpoints = args.score_run / "trials"
        for row in references:
            if read_json(checkpoints / (row["key"] + ".json")) != row:
                raise ValueError("Altered A1 checkpoint")
        live_rows = []
        for key, reference, *_, method in work:
            row = read_json(checkpoints / (key + ".json"))
            if (row["key"], row["method"], row["repeat"], row["sample"], identity(row), row["initial"]) != (
                    key, method, reference["repeat"], reference["sample"], identity(reference), reference["initial"]):
                raise ValueError(f"Checkpoint identity or initial candidate differs: {key}")
            live_rows.append(row)
        requests = [read_json(p) for p in sorted((args.score_run / "requests").glob("*.json"))]
        allowed = {item[0] for item in work}
        if any(r["trial"] not in allowed for r in requests):
            raise ValueError("Unexpected paid request in the supplement")
    verify_release(("labels",))
    labels = load_labels(FILES["labels"], {j.case.case_id for j in jobs})
    reviews = merge_review_catalogue(load_jsonl(args.reviews) if args.reviews else [])
    report = comparison([*references, *live_rows], config, {r["case_id"]: r for r in labels}, reviews, requests, reused)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "report.json", {"config": config, "runs": report,
                                                "independent_reviews": input_fingerprint(args.reviews) if args.reviews else None,
                                                "incremental_usage": accounting(requests)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--confirm-final-test", action="store_true")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--live", action="store_true")
    actions.add_argument("--score-run", type=Path)
    parser.add_argument("--p5-run", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args(argv)
    registration = read_json(PROFILE)
    if args.describe:
        print(json.dumps(registration, indent=2))
        return 0
    if not (args.confirm_final_test and args.output_dir and args.p5_run and (args.live or args.score_run)):
        parser.error("Explicit confirmation, P5 archive, action and output directory are required")
    if args.live and (args.max_calls is None or args.reviews) or args.score_run and (args.resume or args.max_calls is not None):
        parser.error("--max-calls is required for live; --reviews is offline; resume applies to live")
    verify_registration()
    profile = read_json(primary.PROFILE)
    study = registration["architecture_supplement"]
    if (registration["primary_profile"] != str(primary.PROFILE.relative_to(ROOT))
            or tuple(study["methods"]) != METHODS or tuple(study["live_methods"]) != LIVE
            or study["threshold"] != THRESHOLD):
        raise ValueError("Architecture registration differs from the runner")
    parent, jobs, refs, work, reused, files = source_run(args.p5_run, study, profile)
    maximum = args.max_calls if args.live else read_json(args.score_run / "config.json")["max_calls"]
    config = {"protocol": input_fingerprint(PROFILE), "source_lock": input_fingerprint(MANIFEST),
              "p5_run": str(args.p5_run.resolve()), "p5_fingerprints": files, "sample": parent["sample"],
              "scope": "first-verdict", "split": "test", "methods": list(METHODS), "threshold": THRESHOLD,
              "repeats": study["repeats"], "max_calls": maximum, "decision": parent["decision"]}
    if args.score_run:
        score(args, config, jobs, refs, work, reused)
        return 0
    if maximum < len(work):
        parser.error(f"Approved call ceiling must cover {len(work)} A0/A3 requests")
    _, settings = pinned_settings(profile, ["P5"])
    settings = settings.model_copy(update=profile["jev_prices_per_million"])
    if {**public_settings(settings), "base_url": settings.base_url} != parent["decision"]:
        raise ValueError("Current decision settings differ from P5")
    return asyncio.run(run_live(args, config, refs, work, settings))


if __name__ == "__main__":
    raise SystemExit(main())
