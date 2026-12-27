"""Run P0–P5 on dev. Default is an offline preflight. Use --live to send requests."""
import argparse
import asyncio
import fcntl
import json
from contextlib import AsyncExitStack, contextmanager
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from time import perf_counter
from types import SimpleNamespace

import httpx2
from typesafe_sdk import AsyncTypeSafeClient, TypeSafeError

from scripts.shared.paths import ROOT
from scripts.shared.audit_jev import AuditDecisionModel, load_initial_seeds
from archive.scripts.history.run_controlled_probes import preflight
from src.providers.jev import decision_sdk_options
from src.extraction.fields import prepare_fields
from src.extraction.rules import CONTRACT_VERSION
from src.verification.hybrid import HYBRID_ID, HybridVerifier, JevTypedClient, LunaTypedClient
from src.providers.llm import LLMError
from src.verification.llm import LLMDecisionClient
from src.main import InputCase, load_cases, load_labels
from src.pipeline import DocumentTypeDecision, PipelineError, PipelineRejectionError
from src.providers.budget import APICallBudgetError
from src.research.journal import ResearchExtractor, ResearchJournal, load_jsonl, read_json, write_json
from src.research.methods import BASE_METHODS, METHODS, SCOPES, run_trial
from src.research.scoring import build_reports, merge_review_catalogue
from src.run_artifacts import input_fingerprint, public_settings
from src.schemas.extraction_schemas import ExtractionError, ExtractionProposal
from src.settings import DecisionModelSettings, LLMSettings
from src.verification.checks import VerificationError

DATA = ROOT / "data/archive/v3"
DEFAULT_SEED = ROOT / "experiments/luna-v3-dev-full-20261201T183424Z/paired-trace.jsonl"


@dataclass(frozen=True)
class Job:
    case: InputCase
    seed: tuple[DocumentTypeDecision, ExtractionProposal | None] | None
    variant: str = "natural"
    target: str | None = None
    mechanism: str | None = None
    unavailable_seed: bool = False


def load_inputs(args):
    input_path, labels_path = DATA / "cases_v3.jsonl", DATA / "labels_v3.jsonl"
    cases = load_cases(input_path, "dev")
    if len(cases) != 50:
        raise ValueError("Expected the 50 fixed dev dialogues")
    paths = [input_path, labels_path, DATA / "dev-semantic-reviews.jsonl"]
    labels = load_labels(labels_path, {c.case_id for c in cases})
    by_id = {c.case_id: c for c in cases}
    if args.sample == "controlled":
        plan, pairs = DATA / "v3.plan.jsonl", DATA / "jev_probe_pairs_dev.jsonl"
        paths.extend([plan, pairs])
        probes = preflight([c.model_dump(mode="json") for c in cases], labels,
                           [r for r in load_jsonl(plan) if r["split"] == "dev"], load_jsonl(pairs))
        if len(probes) != 30:
            raise ValueError("Expected 15 controlled pairs")
        jobs = [Job(by_id[p["case_id"]], (DocumentTypeDecision(document_type=p["document_type"],
                                                              confidence=1, reason=""),
                                          p["proposal"]), p["variant"], p["path"], p["mechanism"])
                for p in probes]
    else:
        seeds = {}
        if not args.fresh:
            paths.append(args.seed_trace)
            seeds = load_initial_seeds(args.seed_trace, cases)
            prepared = [prepare_fields(proposal, by_id[cid].messages, decision.document_type)
                        for cid, (decision, proposal) in seeds.items() if proposal is not None]
            if len(prepared) != 46 or sum(len(x.model_dump()) for x in prepared) != 454:
                raise ValueError("Expected 46 frozen candidates and 454 root fields")
        jobs = [Job(c, seeds.get(c.case_id)) for c in cases]
    selected = {job.case.case_id for job in jobs}
    return jobs, [label for label in labels if label["case_id"] in selected], paths


def request_ceiling(args, jobs):
    initial = 2 * args.attempts if args.fresh else 0
    costs = {"P0": 0, "P1": 1, "P2": 1, "P3": 1, "P4": 1, "P5": 1, "HJ": 4, "HL": 4}
    if args.scope == "end-to-end" and args.attempts > 1:
        costs.update(P2=2, **dict.fromkeys(("P3", "P4", "P5"), 2 * args.attempts - 1))
        costs.update(dict.fromkeys(("HJ", "HL"), 5 * args.attempts - 1))
    candidates = sum(not job.unavailable_seed and (job.seed is None or job.seed[1] is not None) for job in jobs)
    return args.repeats * (candidates * sum(costs[m] for m in args.methods)
                           + initial * len(jobs) * len(args.methods))


def schedule(args, jobs):
    for repeat in range(1, args.repeats + 1):
        for index, job in enumerate(jobs):
            offset = (repeat - 1 + index) % len(args.methods)
            for method in args.methods[offset:] + args.methods[:offset]:
                key = f"r{repeat:03d}-{job.case.case_id}-{job.variant}-{method}"
                yield key, repeat, job, method


def result_rows(directory, work):
    for key, repeat, job, method in work:
        path = directory / "trials" / (key + ".json")
        if path.is_file():
            row = read_json(path)
            if (row["key"], row["repeat"], row["case_id"], row["variant"], row["method"]) != (
                    key, repeat, job.case.case_id, job.variant, method):
                raise ValueError(f"Checkpoint identity mismatch: {key}")
            yield row


@contextmanager
def locked_run(directory, config, resume):
    directory.mkdir(parents=True, exist_ok=resume)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = directory / "config.json"
        if resume:
            if read_json(path) != config:
                raise ValueError("Resume config differs from the original run")
        else:
            (directory / "trials").mkdir()
            write_json(path, config)
        yield


def config_for(args, paths, llm, decision):
    source = [*sorted((ROOT / "src").rglob("*.py")), Path(__file__).resolve(),
              ROOT / "scripts/shared/audit_jev.py", ROOT / "archive/scripts/history/run_controlled_probes.py",
              ROOT / "data/form_templates.json", ROOT / "uv.lock"]
    if set(args.methods) & {"HJ", "HL"}:
        source.extend(ROOT / name for name in (
            "archive/scripts/history/jev_scope_study.py", "archive/scripts/history/jev_contrastive_study.py", "archive/scripts/history/jev_improvement_study.py",
            "archive/configs/final-verifier-v1.json"))
    return {
        "schema_version": 1, "contract_version": CONTRACT_VERSION, "split": "dev",
        "sample": args.sample, "scope": args.scope, "fresh": args.fresh, "methods": args.methods,
        "attempts": args.attempts, "repeats": args.repeats, "threshold": args.threshold,
        "hybrid_architecture": HYBRID_ID if set(args.methods) & {"HJ", "HL"} else None,
        "budget": args.max_calls, "independent_budget": args.max_independent_calls,
        "llm": {**public_settings(llm), "base_url": llm.base_url, "custom_session_header": bool(llm.opencode_session)},
        "decision": {**public_settings(decision), "base_url": decision.base_url} if decision else None,
        "python": python_version(),
        "packages": {name: version(name) for name in ("pydantic", "pydantic-settings", "typesafe-sdk", "httpx2")},
        "inputs": [input_fingerprint(p) for p in paths], "source": [input_fingerprint(p) for p in source],
    }


async def execute(args, jobs, labels, config, llm_settings, decision_settings, *, catalogue=None):
    directory = args.output_dir
    work = list(schedule(args, jobs))
    with locked_run(directory, config, args.resume):
        journal = ResearchJournal(directory, maximum=args.max_calls, independent_maximum=args.max_independent_calls)
        done = {row["key"] for row in result_rows(directory, work)}
        stop = None
        try:
            async with AsyncExitStack() as stack:
                llm_http = await stack.enter_async_context(httpx2.AsyncClient(event_hooks=journal.hooks))
                llm = ResearchExtractor(llm_settings, journal, client=llm_http)
                verifiers = {"P4": LLMDecisionClient(llm, name=llm_settings.model)}
                if "HL" in args.methods:
                    verifiers["HL"] = HybridVerifier(verifiers["P4"], LunaTypedClient(llm))
                if decision_settings is not None:
                    jev_http = await stack.enter_async_context(httpx2.AsyncClient(event_hooks=journal.hooks))
                    sdk = await stack.enter_async_context(AsyncTypeSafeClient(
                        **decision_sdk_options(decision_settings, max_retries=0), http_client=jev_http))
                    jev = AuditDecisionModel(sdk)
                    jev.name = decision_settings.model
                    verifiers["P5"] = jev
                    if "HJ" in args.methods:
                        verifiers["HJ"] = HybridVerifier(jev, JevTypedClient(jev))
                for key, repeat, job, method in work:
                    if key in done:
                        continue
                    journal.trial = key
                    started = perf_counter()
                    try:
                        if job.unavailable_seed:
                            trial = {"status": "unavailable_seed", "failure_code": None, "initial": None,
                                     "prediction": None, "verdicts": []}
                        else:
                            trial = asdict(await run_trial(method, args.scope, job.case, job.seed, llm,
                                                          verifiers.get(method), journal.phase,
                                                          threshold=args.threshold, attempts=args.attempts))
                    except (PipelineRejectionError, ExtractionError) as error:
                        trial = {"status": "invalid_initial", "failure_code": getattr(error, "failure_reason", None),
                                 "initial": None, "prediction": None, "verdicts": []}
                    data = {**trial, "key": key, "repeat": repeat, "method": method,
                            "case_id": job.case.case_id, "variant": job.variant, "target": job.target,
                            "mechanism": job.mechanism, "elapsed_seconds": perf_counter() - started}
                    write_json(directory / "trials" / (key + ".json"), data)
                    print(f"{key} {data['status']} ({journal.used}/{args.max_calls} API)", flush=True)
        except (APICallBudgetError, LLMError, PipelineError, TypeSafeError, VerificationError) as error:
            stop = {"error_type": type(error).__name__, "trial": journal.trial}
        finally:
            rows = list(result_rows(directory, work))
            reports = {"config": config, "checkpointed_trials": len(rows)}
            if labels is not None:
                reviews = load_jsonl(DATA / "dev-semantic-reviews.jsonl") if catalogue is None else catalogue
                reports = build_reports(rows, labels, list(journal.requests()), config, reviews)
            reports.update(scheduled_trials=len(work), stop=stop)
            write_json(directory / "report.json", reports)
        if stop:
            print(json.dumps(stop), flush=True)
        return int(stop is not None)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", choices=SCOPES, default="first-verdict")
    p.add_argument("--sample", choices=("natural", "controlled"), default="natural")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(BASE_METHODS))
    p.add_argument("--seed-trace", type=Path, default=DEFAULT_SEED)
    p.add_argument("--fresh", action="store_true", help="Run the same LLM-only initialization recipe independently")
    p.add_argument("--attempts", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--threshold", type=float, default=.8)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--max-calls", type=int, default=0)
    p.add_argument("--max-independent-calls", type=int, default=0)
    p.add_argument("--llm-model", default="gpt-6-luna")
    p.add_argument("--jev-model", default="typesafe/jev-1.14")
    p.add_argument("--live", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--score-run", type=Path, help="Re-score saved checkpoints offline")
    p.add_argument("--reviews", type=Path, help="Additional independent reviews for --score-run")
    return p


def main():
    p = parser()
    args = p.parse_args()
    if args.score_run is not None:
        if args.live or args.resume or args.output_dir is None:
            p.error("--score-run requires a new --output-dir and runs offline")
        return score_saved_run(args.score_run, args.output_dir, args.reviews)
    if args.reviews is not None:
        p.error("--reviews requires --score-run")
    if args.fresh and (args.sample != "natural" or args.scope != "end-to-end"):
        p.error("--fresh requires natural end-to-end")
    if (args.repeats < 1 or len(set(args.methods)) != len(args.methods) or not 0 < args.threshold < 1
            or args.max_calls < 0 or args.max_independent_calls < 0):
        p.error("Invalid repeats, duplicate method, threshold or budget")
    jobs, labels, paths = load_inputs(args)
    ceiling = request_ceiling(args, jobs)
    print(f"Dev preflight: {len(jobs)} candidates/routes, {len(jobs) * len(args.methods) * args.repeats} trials, "
          f"up to {ceiling} API calls, including up to "
          f"{args.repeats * sum(j.seed is None or j.seed[1] is not None for j in jobs) if 'P2' in args.methods else 0} "
          "independent extractions")
    if not args.live:
        return 0
    if args.output_dir is None:
        p.error("--live requires --output-dir")
    llm = LLMSettings().model_copy(update={"max_retries": 0, "rate_limit_retries": 0})
    jev = DecisionModelSettings().model_copy(update={"max_retries": 0}) if set(args.methods) & {"P5", "HJ"} else None
    if llm.prompt_language != "ru" or llm.model != args.llm_model or jev is not None and jev.model != args.jev_model:
        p.error("Unexpected model or extraction language. This protocol requires RU.")
    return asyncio.run(execute(args, jobs, labels, config_for(args, paths, llm, jev), llm, jev))


def score_saved_run(directory, output, reviews):
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        config = read_json(directory / "config.json")
        if config["split"] != "dev" or config["contract_version"] != CONTRACT_VERSION:
            raise ValueError("This scoring entry point only supports v3.1 dev")
        args = SimpleNamespace(**config, seed_trace=Path(config["inputs"][-1]["path"]))
        jobs, labels, paths = load_inputs(args)
        if [input_fingerprint(p) for p in paths] != config["inputs"]:
            raise ValueError("Current data differs from the original run")
        work = list(schedule(args, jobs))
        requests = [read_json(p) for p in sorted((directory / "requests").glob("*.json"))]
        catalogue = merge_review_catalogue(load_jsonl(DATA / "dev-semantic-reviews.jsonl"),
                                           load_jsonl(reviews) if reviews else [])
        reports = build_reports(list(result_rows(directory, work)), labels, requests, config, catalogue)
    reports.update(scheduled_trials=len(work), rescored_from=str(directory.resolve()),
                   additional_reviews=input_fingerprint(reviews) if reviews else None)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "report.json", reports)
    print(output / "report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
