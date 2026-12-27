"""One authorized round of the registered parallel v4 final v3.1 study."""
import argparse
import asyncio
import fcntl
import hashlib
import json
import math
import platform
import subprocess
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import httpx2
from typesafe_sdk import AsyncTypeSafeClient, TypeSafeError

from archive.scripts.dataset import audit_dataset_v3_test
from archive.experiments import run_final_architectures
from archive.experiments import run_final_test
from scripts.shared.audit_jev import AuditDecisionModel
from archive.experiments.final_study_transport import Budget, CURRENT, JournalTransport, ProviderStop, ReplayMissing, receipts
from archive.experiments.run_final_verifier import FILES, MANIFEST, load_job_inputs, pinned_settings
from archive.scripts.history.run_research import ROOT
from scripts.shared.paths import verify_registered
from src.providers.jev import decision_sdk_options
from src.verification.architectures import evaluate
from src.extraction.fields import prepare_fields
from src.providers.llm import LLMError
from src.verification.llm import LLMDecisionClient
from src.pipeline import DocumentTypeDecision, PipelineError
from src.research.journal import ResearchExtractor, load_jsonl, read_json, write_json
from src.research.methods import BASE_METHODS, Trial, run_trial
from src.providers.budget import APICallBudgetError
from src.run_artifacts import input_fingerprint, public_settings, write_text_atomic
from src.schemas.extraction_schemas import ExtractionError, ExtractionProposal
from src.verification.checks import VerificationError

PROTOCOL = ROOT / "archive/configs/final-study-v4.json"
REGISTRATION = PROTOCOL.with_suffix(".sha256")
SLICES = ("natural", "controlled", "clean")
ARCHITECTURES = ("A0", "A1", "A3")
LUNA_VERDICTS = ("P1", "P2", "P3", "P4")
THRESHOLD = .8
TECHNICAL = (LLMError, PipelineError, ExtractionError, VerificationError, TypeSafeError, httpx2.HTTPError,
             ReplayMissing, TimeoutError)


@dataclass(frozen=True)
class Task:
    round: int
    sample: str
    mode: str
    method: str
    job: object

    @property
    def key(self):
        return f"r{self.round:03d}-{self.job.case.case_id}-{self.job.variant}-{self.method}"

    def location(self, root):
        return root / self.sample / self.mode / self.key


def preflight():
    run_final_test.verify_source_lock()
    run_final_architectures.verify_registration()
    for manifest in (MANIFEST, REGISTRATION, ROOT / "archive/configs/decision-architectures-dev-20261205.sha256"):
        verify_registered(manifest, f"{manifest.name}: registered file changed")
    audit_dataset_v3_test.main()


def definition(args, old):
    requested = {"methods": args.methods, "slices": args.slices, "architectures": args.architectures,
                 "luna_first_verdict": args.luna_first_verdict}
    defaults = {"methods": list(BASE_METHODS), "slices": list(SLICES), "architectures": list(ARCHITECTURES),
                "luna_first_verdict": "reuse"}
    if old:
        for key, value in requested.items():
            if value is not None and value != old[key]:
                raise ValueError(f"Frozen study option differs: {key}")
        return {key: old[key] for key in defaults}
    return {key: defaults[key] if value is None else value for key, value in requested.items()}


def model_settings():
    primary = read_json(run_final_test.PROFILE)
    llm, jev = pinned_settings(primary, ("P5",))
    # Monetary estimates use the local configuration, explicitly registered fallback only for missing prices.
    from src.settings import LLMSettings
    local = LLMSettings()
    llm = llm.model_copy(update={p: getattr(local, p) if getattr(local, p) is not None else getattr(llm, p)
                                 for p in ("input_price_per_million", "output_price_per_million",
                                           "min_request_interval_seconds")})
    jev = jev.model_copy(update={p: val for p, val in primary["jev_prices_per_million"].items()
                                 if getattr(jev, p) is None})
    return llm, jev


def record_settings(settings):
    return {**public_settings(settings), "base_url": settings.base_url}


def fingerprints(files):
    return {str(p.relative_to(ROOT)): input_fingerprint(p)["sha256"] for p in files}


def freeze_definition(design, llm, jev):
    lockfiles = [PROTOCOL, REGISTRATION, MANIFEST, run_final_test.SOURCE_MANIFEST, ROOT / "archive/configs/final-study-v3.sha256",
                 Path(__file__).resolve(), ROOT / "archive/experiments/final_study_transport.py",
                 ROOT / "archive/experiments/final_study_analysis.py", ROOT / "archive/docs/final-study-v4.md"]
    release = [ROOT / line.split(maxsplit=1)[1].replace("data/v3/", "data/archive/v3/") for line in MANIFEST.read_text().splitlines()]
    # The release seal checks the historical auditor, while this run records the auditor it executes.
    release.remove(ROOT / "scripts/audit_dataset_v3_test.py")
    release.append(Path(audit_dataset_v3_test.__file__).resolve())
    return {**design, "protocol": read_json(PROTOCOL), "fingerprints": fingerprints(lockfiles + release),
            "llm": record_settings(llm), "decision": record_settings(jev),
            "versions": {p: version(p) for p in ("httpx2", "typesafe-sdk", "pydantic", "pydantic-settings")},
            "python": platform.python_version()}


def git_state():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True)
    return {"commit": git("rev-parse", "HEAD").strip(), "status": git("status", "--porcelain"),
            "tracked_diff_sha256": hashlib.sha256(git("diff", "HEAD", "--binary").encode()).hexdigest()}


def work_for(round_number, sample, jobs, design):
    for job in jobs:
        for method in design["methods"]:
            yield Task(round_number, sample, "end-to-end", method, job)
            mode = "first-verdict-derived" if method in LUNA_VERDICTS and design["luna_first_verdict"] == "reuse" else "first-verdict"
            yield Task(round_number, sample, mode, method, job)
        for method in design["architectures"]:
            yield Task(round_number, sample, "architectures", method, job)


def seed_from(row):
    decision = DocumentTypeDecision.model_validate(row["decision"])
    return decision, ExtractionProposal.model_validate(row["seed_proposal"]) if row.get("seed_proposal") else None


def read_checkpoint(task, path):
    row = read_json(path)
    if (row["key"], row["round"], row["sample"], row["mode"], row["method"], row["case_id"], row["variant"]) != (
            task.key, task.round, task.sample, task.mode, task.method, task.job.case.case_id, task.job.variant):
        raise ValueError(f"Checkpoint identity differs: {path}")
    return row


class StudyJournal:
    # The existing ResearchExtractor only relies on phase(), which is task-local here.
    @contextmanager
    def phase(self, name):
        task = CURRENT.get()
        old = task["phase"]
        task["phase"] = name
        try:
            yield
        finally:
            task["phase"] = old


async def parallel(tasks, width, execute):
    submitted = perf_counter()
    pending = iter(tasks)
    stops = []

    async def worker():
        while not stops and (task := next(pending, None)) is not None:
            try:
                await execute(task, perf_counter() - submitted)
            except APICallBudgetError as error:
                stops.append(error)

    async with asyncio.TaskGroup() as group:
        for _ in range(width):
            group.create_task(worker())
    if stops:
        raise next((e for e in stops if isinstance(e, ProviderStop)), stops[0])


def contrasts():
    result = {}
    for row in load_jsonl(FILES["plan"]):
        if row["split"] == "test" and (contrast := row.get("contrast")):
            result.setdefault(contrast["pair"], {})[contrast["variant"]] = row["case_id"]
    return result


async def run_stage(tasks, root, width, llm, jev):
    async def execute(task, queued):
        checkpoint = task.location(root / "checkpoints").with_suffix(".json")
        if checkpoint.is_file():
            read_checkpoint(task, checkpoint)
            return
        stored = task
        if task.mode == "first-verdict-derived":
            stored = Task(task.round, task.sample, "end-to-end", task.method, task.job)
            if not stored.location(root / "checkpoints").with_suffix(".json").is_file():
                return
        directory = stored.location(root / "traces")
        directory.mkdir(parents=True, exist_ok=True)
        counters = {"id": stored.key, "directory": directory, "phase": None, "ordinal": 0, "reused_calls": 0,
                    "task_id": str(stored.location(Path())),
                    "provider_wait_seconds": 0., "offline": task.mode == "first-verdict-derived"}
        token = CURRENT.set(counters)
        job = task.job
        start = perf_counter()
        try:
            seed = tuple(x.model_copy(deep=True) if x is not None else None for x in job.seed) if job.seed else None
            try:
                if job.unavailable_seed:
                    data = asdict(Trial(status="unavailable_seed", failure_code="shared_initial_failure"))
                elif task.mode == "architectures":
                    decision, proposal = seed
                    if proposal is None:
                        data = asdict(Trial(decision=decision.model_dump(mode="json"), status="no_document"))
                    else:
                        fields = prepare_fields(proposal, job.case.messages, decision.document_type)
                        scores, raw = await evaluate(task.method, job.case.messages, decision.document_type, proposal,
                                                     fields, jev, StudyJournal().phase)
                        initial = {"document_type": decision.document_type, "fields": fields.model_dump(mode="json")}
                        data = asdict(Trial(initial=initial, prediction=None, verdicts=[{"scores": scores, "raw": raw}]))
                else:
                    scope = "first-verdict" if task.mode.startswith("first-verdict") else "end-to-end"
                    data = asdict(await run_trial(task.method, scope, job.case, seed, llm,
                                                  LLMDecisionClient(llm) if task.method == "P4" else jev,
                                                  StudyJournal().phase, attempts=2, threshold=THRESHOLD))
            except TECHNICAL as error:
                data = asdict(Trial(status="technical_failure", failure_code=getattr(error, "code", None)
                                    or getattr(error, "failure_reason", None) or type(error).__name__))
                if seed and task.mode != "architectures":
                    baseline = await run_trial("P0", "end-to-end", job.case, seed, llm, None, StudyJournal().phase)
                    data["initial"] = baseline.initial
                    data["seed_proposal"] = baseline.seed_proposal
                    if task.mode == "end-to-end" and task.method != "P0":
                        # A broken repair/recheck does not erase the already obtained first verdict.
                        old = counters.copy()
                        counters.update(offline=True, ordinal=0)
                        try:
                            first = await run_trial(task.method, "first-verdict", job.case, seed, llm,
                                                    LLMDecisionClient(llm) if task.method == "P4" else jev,
                                                    StudyJournal().phase, attempts=2, threshold=THRESHOLD)
                        except TECHNICAL:
                            pass
                        else:
                            data["verdicts"] = first.verdicts
                        finally:
                            counters.update(old)
            if (not counters["offline"] and any(int(p.name.split("-", 1)[0]) > counters["ordinal"]
                                                 for p in directory.glob("[0-9][0-9][0-9]-[12].json"))):
                raise ValueError("Archived task diverged before consuming its recorded requests")
            if counters["offline"] and data["verdicts"]:
                origin = read_checkpoint(stored, stored.location(root / "checkpoints").with_suffix(".json"))
                if origin["verdicts"] and (origin["initial"] != data["initial"]
                        or origin["verdicts"][0] != data["verdicts"][0]):
                    raise ValueError("Derived Luna verdict differs from end-to-end first verdict")
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            write_json(checkpoint, {**data, "key": task.key, "round": task.round, "repeat": 1, "sample": task.sample,
                                    "task_id": str(task.location(Path())),
                                    "mode": task.mode, "case_id": job.case.case_id, "variant": job.variant,
                                    "method": task.method, "target": job.target, "mechanism": job.mechanism,
                                    "elapsed_seconds": perf_counter() - start, "queue_seconds": queued,
                                    "provider_wait_seconds": counters["provider_wait_seconds"],
                                    "reused_calls": counters["reused_calls"],
                                    "origin": str(stored.location(Path("traces"))) if counters["offline"] else None})
        finally:
            CURRENT.reset(token)

    await parallel(tasks, width, execute)


def frozen_candidates(tasks, root):
    rows, jobs = [], []
    for task in tasks:
        row = read_checkpoint(task, task.location(root / "checkpoints").with_suffix(".json"))
        valid = bool(row["decision"] and row["initial"] is not None)
        job = task.job
        jobs.append(replace(job, seed=seed_from(row) if valid else None, unavailable_seed=not valid))
        rows.append(row)
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path = root / "candidates.jsonl"
    if path.exists() and path.read_text() != data:
        raise ValueError("Frozen candidate set changed")
    if not path.exists():
        write_text_atomic(data, path)
    return jobs


async def execute_round(root, args, settings, design, cohorts, delegates=None):
    llm_cfg, jev_cfg = settings
    execution = root / "execution.json"
    previous = read_json(execution) if execution.exists() else {"sessions": []}
    workflow = [Task(args.round, "natural", "freeze", "P0", j) for j in cohorts.get("natural", [])]
    prices = {name: tuple(Decimal(str(getattr(cfg, k))) for k in ("input_price_per_million", "output_price_per_million"))
              for name, cfg in zip(("luna", "jev"), settings, strict=True)}
    budget = Budget(root / "usage.json", args.budget_usd, prices, receipts(root / "traces"))
    transports = delegates or {name: httpx2.AsyncHTTPTransport(retries=0) for name in prices}
    start = perf_counter()
    state = "interrupted"
    try:
        async with (
            httpx2.AsyncClient(transport=JournalTransport("luna", transports["luna"], budget,
                              args.luna_concurrency, llm_cfg.min_request_interval_seconds)) as luna_http,
            httpx2.AsyncClient(transport=JournalTransport("jev", transports["jev"], budget,
                              args.jev_concurrency)) as jev_http,
            AsyncTypeSafeClient(**decision_sdk_options(jev_cfg, max_retries=0), http_client=jev_http) as sdk,
        ):
            llm = ResearchExtractor(llm_cfg, StudyJournal(), client=luna_http)
            jev = AuditDecisionModel(sdk)
            jev.name = jev_cfg.model
            await run_stage(workflow, root, args.concurrency, llm, jev)
            if workflow:
                cohorts = {**cohorts, "natural": frozen_candidates(workflow, root)}
            work = [t for sample, rows in cohorts.items() for t in work_for(args.round, sample, rows, design)]
            await run_stage((t for t in work if t.mode != "first-verdict-derived"), root, args.concurrency, llm, jev)
            await run_stage((t for t in work if t.mode == "first-verdict-derived"), root, args.concurrency, llm, jev)
        state = "complete" if budget.stop is None else "budget_stop"
    except ProviderStop:
        state = "provider_stop"
    except APICallBudgetError:
        state = "budget_stop"
    finally:
        previous["sessions"].append({"wall_seconds": perf_counter() - start, "status": state,
                                     "global": args.concurrency, "luna": args.luna_concurrency,
                                     "jev": args.jev_concurrency, "budget_usd": args.budget_usd})
        previous["status"] = state
        write_json(execution, previous)
    return state


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    for name in ("dry-run", "smoke-test", "live", "aggregate", "score", "close-study"):
        action.add_argument("--" + name, action="store_true")
    p.add_argument("--output", type=Path, default=Path("experiments/final-study"))
    p.add_argument("--round", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--split", choices=("test",), default="test")
    p.add_argument("--threshold", type=float, choices=(THRESHOLD,), default=THRESHOLD)
    p.add_argument("--methods", nargs="+", choices=BASE_METHODS)
    p.add_argument("--slices", nargs="+", choices=SLICES)
    p.add_argument("--architectures", nargs="*", choices=ARCHITECTURES)
    p.add_argument("--no-architectures", dest="architectures", action="store_const", const=[])
    p.add_argument("--luna-first-verdict", choices=("reuse", "independent"))
    p.add_argument("--reuse-luna-first-verdict", dest="luna_first_verdict", action="store_const", const="reuse")
    p.add_argument("--fresh-jev", action="store_true", help="Independent Jev calls are always enabled")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--budget-usd", type=float)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--luna-concurrency", type=int, default=8)
    p.add_argument("--jev-concurrency", type=int, default=8)
    p.add_argument("--reviews", type=Path)
    p.add_argument("--decision-note")
    return p


def main():
    from archive.experiments.final_study_analysis import aggregate, estimate, score_round, smoke_test

    p = parser()
    args = p.parse_args()
    if min(args.concurrency, args.luna_concurrency, args.jev_concurrency) < 1:
        p.error("Concurrency must be positive")
    if args.resume and not args.live:
        p.error("--resume requires --live")
    if args.live and (args.budget_usd is None or not math.isfinite(args.budget_usd) or args.budget_usd <= 0):
        p.error("Live rounds require an approved positive --budget-usd")
    if any(v is not None and len(set(v)) != len(v) for v in (args.methods, args.slices, args.architectures)):
        p.error("Duplicate methods or slices")
    if args.smoke_test:
        return asyncio.run(smoke_test())
    preflight()
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "protocol.json"
    root = args.output / f"round_{args.round:02d}"
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = read_json(protocol_path) if protocol_path.exists() else None
        closure = args.output / "closure.json"
        if args.close_study:
            if old is None or not args.decision_note or closure.exists():
                p.error("Closing requires an existing study, a reason, and no prior closure")
            write_json(closure, {"after_round": args.round, "reason": args.decision_note,
                                 "recorded_at": datetime.now(UTC).isoformat()})
            return 0
        if args.aggregate or args.score:
            if old is None:
                p.error("Missing study registration")
            return aggregate(args.output) if args.aggregate else score_round(root, old, args.reviews)
        design = definition(args, old)
        llm, jev = model_settings()
        frozen = freeze_definition(design, llm, jev)
        if old is not None and frozen != old:
            raise ValueError("Current code, input, or model configuration differs from the study")
        if args.dry_run:
            result = estimate(design, frozen, args)
            write_json(args.output / "dry-run.json", result)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        if args.reviews:
            p.error("Independent reviews are only supplied during offline scoring")
        if closure.exists():
            p.error("The study has been closed")
        if args.round > 1:
            prior = args.output / f"round_{args.round - 1:02d}" / "execution.json"
            if (old is None or not prior.is_file() or read_json(prior)["status"] != "complete"
                    or not prior.with_name("report.json").is_file()):
                p.error("A later round requires a completed previous round")
            if not args.resume and not args.decision_note:
                p.error("Record the decision to continue with --decision-note")
        if args.resume != root.is_dir():
            p.error("Existing round requires --resume and a new round must not use it")
        if old is None:
            write_json(protocol_path, frozen)
            write_json(args.output / "manifest.json", frozen["fingerprints"])
        if not args.resume:
            root.mkdir()
            write_json(root / "config.json", {"round": args.round, "study": frozen, "git": git_state(),
                                             "approved_budget_usd": args.budget_usd, "decision": args.decision_note})
        round_cfg = read_json(root / "config.json")
        if round_cfg["study"] != frozen or round_cfg["round"] != args.round:
            raise ValueError("Incompatible round registration")
        execution = root / "execution.json"
        if args.resume and execution.exists() and read_json(execution)["status"] == "complete":
            return 0 if (root / "report.json").is_file() else score_round(root, frozen, None)
        cohorts = {s: load_job_inputs("freeze" if s == "natural" else s, None)[0] for s in design["slices"]}
        state = asyncio.run(execute_round(root, args, (llm, jev), design, cohorts))
        if state == "complete":
            return score_round(root, frozen, None)
        print(f"Round {args.round}: {state}. See {root / 'usage.json'}")
        return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
