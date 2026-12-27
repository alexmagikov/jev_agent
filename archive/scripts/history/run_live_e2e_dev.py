"""One capped end-to-end run on the frozen natural RU dev candidates."""
import argparse
import asyncio
import fcntl
import json
from contextlib import AsyncExitStack
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import httpx2
from typesafe_sdk import AsyncTypeSafeClient, TypeSafeAPIConnectionError

from scripts.shared.audit_jev import AuditDecisionModel
from archive.experiments.run_final_verifier import PROFILE, pinned_settings, verify_source_lock
from archive.scripts.history.run_live_verifier_comparison import ConcurrentJournal, rates_for
from archive.scripts.history.run_research import DEFAULT_SEED, ROOT, config_for, load_inputs, request_ceiling, result_rows, schedule
from archive.scripts.history.resume_live_verifier_comparison import LunaWireAdapter, RecoveryBudget
from src.providers.jev import decision_sdk_options
from src.verification.hybrid import HybridVerifier, JevTypedClient, LunaTypedClient
from src.providers.llm import LLMUnavailableError
from src.verification.llm import LLMDecisionClient
from src.research.journal import ResearchExtractor, ResearchJournal, read_json, write_json
from src.research.methods import METHODS, run_trial
from src.providers.budget import APICallBudgetError
from src.run_artifacts import input_fingerprint

WORKERS = 8
HTTP_READ_SECONDS = 60
HISTORY = ROOT / "experiments/jev-live-verifier-20261205-r1/comparison.json"
REPAIR = ROOT / "experiments/v3-natural-luna-20261202T152108Z/report.json"
P0 = ROOT / ("experiments/v3-prompt-language-20261204-retry"
             "/ru.runs/20261204T124429.963037Z-72be216f/run.json")


def forecast(args, jobs, settings):
    earlier = read_json(HISTORY)["slices"]["natural"]["methods"]
    profile = read_json(P0)
    repair = read_json(REPAIR)["cost_comparison"]["phases"]["enhanced"]
    repair_rate = repair["cost_usd"] / repair["calls"]
    baseline_mean = profile["usage"]["llm"]["estimated_cost"] / profile["usage"]["llm"]["responses"]
    drafts = sum(job.seed[1] is not None for job in jobs)
    observed = sum(row["aggregate"]["usd"] for row in earlier.values())
    observed_followup = sum(
        row["by_threshold"]["0.80"]["any_flag"] * (row["aggregate"]["usd"] / drafts + repair_rate)
        for row in earlier.values())
    # P1/refine, P2/independent and at most one resolution, P3/judge use one
    # empirical Luna completion each as a planning proxy, not a quoted tariff.
    proxy_first = 3 * drafts * baseline_mean
    gross_expected = observed + observed_followup + proxy_first + drafts * baseline_mean * .5
    repairable = ("P3", "P4", "P5", "HJ", "HL")
    stress = 2 * observed + len(repairable) * drafts * repair_rate + 5 * drafts * baseline_mean
    luna_max_calls = drafts * (1 + 2 + 3 + 3 + 9 + 1 + 1)
    output_bound = (luna_max_calls * settings.max_output_tokens * settings.output_price_per_million / 1e6)
    return {
        "budget_usd": 1.0, "drafts": drafts, "syntactic_call_ceiling_without_retries": request_ceiling(args, jobs),
        "reference_first_verdict_four_verifiers_usd": observed,
        "expected_activity_proxy_usd": gross_expected, "all_drafts_repaired_stress_proxy_usd": stress,
        "luna_output_only_at_configured_token_max_usd": output_bound,
        "historic_repair_mean_usd": repair_rate, "historic_repair_calls": repair["calls"],
        "historic_luna_completion_proxy_usd": baseline_mean,
        "assumptions": "Observed costs at recorded tariffs. Stress allows all eligible repairs; token ceiling is a theoretical output-only case. The $1 per-request admission guard is authoritative.",
        "sources": [input_fingerprint(p) for p in (HISTORY, REPAIR, P0)],
    }


class E2EJournal(ConcurrentJournal):
    def __init__(self, directory, maximum, budget):
        super().__init__(directory, maximum, budget)
        self.independent_maximum = 52
        self.active = {}

    async def on_request(self, request):
        body = await request.aread()
        payload = json.loads(body)
        backend = "jev" if "questions" in payload else "luna"
        reserve = await self.budget.wait_reserve(backend, payload, len(body))
        self.active[self.trial] = backend, reserve
        try:
            await ResearchJournal.on_request(self, request)
        except Exception:
            self.active.pop(self.trial)
            self.budget.pending -= reserve
            self.budget.save()
            self.budget.released.set()
            raise
        request.extensions["e2e_trial"] = self.trial
        request.extensions["e2e_path"] = request.extensions["research_request"][0]
        if "timeout" in request.extensions:
            clock = dict(request.extensions["timeout"])
            for operation, seconds in clock.items():
                clock[operation] = min(seconds, HTTP_READ_SECONDS) if seconds is not None else HTTP_READ_SECONDS
            request.extensions["timeout"] = clock

    async def on_response(self, response):
        await ResearchJournal.on_response(self, response)
        trial = response.request.extensions["e2e_trial"]
        backend, reserve = self.active.pop(trial)
        status = read_json(response.request.extensions["e2e_path"])["response"]
        self.budget.settle(backend, reserve, status)

    def hold_unanswered(self):
        if self.trial in self.active:
            _, reserve = self.active.pop(self.trial)
            self.budget.unavailable(reserve)


def arguments():
    return SimpleNamespace(sample="natural", scope="end-to-end", fresh=False, seed_trace=DEFAULT_SEED,
                           methods=list(METHODS), repeats=1, attempts=2, threshold=.8, max_calls=0,
                           max_independent_calls=52)


async def study(output, live, resume=False):
    verify_source_lock()
    args = arguments()
    jobs, _, paths = load_inputs(args)
    profile = read_json(PROFILE)
    llm_settings, jev_settings = pinned_settings(profile, args.methods)
    estimate = forecast(args, jobs, llm_settings)
    print(json.dumps({k: v for k, v in estimate.items() if k != "sources"}), flush=True)
    if not live:
        return 0
    planned = list(schedule(args, jobs))
    args.max_calls = request_ceiling(args, jobs) + 32
    config = config_for(args, paths, llm_settings, jev_settings)
    config.update(no_threshold_sweep=True, candidate_concurrency=WORKERS, network_timeout_cap=HTTP_READ_SECONDS,
                  budget_usd=1.0, runner=input_fingerprint(Path(__file__)))
    if resume:
        original = read_json(output / "config.json")
        if {k: v for k, v in original.items() if k != "runner"} != {
            k: v for k, v in config.items() if k != "runner"
        }:
            raise ValueError("Frozen experiment configuration changed")
        prior = read_json(output / "budget.json")
        if prior["stop"]:
            raise ValueError("The original run reached its spending stop")
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "trials").mkdir()
        write_json(output / "preflight.json", estimate)
        write_json(output / "config.json", config)
        prior = {"reported_usd": 0, "reserved_or_unknown_usd": 0}
    lock = (output / ".e2e.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    budget = RecoveryBudget(output / "budget.json", rates_for((llm_settings, jev_settings)),
                            prior)
    journal = E2EJournal(output, args.max_calls, budget)
    errors_file = output / "failures.json"
    errors = read_json(errors_file) if errors_file.exists() else {}
    completed = {row["key"] for row in result_rows(output, planned)}
    finished = len(completed)
    pending = [item for item in planned if item[0] not in completed]
    started = perf_counter()
    order = {job.case.case_id: index for index, job in enumerate(jobs)}

    async with AsyncExitStack() as stack:
        llm_http = await stack.enter_async_context(httpx2.AsyncClient(event_hooks=journal.hooks))
        jev_http = await stack.enter_async_context(httpx2.AsyncClient(event_hooks=journal.hooks))
        sdk = await stack.enter_async_context(AsyncTypeSafeClient(
            **decision_sdk_options(jev_settings, max_retries=0), http_client=jev_http))
        llm = ResearchExtractor(llm_settings, journal, client=llm_http)
        luna = LLMDecisionClient(llm, name=llm_settings.model)
        jev = AuditDecisionModel(sdk)
        jev.name = jev_settings.model
        verifiers = {"P4": luna, "P5": jev, "HL": HybridVerifier(luna, LunaTypedClient(LunaWireAdapter(llm))),
                     "HJ": HybridVerifier(jev, JevTypedClient(jev))}
        limiter = asyncio.Semaphore(WORKERS)

        async def run(item):
            nonlocal finished
            key, repeat, job, method = item
            async with limiter:
                if budget.stop and method != "P0":
                    return
                journal.trial = key
                wall = perf_counter()
                for attempt in (1, 2):
                    try:
                        result = asdict(await run_trial(method, args.scope, job.case, job.seed, llm,
                                                        verifiers.get(method), journal.phase, threshold=.8, attempts=2))
                        break
                    except Exception as error:
                        journal.hold_unanswered()
                        transient = isinstance(error, (TypeSafeAPIConnectionError, LLMUnavailableError, httpx2.TimeoutException))
                        if transient and attempt == 1 and not budget.stop and getattr(error, "status_code", None) is None:
                            continue
                        errors[key] = type(error).__name__
                        write_json(output / "failures.json", errors)
                        if isinstance(error, APICallBudgetError):
                            return
                        result = {"status": "transport_failure" if transient else "invalid_trial",
                                  "failure_code": type(error).__name__, "decision": None,
                                  "initial": None, "prediction": None, "verdicts": []}
                        break
                row = {**result, "key": key, "repeat": repeat, "method": method,
                       "case_id": job.case.case_id, "variant": job.variant, "target": None,
                       "mechanism": None, "elapsed_seconds": perf_counter() - wall}
                write_json(output / "trials" / (key + ".json"), row)
                finished += 1
                if finished % 16 == 0:
                    print(f"{finished}/{len(planned)} checkpoints, {journal.used} HTTP tries, "
                          f"${budget.reported:.5f} reported", flush=True)

        # P0 first so even an unexpectedly expensive run preserves the full baseline.
        await asyncio.gather(*(run(item) for item in pending if item[-1] == "P0"))
        work = [item for item in pending if item[-1] != "P0"]
        # Mix methods and case types. Independent trials need not wait for a slow batch peer.
        work.sort(key=lambda item: order[item[2].case.case_id])
        await asyncio.gather(*(run(item) for item in work))
    rows = list(result_rows(output, planned))
    status = {"complete_checkpoint_matrix": len(rows) == len(planned), "checkpoints": len(rows),
              "planned": len(planned), "errors": errors, "stop": budget.stop,
              "wall_seconds": perf_counter() - started, "http_attempts": journal.used,
              "reported_usd": float(budget.reported), "unanswered_reserve_usd": float(budget.uncertain)}
    write_json(output / "run.json", status)
    lock.close()
    return 0 if status["complete_checkpoint_matrix"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.live and args.output_dir is None:
        parser.error("--live requires a fresh --output-dir")
    if args.resume and not args.live:
        parser.error("--resume requires --live")
    return asyncio.run(study(args.output_dir, args.live, args.resume))


if __name__ == "__main__":
    main()
