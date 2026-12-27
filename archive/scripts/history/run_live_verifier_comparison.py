"""Fresh first verdicts on frozen v3.1 dev candidates. No test access or threshold tuning."""
import argparse
import asyncio
import json
from contextlib import AsyncExitStack
from contextvars import ContextVar
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import httpx2
from typesafe_sdk import AsyncTypeSafeClient

from scripts.shared.audit_jev import AuditDecisionModel
from archive.experiments.run_final_verifier import PROFILE, pinned_settings, verify_source_lock
from archive.scripts.history.run_research import DEFAULT_SEED, config_for, load_inputs, request_ceiling, result_rows, schedule
from src.providers.jev import decision_sdk_options
from src.verification.hybrid import HybridVerifier, JevTypedClient, LunaTypedClient
from src.verification.llm import LLMDecisionClient
from src.research.journal import ResearchExtractor, ResearchJournal, load_jsonl, read_json, write_json
from src.research.methods import run_trial
from src.research.scoring import controlled_report, natural_detection
from src.providers.budget import APICallBudgetError
from src.run_artifacts import input_fingerprint

METHODS = ["P4", "P5", "HJ", "HL"]
CAP = Decimal("1.00")
MILLION = Decimal(1_000_000)
PORTION = {"controlled": 30, "natural": 46}
CONCURRENCY = 6


class DollarBudget:
    """Reserve projected maximum cost of each in-flight request against the shared cap."""

    def __init__(self, path, rates):
        self.path = path
        self.rates = rates
        self.pending = Decimal(0)
        self.reported = Decimal(0)
        self.uncertain = Decimal(0)
        self.stop = None
        self.save()

    def save(self):
        write_json(self.path, {"cap_usd": float(CAP), "reported_usd": float(self.reported),
                               "reserved_or_unknown_usd": float(self.pending + self.uncertain),
                               "stop": self.stop})

    def reserve(self, backend, body, size):
        if self.stop is not None:
            raise APICallBudgetError(self.stop)
        inp, out = self.rates[backend]
        # Inputs are bounded conservatively from transport bytes and envelope headroom;
        # Jev can charge the state per question. OpenAI output uses the actual request cap.
        if backend == "jev":
            tokens = (2 * size + 8192) * len(body["questions"])
            maximum = tokens * inp
        else:
            maximum = (2 * size + 8192) * inp + body["max_completion_tokens"] * out
        if self.reported + self.pending + self.uncertain + maximum > CAP:
            self.stop = "Cannot reserve enough budget for the next request"
            self.save()
            raise APICallBudgetError(self.stop)
        self.pending += maximum
        self.save()
        return maximum

    def settle(self, backend, reserve, response):
        self.pending -= reserve
        try:
            if response["status_code"] >= 400:
                if response["status_code"] in (400, 401, 403, 404, 429):
                    self.stop = f"Provider returned HTTP {response['status_code']}"
                    return
                raise ValueError("Billability of unsuccessful response is unknown")
            usage = json.loads(response["body"])["usage"]
            token_keys = ("input_tokens", "output_tokens") if backend == "jev" else ("prompt_tokens", "completion_tokens")
            counts = tuple(usage[k] for k in token_keys)
            if not all(type(count) is int and count >= 0 for count in counts):
                raise ValueError("Invalid token usage")
            actual = sum(c * p for c, p in zip(counts, self.rates[backend], strict=True))
            self.reported += actual
            if actual > reserve:
                self.stop = "Reported usage exceeded the conservative reservation"
        except (ValueError, KeyError, TypeError):
            self.uncertain += reserve
            self.stop = "Provider did not return verifiable usage"
        finally:
            self.save()


class ConcurrentJournal(ResearchJournal):
    def __init__(self, directory, maximum, budget):
        self._trial = ContextVar("trial", default=None)
        self._phase = ContextVar("phase", default=None)
        self.budget = budget
        super().__init__(directory, maximum=maximum, independent_maximum=0)

    @property
    def trial(self):
        return self._trial.get()

    @trial.setter
    def trial(self, value):
        self._trial.set(value)

    @property
    def current_phase(self):
        return self._phase.get()

    @current_phase.setter
    def current_phase(self, value):
        self._phase.set(value)

    async def on_request(self, request):
        body = await request.aread()
        backend = "jev" if self.trial.rsplit("-", 1)[1] in ("P5", "HJ") else "luna"
        reserved = self.budget.reserve(backend, json.loads(body), len(body))
        await super().on_request(request)
        request.extensions["comparison_budget"] = (backend, reserved)

    async def on_response(self, response):
        await super().on_response(response)
        path = self.entries / f"{response.request.extensions['comparison_record']:09d}.json"
        backend, reserved = response.request.extensions.pop("comparison_budget")
        self.budget.settle(backend, reserved, read_json(path)["response"])


class Journal(ConcurrentJournal):
    async def on_request(self, request):
        await super().on_request(request)
        # Request hook returns synchronously after the journal index is assigned.
        path, _, _ = request.extensions["research_request"]
        request.extensions["comparison_record"] = int(path.stem)


def arguments(sample, output):
    return SimpleNamespace(sample=sample, scope="first-verdict", fresh=False, seed_trace=DEFAULT_SEED,
                           methods=METHODS, repeats=1, attempts=2, threshold=.8, max_calls=0,
                           max_independent_calls=0, output_dir=output)


def accounting_rows(result, requests, config):
    """Fixed-threshold reports share the exact same raw scores and request ledger."""
    labels, catalogue, rows = result
    gold = {row["case_id"]: row for row in labels}
    by_method = {m: [r for r in rows if r["method"] == m] for m in METHODS}
    return {
        f"{t:.2f}": {m: controlled_report(group, gold, t, True, sweep=False) if config["sample"] == "controlled"
                    else natural_detection(group, gold, catalogue, t, True, sweep=False)
                    for m, group in by_method.items()} for t in (.8, .78)
    }


async def run_slice(sample, output, budget, llm_settings, decision_settings):
    args = arguments(sample, output)
    jobs, labels, paths = load_inputs(args)
    work = list(schedule(args, jobs))
    args.max_calls = request_ceiling(args, jobs)
    output.mkdir()
    (output / "trials").mkdir()
    config = config_for(args, paths, llm_settings, decision_settings)
    config.update(live_baseline=True, concurrency=CONCURRENCY, threshold_sweep=False,
                  comparison_runner=input_fingerprint(Path(__file__)))
    write_json(output / "config.json", config)
    journal = Journal(output, args.max_calls, budget)
    stop = None
    wall = perf_counter()
    async with AsyncExitStack() as stack:
        llm_http = await stack.enter_async_context(httpx2.AsyncClient(event_hooks=journal.hooks))
        jev_http = await stack.enter_async_context(httpx2.AsyncClient(event_hooks=journal.hooks))
        sdk = await stack.enter_async_context(AsyncTypeSafeClient(
            **decision_sdk_options(decision_settings, max_retries=0), http_client=jev_http))
        llm = ResearchExtractor(llm_settings, journal, client=llm_http)
        luna = LLMDecisionClient(llm, name=llm_settings.model)
        jev = AuditDecisionModel(sdk)
        jev.name = decision_settings.model
        verifiers = {"P4": luna, "P5": jev, "HL": HybridVerifier(luna, LunaTypedClient(llm)),
                     "HJ": HybridVerifier(jev, JevTypedClient(jev))}
        workers = asyncio.Semaphore(CONCURRENCY)

        async def run_one(key, repeat, job, method):
            nonlocal stop
            async with workers:
                if stop or budget.stop:
                    return
                journal.trial = key
                started = perf_counter()
                try:
                    trial = asdict(await run_trial(method, args.scope, job.case, job.seed, llm, verifiers[method],
                                                   journal.phase, threshold=.8, attempts=2))
                except Exception as error:
                    stop = stop or {"error_type": type(error).__name__, "trial": key}
                    # Preserve diagnostics privately in the run without raw traces or exception bodies.
                    stop["http_status"] = getattr(error, "status_code", None) or getattr(error, "status", None)
                    print(f"{sample} stopped: {stop}", flush=True)
                    return
                row = {**trial, "key": key, "repeat": repeat, "method": method,
                       "case_id": job.case.case_id, "variant": job.variant, "target": job.target,
                       "mechanism": job.mechanism, "elapsed_seconds": perf_counter() - started}
                write_json(output / "trials" / (key + ".json"), row)

        async def handle_case(group):
            # Keep candidate order and interleave backends without launching every arm for one candidate simultaneously.
            for job in group:
                await run_one(*job)
                if stop or budget.stop:
                    break

        by_case = {}
        for item in work:
            by_case.setdefault((item[0].rsplit("-", 1)[0]), []).append(item)
        completed = 0
        # Work in small batches to limit open jobs and bound error propagation.
        groups = list(by_case.values())
        for offset in range(0, len(groups), CONCURRENCY):
            await asyncio.gather(*(handle_case(group) for group in groups[offset:offset+CONCURRENCY]))
            completed += len(groups[offset:offset+CONCURRENCY])
            print(f"{sample}: {min(completed, len(groups))}/{len(groups)} candidate groups, "
                  f"{journal.used} HTTP tries, ${budget.reported:.5f}", flush=True)
            if stop or budget.stop:
                break

    rows = list(result_rows(output, work))
    catalogue = load_jsonl(paths[2])
    measurements = accounting_rows((labels, catalogue, rows), list(journal.requests()), config)
    status = {"complete": len(rows) == len(work) and not stop and not budget.stop,
              "scheduled_trials": len(work), "checkpointed_trials": len(rows),
              "wall_seconds": perf_counter() - wall, "stop": stop, "methods": METHODS}
    write_json(output / "report.json", {**status, "thresholds": measurements})
    return status


def rates_for(settings):
    pairs = [(value.input_price_per_million, value.output_price_per_million) for value in settings]
    if any(v is None or v < 0 for pair in pairs for v in pair):
        raise ValueError("Fill explicit tariffs in model settings before a live comparison")
    return {backend: tuple(Decimal(str(v)) / MILLION for v in pair)
            for backend, pair in zip(("luna", "jev"), pairs, strict=True)}


async def study(output, live):
    verify_source_lock()
    if not live:
        for sample in PORTION:
            jobs, *_ = load_inputs(arguments(sample, None))
            print(f"{sample}: {len(jobs)} common candidates/routes; four arms, two offline thresholds")
        return 0
    profile = read_json(PROFILE)
    llm, jev = pinned_settings(profile, METHODS)
    rates = rates_for((llm, jev))
    output.mkdir(parents=True, exist_ok=False)
    budget = DollarBudget(output / "budget.json", rates)
    status = {}
    for sample in PORTION:
        if sample == "natural":
            projected = budget.reported * Decimal(PORTION["natural"]) / Decimal(PORTION["controlled"])
            if budget.reported + 2 * projected >= CAP:
                print("Projected remaining budget insufficient for a complete natural slice", flush=True)
                break
        status[sample] = await run_slice(sample, output / sample, budget, llm, jev)
        write_json(output / "run.json", status)
        if not status[sample]["complete"]:
            return 1
    return int(len(status) != len(PORTION))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.live and args.output_dir is None:
        parser.error("--live requires a fresh --output-dir")
    return asyncio.run(study(args.output_dir, args.live))


if __name__ == "__main__":
    raise SystemExit(main())
