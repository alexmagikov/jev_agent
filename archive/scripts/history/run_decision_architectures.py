"""Live first-verdict Jev architecture study on frozen dev only."""
import argparse
import asyncio
import fcntl
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import httpx2
from typesafe_sdk import AsyncTypeSafeClient, TypeSafeAPIConnectionError, TypeSafeAPIError

from scripts.shared.audit_jev import AuditDecisionModel
from archive.experiments.run_final_verifier import verify_source_lock
from archive.scripts.history.run_live_verifier_comparison import ConcurrentJournal, DollarBudget
from archive.scripts.history.run_research import DEFAULT_SEED, ROOT, load_inputs
from src.providers.jev import decision_sdk_options
from src.verification.architectures import ARCHITECTURES, evaluate, prepared_plan
from src.extraction.fields import prepare_fields
from src.providers.budget import APICallBudgetError
from src.research.journal import ResearchJournal, load_jsonl, read_json, write_json
from src.research.scoring import controlled_report, natural_detection
from src.run_artifacts import input_fingerprint, public_settings
from src.settings import DecisionModelSettings
from src.verification.checks import VerificationError

CAP = Decimal("0.30")
RATE = Decimal("0.052") / 1_000_000
MODEL = "typesafe/jev-1.14"
THRESHOLD = .8
SAMPLES = ("natural", "controlled")
WORKERS = 8
HISTORY = ROOT / "experiments/jev-live-verifier-20261205-r1/comparison.json"


def encoded_size(value):
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def units(state, questions):
    return sum(encoded_size(state) + encoded_size({k: q}) for k, q in questions.items())


class StudyBudget(DollarBudget):
    def __init__(self, path, prior):
        self.path = path
        self.rates = {"jev": (RATE, Decimal(0))}
        self.pending = Decimal(0)
        self.reported = Decimal(str(prior.get("reported_usd", 0)))
        self.uncertain = Decimal(str(prior.get("reserved_or_unknown_usd", 0)))
        self.stop = prior.get("stop")
        self.released = asyncio.Event()
        self.save()

    def save(self):
        write_json(self.path, {"cap_usd": float(CAP), "reported_usd": float(self.reported),
                               "reserved_or_unknown_usd": float(self.pending + self.uncertain),
                               "stop": self.stop})

    async def admit(self, body):
        # System One can consume the shared state once per question. Count UTF-8 bytes
        # and a per-question envelope allowance, independently of the planning forecast.
        reserve = (units(body["state"], body["questions"]) + 4096 * len(body["questions"])) * RATE
        while not self.stop:
            available = CAP - self.reported - self.uncertain
            if reserve > available:
                self.stop = "Cannot reserve the next request under $0.30"
                self.save()
                break
            if reserve <= available - self.pending:
                self.pending += reserve
                self.save()
                return reserve
            self.released.clear()
            await self.released.wait()
        raise APICallBudgetError(self.stop)

    def settle(self, backend, reserve, response):
        super().settle(backend, reserve, response)
        self.released.set()

    def release(self, reserve, *, unanswered):
        self.pending -= reserve
        if unanswered:
            self.uncertain += reserve
        self.save()
        self.released.set()


class Journal(ConcurrentJournal):
    def __init__(self, directory, maximum, budget):
        super().__init__(directory, maximum, budget)
        self.active = {}

    async def on_request(self, request):
        body = json.loads(await request.aread())
        reserve = await self.budget.admit(body)
        try:
            await ResearchJournal.on_request(self, request)
        except Exception:
            self.budget.release(reserve, unanswered=False)
            raise
        self.active[self.trial] = reserve
        request.extensions["architecture_trial"] = self.trial
        request.extensions["architecture_record"] = request.extensions["research_request"][0]
        request.extensions["timeout"] = {name: min(seconds, 45) if seconds is not None else 45
                                         for name, seconds in request.extensions.get("timeout", {}).items()}

    async def on_response(self, response):
        await ResearchJournal.on_response(self, response)
        key = response.request.extensions["architecture_trial"]
        path = response.request.extensions["architecture_record"]
        self.budget.settle("jev", self.active.pop(key), read_json(path)["response"])

    def timeout(self):
        if self.trial in self.active:
            self.budget.release(self.active.pop(self.trial), unanswered=True)


def datasets():
    bundles, paths = {}, []
    for sample in SAMPLES:
        args = SimpleNamespace(sample=sample, fresh=False, seed_trace=DEFAULT_SEED)
        jobs, labels, inputs = load_inputs(args)
        samples = []
        for j in jobs:
            decision, proposal = j.seed
            if proposal is not None:
                fields = prepare_fields(proposal, j.case.messages, decision.document_type)
                samples.append((j, decision.document_type, proposal, fields))
        bundles[sample] = (samples, {r["case_id"]: r for r in labels}, load_jsonl(inputs[2]))
        paths.extend(inputs)
    return bundles, list(dict.fromkeys(paths))


def forecast(bundles):
    history = read_json(HISTORY)["slices"]
    estimates = {}
    for sample, (candidates, _, _) in bundles.items():
        sizes = defaultdict(int)
        questions = defaultdict(int)
        for job, dt, proposal, fields in candidates:
            for method in ARCHITECTURES:
                plan = prepared_plan(method, job.case.messages, dt, proposal, fields)
                sizes[method] += sum(units(state, q) for state, q in plan.values())
                questions[method] += sum(len(q) for _, q in plan.values())
        baseline = history[sample]["methods"]["P5"]["aggregate"]["usd"]
        estimates[sample] = {m: {"questions_before_value_gating": questions[m],
                                  "usd_byte_weighted_proxy": baseline * sizes[m] / sizes["A1"]}
                             for m in ARCHITECTURES}
    return estimates


def run_key(sample, repeat, job, method):
    return f"r{repeat:03d}-{sample}-{job.case.case_id}-{job.variant}-{method}"


def planned(bundles, samples, methods, repeat):
    # Alternate strata and rotate methods. If a cost stop occurs it affects both slices.
    for index in range(max(len(bundles[sample][0]) for sample in samples)):
        for sample in samples:
            if index >= len(bundles[sample][0]):
                continue
            job_data = bundles[sample][0][index]
            offset = (index + repeat - 1) % len(methods)
            for method in methods[offset:] + methods[:offset]:
                yield run_key(sample, repeat, job_data[0], method), sample, repeat, job_data, method


async def run_batch(work, output, client, journal, budget):
    checkpoint = output / "trials"
    pending = iter(item for item in work if not (checkpoint / (item[0] + ".json")).exists())
    complete = sum((checkpoint / (item[0] + ".json")).exists() for item in work)

    async def worker():
        nonlocal complete
        for key, sample, repeat, (job, dt, proposal, fields), method in pending:
            if budget.stop:
                return
            journal.trial = key
            wall = perf_counter()
            initial = {"document_type": dt, "fields": fields.model_dump(mode="json")}
            row = {"key": key, "sample": sample, "repeat": repeat, "method": method, "case_id": job.case.case_id,
                   "variant": job.variant, "target": job.target, "mechanism": job.mechanism, "initial": initial,
                   "prediction": initial, "verdicts": []}
            try:
                scores, stages = await evaluate(method, job.case.messages, dt, proposal, fields, client, journal.phase)
                row.update(verdicts=[{"scores": scores, "raw": stages}], status="complete")
            except APICallBudgetError:
                return
            except (TypeSafeAPIConnectionError, httpx2.TimeoutException, TypeSafeAPIError, VerificationError) as error:
                journal.timeout()
                row.update(status="failed_verdict", failure=type(error).__name__)
            row["elapsed_seconds"] = perf_counter() - wall
            write_json(checkpoint / (key + ".json"), row)
            complete += 1
            if complete % 24 == 0:
                print(f"{complete}/{len(work)} checkpoints, {journal.used} HTTP tries, "
                      f"${budget.reported:.5f} observed", flush=True)

    await asyncio.gather(*(worker() for _ in range(WORKERS)))


def accounting(records):
    stats = {"requests": len(records), "questions": 0, "input_tokens": 0, "output_tokens": 0, "unknown_usage": 0}
    latency = []
    for entry in records:
        stats["questions"] += len(json.loads(entry["request_body"])["questions"])
        response = entry["response"]
        if response is None or response["status_code"] >= 400:
            stats["unknown_usage"] += 1
            continue
        usage = json.loads(response["body"]).get("usage") or {}
        latency.append(response["elapsed_seconds"])
        if any(type(usage.get(key)) is not int for key in ("input_tokens", "output_tokens")):
            stats["unknown_usage"] += 1
            continue
        for key in ("input_tokens", "output_tokens"):
            stats[key] += usage[key]
    return {**stats, "usd": float(stats["input_tokens"] * RATE),
            "http_seconds_median": median(latency) if latency else None, "http_seconds_sum": sum(latency)}


def summarize(output, bundles, requests):
    checkpoints = [read_json(p) for p in (output / "trials").glob("*.json")]
    by_group = defaultdict(list)
    for row in checkpoints:
        by_group[row["repeat"], row["sample"], row["method"]].append(row)
    req_groups = defaultdict(list)
    for row in requests:
        repeat, sample, _, _, method = row["trial"].split("-")
        req_groups[int(repeat[1:]), sample, method].append(row)
    result = {}
    for (repeat, sample, method), rows in sorted(by_group.items()):
        candidates, labels, reviews = bundles[sample]
        rows = sorted(rows, key=lambda row: row["key"])
        if sample == "controlled":
            detector = controlled_report(rows, labels, THRESHOLD, True, sweep=False)
            scores = {name: detector[name] for name in ("targets", "roots")}
            scores.update({name: detector[name] for name in (
                "pair_success_all_planned", "complete_pairs", "clean_document_pass_rate",
            )})
        else:
            detector = natural_detection(rows, labels, reviews, THRESHOLD, True, sweep=False)
            scores = {name: detector[name] for name in ("semantic_reviewed", "scored_field_fraction", "scores")}
        latency = [r["elapsed_seconds"] for r in rows if r["verdicts"]]
        result.setdefault(str(repeat), {}).setdefault(sample, {})[method] = {
            "planned": len(candidates), "checkpointed": len(rows), "valid_verdicts": len(latency),
            "candidate_seconds_median": median(latency) if latency else None,
            "candidate_seconds_sum": sum(latency), "usage": accounting(req_groups[repeat, sample, method]), **scores,
        }
    return result


def repeat_plan(summary):
    primary = summary.get("1", {})
    if any(primary.get(s, {}).get(m, {}).get("valid_verdicts", -1)
           != primary.get(s, {}).get(m, {}).get("planned", -2) for s in SAMPLES for m in ARCHITECTURES):
        return None

    def rank(method):
        m = [primary["natural"][method]["semantic_reviewed"], primary["controlled"][method]["targets"]]
        return (sum(x.get("f1") or 0 for x in m), sum(x.get("average_precision") or 0 for x in m))

    return max(("A0", "A2", "A3"), key=rank)


async def study(output, *, live, resume):
    verify_source_lock()
    bundles, paths = datasets()
    estimates = forecast(bundles)
    print(json.dumps(estimates, ensure_ascii=False), flush=True)
    if not live:
        return 0
    settings = DecisionModelSettings().model_copy(update={"max_retries": 0, "timeout_seconds": 60,
                                                            "input_price_per_million": .052,
                                                            "output_price_per_million": 0.0})
    if settings.model != MODEL:
        raise ValueError(f"Expected configured decision model {MODEL}")
    config = {"architectures": ARCHITECTURES, "threshold": THRESHOLD, "cap": float(CAP), "workers": WORKERS,
              "decision": public_settings(settings), "base_url": settings.base_url, "estimates": estimates,
              "repeat_selection": "max sum of natural semantic-root and controlled-target F1, tie by sum of AP, then A0/A2/A3",
              "inputs": [input_fingerprint(p) for p in [*paths, HISTORY]],
              "sources": [input_fingerprint(p) for p in (Path(__file__), ROOT / "src/verification/architectures.py",
                                                         ROOT / "archive/configs/final-verifier-v1.sha256")]}
    output.mkdir(parents=True, exist_ok=resume)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            if json.loads(json.dumps(config)) != read_json(output / "config.json"):
                raise ValueError("Frozen experiment configuration changed")
            prior = read_json(output / "budget.json")
        else:
            (output / "trials").mkdir()
            write_json(output / "config.json", config)
            prior = {}
        budget = StudyBudget(output / "budget.json", prior)
        journal = Journal(output, 700, budget)
        async with httpx2.AsyncClient(event_hooks=journal.hooks) as http:
            async with AsyncTypeSafeClient(**decision_sdk_options(settings, max_retries=0), http_client=http) as sdk:
                client = AuditDecisionModel(sdk)
                client.name = MODEL
                await run_batch(list(planned(bundles, SAMPLES, ARCHITECTURES, 1)), output, client, journal, budget)
                summary = summarize(output, bundles, list(journal.requests()))
                repeat = repeat_plan(summary)
                if repeat and not budget.stop:
                    remaining = float(CAP - budget.reported - budget.uncertain)
                    chosen = []
                    for sample in SAMPLES:
                        estimate = sum(summary["1"][sample][m]["usage"]["usd"] for m in ("A1", repeat))
                        if remaining >= 1.15 * estimate + .01:
                            chosen.append(sample)
                            remaining -= 1.15 * estimate
                    if chosen:
                        print(f"Repeat: A1 and {repeat} on {chosen}", flush=True)
                        await run_batch(list(planned(bundles, chosen, ("A1", repeat), 2)), output, client, journal, budget)
        summary = summarize(output, bundles, list(journal.requests()))
        write_json(output / "summary.json", summary)
        write_json(output / "run.json", {"budget": read_json(output / "budget.json"), "attempts": journal.used,
                                         "repeat_selected": repeat_plan(summary)})
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.live and args.output_dir is None or args.resume and not args.live:
        parser.error("--live requires --output-dir; --resume requires --live")
    return asyncio.run(study(args.output_dir, live=args.live, resume=args.resume))


if __name__ == "__main__":
    raise SystemExit(main())
