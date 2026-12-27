"""Dev-only study of targeted Jev invoice-total checks on the frozen C-split candidates."""
import argparse
import asyncio
import copy
import csv
import json
from decimal import Decimal
from pathlib import Path
from statistics import median
from time import perf_counter

from typesafe_sdk import AsyncTypeSafeClient

from archive.scripts.history.run_controlled_probes import ranking_metrics
from archive.scripts.history.t_decision_experiment import ROOT, archived_results, collect, load_inputs, score_job
from src.verification.hybrid_checks import BLIND_CRITERIA, CHOICES, ATOMS, COMMON, expression_tree, probabilities, request
from src.providers.jev import decision_sdk_options
from src.research.journal import write_json
from src.research.scoring import binary_metrics
from src.run_artifacts import input_fingerprint
from src.settings import DecisionModelSettings

THRESHOLD = .8
CAP = Decimal(".50")
ARCHITECTURES = ("atomic", "choice", "blind", "confirm")
PRIMITIVES = ("atomic", "choice", "blind")
# RouterAI publishes 262K input context. Reserve a full context per question
# (to account for providers charging the supplied state for each question).
CONTEXT_RESERVE = 262_144
def billing_rate(settings):
    rate = settings.input_price_per_million
    if settings.output_price_per_million != 0 or rate is None or not 0 < rate <= .052:
        raise ValueError("Expected a configured input tariff no greater than $0.052/M and zero output tariff")
    return Decimal(str(rate)) / 1_000_000


class Budget:
    def __init__(self, path, rate, cap=CAP):
        self.path = path
        self.rate = rate
        self.cap = cap
        self.spent = Decimal(0)
        self.pending = Decimal(0)
        self.stop = None

    def reserve(self, questions):
        reserve = CONTEXT_RESERVE * len(questions) * self.rate
        if self.stop or self.spent + self.pending + reserve > self.cap:
            raise RuntimeError("USD budget cannot reserve another request")
        self.pending += reserve
        return reserve

    def finish(self, reserve, tokens):
        self.pending -= reserve
        if tokens is None:
            self.stop = "Missing verified billable usage or transport failure; reserve charged conservatively"
            self.spent += reserve
        else:
            actual = tokens * self.rate
            self.spent += actual
            if actual > reserve:
                self.stop = "Billable input exceeded the documented context-based reservation"
        write_json(self.path, {"cap_usd": float(self.cap), "reserved_in_flight_usd": float(self.pending),
                               "budget_consumed_usd": float(self.spent), "stop": self.stop})


async def run_primitive(sdk, directory, jobs, primitive, budget, *, builder=request,
                        eligible=lambda job: job["document_type"] == "invoice_draft", parallelism=4):
    directory.mkdir()
    semaphore = asyncio.Semaphore(parallelism)

    async def evaluate(index, item):
        state, questions = builder(item, primitive)
        async with semaphore:
            reserve = budget.reserve(questions)
            path = directory / f"{index:03d}.json"
            record = {"job_index": index, "request": {"state": state, "questions": questions}, "response": None}
            write_json(path, record)
            started = perf_counter()
            tokens = None
            try:
                reply = await sdk.system_one(state=state, questions=questions)
                record["response"] = reply.model_dump(mode="json")
                tokens = reply.usage.input_tokens if reply.usage is not None else None
                if tokens is None or tokens < 0:
                    tokens = None
                    raise ValueError("The provider did not return valid usage")
                if not reply.model or "jev-1.14" not in reply.model:
                    budget.stop = "Provider resolved unexpected model"
                    raise ValueError("Unexpected response model")
                if set(reply.answers) != set(questions):
                    raise ValueError("Incomplete Jev response")
            except Exception as error:
                record["error"] = {"type": type(error).__name__, "status": getattr(error, "status", None)}
                budget.stop = budget.stop or f"Provider error or invalid response: {type(error).__name__}"
                raise
            finally:
                record["elapsed_seconds"] = perf_counter() - started
                write_json(path, record)
                budget.finish(reserve, tokens)
            return index, record

    tasks = [asyncio.create_task(evaluate(i, j)) for i, j in enumerate(jobs) if eligible(j)]
    started = perf_counter()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    records = {r[0]: r[1] for r in results if not isinstance(r, BaseException)}
    usage = {"completed": len(records), "planned": len(tasks), "wall_seconds": perf_counter() - started,
             "input_tokens": sum(x["response"]["usage"]["input_tokens"] for x in records.values()),
             "median_request_seconds": median([x["elapsed_seconds"] for x in records.values()]) if records else None}
    usage["usd"] = usage["input_tokens"] * float(budget.rate)
    write_json(directory / "usage.json", usage)
    print(f"{directory.name}: {len(records)}/{len(tasks)} responses, ${usage['usd']:.5f}", flush=True)
    if len(records) != len(tasks) or budget.stop:
        raise RuntimeError(budget.stop or "Study did not complete its planned calls")
    return records, usage


def signals(records, i, status):
    answers = {name: rows[i]["response"]["answers"] for name, rows in records.items() if i in rows}
    atomic = {k: float(1 - Decimal(str(v["noul"]))) for k, v in answers.get("atomic", {}).items()}
    choice = probabilities(answers["choice"]["diagnosis"], CHOICES) if "choice" in answers else {}
    blind = probabilities(answers["blind"]["resolution"], BLIND_CRITERIA) if "blind" in answers else {}
    b = blind.get("unresolved", 0) if status == "fillable" else blind.get("single_total", 0) if status == "ambiguous" else 0
    return atomic, sum(v for k, v in choice.items() if k not in ("supported", "uncertain")), b


def composite(jobs, baseline_results, records, name):
    changed, patches = [], []
    for i, (job, base) in enumerate(zip(jobs, baseline_results, strict=True)):
        row = dict(base["answers"])
        packed = copy.copy(job)
        if job["document_type"] == "invoice_draft":
            atomic, choice, blind = signals(records, i, job["prepared"]["amount_rub"]["status"])
            selected = {
                "atomic": max(atomic.values(), default=0),
                "choice": choice,
                "blind": max(blind, *(v for k, v in atomic.items() if k != "consistency")),
                "confirm": min(max(atomic.values(), default=0), choice),
            }[name] if atomic else choice
            key = "amount_rub::study_component"
            packed["questions"] = {**job["questions"], key: {}}
            row[key] = {"noul": float(1 - Decimal(str(selected)))}
            patches.append({"job_index": i, "case_id": job["case_id"], "variant": job.get("variant"),
                            "atomic_error": atomic, "choice_error_mass": choice, "blind_status_error": blind,
                            "appended_error_score": selected})
        changed.append((packed, {"answers": row}))
    return list(zip(*changed, strict=True)), patches


def report(jobs, results, gold, reviews, output, patches=()):
    output.mkdir()
    main, points, mechanisms = collect(jobs, results, gold, reviews, THRESHOLD)
    pairs = main["controlled_targets"]["pairs"]
    sweep = []
    for t in range(1, 101):
        threshold = t / 100
        for scope, scores in points.items():
            entry = {"threshold": threshold, "scope": scope, **binary_metrics(scores, threshold)}
            entry["pairs"] = sum(x["correct_score"] < threshold <= x["wrong_score"] for x in pairs) \
                if scope == "controlled_targets" else None
            sweep.append(entry)
    with (output / "threshold_sweep.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(sweep[0]))
        writer.writeheader()
        writer.writerows(sweep)
    detail = {}
    for job, result in zip(jobs, results, strict=True):
        scores = {k: max(v.values()) for k, v in score_job(job, result["answers"]).items()}
        key = f'{job["kind"]}/{job["case_id"]}/{job.get("variant", "-")}'
        detail[key] = scores
    zero_fp = max((x for x in sweep if x["scope"] == "controlled_roots" and not x["fp"]),
                  key=lambda x: (x["tp"], x["threshold"]), default=None)
    summary = {"threshold": THRESHOLD, "metrics": main, "ranking": {k: ranking_metrics(v) for k, v in points.items()},
               "mechanisms": mechanisms, "controlled_roots_best_zero_fp": zero_fp,
               "scores_by_candidate": detail, "specialist_scores": list(patches)}
    write_json(output / "report.json", summary)
    return summary


def rank(summary):
    root, natural = (summary["metrics"][x] for x in ("controlled_roots", "natural_roots"))
    return (-root["fp"], root["tp"], natural["f1"] or 0, summary["ranking"]["controlled_roots"]["average_precision"])


async def study(args):
    jobs, gold, reviews, baselines = load_inputs(ROOT)
    baseline_results = archived_results(jobs, baselines["Jev 1.14"])
    # Local preflight still builds every payload, including archive-safe metadata projection.
    for j in jobs:
        if j["document_type"] == "invoice_draft":
            for primitive in PRIMITIVES:
                request(j, primitive)
    print(f"Preflight: {len(jobs)} frozen candidates, 56 invoice routes per primitive", flush=True)
    if not args.live:
        return
    settings = DecisionModelSettings()
    if settings.model != "typesafe/jev-1.14" or settings.base_url != "https://routerai.ru/api":
        raise ValueError("Unexpected Jev endpoint/model for this pricing and protocol")
    budget = Budget(args.output_dir / "budget.json", billing_rate(settings))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    files = [Path(__file__), ROOT / "experiments/v3-verifier-stability-20261202T154942Z/requests.jsonl"]
    files.extend(ROOT / "data/v3" / name for name in (
        "cases_v3.jsonl", "labels_v3.jsonl", "jev_probe_pairs_dev.jsonl", "dev-semantic-reviews.jsonl"))
    write_json(args.output_dir / "config.json", {"model": settings.model, "provider": settings.base_url,
               "budget_usd": float(CAP), "usd_per_million_input": settings.input_price_per_million,
               "api_retries": 0, "fixed_threshold": THRESHOLD, "architectures": ARCHITECTURES,
               "winner_rule": "min controlled root FP, max controlled root TP, max natural F1, max controlled root AP",
               "inputs": [input_fingerprint(p) for p in files]})
    report(jobs, baseline_results, gold, reviews, args.output_dir / "baseline")
    raw, usage, summaries = {}, {}, {}
    async with AsyncTypeSafeClient(**decision_sdk_options(settings, max_retries=0)) as sdk:
        for primitive in PRIMITIVES:
            raw[primitive], usage[primitive] = await run_primitive(
                sdk, args.output_dir / f"trace-{primitive}", jobs, primitive, budget)
        for name in ARCHITECTURES:
            (configured, results), patches = composite(jobs, baseline_results, raw, name)
            summaries[name] = report(configured, results, gold, reviews, args.output_dir / name, patches)
        winner = max(ARCHITECTURES, key=lambda name: rank(summaries[name]))
        components = {"atomic": ("atomic",), "choice": ("choice",),
                      "blind": ("atomic", "blind"), "confirm": ("atomic", "choice")}
        write_json(args.output_dir / "selection.json", {"winner_at_fixed_threshold": winner, "initial_usage": usage})
        repeated, repeat_usage = {}, {}
        for primitive in components[winner]:
            repeated[primitive], repeat_usage[primitive] = await run_primitive(
                sdk, args.output_dir / f"repeat-trace-{primitive}", jobs, primitive, budget)
        (configured, results), patches = composite(jobs, baseline_results, repeated, winner)
        report(configured, results, gold, reviews, args.output_dir / "repeat", patches)
        write_json(args.output_dir / "selection.json", {"winner_at_fixed_threshold": winner,
                   "initial_usage": usage, "repeat_usage": repeat_usage, "spent_usd": float(budget.spent)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.live and args.output_dir is None:
        parser.error("--live requires a fresh --output-dir")
    asyncio.run(study(args))


if __name__ == "__main__":
    main()
