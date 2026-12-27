"""Fifth dev configuration: select between candidate-local counterfactual formulas."""
import argparse
import asyncio
from decimal import Decimal
from pathlib import Path

from typesafe_sdk import AsyncTypeSafeClient

from archive.scripts.history.jev_improvement_study import (
    CAP, ROOT, Budget, archived_results, billing_rate, load_inputs, probabilities, rank,
    report, request, run_primitive,
)
from src.verification.hybrid_checks import contrastive_request, reassign_adjustment
from src.providers.jev import decision_sdk_options
from src.research.journal import read_json, write_json
from src.run_artifacts import input_fingerprint
from src.settings import DecisionModelSettings


def score_variant(jobs, base, raw):
    matched, results, diagnostics = [], [], []
    for index, (job, response) in enumerate(zip(jobs, base, strict=True)):
        if index in raw:
            entry = raw[index]
            criteria = entry["request"]["questions"]["comparison"]["criteria"]
            answer = probabilities(entry["response"]["answers"]["comparison"], criteria)
            error = sum(p for key, p in answer.items() if key not in ("keep", "unknown"))
            key = "amount_rub::study_component"
            job = {**job, "questions": {**job["questions"], key: {}}}
            response = {"answers": {**response["answers"], key: {"noul": float(1 - Decimal(str(error)))}}}
            diagnostics.append({"job_index": index, "case_id": job["case_id"], "variant": job.get("variant"),
                                "class_probabilities": answer, "appended_error_score": error})
        matched.append(job)
        results.append(response)
    return matched, results, diagnostics


async def run(previous, output, live):
    jobs, gold, reviews, baselines = load_inputs(ROOT)
    base = archived_results(jobs, baselines["Jev 1.14"])
    for j in jobs:
        if j["document_type"] == "invoice_draft":
            contrastive_request(j, None)
    print("Preflight: 76 candidates, 56 targeted requests", flush=True)
    if not live:
        return
    original = read_json(previous / "config.json")
    original_budget = read_json(previous / "budget.json")
    selection = read_json(previous / "selection.json")
    settings = DecisionModelSettings()
    if (settings.model != original["model"] or settings.base_url != original["provider"]
            or settings.input_price_per_million != original["usd_per_million_input"]
            or original_budget["stop"] or original_budget["reserved_in_flight_usd"]):
        raise ValueError("Incompatible or unfinished study budget")
    output.mkdir(parents=True, exist_ok=False)
    budget = Budget(output / "budget.json", billing_rate(settings))
    budget.spent = Decimal(str(original_budget["budget_consumed_usd"]))
    write_json(output / "config.json", {"architecture": "contrastive", "provider": settings.base_url,
               "model": settings.model, "budget_usd": float(CAP), "initial_spent_usd": float(budget.spent),
               "original_config": input_fingerprint(previous / "config.json"),
               "original_budget": input_fingerprint(previous / "budget.json"),
               "runner": input_fingerprint(Path(__file__)), "shared_runner": input_fingerprint(
                   Path(__file__).with_name("jev_improvement_study.py")),
               "additional_repeat_only_if_strictly_beats_initial_winner_at_fixed_threshold": True})
    async with AsyncTypeSafeClient(**decision_sdk_options(settings, max_retries=0)) as sdk:
        records, usage = await run_primitive(sdk, output / "trace", jobs, "contrastive", budget,
                                             builder=contrastive_request)
        matched, scored, diagnostics = score_variant(jobs, base, records)
        result = report(matched, scored, gold, reviews, output / "contrastive", diagnostics)
        winner = selection["winner_at_fixed_threshold"]
        incumbent = read_json(previous / winner / "report.json")
        repeat_usage = None
        if rank(result) > rank(incumbent):
            winner = "contrastive"
            rows, repeat_usage = await run_primitive(sdk, output / "repeat-trace", jobs, "contrastive", budget,
                                                     builder=contrastive_request)
            matched, scored, detail = score_variant(jobs, base, rows)
            report(matched, scored, gold, reviews, output / "repeat", detail)
    write_json(output / "selection.json", {"winner_at_fixed_threshold": winner, "initial_usage": usage,
               "repeat_usage": repeat_usage, "combined_spent_usd": float(budget.spent)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.live and (args.previous is None or args.output_dir is None):
        parser.error("--live requires --previous and a fresh --output-dir")
    asyncio.run(run(args.previous, args.output_dir, args.live))


if __name__ == "__main__":
    main()
