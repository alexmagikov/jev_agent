"""Combine frozen C-split with live Contrastive Choice, Calc consistency and line-level scope."""
import argparse
import asyncio
from decimal import Decimal
from pathlib import Path

from typesafe_sdk import AsyncTypeSafeClient

from scripts.shared.audit_jev import read_latest
from archive.scripts.history.jev_contrastive_study import contrastive_request
from archive.scripts.history.jev_improvement_study import Budget, billing_rate, probabilities, report, request, run_primitive
from archive.scripts.history.t_decision_experiment import ROOT, archived_results, load_inputs
from src.verification.hybrid_checks import CALC_KEY, component_ledger, line_payload, line_scores, noul, op, rate_operand
from src.providers.jev import decision_sdk_options
from src.research.journal import load_jsonl, read_json, write_json
from src.run_artifacts import input_fingerprint
from src.settings import DecisionModelSettings

CAP = Decimal(".30")
VARIANTS = {"contrastive-calc": ("calc",), "contrastive-lines": ("lines",), "contrastive-both": ("calc", "lines")}
CALC_CONTROL = ROOT / "experiments/v3-controlled-comparison-20261202T140943Z/c-split-calc/trace.jsonl"
CALC_NATURAL = ROOT / "experiments/v3-natural-c-split-calc/trace.jsonl"
def calc_payloads(jobs):
    control = {(r["case_id"], r["variant"]): r for r in load_jsonl(CALC_CONTROL)}
    natural = read_latest(CALC_NATURAL)
    result = {}
    for i, j in enumerate(jobs):
        cid = j["case_id"]
        if j["kind"] == "controlled":
            row = control[cid, j["variant"]]
            fields, verdict = row["prepared_fields"], row["verdict"]
        else:
            row = natural[cid]
            fields = row["candidates"][0]["checked_fields"]
            verdict = next(v for v in row["jev_rounds"] if v["candidate_index"] == 0 and v.get("answers"))
        if fields != j["prepared"] or verdict.get("state", j["state"])["messages"] != j["state"]["messages"]:
            raise ValueError(f"Calc candidate or dialogue mismatch: {cid}")
        if CALC_KEY in verdict["questions"]:
            result[i] = (verdict.get("state", j["state"]), {CALC_KEY: verdict["questions"][CALC_KEY]})
    return result


def error(noul):
    return float(1 - Decimal(str(noul)))


def combine(jobs, base, raw, components):
    configured, results, diagnostics = [], [], []
    for i, (job, row) in enumerate(zip(jobs, base, strict=True)):
        if i in raw["choice"]:
            choice = raw["choice"][i]
            q = choice["request"]["questions"]["comparison"]
            distribution = probabilities(choice["response"]["answers"]["comparison"], q["criteria"])
            contrastive = sum(p for k, p in distribution.items() if k not in ("keep", "unknown"))
            calc = error(raw["calc"][i]["response"]["answers"][CALC_KEY]["noul"]) if i in raw.get("calc", {}) else None
            line = line_scores(raw["lines"][i]) if i in raw.get("lines", {}) else {}
            chosen = {"calc": calc, "lines": max(line.values(), default=None)}
            value = max([contrastive, *(chosen[k] for k in components if chosen[k] is not None)])
            diagnostics.append({"job_index": i, "case_id": job["case_id"], "variant": job.get("variant"),
                                "contrastive": contrastive, "calc": calc, "lines": line, "appended_error_score": value})
            key = "amount_rub::study_component"
            job = {**job, "questions": {**job["questions"], key: {}}}
            row = {"answers": {**row["answers"], key: {"noul": float(1 - Decimal(str(value)))}}}
        configured.append(job)
        results.append(row)
    return configured, results, diagnostics


def rank(summary):
    c = summary["metrics"]["controlled_roots"]
    n = summary["metrics"]["natural_roots"]
    return (-c["fp"] - n["fp"], c["tp"], n["tp"], summary["ranking"]["controlled_roots"]["average_precision"])


async def study(output, live):
    jobs, gold, reviews, baselines = load_inputs(ROOT)
    base = archived_results(jobs, baselines["Jev 1.14"])
    calc = calc_payloads(jobs)
    lines = {i: p for i, j in enumerate(jobs) if j["document_type"] == "invoice_draft" and (p := line_payload(j))}
    print(f"Preflight: 76 candidates; 56 Choice, {len(calc)} Calc, {len(lines)} line checks "
          f"(max {max(len(q) for _, q in lines.values())} questions/request)", flush=True)
    if not live:
        return
    settings = DecisionModelSettings()
    if (settings.model, settings.base_url) != ("typesafe/jev-1.14", "https://routerai.ru/api"):
        raise ValueError("Unexpected Jev endpoint/model for this pricing")
    output.mkdir(parents=True, exist_ok=False)
    budget = Budget(output / "budget.json", billing_rate(settings), CAP)
    paths = [Path(__file__), CALC_CONTROL, CALC_NATURAL, ROOT / "archive/scripts/history/jev_contrastive_study.py",
             ROOT / "archive/scripts/history/jev_improvement_study.py", ROOT / "data/v3/dev-semantic-reviews.jsonl",
             ROOT / "data/v3/jev_probe_pairs_dev.jsonl", ROOT / "data/v3/cases_v3.jsonl", ROOT / "data/v3/labels_v3.jsonl"]
    write_json(output / "config.json", {"inputs": [input_fingerprint(p) for p in paths],
               "model": settings.model, "provider": settings.base_url, "cap_usd": float(CAP),
               "variant_components": VARIANTS, "threshold": .8, "ranking": "min combined FP, max controlled TP, natural TP, control AP",
               "rate_input_usd_per_million": settings.input_price_per_million, "retries": 0})

    def save(name, raw, components):
        j, r, trace = combine(jobs, base, raw, components)
        return report(j, r, gold, reviews, output / name, trace)

    async def stages(sdk, prefix, names):
        raw, usage = {}, {}
        numbered = {id(j): i for i, j in enumerate(jobs)}
        for name in names:
            payload = {"calc": calc, "lines": lines}.get(name)
            options = {}
            if payload is not None:
                options = {"builder": lambda j, _: payload[numbered[id(j)]],
                           "eligible": lambda j: numbered[id(j)] in payload}
            if name == "choice":
                options = {"builder": contrastive_request}
            raw[name], usage[name] = await run_primitive(
                sdk, output / f"{prefix}-trace-{name}", jobs, name, budget,
                parallelism=1 if name == "lines" else 4, **options)
        return raw, usage

    async with AsyncTypeSafeClient(**decision_sdk_options(settings, max_retries=0)) as sdk:
        raw, initial = await stages(sdk, "initial", ("choice", "calc", "lines"))
        save("contrastive-reference", raw, ())
        summaries = {name: save(name, raw, comps) for name, comps in VARIANTS.items()}
        best = max(VARIANTS, key=lambda x: rank(summaries[x]))
        write_json(output / "selection.json", {"winner": best, "initial": initial, "repeats": []})
        repeated = []
        for i in (1, 2):
            new, usage = await stages(sdk, f"repeat-{i}", ("choice", *VARIANTS[best]))
            save(f"reference-repeat-{i}", new, ())
            save(f"repeat-{i}", new, VARIANTS[best])
            repeated.append(usage)
            write_json(output / "selection.json", {"winner": best, "initial": initial, "repeats": repeated,
                                                  "cost_usd": float(budget.spent)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.live and args.output_dir is None:
        parser.error("--live requires a fresh --output-dir")
    asyncio.run(study(args.output_dir, args.live))


if __name__ == "__main__":
    main()
