"""Combine frozen C-split with live Contrastive Choice, Calc consistency and line-level scope."""
import argparse
import asyncio
from decimal import Decimal
from pathlib import Path

from typesafe_sdk import AsyncTypeSafeClient

from scripts.shared.audit_jev import read_latest
from scripts.history.jev_contrastive_study import contrastive_request
from scripts.history.jev_improvement_study import Budget, billing_rate, probabilities, report, request, run_primitive
from scripts.history.t_decision_experiment import ROOT, archived_results, load_inputs
from src.client import decision_sdk_options
from src.research_journal import load_jsonl, read_json, write_json
from src.run_artifacts import input_fingerprint
from src.settings import DecisionModelSettings

CAP = Decimal(".30")
VARIANTS = {"contrastive-calc": ("calc",), "contrastive-lines": ("lines",), "contrastive-both": ("calc", "lines")}
CALC_CONTROL = ROOT / "experiments/v3-controlled-comparison-20261202T140943Z/c-split-calc/trace.jsonl"
CALC_NATURAL = ROOT / "experiments/v3-natural-c-split-calc/trace.jsonl"
CALC_KEY = "amount_rub::total_consistent"


def op(node, *names):
    return isinstance(node, list) and node[0] in names


def rate_operand(node):
    if op(node, "Add", "Sub") and node[1] == {"literal": 100} and isinstance(node[2], dict):
        return node[2].get("operand")
    if op(node, "Add") and node[2] == {"literal": 100} and isinstance(node[1], dict):
        return node[1].get("operand")
    return None


def component_ledger(tree, sources):
    """Expose mathematical membership of a term in particular percentage multipliers."""
    operations, components = {}, {}
    sources = {x["name"]: x["source"] for x in sources}

    def split(node, applied=(), sign=1):
        if op(node, "Add", "Sub"):
            split(node[1], applied, sign)
            split(node[2], applied, -sign if node[0] == "Sub" else sign)
            return
        if op(node, "Div") and node[2] == {"literal": 100} and op(node[1], "Mult"):
            left, right = node[1][1:]
            factor, basis = (left, right) if rate_operand(left) else (right, left)
            name = rate_operand(factor)
            if name in sources:
                identifier = f"op{len(operations)}"
                operations[identifier] = {"direction": "increase" if factor[0] == "Add" else "decrease",
                                          "rate_operand": name, "rate_source": sources[name]}
                split(basis, (*applied, identifier), sign)
                return
        identifier = f"term{len(components)}"
        components[identifier] = {"expression": node, "sign": sign, "applied_percent_operations": list(applied)}

    split(tree)
    return operations, components


def noul(instructions, yes, no):
    return {"type": "noul", "instructions": instructions, "criteria": {"true": yes, "false": no}}


def line_payload(job):
    state, _ = request(job, "choice")
    formula = state["candidate"]["formula"]
    if not formula:
        return None
    operations, terms = component_ledger(formula["tree"], formula["sources"])
    lines = job["prepared"]["items"]["value"] or []
    state = {"messages": state["messages"], "contract": state["contract"], "amount_contract": state["amount_contract"],
             "candidate_lines": lines, "operand_sources": formula["sources"],
             "percentage_operations": operations, "additive_components": terms,
             "mathematical_note": "Components expose additive parts and which literal percentage operations affect them. "
             "They do not assign a component to an invoice line. Signs indicate addition or subtraction only."}
    questions = {}
    for i, line in enumerate(lines):
        questions[f"line{i}.component"] = {"type": "choice", "instructions": {
            "line": line, "task": "Which component in additive_components represents this particular line in the "
            "candidate calculation? Use source roles and expressions, including a flat service charge when quantity "
            "or unit price is null. An applied percentage does not itself constitute a component for the line. "
            "Use absent only when no calculation component covers this line. Use unresolved when the mapping cannot "
            "be decomposed or decided confidently."}, "criteria": {
                **{name: f"additive_components.{name} represents this line" for name in terms},
                "absent": "No component covers this line", "unresolved": "Mapping is uncertain or a shared aggregate"}}
        questions[f"line{i}.billed"] = noul(
            {"line": line, "task": "Does the current dialogue explicitly require charging this line in the payable total? "
             "Judge only billing scope from the dialogue, including confirmed whole-line fees."},
            "It is explicitly a current billed component.", "It is not clearly a billed component of the current invoice.")
        for name, operation in operations.items():
            questions[f"line{i}.{name}.eligible"] = noul(
                {"line": line, "operation": operation, "task": "From the dialogue alone, should this specific "
                 "percentage change affect this particular line? Decide from the cited rate and current price basis. "
                 "Use uncertainty if scope is unresolved. A tax already included in the unit price is not an increase."},
                "The operation must apply to this line.", "The line is exempt, already includes it or belongs to another base.")
    for name, term in terms.items():
        if isinstance(term["expression"], dict) and "operand" in term["expression"]:
            questions[f"{name}.authorized"] = noul(
                {"component": term, "task": "Is including this sourced component with this plus or minus sign justified "
                 "for the current payable total? A flat service, charge, deduction or directly stated line subtotal is valid "
                 "when current and applicable. Judge its role separately from any adjustment applied to it."},
                "The component and sign are justified or no clear error is supported.",
                "The component is clearly unrelated, obsolete, duplicated or has the wrong sign.")
    return (state, questions) if questions else None


def line_scores(entry):
    state, questions = (entry["request"][key] for key in ("state", "questions"))
    answers = entry["response"]["answers"]
    terms = state["additive_components"]
    results = {}
    for i, _ in enumerate(state["candidate_lines"]):
        label = f"line{i}"
        key = f"{label}.component"
        mapping = probabilities(answers[key], questions[key]["criteria"])
        billed = answers[f"{label}.billed"]["noul"]
        included = sum(mapping[k] for k in terms)
        results[f"{label}.missing"] = min(billed, mapping["absent"])
        results[f"{label}.unexpected"] = min(1 - billed, included)
        for name in state["percentage_operations"]:
            desired = answers[f"{label}.{name}.eligible"]["noul"]
            present = sum(mapping[k] for k, term in terms.items() if name in term["applied_percent_operations"])
            absent = sum(mapping[k] for k, term in terms.items() if name not in term["applied_percent_operations"])
            results[f"{label}.{name}.underapplied"] = min(desired, absent)
            results[f"{label}.{name}.overapplied"] = min(1 - desired, present)
    for key in questions:
        if key.endswith(".authorized"):
            results[key] = 1 - answers[key]["noul"]
    return results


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
    paths = [Path(__file__), CALC_CONTROL, CALC_NATURAL, ROOT / "scripts/history/jev_contrastive_study.py",
             ROOT / "scripts/history/jev_improvement_study.py", ROOT / "data/v3/dev-semantic-reviews.jsonl",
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
