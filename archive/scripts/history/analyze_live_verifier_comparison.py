"""Offline summaries at the two registered thresholds and test cost projections."""
import argparse
import copy
import json
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import median

from archive.scripts.history.run_live_verifier_comparison import METHODS, arguments
from archive.scripts.history.run_research import ROOT, load_inputs, result_rows, schedule
from src.evaluation.audit import round_error_scores
from src.research.journal import load_jsonl, read_json, write_json
from src.research.scoring import controlled_report, natural_detection, response_usage
from src.run_artifacts import input_fingerprint

THRESHOLDS = (.8, .78)
EFFECTS = (("P4", "HL"), ("P5", "HJ"), ("P4", "P5"), ("HL", "HJ"))
TEST_SIZES = {"controlled": 80, "natural": 150, "clean": 5}
REPAIR_REF = ROOT / "experiments/v3-natural-luna-20261202T152108Z/report.json"
FREEZE_REF = (ROOT / "experiments/v3-prompt-language-20261204-retry"
              / "ru.runs/20261204T124429.963037Z-72be216f/run.json")


def classify_request(record):
    body = json.loads(record["request_body"])
    if "questions" not in body:
        body = json.loads(body["messages"][-1]["content"])
    keys = set(body["questions"])
    if keys == {"comparison"}:
        return "choice"
    if keys == {"amount_rub::total_consistent"}:
        return "calc"
    if keys and all(key.startswith(("line", "term")) for key in keys):
        return "lines"
    return "c-split"


def timing(values):
    ordered = sorted(values)
    return {"n": len(ordered), "sum": sum(ordered), "p50": median(ordered) if ordered else None,
            "p95_nearest_rank": ordered[ceil(.95 * len(ordered)) - 1] if ordered else None}


def aggregate_requests(records, config):
    values = [response_usage(r, config) for r in records]
    return {"requests": len(records), "input_tokens": sum(v[0] or 0 for v in values),
            "output_tokens": sum(v[1] or 0 for v in values),
            "usage_complete": all(v[0] is not None and v[2] is not None for v in values),
            "usd": sum(v[2] for v in values if v[2] is not None),
            "latency_seconds": timing(r["response"]["elapsed_seconds"] for r in records if r["response"])}


def diagnostics(sample, rows, gold, reviews, threshold):
    if sample == "controlled":
        m = controlled_report(rows, gold, threshold, True, sweep=False)
        return {"roots": m["roots"], "targets": m["targets"], "pair_success": m["pair_success"],
                "complete_pairs": m["complete_pairs"], "mechanisms": m["mechanisms"],
                "clean_document_pass_rate": m["clean_document_pass_rate"]}
    m = natural_detection(rows, gold, reviews, threshold, True, sweep=False)
    return {"roots": m["semantic_reviewed"], "coverage": m["scored_field_fraction"],
            "semantic_complete": m["semantic_complete"], "scores": m["scores"]}


def only_live_base(rows):
    result = copy.deepcopy(rows)
    for row in result:
        if not row["verdicts"]:
            continue
        verdict = row["verdicts"][0]
        if "baseline" not in verdict["raw"]:
            continue
        scores = {}
        for group in round_error_scores(verdict["raw"]["baseline"], row["initial"]["fields"]).values():
            for key, score in group.items():
                path = key.split("::", 1)[0]
                scores[path] = max(score, scores.get(path, 0.))
        verdict["scores"] = scores
    return result


def changes(a, b):
    keys = ("tp", "fp", "fn", "f1", "average_precision")
    roots = {k: b["roots"][k] - a["roots"][k]
             for k in keys if a["roots"].get(k) is not None and b["roots"].get(k) is not None}
    if "pair_success" in a and a["pair_success"] is not None and b["pair_success"] is not None:
        roots["pair_success_delta"] = b["pair_success"] - a["pair_success"]
    return roots


def new_specialist_flags(rows, baseline, threshold):
    added = defaultdict(list)
    for row, base in zip(rows, baseline, strict=True):
        if not row["verdicts"] or base["verdicts"][0]["scores"].get("amount_rub", 0) >= threshold:
            continue
        scores = row["verdicts"][0]["raw"].get("specialist_error_scores", {})
        for stage in ("choice", "calc", "lines"):
            p = max((value for name, value in scores.items()
                     if name == stage or name.startswith(stage + ".")), default=0.)
            if p >= threshold:
                added[stage].append({"case_id": row["case_id"], "variant": row["variant"], "score": p})
    return dict(added)


def error_lists(sample, rows, gold, metrics, threshold):
    if sample == "natural":
        return {kind: [(r["case_id"], r["field"], r["score"]) for r in metrics["scores"]
                       if (r["semantic_error"] is False and r["score"] >= threshold if kind == "fp"
                           else r["semantic_error"] is True and r["score"] < threshold)]
                for kind in ("fp", "fn")}
    output = {"fp": [], "fn": []}
    for row in rows:
        if not row["verdicts"]:
            continue
        scores = row["verdicts"][0]["scores"]
        case = row["case_id"]
        target = row["target"].split("[", 1)[0].split(".", 1)[0]
        for root in gold[case]["fields"]:
            p = max((value for path, value in scores.items()
                     if path == root or path.startswith((root + "[", root + "."))), default=None)
            if p is None:
                continue
            is_error = row["variant"] == "wrong" and root == target
            if is_error and p < threshold:
                output["fn"].append((case, row["variant"], root, p))
            elif not is_error and p >= threshold:
                output["fp"].append((case, row["variant"], root, p))
    return output


def analyze_slice(path, sample):
    config = read_json(path / "config.json")
    jobs, labels, paths = load_inputs(arguments(sample, None))
    if config["inputs"] != [input_fingerprint(p) for p in paths]:
        raise ValueError(f"{sample}: source fingerprints differ from the live run")
    catalogue = load_jsonl(paths[2])
    gold = {row["case_id"]: row for row in labels}
    schedule_rows = list(schedule(arguments(sample, None), jobs))
    recoveries = [parent / sample for parent in sorted(path.parent.glob("recovery*"))
                  if (parent / sample / "config.json").is_file()]
    request_dirs = [path, *recoveries]
    rows = list(result_rows(request_dirs[-1], schedule_rows))
    requests = [read_json(p) for directory in request_dirs for p in sorted((directory / "requests").glob("*.json"))]
    grouped = {method: [r for r in rows if r["method"] == method] for method in METHODS}
    reqs = {method: [r for r in requests if r["trial"].rsplit("-", 1)[1] == method] for method in METHODS}
    result = {"complete": len(rows) == len(schedule_rows) and all(r["status"] == "complete" for r in rows),
              "checkpoints": len(rows), "scheduled": len(schedule_rows),
              "methods": {}, "effects": {}}
    for method, trials in grouped.items():
        usage = reqs[method]
        phases = defaultdict(list)
        for record in usage:
            phases[classify_request(record)].append(record)
        by_key = defaultdict(list)
        for request in usage:
            by_key[request["trial"]].append(request)
        stage_keys = {"choice": set(), "calc": set(), "lines": set(), "c-split": set()}
        for r in trials:
            if not r["verdicts"]:
                continue
            stage_keys["c-split"].add(r["key"])
            for stage in r["verdicts"][0]["raw"].get("specialists", {}):
                stage_keys[stage].add(r["key"])
        counts = {stage: len(keys) for stage, keys in stage_keys.items()}
        count_drafts = sum(bool(r["verdicts"]) for r in trials)
        output = {"aggregate": aggregate_requests(usage, config),
                  "stages": {stage: aggregate_requests(records, config) for stage, records in phases.items()},
                  "successful_request_usage": aggregate_requests(
                      [r for r in usage if r["response"] and r["response"]["status_code"] == 200], config),
                  "draft_http_latency_seconds": timing(
                      sum(r["response"]["elapsed_seconds"] for r in by_key[trial["key"]] if r["response"])
                      for trial in trials if trial["verdicts"]),
                  "eligible_or_completed": {stage: counts.get(stage, 0)
                                            for stage in ("c-split", "choice", "calc", "lines")},
                  "drafts": count_drafts, "trial_latency_seconds": timing(r["elapsed_seconds"] for r in trials if r["verdicts"]),
                  "resolved_models": sorted({json.loads(r["response"]["body"])["model"]
                                             for r in usage if r["response"] and r["response"]["status_code"] == 200}),
                  "by_threshold": {}, "direct_base_only": {}}
        for threshold in THRESHOLDS:
            key = f"{threshold:.2f}"
            values = diagnostics(sample, trials, gold, catalogue, threshold)
            values["errors"] = error_lists(sample, trials, gold, values, threshold)
            values["any_flag"] = sum(bool(r["verdicts"]) and max(r["verdicts"][0]["scores"].values(), default=0) >= threshold
                                     for r in trials)
            values["clean_correct_candidates_flagged"] = sum(
                r["variant"] == "correct" and bool(r["verdicts"])
                and max(r["verdicts"][0]["scores"].values(), default=0) >= threshold for r in trials)
            values["forecast_clean_sample_usd"] = None
            if sample == "controlled":
                clean = [r for r in trials if r["variant"] == "correct"]
                if len(clean) == 15:
                    values["forecast_clean_sample_usd"] = sum(
                        aggregate_requests(by_key[r["key"]], config)["usd"] for r in clean) / len(clean) * TEST_SIZES["clean"]
            output["by_threshold"][key] = values
            if method in ("HJ", "HL"):
                base_trials = only_live_base(trials)
                base = diagnostics(sample, base_trials, gold, catalogue, threshold)
                output["direct_base_only"][key] = {"roots": base["roots"], "change_with_specialists": changes(base, values),
                                                   "new_specialist_flags": new_specialist_flags(trials, base_trials, threshold)}
        result["methods"][method] = output
    for t in (f"{t:.2f}" for t in THRESHOLDS):
        effect = {}
        for left, right in EFFECTS:
            a, b = result["methods"][left], result["methods"][right]
            effect[f"{left}→{right}"] = {
                **changes(a["by_threshold"][t], b["by_threshold"][t]),
                "usd_delta": b["aggregate"]["usd"] - a["aggregate"]["usd"],
                "input_tokens_delta": b["aggregate"]["input_tokens"] - a["aggregate"]["input_tokens"],
                "output_tokens_delta": b["aggregate"]["output_tokens"] - a["aggregate"]["output_tokens"],
                "requests_delta": b["aggregate"]["requests"] - a["aggregate"]["requests"],
            }
        result["effects"][t] = effect
    return result


def projection(slices):
    if not all(slices.get(s, {}).get("complete") for s in ("controlled", "natural")):
        return None
    if not all(row["successful_request_usage"]["usage_complete"] for src in slices.values()
               for row in src["methods"].values()):
        return None
    repair = read_json(REPAIR_REF)["cost_comparison"]["phases"]["enhanced"]
    repair_mean = repair["cost_usd"] / repair["calls"]
    freeze_mean = read_json(FREEZE_REF)["usage"]["llm"]["estimated_cost"] / 50
    per_method = {}
    for method in METHODS:
        c, n = [slices[s]["methods"][method] for s in ("controlled", "natural")]
        cost_c, cost_n = c["successful_request_usage"]["usd"], n["successful_request_usage"]["usd"]
        fixed = cost_c * TEST_SIZES["controlled"] / 30 + cost_n * TEST_SIZES["natural"] / 50
        fixed += c["by_threshold"]["0.80"]["forecast_clean_sample_usd"]
        all_in = {}
        verify_c = cost_c / c["drafts"]
        verify_n = cost_n / n["drafts"]
        for t in ("0.80", "0.78"):
            a, b = c["by_threshold"][t], n["by_threshold"][t]
            additional = (a["any_flag"] * TEST_SIZES["controlled"] / 30 * (verify_c + repair_mean)
                          + b["any_flag"] * TEST_SIZES["natural"] / 50 * (verify_n + repair_mean)
                          + a["clean_correct_candidates_flagged"] * TEST_SIZES["clean"] / 15 * (verify_c + repair_mean))
            all_in[t] = fixed + additional
        all_flagged = fixed + (TEST_SIZES["controlled"] + TEST_SIZES["clean"]) * (verify_c + repair_mean)
        all_flagged += (n["drafts"] / 50 * TEST_SIZES["natural"]) * (verify_n + repair_mean)
        per_method[method] = {"first_verdict_per_repeat_usd": fixed, "end_to_end_per_repeat_usd": all_in,
                              "sensitivity_if_every_draft_is_repaired_per_repeat_usd": all_flagged}
    return {"scope": "P4/P5/HJ/HL only; 80 controlled + 150 natural + 5 clean, three repeats",
            "rates": "observed dev API usage at configured rates, not a quotation or hard upper limit",
            "shared_freeze_usd": freeze_mean * TEST_SIZES["natural"],
            "repair_usd_per_call": repair_mean, "historic_repair_calls": repair["calls"],
            "methods": per_method,
            "total_first_verdict_three_repeats_usd": 3 * sum(x["first_verdict_per_repeat_usd"] for x in per_method.values()),
            "total_primary_end_to_end_three_repeats_usd": 3 * sum(x["end_to_end_per_repeat_usd"]["0.80"] for x in per_method.values()),
            "total_secondary_end_to_end_three_repeats_usd": 3 * sum(x["end_to_end_per_repeat_usd"]["0.78"] for x in per_method.values()),
            "external_repair_reference": str(REPAIR_REF.relative_to(ROOT)),
            "external_initialization_reference": str(FREEZE_REF.relative_to(ROOT))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new file")
    slices = {s: analyze_slice(args.run_dir / s, s) for s in ("controlled", "natural")
              if (args.run_dir / s / "config.json").is_file()}
    budgets = [args.run_dir / "budget.json", *sorted(args.run_dir.glob("recovery*/budget.json"))]
    write_json(args.output, {"run_dir": str(args.run_dir), "slices": slices,
                            "budget": read_json(budgets[-1]),
                            "test_projection": projection(slices)})
    print(args.output)


if __name__ == "__main__":
    main()
