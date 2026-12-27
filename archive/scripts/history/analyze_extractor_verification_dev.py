"""Score the two extraction arms with one shared Jev and Luna repair policy."""
import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random
from statistics import mean

from archive.scripts.history.analyze_live_e2e_dev import field_truth, summarize_changes
from archive.scripts.history.analyze_live_verifier_comparison import aggregate_requests, timing
from archive.scripts.history.run_extractor_verification_dev import router_charge, sources
from src.research.journal import load_jsonl, read_json, write_json
from src.research.scoring import merge_review_catalogue, natural_detection, quality_report
from src.evaluation.semantic import snapshot


def paired_delta(labels, by_arm):
    a, b = by_arm["luna"], by_arm["deepseek"]
    docs = []
    for cid, label in labels.items():
        db, da = (x["correctness"]["semantic"][cid] for x in b["quality"])
        lb, la = (x["correctness"]["semantic"][cid] for x in a["quality"])
        fields = [(cid, name) for name in label["fields"]]
        vals = [t[k] for arm in (a, b) for t in arm["truth"] for k in fields]
        if None in (db, da, lb, la) or None in vals:
            return None
        totals = [sum(t[k] for k in fields) for arm in (a, b) for t in arm["truth"]]
        docs.append((da - db - (la - lb), totals[3] - totals[2] - (totals[1] - totals[0]), len(fields)))
    rng = Random(31)
    dd, fd = [], []
    for _ in range(10000):
        x, y, n = map(sum, zip(*rng.choices(docs, k=len(docs))))
        dd.append(x / len(docs))
        fd.append(y / n)
    return {"document_delta": mean(d[0] for d in docs),
            "field_delta": sum(d[1] for d in docs) / sum(d[2] for d in docs),
            "document_interval": [sorted(dd)[250], sorted(dd)[9749]],
            "field_interval": [sorted(fd)[250], sorted(fd)[9749]]}


def read_wires(directory):
    return [read_json(p) for p in sorted(directory.glob("*.json"))]


def breakdown(gold, output, truth):
    result = []
    for (cid, field), verdict in truth.items():
        if verdict is not False or cid not in output:
            continue
        correct = gold[cid]["fields"][field]
        observed = output[cid]["fields"].get(field)
        if observed is None or correct["status"] == "fillable" and observed["status"] != "fillable":
            kind = "omission_or_unusable"
        elif correct["status"] != "fillable" and observed["status"] == "fillable":
            kind = "unsupported_value"
        elif observed["status"] != correct["status"]:
            kind = "nonfillable_status"
        else:
            kind = "wrong_list_content" if field == "items" else "wrong_value"
        result.append({"case_id": cid, "field": field, "type": kind, "expected": snapshot(correct),
                       "predicted": snapshot(observed)})
    return result


def analyze(output, extra_reviews):
    jobs, labels, paths, archived = sources()
    gold = {r["case_id"]: r for r in labels}
    messages = {j.case.case_id: [m.model_dump(mode="json") for m in j.case.messages] for j in jobs}
    reviews = merge_review_catalogue(load_jsonl(paths[2]), load_jsonl(extra_reviews) if extra_reviews else [])
    config = read_json(output / "config.json")
    pricing = {**config, "llm": config["luna"]}
    current = read_wires(output / "requests")
    deep = read_wires(output / "deepseek" / "requests")
    by_arm, pending = {}, {}
    for arm in ("luna", "deepseek"):
        trials = {r["case_id"]: r for r in read_wires(output / "trials") if r["method"] == arm}
        if set(trials) != set(gold):
            raise ValueError(f"{arm}: incomplete verification cohort")
        before, after = ({cid: r[name] for cid, r in trials.items() if r[name] is not None}
                         for name in ("initial", "prediction"))
        bt, bp = field_truth(gold, before, reviews)
        at, ap = field_truth(gold, after, reviews)
        for r in bp + ap:
            pending[json.dumps(r, ensure_ascii=False, sort_keys=True)] = r
        changes, details, _ = summarize_changes(
            {cid: {**r, "prediction": r["initial"]} for cid, r in trials.items()}, list(trials.values()), gold, reviews, messages,
        )
        base_err = sum(v is False and k[0] in before for k, v in bt.items())
        base_correct = sum(v is True and k[0] in before for k, v in bt.items())
        scored = natural_detection(list(trials.values()), gold, reviews, .8, True, sweep=False)
        initial_http = deep if arm == "deepseek" else [entry for _, entry in archived.values()]
        by_arm[arm] = {
            "quality": [quality_report(gold, pred, reviews) for pred in (before, after)],
            "truth": (bt, at), "outputs": [before, after],
            "valid_initial": sorted(cid for cid in before if before[cid]["fields"]),
            "initial_failures": {cid: r["failure_code"] for cid, r in trials.items() if r["status"] == "invalid_initial"},
            "trial_outcomes": dict(Counter(r["status"] for r in trials.values())),
            "changes": changes, "changed_documents": details,
            "semantic_errors_before": breakdown(gold, before, bt),
            "semantic_errors_after": breakdown(gold, after, at),
            "fix_fraction": changes["corrected"] / base_err if base_err else None,
            "regression_fraction": changes["new_error"] / base_correct if base_correct else None,
            "first_verdict": scored,
            "initial_usage": aggregate_requests(initial_http, pricing if arm == "luna" else {
                **pricing, "llm": {**config["deepseek"], "input_price_per_million": 0, "output_price_per_million": 0},
            }),
            "downstream": {phase: aggregate_requests([{**r, "trial": r["trial"] + "-P5"} for r in current
                                                       if r["trial"].startswith(arm + "-") and r["phase"] == phase], pricing)
                           for phase in ("verification", "targeted_repair")},
            "candidate_downstream_seconds": timing(r["elapsed_seconds"] for r in trials.values()
                                                   if r.get("elapsed_seconds") is not None and r["case_id"] in archived),
        }
        if arm == "deepseek":
            initial_usage = by_arm[arm]["initial_usage"]
            initial_usage.pop("usd")
            initial_usage["uncached_rub"] = sum(router_charge(r["request_body"], r["response"])
                                                for r in deep if r["response"] and r["response"]["status_code"] == 200)
            costs = [json.loads(r["response"]["body"])["usage"].get("cost") for r in deep
                     if r["response"] and r["response"]["status_code"] == 200]
            initial_usage["provider_reported_rub"] = sum(costs) if all(isinstance(p, (int, float)) for p in costs) else None
    ids = set(by_arm["luna"]["valid_initial"]) & set(by_arm["deepseek"]["valid_initial"])
    common = {cid: gold[cid] for cid in sorted(ids)}
    for result in by_arm.values():
        result["common_quality"] = [quality_report(common, {cid: pred[cid] for cid in ids if cid in pred}, reviews)
                                    for pred in result.pop("outputs")]
    delta = paired_delta(gold, by_arm)
    for result in by_arm.values():
        result.pop("truth")
    write_json(output / "comparison.json", {"arms": by_arm, "paired_delta": delta,
                                             "common_ids": sorted(ids), "pending_reviews": list(pending.values())})
    print(f"{len(pending)} semantic judgements pending", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args()
    analyze(args.output, args.reviews)
