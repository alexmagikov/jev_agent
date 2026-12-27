"""Audit each changed final document against P0 and independent v3.1 dev labels."""
import argparse
from collections import defaultdict
from pathlib import Path

from archive.scripts.history.analyze_live_verifier_comparison import aggregate_requests, timing
from archive.scripts.history.run_live_e2e_dev import arguments
from archive.scripts.history.run_research import load_inputs, result_rows, schedule
from src.evaluation.audit import round_error_scores
from src.research.journal import load_jsonl, read_json, write_json
from src.research.scoring import matching_reviews, merge_review_catalogue, natural_detection, quality_report
from src.evaluation.semantic import compare_field, snapshot


def accept(prediction):
    return prediction and prediction["validation"]["status"]


def contents(row):
    if row is None:
        return None
    return {name: {k: v for k, v in field.items() if k != "validation_status"}
            for name, field in row["fields"].items()}


def same_input(rows, reference):
    for row in rows:
        base = reference.get(row["case_id"])
        if base is None or row["initial"] is None:
            continue
        if row["initial"] != base["initial"] or row.get("seed_proposal") != base.get("seed_proposal"):
            raise ValueError(f"{row['key']}: initial candidate differs from P0")


def field_truth(gold, prediction, catalogue):
    overrides = {(r["case_id"], r["field"]): r["equivalent"] for r in matching_reviews(gold, prediction, catalogue)}
    outcome = {}
    pending = []
    for cid, target in gold.items():
        doc = prediction.get(cid)
        fields = doc["fields"] if doc and doc["document_type"] == target["document_type"] else {}
        for name, expected in target["fields"].items():
            actual = fields.get(name)
            semantic = compare_field(target["document_type"], name, expected, actual)[2]
            semantic = overrides.get((cid, name), semantic)
            outcome[cid, name] = semantic
            if semantic is None:
                pending.append({"case_id": cid, "document_type": target["document_type"], "field": name,
                                "expected": snapshot(expected), "predicted": snapshot(actual),
                                "equivalent": None, "reason": ""})
    return outcome, pending


def summarize_changes(reference, rows, gold, reviews, messages):
    a = {cid: r["prediction"] for cid, r in reference.items() if r["prediction"] is not None}
    b = {r["case_id"]: r["prediction"] for r in rows if r["prediction"] is not None}
    a_truth, _ = field_truth(gold, a, reviews)
    b_truth, pending = field_truth(gold, b, reviews)
    outcomes = defaultdict(int)
    changed_docs = []
    for row in rows:
        cid = row["case_id"]
        old, new = a.get(cid), b.get(cid)
        old_fields, new_fields = contents(old) or {}, contents(new) or {}
        fields = []
        for name, expected in gold[cid]["fields"].items():
            old_field, new_field = old_fields.get(name), new_fields.get(name)
            if old_field == new_field:
                continue
            x, y = a_truth[cid, name], b_truth[cid, name]
            if new is None:
                kind = "withheld"
            elif snapshot(old_field) == snapshot(new_field):
                kind = "sources_only"
            elif x is None or y is None:
                kind = "unresolved"
            elif x is False and y is True:
                kind = "corrected"
            elif x is True and y is False:
                kind = "new_error"
            elif x is True:
                kind = "both_semantically_correct"
            else:
                kind = "changed_but_still_wrong"
            outcomes[kind] += 1
            fields.append({"field": name, "before": old_field, "after": new_field, "gold": expected,
                           "before_correct": x, "after_correct": y, "transition": kind})
        old_issues = old["validation"]["issues"] if old else []
        new_issues = new["validation"]["issues"] if new else []
        if fields or accept(old) != accept(new) or old_issues != new_issues:
            changed_docs.append({"case_id": cid, "method": row["method"], "before_acceptance": accept(old),
                                 "after_acceptance": accept(new), "outcome": row["status"],
                                 "failure_code": row["failure_code"], "fields": fields,
                                 "before_issues": old_issues, "after_issues": new_issues,
                                 "dialogue": messages[cid]})
    for key in ("corrected", "new_error", "withheld", "sources_only", "unresolved",
                "both_semantically_correct", "changed_but_still_wrong"):
        outcomes.setdefault(key, 0)
    return dict(outcomes), changed_docs, pending


def first_c_split(row):
    if not row["verdicts"]:
        return None
    raw = row["verdicts"][0]["raw"].get("baseline")
    if raw is None:
        return None
    fields = row["initial"]["fields"]
    scores = {}
    for group in round_error_scores(raw, fields).values():
        for key, p in group.items():
            path = key.split("::", 1)[0]
            scores[path] = max(p, scores.get(path, 0.))
    return scores


def hybrid_contribution(rows, gold, catalogue, changes):
    modified = {x["case_id"]: x for x in changes}
    common, augmented, events = [], [], []
    applicability = defaultdict(int)
    specialist_attempts = defaultdict(int)
    for row in rows:
        scores = first_c_split(row)
        if scores is None:
            continue
        verdict = row["verdicts"][0]
        for component in verdict["raw"]["specialists"]:
            applicability[component] += 1
        for round_ in row["verdicts"]:
            for component in round_["raw"].get("specialists", {}):
                specialist_attempts[component] += 1
        common.append({**row, "verdicts": [{"scores": scores}]})
        augmented.append(row)
        base_paths = {path for path, p in scores.items() if p >= .8}
        additional = {path for path, p in verdict["scores"].items() if p >= .8} - base_paths
        if additional:
            events.append({"case_id": row["case_id"], "base_paths": sorted(base_paths),
                           "specialist_added_paths": sorted(additional),
                           "triggered_first_repair": not base_paths,
                           "specialist_scores": verdict["raw"]["specialist_error_scores"],
                           "final_change": modified.get(row["case_id"])})
    aggregate = lambda trials: natural_detection(trials, gold, catalogue, .8, True, sweep=False)["semantic_reviewed"]
    return {"same_real_c_split": aggregate(common), "hybrid": aggregate(augmented),
            "first_stage_cases_with_complete_scores": len(common),
            "component_applicability_first_verdict": dict(applicability),
            "component_rounds_all_verdicts": dict(specialist_attempts),
            "cases_flagged_only_by_additions_or_at_new_path": events}


def analyze(run, reviews):
    args = arguments()
    jobs, labels, paths = load_inputs(args)
    gold = {row["case_id"]: row for row in labels}
    messages = {j.case.case_id: [m.model_dump(mode="json") for m in j.case.messages] for j in jobs}
    catalogue = merge_review_catalogue(load_jsonl(paths[2]), load_jsonl(reviews) if reviews else [])
    config = read_json(run / "config.json")
    rows = list(result_rows(run, list(schedule(args, jobs))))
    stages = [read_json(p) for p in sorted((run / "requests").glob("*.json"))]
    grouped = {m: [r for r in rows if r["method"] == m] for m in args.methods}
    reference = {r["case_id"]: r for r in grouped["P0"]}
    same_input(rows, reference)
    base_truth = quality_report(gold, {cid: r["prediction"] for cid, r in reference.items()
                                      if r["prediction"]}, catalogue)["correctness"]["semantic"]
    base_fields, _ = field_truth(gold, {cid: r["prediction"] for cid, r in reference.items()
                                        if r["prediction"]}, catalogue)
    result = {"methods": {}, "budget": read_json(run / "budget.json"), "checkpointed": len(rows),
              "expected": len(gold) * len(args.methods), "unresolved_review_snapshots": []}
    result["p0_semantic_errors"] = [
        {"case_id": cid, "field": name, "gold": gold[cid]["fields"][name],
         "prediction": (reference[cid]["prediction"] or {}).get("fields", {}).get(name),
         "dialogue": messages[cid]}
        for (cid, name), correct in base_fields.items() if correct is False
    ]
    pending = {}
    for method, trials in grouped.items():
        usage = [r for r in stages if r["trial"].rsplit("-", 1)[1] == method]
        pred = {r["case_id"]: r["prediction"] for r in trials if r["prediction"] is not None}
        quality = quality_report(gold, pred, catalogue)
        transitions, changes, review_queue = summarize_changes(reference, trials, gold, catalogue, messages)
        for review in review_queue:
            key = (review["case_id"], review["field"], str(review["predicted"]))
            pending[key] = review
        result["methods"][method] = {
            "checkpointed": len(trials), "quality": quality, "changes": changes, "field_transitions": transitions,
            "changed_document_semantic_correctness": {
                c["case_id"]: [base_truth[c["case_id"]], quality["correctness"]["semantic"][c["case_id"]]]
                for c in changes
            },
            "technical_missing_when_baseline_semantically_correct": sum(
                r["prediction"] is None and base_truth[r["case_id"]] is True for r in trials),
            "usage": aggregate_requests(usage, config),
            "phases": {name: aggregate_requests([r for r in usage if r["phase"] == name], config)
                       for name in sorted({r["phase"] for r in usage})},
            "candidate_latency_seconds": timing(r["elapsed_seconds"] for r in trials
                                                if reference.get(r["case_id"], {}).get("seed_proposal")),
            "outcomes": {name: sum(r["status"] == name for r in trials)
                         for name in sorted({r["status"] for r in trials})},
        }
        if method in ("HJ", "HL"):
            result["methods"][method]["live_c_split_ablation"] = hybrid_contribution(trials, gold, catalogue, changes)
    result["unresolved_review_snapshots"] = list(pending.values())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new file")
    summary = analyze(args.run_dir, args.reviews)
    write_json(args.output, summary)
    print(f"{summary['checkpointed']}/{summary['expected']} rows, "
          f"{len(summary['unresolved_review_snapshots'])} unresolved status/value snapshots")


if __name__ == "__main__":
    main()
