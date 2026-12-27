"""Reproduce the numeric-focus dev comparison and threshold sweep offline."""

import argparse
import csv
import json
from pathlib import Path

from scripts.shared.audit_jev import read_latest
from archive.scripts.history.run_controlled_probes import load_jsonl, ranking_metrics, summarize
from src.evaluation.audit import first_verdict_rows, round_error_scores
from src.evaluation.semantic import compare_field, score_fields

EXPERIMENTS = Path("experiments")
DATA = Path("data/v3")
ARCHITECTURES = ("c-split", "c-split-calc", "c-split-numeric-focus")
METRICS = ("tp", "fp", "fn", "tn", "precision", "recall", "fpr", "f1")


def natural_sample(directory, labels, reviews):
    records = read_latest(directory / "trace.jsonl")
    rows, skipped = first_verdict_rows(records.values(), labels)
    if skipped or len(rows) != 454:
        raise ValueError(f"Incomplete first-verdict sample: {directory}")
    validated = score_fields(rows, reviews, threshold=0.8)
    if not validated["semantic_complete"]:
        raise ValueError(f"Incomplete semantic adjudication: {directory}")
    decisions = {(r["case_id"], r["field"]): r["equivalent"] for r in reviews}
    scored = []
    for row in rows:
        key = (row["case_id"], row["field"])
        _, _, correct = compare_field(row["document_type"], row["field"], row["expected"], row["predicted"])
        correct = decisions.get(key, correct)
        if correct is None:
            raise ValueError(f"Unresolved semantic label: {key}")
        scored.append((row["max_error_probability"], not correct))
    sample = {case_id: (r["messages"], r["candidates"][0])
              for case_id, r in records.items() if r.get("candidates")}
    if len(sample) != 46 or sum(error for _, error in scored) != 4:
        raise ValueError(f"Unexpected dev sample: {directory}")
    return sample, scored


def tally(scored, threshold):
    tp = sum(error and score >= threshold for score, error in scored)
    fp = sum(not error and score >= threshold for score, error in scored)
    positives = sum(error for _, error in scored)
    fn, tn = positives - tp, len(scored) - positives - fp
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / positives, fpr=fp / (tn + fp), f1=2 * tp / (2 * tp + fp + fn))


def controlled_metrics(rows, threshold, *, include_ranking=False):
    rescored = []
    for row in rows:
        checks = round_error_scores(row["verdict"], row["prepared_fields"])
        scores = {root: max(values.values()) for root, values in checks.items()}
        rescored.append({
            **row, "threshold": threshold, "target_flagged": row["target_error_probability"] >= threshold,
            "any_flagged": max(scores.values()) >= threshold,
            "non_target_root_flags": [root for root, score in scores.items()
                                      if root != row["root"] and score >= threshold],
        })
    result = summarize(rescored, 15)
    keys = (*METRICS, "roc_auc", "average_precision") if include_ranking else METRICS
    return {
        "controlled_target": {**{k: result[k] for k in keys}, "successful_pairs": result["pair_successes"]},
        "controlled_roots": {k: result["roots"][k] for k in keys},
    }


def read_report(directory):
    return json.loads((directory / "report.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=EXPERIMENTS / "numeric-focus-comparison-r1")
    args = parser.parse_args()
    labels = load_jsonl(DATA / "labels_v3.jsonl")
    reviews = load_jsonl(DATA / "dev-semantic-reviews.jsonl")
    controlled_reference = natural_reference = None
    comparison, grid = {}, []
    for architecture in ARCHITECTURES:
        if architecture == "c-split-numeric-focus":
            controlled = EXPERIMENTS / "numeric-focus-controlled-r1"
            natural = EXPERIMENTS / "numeric-focus-natural-r1"
        else:
            controlled = EXPERIMENTS / "v3-controlled-comparison-20261202T140943Z" / architecture
            natural = EXPERIMENTS / f"v3-natural-{architecture}"
        rows = load_jsonl(controlled / "trace.jsonl")
        controlled_sample = {(r["case_id"], r["variant"]): (r["path"], r["prepared_fields"])
                             for r in rows}
        natural_cases, natural_scores = natural_sample(natural, labels, reviews)
        if controlled_reference is None:
            controlled_reference, natural_reference = controlled_sample, natural_cases
        if len(controlled_sample) != 30 or controlled_sample != controlled_reference or natural_cases != natural_reference:
            raise ValueError(f"Candidates differ or are incomplete: {architecture}")

        control_report, natural_report = read_report(controlled), read_report(natural)
        if "cost_comparison" in natural_report:
            usage = natural_report["cost_comparison"]["phases"]["verification"]
            expense = dict(calls=usage["calls"], cost_usd=usage["cost_usd"],
                           seconds=usage["usage"]["elapsed_seconds"], scope="Jev calls including repair rechecks")
        else:
            expense = dict(calls=natural_report["usage"]["sdk_calls"],
                           cost_usd=natural_report["cost_estimate"]["total_usd"],
                           seconds=natural_report["usage"]["elapsed_seconds"], scope="Jev first-verdict calls")
        metrics_at_threshold = controlled_metrics(rows, 0.8, include_ranking=True)
        comparison[architecture] = {
            "reports": [str(controlled / "report.json"), str(natural / "report.json")],
            **metrics_at_threshold,
            "controlled_usage": dict(calls=control_report["usage"]["sdk_calls"],
                                     cost_usd=control_report["cost_estimate"]["total_usd"],
                                     seconds=control_report["elapsed_seconds"]),
            "natural_roots": {**tally(natural_scores, 0.8), **ranking_metrics(natural_scores)},
            "natural_usage": expense,
        }
        for i in range(1, 101):
            threshold = i / 100
            scopes = controlled_metrics(rows, threshold)
            scopes["natural_roots"] = tally(natural_scores, threshold)
            grid.extend(dict(architecture=architecture, scope=scope, threshold=threshold, **metrics)
                        for scope, metrics in scopes.items())
    zero_fp = {}
    for row in grid:
        if row["fp"] == 0:
            zero_fp.setdefault(row["architecture"], {}).setdefault(row["scope"], []).append(row)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "thresholds.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("architecture", "scope", "threshold", *METRICS, "successful_pairs"))
        writer.writeheader()
        writer.writerows(grid)
    (args.output_dir / "report.json").write_text(json.dumps({
        "threshold": 0.8, "experiments": comparison, "zero_fp": zero_fp,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
