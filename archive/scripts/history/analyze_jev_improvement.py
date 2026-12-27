"""Rescore archived ablations and sweep the specialist threshold with frozen C-split."""
import argparse
import csv
from decimal import Decimal
from pathlib import Path

from scripts.shared.audit_jev import read_latest
from archive.scripts.history.jev_improvement_study import ROOT, load_inputs
from archive.scripts.history.run_controlled_probes import ranking_metrics
from archive.scripts.history.t_decision_experiment import archived_results, collect
from src.evaluation.audit import round_error_scores
from src.research.journal import load_jsonl, read_json, write_json
from src.run_artifacts import input_fingerprint

ARCHIVE = ROOT / "experiments"
HISTORICAL = {
    "original": ("v3-controlled-comparison-20261202T140943Z/c-split-original", "v3-natural-c-split-original"),
    "calc": ("v3-controlled-comparison-20261202T140943Z/c-split-calc", "v3-natural-c-split-calc"),
    "c-split-rerun": ("c-split-controlled-rerun-r1", "c-split-natural-rerun-r1"),
    **{name: (f"{name}-controlled-r1", f"{name}-natural-r1") for name in
       ("negative", "refined", "value-refined", "status-refined", "numeric-focus")},
}


def archived_ablations(jobs, gold, reviews):
    summaries, sources = {}, []
    for name, (controlled, natural) in HISTORICAL.items():
        paths = [ARCHIVE / directory / "trace.jsonl" for directory in (controlled, natural)]
        sources.extend(input_fingerprint(p) for p in paths)
        controls = {(r["case_id"], r["variant"]): r for r in load_jsonl(paths[0])}
        naturals = read_latest(paths[1])
        configured, results = [], []
        for job in jobs:
            cid = job["case_id"]
            if job["kind"] == "controlled":
                row = controls[cid, job["variant"]]
                fields, verdict = row["prepared_fields"], row["verdict"]
            else:
                row = naturals[cid]
                fields = row["candidates"][0]["checked_fields"]
                verdict = next(v for v in row["jev_rounds"] if v.get("answers") and v["candidate_index"] == 0)
            if fields != job["prepared"]:
                raise ValueError(f"{name}: incomparable candidate {cid}")
            grouped = round_error_scores(verdict, fields)
            # Convert historical negative polarity once to the positive schema of the shared collector.
            answers = {k: {"noul": float(1 - Decimal(str(s)))} for root in grouped.values() for k, s in root.items()}
            configured.append({**job, "questions": verdict["questions"]})
            results.append({"answers": answers})
        metrics, points, mechanisms = collect(configured, results, gold, reviews, .8)
        bad = []
        for job, row in zip(configured, results, strict=True):
            scored = round_error_scores({"answers": row["answers"], "questions": job["questions"],
                                         "noul_semantics": "correctness"}, job["prepared"])
            if job["kind"] == "controlled":
                bad.extend({"case_id": job["case_id"], "variant": job["variant"], "root": root, "score": max(ps.values())}
                           for root, ps in scored.items() if max(ps.values()) >= .8 and
                           (job["variant"] == "correct" or root != job["root"]))
        summaries[name] = {"metrics": metrics, "ranking": {k: ranking_metrics(v) for k, v in points.items()},
                           "mechanisms": mechanisms, "controlled_false_positive_roots": bad}
    return summaries, sources


def split_threshold_sweep(jobs, gold, reviews, baselines, original, repeated):
    base = archived_results(jobs, baselines["Jev 1.14"])
    a = {r["job_index"]: r["appended_error_score"] for r in original["specialist_scores"]}
    b = {r["job_index"]: r["appended_error_score"] for r in repeated["specialist_scores"]}
    if a.keys() != b.keys() or len(a) != 56 or any(not 0 <= p <= 1 for p in (*a.values(), *b.values())):
        raise ValueError("Both runs need identical complete specialist coverage and valid scores")
    summaries = []
    for t in range(1, 101):
        threshold = t / 100
        for num, specialist in enumerate((a, b), 1):
            js, rs = [], []
            for i, (job, result) in enumerate(zip(jobs, base, strict=True)):
                key = "amount_rub::study_component"
                js.append({**job, "questions": {**job["questions"], key: {}}} if i in specialist else job)
                rs.append({"answers": {**result["answers"], key: {"noul": float(specialist[i] < threshold)}}}
                          if i in specialist else result)
            metrics, _, _ = collect(js, rs, gold, reviews, .8)
            row = {"specialist_threshold": threshold, "baseline_threshold": .8, "run": num,
                   "pairs": metrics["controlled_targets"]["pair_successes"]}
            for slice_name in ("controlled_roots", "natural_roots"):
                row.update({f"{slice_name}_{k}": metrics[slice_name][k] for k in ("tp", "fp", "fn", "f1")})
            summaries.append(row)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contrastive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    jobs, gold, reviews, baselines = load_inputs(ROOT)
    archived, sources = archived_ablations(jobs, gold, reviews)
    a, b = [args.contrastive / directory / "report.json" for directory in ("contrastive", "repeat")]
    rows = split_threshold_sweep(jobs, gold, reviews, baselines, read_json(a), read_json(b))
    with (args.output_dir / "threshold_specialist.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sources.extend(input_fingerprint(p) for p in (
        a, b, ROOT / "experiments/v3-controlled-comparison-20261202T140943Z/c-split/trace.jsonl",
        ROOT / "experiments/v3-natural-c-split/trace.jsonl"))
    write_json(args.output_dir / "archives.json", {"historical": archived, "sources": sources})
    print(args.output_dir, flush=True)


if __name__ == "__main__":
    main()
