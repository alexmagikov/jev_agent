"""Offline empirical threshold study. No extractor, verifier or test data access."""
import argparse
import csv
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from archive.scripts.history.analyze_research_archive import svg
from archive.scripts.analysis.threshold_study_sources import Archive, JEV, LUNA, STABILITY, digest
from src.research.journal import write_json
from src.research.scoring import calibration, ranking_metrics

FIXED = (.76, .78, .8, .93)
CAPS = (0., .005, .01)
METRICS = ("precision", "recall", "f1", "fpr", "coverage")
SCORE_FIELDS = ("tp", "fp", "fn", "tn", *METRICS)
COHORT_FIELDS = ("sample", "unit", "architecture", "family", "polarity", "truth", "fingerprint", "denominator")


def moments(values):
    rows = [v for v in values if v is not None]
    return {"mean": mean(rows) if rows else None, "sd": stdev(rows) if len(rows) > 1 else None,
            "min": min(rows, default=None), "max": max(rows, default=None), "n": len(rows)}


class Distribution:
    def __init__(self, source, points, denominator):
        self.source = source
        self.points = points
        self.positive = sorted(p for p, error in points.values() if error)
        self.negative = sorted(p for p, error in points.values() if not error)
        self.coverage = len(points) / denominator
        raw = list(points.values())
        ranks = ranking_metrics(raw)
        cal = calibration(raw)
        self.ranking = {**ranks, "brier": cal["brier"], "ece": cal["ece"]}
        self.bins = cal["bins"]
        assert denominator >= len(points) and all(0 <= p <= 1 for p, _ in raw)

    def at(self, threshold):
        fn = bisect_left(self.positive, threshold)
        tn = bisect_left(self.negative, threshold)
        tp, fp = len(self.positive) - fn, len(self.negative) - tn
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None,
                "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                "fpr": fp / (fp + tn) if fp + tn else None, "coverage": self.coverage}

    def roc_recall(self, fpr):
        """Point on empirical ROC envelope, interpolated only between attainable FPRs."""
        envelope = {0.: 0.}
        for threshold in sorted(set(self.positive) | set(self.negative), reverse=True):
            point = self.at(threshold)
            if point["fpr"] is None or point["recall"] is None:
                return None
            envelope[point["fpr"]] = max(envelope.get(point["fpr"], 0.), point["recall"])
        keys = sorted(envelope)
        i = bisect_left(keys, fpr)
        if i < len(keys) and keys[i] == fpr:
            return envelope[fpr]
        if i == 0 or i == len(keys):
            return None
        left, right = keys[i - 1], keys[i]
        fraction = (fpr - left) / (right - left)
        return envelope[left] + fraction * (envelope[right] - envelope[left])


def thresholds(runs):
    return sorted({i / 100 for i in range(101)} |
                  {p for run in runs for p, _ in run.points.values()})


def table_for(runs, grid):
    return [{"threshold": t, "runs": [r.at(t) for r in runs]} for t in grid]


def mean_metric(row, name):
    v = [r[name] for r in row["runs"] if r[name] is not None]
    return mean(v) if v else None


def worst_fpr(row):
    values = [r["fpr"] for r in row["runs"]]
    return max(values) if all(v is not None for v in values) else None


def choose(table, metric, cap=None):
    rows = [r for r in table if mean_metric(r, metric) is not None and mean_metric(r, "recall") is not None
            and worst_fpr(r) is not None and (cap is None or worst_fpr(r) <= cap)]
    if not rows:
        return None
    return max(rows, key=lambda r: (mean_metric(r, metric),
                                    -(worst_fpr(r) if worst_fpr(r) is not None else 1.),
                                    r["threshold"]))


def macro(row):
    if row is None:
        return None
    return {**row, "worst_fpr": worst_fpr(row),
            **{name: moments([r[name] for r in row["runs"]]) for name in METRICS}}


def stability(runs):
    if len(runs) < 2:
        return None
    common = set.intersection(*(set(run.points) for run in runs))
    # A sign changing across repetitions is one changed field, not two observations.
    fluctuation = {str(t): sum(len({run.points[k][0] >= t for run in runs}) > 1 for k in common) for t in FIXED}
    loo = []
    for index, held in enumerate(runs):
        train = [r for i, r in enumerate(runs) if i != index]
        table = table_for(train, thresholds(train))
        choices = {"max_mean_f1": choose(table, "f1")}
        choices.update({f"recall_at_fpr_{cap:g}": choose(table, "recall", cap) for cap in CAPS})
        loo.append({"held": held.source, "choices": {
            name: {"threshold": row["threshold"], "held_metrics": held.at(row["threshold"])}
            if row else None for name, row in choices.items()}, "fixed_080": held.at(.8)})
    # Leave-one-dialogue-out sensitivity, with all variants and repeats of the dialogue removed together.
    clustered = {}
    for cid in sorted({k[0] for k in common}):
        if all(k[0] == cid for k in common):
            continue
        reduced = []
        for r in runs:
            points = {k: v for k, v in r.points.items() if k[0] != cid}
            reduced.append(Distribution(r.source, points, len(points)))
        row = choose(table_for(reduced, thresholds(reduced)), "f1")
        if row:
            t = row["threshold"]
            clustered[t] = clustered.get(t, 0) + 1
    return {"common_fields": len(common), "flips": fluctuation, "leave_one_repeat_out": loo,
            "leave_one_dialogue_out_threshold_counts": clustered}


def model_summary(runs, grid, allow_stability):
    table = table_for(runs, grid)
    by_t = {r["threshold"]: r for r in table}
    cert = {
        "runs": [{"source": r.source, "n": len(r.points), "positives": len(r.positive),
                  "negatives": len(r.negative), "coverage": r.coverage, "calibration_bins": r.bins,
                  "ranking": r.ranking, "best_f1": choose(table_for([r], grid), "f1"),
                  "best_recall_at_caps": {str(cap): choose(table_for([r], grid), "recall", cap)
                                          for cap in CAPS}} for r in runs],
        "ranking": {key: moments([r.ranking[key] for r in runs])
                    for key in ("average_precision", "roc_auc", "brier", "ece")},
        "fixed": {str(t): macro(by_t[t]) for t in FIXED},
        "max_mean_f1": macro(choose(table, "f1")),
        "max_mean_recall": {str(cap): macro(choose(table, "recall", cap)) for cap in CAPS},
        "interpolated_mean_recall_at_fpr": {str(cap): moments([r.roc_recall(cap) for r in runs]) for cap in CAPS},
    }
    if allow_stability:
        cert["stability"] = stability(runs)
    archival = [r for r in runs if r.source.startswith(STABILITY)]
    if len(archival) > 1 and len(archival) != len(runs):
        cert["formal_repeats"] = model_summary(archival, thresholds(archival), allow_stability)[0]
    return cert, table


def cohorts(runs):
    groups = defaultdict(lambda: defaultdict(list))
    for run in runs:
        for unit, points in run.points.items():
            # Identical candidate/request payloads alone do not prove identical evaluation truth.
            truth_hash = digest(sorted((key, wrong) for key, (_, wrong) in points.items()))
            key = (run.sample, unit, run.architecture, run.family, run.polarity, run.truth,
                   digest((run.fingerprint, truth_hash)), run.planned[unit])
            groups[key][run.model].append(Distribution(run.name, points, run.planned[unit]))
    return groups


def chart_data(table, x, y, start):
    rows = [(mean_metric(r, x), mean_metric(r, y)) for r in reversed(table)]
    return [start, *[(a, b) for a, b in rows if a is not None and b is not None]]


def write_tsv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def study(output):
    runs, inventory = Archive().load()
    output.mkdir(parents=True, exist_ok=True)
    graphs = output / "graphs"
    graphs.mkdir(exist_ok=True)
    metrics, raw_rows, series_rows, index = {}, [], [], []
    for key, models in sorted(cohorts(runs).items()):
        sample, unit, architecture, family, polarity, truth, fingerprint, denominator = key
        identifier = f"{sample}-{unit}-{digest(key)[:10]}"
        entry = metrics[identifier] = {**dict(zip(COHORT_FIELDS, key, strict=True)), "models": {}}
        readable = f"{sample} {unit} · {architecture} · {identifier[-10:]}"
        pr, roc, f1 = {}, {}, {}
        grid = thresholds([r for group in models.values() for r in group])
        for model, repeats in sorted(models.items()):
            # Reused offline compositions do not provide independent repetitions.
            report, table = model_summary(repeats, grid, allow_stability=family != "offline-composite")
            entry["models"][model] = report
            label = {JEV: "Jev 1.14", LUNA: "Luna"}.get(model, model[:27])
            pr[label] = chart_data(table, "recall", "precision", (0, 1))
            roc[label] = chart_data(table, "fpr", "recall", (0, 0))
            f1[label] = [(r["threshold"], mean_metric(r, "f1")) for r in table]
            for row in table:
                t = row["threshold"]
                for run, values in zip(repeats, row["runs"], strict=True):
                    raw_rows.append({"series": identifier, "model": model, "run": run.source, "threshold": t, **values})
                series_rows.append({"series": identifier, "model": model, "threshold": t,
                                    **{f"{m}_{f}": value for m in METRICS
                                       for f, value in moments([r[m] for r in row["runs"]]).items()}})
        if architecture == "c-split" and JEV in models and LUNA in models:
            entry["matched_fpr"] = {str(cap): {
                name: {"fixed_shared_threshold": e["max_mean_recall"][str(cap)],
                       "roc_interpolated_recall": e["interpolated_mean_recall_at_fpr"][str(cap)]}
                for name, e in entry["models"].items()} for cap in CAPS}
        svg(graphs / f"{identifier}-pr.svg", readable + " · PR", "Recall", "Precision", pr)
        svg(graphs / f"{identifier}-roc.svg", readable + " · ROC", "FPR", "Recall", roc)
        f1_link = ""
        if architecture == "c-split" and family == "standalone" and JEV in models and LUNA in models:
            svg(graphs / f"{identifier}-f1.svg", readable + " · F1 by threshold", "Threshold", "F1", f1)
            f1_link = f" · [F1](graphs/{identifier}-f1.svg)"
        index.append(f"| {identifier} | {sample} / {unit} | {architecture} | {family} | "
                     f"{sum(map(len, models.values()))} | [PR](graphs/{identifier}-pr.svg) · [ROC](graphs/{identifier}-roc.svg){f1_link} |")
    write_tsv(output / "thresholds-by-run.tsv", ("series", "model", "run", "threshold", *SCORE_FIELDS), raw_rows)
    mean_cols = tuple(f"{name}_{suffix}" for name in METRICS for suffix in ("mean", "sd", "min", "max", "n"))
    write_tsv(output / "thresholds-by-series.tsv", ("series", "model", "threshold", *mean_cols), series_rows)
    write_json(output / "results.json", {"inventory": inventory, "series": metrics, "run_count": len(runs)})
    (output / "graphs.md").write_text(
        "# PR и ROC по сопоставимым сериям\n\n"
        "| Серия | Срез / уровень | Архитектура | Режим | Трассы | Графики |\n"
        "|---|---|---|---|---:|---|\n" + "\n".join(index) + "\n", encoding="utf-8")
    print(f"{len(runs)} scored traces, {len(metrics)} comparable series, {len(raw_rows)} threshold rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    study(args.output_dir)


if __name__ == "__main__":
    main()
