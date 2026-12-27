"""Offline summaries and threshold curves for the Jev decomposition study."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from archive.scripts.history.run_decision_architectures import ARCHITECTURES, THRESHOLD, datasets
from src.research_journal import read_json, write_json
from src.research_scoring import binary_metrics, controlled_report, first_scores, natural_detection, path_scores
from src.schemas.document_schemas import field_root

METRICS = ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "fpr")
COLORS = dict(zip(ARCHITECTURES, ("#16697a", "#272635", "#ad420a", "#7332a8"), strict=True))
PANELS = ("natural.roots", "controlled.targets", "controlled.roots")


def controlled_points(rows, labels):
    targets, roots = [], []
    for row in rows:
        scores, target = first_scores(row), row["target"]
        root = field_root(target)
        is_wrong = row["variant"] == "wrong"
        target_score = path_scores(scores, target, include_descendants=target == root)
        if target_score is not None:
            targets.append((target_score, is_wrong))
        for name in labels[row["case_id"]]["fields"]:
            p = path_scores(scores, name, include_descendants=True)
            if p is not None:
                roots.append((p, is_wrong and root == name))
    return {"targets": targets, "roots": roots}


def identity(row):
    return row["case_id"], row["variant"]


def analyze(output):
    bundles, _ = datasets()
    grouped = defaultdict(lambda: defaultdict(list))
    for path in sorted((output / "trials").glob("*.json")):
        row = read_json(path)
        grouped[row["repeat"], row["sample"]][row["method"]].append(row)
    result, curves = {}, []
    for (repeat, sample), methods in sorted(grouped.items()):
        candidates, labels, catalogue = bundles[sample]
        expected = {(job.case.case_id, job.variant): (dt, fields.model_dump(mode="json"))
                    for job, dt, _, fields in candidates}
        valid = {m: {identity(row) for row in rows if row["verdicts"]} for m, rows in methods.items()}
        common = set.intersection(*valid.values())
        for method, raw in sorted(methods.items()):
            for row in raw:
                assert (row["initial"]["document_type"], row["initial"]["fields"]) == expected[identity(row)]
            rows = [r for r in raw if identity(r) in common]
            if sample == "controlled":
                points = controlled_points(rows, labels)
                metrics = controlled_report(rows, labels, THRESHOLD, True, sweep=False)
            else:
                metrics = natural_detection(rows, labels, catalogue, THRESHOLD, True, sweep=False)
                points = {"roots": [(r["score"], r["semantic_error"]) for r in metrics["scores"]
                                    if r["semantic_error"] is not None]}
            result.setdefault(str(repeat), {}).setdefault(sample, {})[method] = {
                "common_valid_candidates": len(common), "planned": len(candidates),
                "available_for_method": len(valid[method]), "metrics": metrics,
            }
            for level, values in points.items():
                reference = metrics["semantic_reviewed" if sample == "natural" else level]
                assert all(binary_metrics(values, THRESHOLD)[k] == reference[k] for k in ("tp", "fp", "fn", "tn"))
                for i in range(1, 101):
                    threshold = i / 100
                    summary = binary_metrics(values, threshold)
                    curves.append({"repeat": repeat, "slice": f"{sample}.{level}", "method": method,
                                   "threshold": threshold, **{k: summary[k] for k in METRICS}})
    return result, curves


def plot(curves, destination):
    legend = []
    for i, method in enumerate(ARCHITECTURES):
        x = 56 + 110 * i
        legend.append(f'<path d="M{x} 39h24" stroke="{COLORS[method]}" stroke-width="3"/>'
                      f'<text x="{x + 29}" y="43">{method}</text>')
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1090" height="370" viewBox="0 0 1090 370" '
             'role="img" aria-labelledby="title"><title id="title">First-verdict F1 by threshold</title>'
             '<rect width="100%" height="100%" fill="white"/>'
             '<g font-family="sans-serif" font-size="12" fill="#192734">'
             '<text x="54" y="23" font-size="17">F1 by threshold · Jev dev · first run</text>', *legend]
    for i, panel in enumerate(PANELS):
        x, y, w, h = 50 + 355 * i, 80, 310, 238
        parts.append(f'<text x="{x}" y="{y - 11}" font-size="14">{panel}</text>')
        for tick in (0, .25, .5, .75, 1):
            yy, xx = y + h * (1 - tick), x + w * tick
            parts.extend((
                f'<path d="M{x} {yy}h{w}" stroke="#dae1e8"/>',
                f'<text x="{x - 6}" y="{yy + 4}" text-anchor="end">{tick:g}</text>',
                f'<text x="{xx}" y="{y + h + 18}" text-anchor="middle">{tick:g}</text>',
            ))
        mark = x + w * THRESHOLD
        parts.append(f'<path d="M{mark} {y}v{h}" stroke="#7e8b97" stroke-dasharray="4 4"/>')
        for method, color in COLORS.items():
            points = [f'{x + w * r["threshold"]:.1f},{y + h * (1 - (r["f1"] or 0)):.1f}'
                      for r in curves if (r["repeat"], r["slice"], r["method"]) == (1, panel, method)]
            if points:
                parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<text x="{x + w / 2}" y="{y + h + 38}" text-anchor="middle">Threshold</text>')
    destination.write_text("".join(parts) + "</g></svg>\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    output = args.run_directory
    result, curves = analyze(output)
    write_json(output / "paired_comparison.json", result)
    with (output / "threshold_curves.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("repeat", "slice", "method", "threshold", *METRICS))
        writer.writeheader()
        writer.writerows(curves)
    plot(curves, output / "threshold_f1.svg")


if __name__ == "__main__":
    main()
