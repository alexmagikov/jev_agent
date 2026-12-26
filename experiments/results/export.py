"""Export only aggregate counters from the local research archive."""
import csv
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(folder, name, rows):
    with (folder / name).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(root, out):
    natural = root / "natural-recovery"
    costs = {(r["round"], r["method"]): r for r in
             read(root / "qwen-repeated-rounds/cost_by_round.csv")}
    extra = defaultdict(Decimal)
    for r in read(natural / "requests.csv"):
        n, _, method = r["task"].partition("-")
        method = method.rsplit("-", 1)[-1]
        extra[n, method] += Decimal(r["amount"])
    quality = []
    for r in read(natural / "metrics_by_round.csv"):
        key = r["round"], r["method"]
        cost = costs[key]
        row = {k: r[k] for k in ("round", "method", "correct", "dialogs", "correct_fields", "fields")}
        row.update(cost_rub=Decimal(cost["total"]) + extra.pop(key, 0),
                   median_s=cost["median"], p95_s=cost["p95"])
        quality.append(row)
    if extra or len(quality) != 22:
        raise ValueError("Incomplete cost or quality data")
    detection = []

    def add(dataset, n, method, r, pairs="", total=""):
        row = dict(dataset=dataset, round=n, method=method)
        row.update({k: r[k] for k in ("tp", "fp", "fn", "tn")})
        detection.append(dict(row, pairs=pairs, total_pairs=total))

    for r in read(natural / "detection_by_round.csv"):
        add("Natural", r["round"], r["method"], r)
    audit = read(root / "final-audit/metrics_recalculated.csv")
    methods = dict(DC="P4", JC="P5", DA="P6", JA="P7")
    for group, name in (("controlled", "Controlled"), ("hard", "Hard Controlled")):
        for code, method in methods.items():
            rows = {r["scope"]: r for r in audit if r["group"] == group
                    and r["method"] == code and r["scenario"] == "S0"}
            add(name, "01", method, rows["all"], rows["target"]["pairs"],
                int(rows["target"]["n"]) // 2)
    if len(detection) != 23:
        raise ValueError("Incomplete detection data")
    out.mkdir(parents=True, exist_ok=True)
    write(out, "natural.csv", quality)
    write(out, "detection.csv", detection)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python export.py ARCHIVE OUTPUT_DIRECTORY")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
