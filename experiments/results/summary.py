"""Summarize saved round counters without credentials or network access."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def records(name):
    with Path(__file__).with_name(name).open(encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def show(title, rows):
    print(title)
    for key, values in rows.items():
        cells = [f"{mean(column):.2f}" if None not in column else "—"
                 for column in zip(*values, strict=True)]
        print(*key, *cells, sep="\t")


def main():
    quality = defaultdict(list)
    for r in records("natural.csv"):
        quality[r["method"],].append((
            100 * int(r["correct"]) / int(r["dialogs"]),
            100 * int(r["correct_fields"]) / int(r["fields"]),
            float(r["cost_rub"]),
            float(r["median_s"]) if r["median_s"] else None,
            float(r["p95_s"]) if r["p95_s"] else None,
        ))
    show("Метод\tDA %\tFA %\t₽/раунд\tMed, с\tP95, с", quality)
    detection = defaultdict(list)
    for r in records("detection.csv"):
        tp, fp, fn, tn = (int(r[k]) for k in ("tp", "fp", "fn", "tn"))
        detection[r["dataset"], r["method"]].append((
            100 * tp / (tp + fp), 100 * tp / (tp + fn),
            200 * tp / (2 * tp + fp + fn), 100 * fp / (fp + tn),
            100 * int(r["pairs"]) / int(r["total_pairs"]) if r["total_pairs"] else None,
        ))
    show("\nВыборка\tМетод\tPrec %\tRec %\tF1 %\tFPR %\tПары %", detection)


if __name__ == "__main__":
    main()
