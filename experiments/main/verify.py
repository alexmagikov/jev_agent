"""Verify published Natural observations and rebuild both summary tables offline."""
import csv
import hashlib
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "results"


def groups(name):
    grouped = defaultdict(list)
    with (ROOT / "natural-recovery" / name).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            grouped[row["round"], row["method"]].append(row)
    return grouped


def check(source, summary, keys, columns, calculate):
    observations, totals = groups(source), groups(summary)
    if set(observations) != keys or set(totals) != keys:
        raise ValueError(f"{source}: missing or unexpected rounds")
    for key, rows in observations.items():
        total, = totals[key]
        if calculate(rows) != tuple(int(total[k]) for k in columns):
            raise ValueError(f"{source}: mismatch for {key}")


def quality(rows):
    return (len({r["case"] for r in rows}), len(rows),
            sum(int(r["fields"]) for r in rows), sum(int(r["correct"]) for r in rows),
            sum(int(r["correct_fields"]) for r in rows))


def detection(rows):
    counts = Counter((r["error"], r["flag"]) for r in rows)
    return (len({(r["case"], r["field"]) for r in rows}), len(rows),
            counts["1", "1"], counts["0", "1"], counts["1", "0"], counts["0", "0"])


def main():
    for line in (ROOT / "manifest.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
    rounds = {(f"{n:02}", f"P{i}") for n in range(1, 4) for i in range(1, 8)}
    check("pipeline_cases.csv", "metrics_by_round.csv", rounds | {("fixed", "P0")},
          ("dialogs", "dialogs", "fields", "correct", "correct_fields"), quality)
    check("first_verdicts.csv", "detection_by_round.csv",
          {(n, m) for n, m in rounds if m not in ("P1", "P2")},
          ("n", "n", "tp", "fp", "fn", "tn"), detection)
    with TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, RESULTS / "export.py", ROOT, tmp], check=True)
        for name in ("natural.csv", "detection.csv"):
            if (Path(tmp) / name).read_text() != (RESULTS / name).read_text():
                raise ValueError(f"Summary mismatch: {name}")
    print("OK: Natural P0–P7, natural.csv, detection.csv")


if __name__ == "__main__":
    main()
