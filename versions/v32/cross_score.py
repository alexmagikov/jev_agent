"""Score a saved 50-case dev freeze against either same-schema contract, offline."""

import argparse
import json
from pathlib import Path

from src.field_rules import CONTRACT_VERSION
from src.research_scoring import merge_review_catalogue, quality_report
from src.run_artifacts import write_text_atomic

from versions.v32.data_migration import ROOT, by_id, rows
from versions.v32.approved_equivalences import resolved_reviews


def score_freeze(candidates, *, root=ROOT, reviews=()):
    original = by_id(rows(root / "data/v3/cases_v3.jsonl"))
    migrated = by_id(rows(root / "data/v3.2/cases_dev.jsonl"))
    if original != migrated or len(original) != 50:
        raise ValueError("v3.1 and v3.2 dev dialogues differ")
    if original.keys() != candidates.keys():
        raise ValueError("A freeze needs all 50 dev IDs, including technical failures")
    predictions = {cid: row["initial"] for cid, row in candidates.items() if row.get("initial") is not None}
    path = {"3.1": "data/v3/labels_v3.jsonl", "3.2": "data/v3.2/labels_dev.jsonl"}[CONTRACT_VERSION]
    labels = by_id(rows(root / path))
    independent = [r for r in reviews if r["contract"] == CONTRACT_VERSION]
    if CONTRACT_VERSION == "3.2":
        independent = merge_review_catalogue(independent, resolved_reviews(
            root / "data/v3.2/equivalences-proposed.jsonl", labels, predictions,
        ))
    return {"dialogues": 50, "technical_failures": 50 - len(predictions), "label_contract": CONTRACT_VERSION,
            "evaluation": quality_report(labels, predictions, independent)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--reviews", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new report path")
    report = score_freeze(by_id(rows(args.candidates)), reviews=rows(args.reviews) if args.reviews else ())
    write_text_atomic(json.dumps(report, ensure_ascii=False, indent=2) + "\n", args.output)
