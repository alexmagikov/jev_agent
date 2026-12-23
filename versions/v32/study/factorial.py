"""Offline cross-scoring of one registered E1–E4 freeze under the current runtime's criterion."""
import argparse
import hashlib
import json
from pathlib import Path

from src.field_rules import CONTRACT_VERSION
from src.research_journal import write_json

from versions.v32.cross_score import score_freeze
from versions.v32.data_migration import ROOT, by_id, rows
from versions.v32.estimate import CELLS


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(cell, run, review_path=None):
    provider, generated = CELLS[cell]
    data = ROOT / "data/v3.2/cases_dev.jsonl"
    labels = ROOT / ("data/v3/labels_v3.jsonl" if CONTRACT_VERSION == "3.1" else "data/v3.2/labels_dev.jsonl")
    cfg = json.loads((run / "config.json").read_text())
    if (cfg["cell"], cfg["provider"], cfg["contract"], cfg["dialogues_sha256"]) != (
            cell, provider, generated, sha(data)):
        raise ValueError("This freeze belongs to another experimental cell or dialogue set")
    release = ROOT / "versions/v32/release.sha256"
    if cfg["release_sha256"] != sha(release):
        raise ValueError("This freeze belongs to another registered release")
    execution = json.loads((run / "execution.json").read_text())
    if execution["status"] != "complete":
        raise ValueError("Freeze needs a finalized run, including any technical failures")
    candidates = run / "candidates.jsonl"
    output = score_freeze(by_id(rows(candidates)), reviews=rows(review_path) if review_path else ())
    return {"cell": cell, "provider": provider, "generation_contract": generated,
            "evaluation_contract": CONTRACT_VERSION, "dialogues_sha256": sha(data),
            "candidate_sha256": sha(candidates), "labels_sha256": sha(labels),
            "reviews_sha256": sha(review_path) if review_path else None, **output}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cell", choices=CELLS, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--reviews", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists() or args.run.resolve() in args.output.resolve().parents:
        p.error("Use a new report path outside the source run")
    write_json(args.output, evaluate(args.cell, args.run, args.reviews))
