"""Approval-gated final test runner for the independent v3.2 holdout."""
import argparse
import asyncio
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.run_final_study import THRESHOLD, execute_round, record_settings
from scripts.run_research import Job
from src.cases.document_type import DocumentMessage
from src.extraction import ExtractionProposal, prepare_fields
from src.field_rules import CONTRACT_VERSION
from src.main import InputCase
from src.pipeline import DocumentTypeDecision
from src.research_journal import ResearchExtractor, write_json
from src.settings import DecisionModelSettings

from versions.v32.gateway import routerai_settings
from versions.v32.prepare import ROOT, sha256
from versions.v32.study.run_frozen_p0p5 import DESIGN

LIMIT = 16_384
TIMEOUT = 240
ROUTING = {"only": ["BytePlus"], "allow_fallbacks": False, "require_parameters": True}
REASONING_EFFORT = "low"


class FinalExtractor(ResearchExtractor):
    async def _send(self, payload):
        return await super()._send({**payload, "reasoning_effort": REASONING_EFFORT, "provider": ROUTING})


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def inputs(directory):
    manifest = directory / "manifest.sha256"
    files = {name: digest for digest, name in (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}
    if set(files) != {"cases.jsonl", "labels.jsonl", "sources.jsonl", "controlled.jsonl", "clean.jsonl", "plan.jsonl"}:
        raise ValueError("Unexpected holdout manifest")
    if any(sha256(directory / name) != digest for name, digest in files.items()):
        raise ValueError("Holdout manifest mismatch")
    cases = {r["case_id"]: InputCase.model_validate(r) for r in rows(directory / "cases.jsonl")}
    labels = {r["case_id"]: r for r in rows(directory / "labels.jsonl")}
    sources = {r["case_id"]: r["fields"] for r in rows(directory / "sources.jsonl")}
    controlled, clean = (rows(directory / (name + ".jsonl")) for name in ("controlled", "clean"))
    if (len(cases), len(controlled), len(clean)) != (150, 40, 5) or cases.keys() != labels.keys() or cases.keys() != sources.keys():
        raise ValueError("Unexpected holdout membership")
    if any(c.split != "test" or not cid.startswith("I32-") for cid, c in cases.items()):
        raise ValueError("Expected new independent test IDs")
    if len({r["case_id"] for r in controlled + clean}) != 45:
        raise ValueError("Duplicate controlled or clean case")
    groups = {"natural": [Job(c, None) for c in cases.values()], "controlled": [], "clean": []}
    for sample, selected in (("controlled", controlled), ("clean", clean)):
        for row in selected:
            cid = row["case_id"]
            dt = labels[cid]["document_type"]
            if dt == "none" or row["correct"] != sources[cid]:
                raise ValueError(f"{cid}: non-document or mismatched clean source")
            decision = DocumentTypeDecision(document_type=dt, confidence=1.0, none_reason=None)
            messages = cases[cid].messages
            correct = ExtractionProposal.model_validate({"fields": row["correct"]})
            prepared = prepare_fields(correct, messages, dt).model_dump(mode="json")
            if prepared != labels[cid]["fields"]:
                raise ValueError(f"{cid}: clean source differs from label")
            if sample == "clean":
                groups[sample].append(Job(cases[cid], (decision, correct)))
                continue
            wrong = ExtractionProposal.model_validate({"fields": row["wrong"]})
            prepared_wrong = prepare_fields(wrong, messages, dt).model_dump(mode="json")
            target = row["target"]
            if {k for k in prepared if prepared[k] != prepared_wrong[k]} != {target}:
                raise ValueError(f"{cid}: mutation is not isolated")
            if all(prepared[target][k] == prepared_wrong[target][k] for k in ("status", "value")):
                raise ValueError(f"{cid}: mutation changed only evidence")
            for variant, proposal in (("correct", correct), ("wrong", wrong)):
                groups[sample].append(Job(cases[cid], (decision, proposal), variant, target, row["mechanism"]))
    return manifest, groups


def final_settings():
    return routerai_settings().model_copy(update={
        "max_output_tokens": LIMIT, "timeout_seconds": TIMEOUT, "response_format": "json_schema",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if CONTRACT_VERSION != "3.2" or THRESHOLD != .8:
        parser.error("Use the locked v3.2 runtime and threshold")
    manifest, groups = inputs(args.dataset)
    subject = {"dataset_manifest_sha256": sha256(manifest), "contract": CONTRACT_VERSION, "threshold": THRESHOLD,
               "release_sha256": sha256(ROOT / "versions/v32/release.sha256"), "max_output_tokens": LIMIT,
               "timeout_seconds": TIMEOUT, "profile": "routerai-final-v32-low-strict", "concurrency": 4,
               "deepseek_request": {"model": "deepseek/deepseek-v4.1-flash", "reasoning_effort": REASONING_EFFORT,
                                    "response_format": {"type": "json_schema", "strict": True}, "provider": ROUTING}}
    if args.dry_run:
        print(json.dumps({**subject, "candidates": {k: len(v) for k,v in groups.items()}}, indent=2))
        return 0
    if not args.output or not args.approval:
        parser.error("Live needs an output and dataset approval")
    approval=json.loads(args.approval.read_text())
    if approval.get("status") != "approved" or any(approval.get(k) != v for k,v in subject.items()):
        parser.error("Dataset approval does not match the final profile")
    llm,jev=final_settings(),DecisionModelSettings(DECISION_MAX_RETRIES=0)
    if jev.model != "typesafe/jev-1.14" or jev.base_url.rstrip("/") != "https://routerai.ru/api":
        parser.error("Use the registered Jev RouterAI route")
    cfg={**subject, **DESIGN, "provider": "routerai", "approval_sha256": sha256(args.approval),
         "llm":record_settings(llm), "decision":record_settings(jev)}
    args.output.mkdir(parents=True, exist_ok=args.resume)
    with (args.output/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path=args.output/"config.json"
        if args.resume:
            if json.loads(path.read_text()) != cfg:
                raise ValueError("Cannot resume a different final run")
        else:
            write_json(path,cfg)
        execution=SimpleNamespace(round=1,concurrency=4,luna_concurrency=4,jev_concurrency=4)
        status=asyncio.run(execute_round(args.output,execution,(llm,jev),DESIGN,groups,
                                         extractor_cls=FinalExtractor))
    print(status)
    return 0 if status == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
