"""Recompute v3.2 first-verdict metrics from bound, individually recoverable answers."""
import asyncio
import json
from contextlib import nullcontext
from pathlib import Path

from src.cases.document_type import DocumentMessage
from src.extraction import prepare_fields
from src.research_journal import write_json
from src.research_scoring import controlled_report, natural_detection, probability_metrics
from src.schemas.extraction_schemas import ExtractionProposal
from src.verification import VerificationError

from versions.v32.study.architectures import THRESHOLD, evaluate_bound, replay_bound
from versions.v32.verdict_binding import json_digest


def verdict_path(directory, candidate_id, method, profile):
    return directory / (json_digest([candidate_id, method, profile]) + ".json")


def _candidate_parts(row):
    messages = [DocumentMessage.model_validate(m) for m in row["messages"]]
    proposal = ExtractionProposal.model_validate(row["proposal"])
    doc_type = row["document_type"]
    return messages, doc_type, proposal, prepare_fields(proposal, messages, doc_type)


async def checkpoint_candidate(row, method, directory, client, phase, *, profile="native"):
    """Run one registered task with the caller's budgeted client and keep its bound record."""
    candidate_id = row["candidate_id"]
    path = verdict_path(directory, candidate_id, method, profile)
    if path.exists():
        return "present"
    if row["proposal"] is None or row["document_type"] == "none":
        return "unavailable"
    record = await evaluate_bound(candidate_id, method, *_candidate_parts(row), client, phase, profile=profile)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, record)
    return record["status"]


async def score_batch(candidates, method, directory, labels, *, reviews=(), profile="native"):
    """Read immutable candidate rows and independent scoring truth from separate inputs."""
    from versions.v32.study.architectures import ALL, PROFILES, SLICES

    if method not in ALL or profile not in PROFILES or (method == "A2" and profile == "matched"):
        raise ValueError("Method and context profile must be registered")
    expected = {s: [] for s in SLICES}
    seen = set()
    for candidate in candidates:
        cid = candidate["candidate_id"]
        if cid in seen:
            raise ValueError(f"Duplicate frozen candidate: {cid}")
        seen.add(cid)
        expected[candidate["slice"]].append(candidate)

    reports = {}
    for sample, rows in expected.items():
        failures, scored, clean_points = [], [], []
        curated = {row["case_id"]: labels[row["case_id"]] for row in rows}
        clean_docs = 0
        for row in rows:
            cid, case_id = row["candidate_id"], row["case_id"]
            doc_type = row["document_type"]
            scores = {}
            initial = None
            if row["proposal"] is None or doc_type != curated[case_id]["document_type"] or doc_type == "none":
                failures.append({"candidate_id": cid, "reason": "unavailable_or_wrong_routing"})
            else:
                messages, _, proposal, fields = _candidate_parts(row)
                initial = {"document_type": doc_type, "fields": fields.model_dump(mode="json")}
                try:
                    record = json.loads(verdict_path(directory, cid, method, profile).read_text())
                    scores = await replay_bound(record, cid, method, messages, doc_type, proposal, fields,
                                                nullcontext, profile=profile)
                except (OSError, UnicodeError, VerificationError, ValueError, KeyError, TypeError, AttributeError) as error:
                    failures.append({"candidate_id": cid, "reason": type(error).__name__})
            entry = {"case_id": case_id, "initial": initial, "prediction": None,
                     "verdicts": [{"scores": scores}] if scores else []}
            if sample == "controlled":
                entry.update(target=row["target"], variant=row["variant"], mechanism=row["mechanism"])
            if sample == "clean" and scores:
                from versions.v32.study.architectures import to_root
                roots = to_root(scores)
                clean_points.extend((score, False) for score in roots.values())
                clean_docs += roots.keys() == curated[case_id]["fields"].keys() and max(roots.values()) < THRESHOLD
            scored.append(entry)
        if sample == "controlled":
            metrics = controlled_report(scored, curated, THRESHOLD, True, sweep=False)
            del metrics["final_pair_correct_all_planned"]
            for mechanism in metrics["mechanisms"].values():
                for detail in mechanism["details"]:
                    del detail["final_pair_correct"]
        elif sample == "clean":
            metrics = probability_metrics(clean_points, THRESHOLD, True, sweep=False)
            metrics.update(f1=None, completely_accepted=clean_docs)
        else:
            metrics = natural_detection(scored, curated, reviews, THRESHOLD, True, sweep=False)
        reports[sample] = {"planned_candidates": len(rows),
                           "scored_candidates": sum(bool(r["verdicts"]) for r in scored),
                           "planned_root_fields": sum(len(curated[r["case_id"]]["fields"]) for r in rows),
                           "unavailable": failures, "metrics": metrics}
    return reports


if __name__ == "__main__":
    import argparse
    from versions.v32.data_migration import by_id, rows

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--verdicts", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--method", required=True)
    parser.add_argument("--context-profile", default="native")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(score_batch(
        rows(args.candidates), args.method, args.verdicts, by_id(rows(args.labels)),
        reviews=rows(args.reviews) if args.reviews else (), profile=args.context_profile,
    )), ensure_ascii=False, indent=2))
