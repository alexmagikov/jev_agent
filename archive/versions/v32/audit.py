"""Offline v3.2 audit, including projection of controlled candidates through Python and C-split."""

import argparse
import json
from collections import Counter
from pathlib import Path

from pydantic import TypeAdapter

from scripts.audit_dataset_v3_test import check_contrasts
from scripts.check_dataset_v3 import check_field
from scripts.jev_probe_pairs import prepare_probe_variants
from src.cases.document_type import DocumentMessage
from src.extraction import ExtractionProposal, apply_python_review, prepare_fields, typed_proposal, validate_messages
from src.field_rules import CONTRACT_VERSION
from src.schemas.document_schemas import DocumentResult

from versions.v32.data_migration import by_id, rows


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def audit(directory):
    require(CONTRACT_VERSION == "3.2", "Run the v3.2 audit in the materialized runtime")
    plan = by_id(rows(directory / "plan.jsonl"))
    gold = by_id(rows(directory / "gold_sources_diagnostic.jsonl"))
    clean = by_id(rows(directory / "clean_diagnostic.jsonl"))
    adapter = TypeAdapter(DocumentResult)
    output = {}
    seen = set()
    seen_pairs = set()
    changes = rows(directory / "change-log.jsonl")
    count_changes = Counter(r["field"] for r in changes)
    require(count_changes == {"subject": 49, "recipient_account": 2, "items": 5,
                              "basis_number": 2, "basis_date": 1}, "Migration log")
    for split, expected, pairs_count in (("dev", 50, 15), ("diagnostic", 150, 40)):
        cases = by_id(rows(directory / f"cases_{split}.jsonl"))
        labels = by_id(rows(directory / f"labels_{split}.jsonl"))
        require(len(cases) == expected and cases.keys() == labels.keys() ==
                {cid for cid, p in plan.items() if p["split"] == split}, split)
        changed = [change for change in changes if change["split"] == split]
        require(not seen & cases.keys(), "Overlap between cohorts")
        seen.update(cases)
        for cid, case in cases.items():
            label = labels[cid]
            dt = label["document_type"]
            require(case["split"] == split and plan[cid]["document_type"] == dt, cid)
            messages = [DocumentMessage.model_validate(m) for m in case["messages"]]
            validate_messages(messages)
            adapter.validate_python(label)
            for name, field in label["fields"].items():
                problems = check_field(name, field, case["messages"], allow_spelled_amount=True)
                require(not problems, (cid, name, problems))
            if cid in gold:
                raw = gold[cid]["fields"]
                if dt == "none":
                    require(not raw, cid)
                    continue
                proposal = typed_proposal(ExtractionProposal.model_validate({"fields": raw}), dt)
                prepared = prepare_fields(proposal, messages, dt)
                apply_python_review(proposal, prepared)
                actual = prepared.model_dump(mode="json")
                require(actual == label["fields"], (cid, {
                    field: (actual.get(field), value) for field, value in label["fields"].items()
                    if actual.get(field) != value
                }))
                if cid in clean:
                    require(clean[cid]["correct"] == raw, cid)
        for change in changed:
            cid, name = change["case_id"], change["field"]
            require(labels[cid]["fields"][name] == change["new"], (cid, name, "journal snapshot"))
            sources = {m["id"]: m["text"] for m in cases[cid]["messages"]}
            evidence_ids = set(change["new"]["evidence"])
            cited_ids = {q["message_id"] for q in change["messages"]}
            require(evidence_ids <= cited_ids and all(
                q["quote"] and q["quote"] in sources[q["message_id"]] for q in change["messages"]
            ), (cid, name, "journal evidence"))
        pairs = rows(directory / f"controlled_{split}.jsonl")
        variants = prepare_probe_variants(pairs, cases.values(), labels.values(), plan.values(), split=split)
        require(len(variants) == 2 * pairs_count, split)
        seen_pairs.update(r["case_id"] for r in pairs)
        mechanisms = Counter(plan[r["case_id"]]["jev_probe"]["kind"] for r in pairs)
        coverage = Counter(cls["id"] for cid in cases for cls in plan[cid]["classes"]
                           if (plan[cid].get("contrast") or {}).get("variant") != "b")
        output[split] = {"cases": len(cases), "pairs": len(pairs), "journal_evidence_checked": len(changed),
                         "invoice_fields_by_status": {
                             name: dict(Counter(l["fields"][name]["status"] for l in labels.values()
                                                if l["document_type"] == "invoice_draft"))
                             for name in ("recipient_account", "basis_number", "basis_date")
                         }, "mechanisms": dict(mechanisms),
                         "planned_class_coverage_excluding_second_contrasts": dict(sorted(coverage.items()))}
        if split == "diagnostic":
            # Contrast checker uses target projections and expects the complete peer cohort.
            check_contrasts({cid: plan[cid] for cid in cases}, cases, labels,
                            additional_changed={"КП8": {"subject"}})
            output[split]["contrasts"] = 10
            require(len(clean) == 5 and clean.keys() <= cases.keys(), "Clean controls")
    require(seen_pairs == by_id(rows(directory / "controlled-register.jsonl")).keys(), "Controlled register")
    require(seen == by_id(rows(directory / "field-review-register.jsonl")).keys(), "Review register")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/v3.2"))
    print(json.dumps(audit(parser.parse_args().data), ensure_ascii=False, indent=2))
