"""Resolve only exact alternatives approved in the v3.2 arbitration."""
from versions.v32.data_migration import rows
from src.semantic_metrics import snapshot


def resolved_reviews(path, labels, predictions):
    result = []
    for row in rows(path):
        if row.get("approval") != "resolved_in_review":
            continue
        cid, name = row["case_id"], row["field"]
        gold, candidate = labels.get(cid), predictions.get(cid)
        if gold is None or candidate is None or gold["document_type"] != candidate["document_type"]:
            continue
        expected, predicted = snapshot(gold["fields"].get(name)), snapshot(candidate["fields"].get(name))
        if predicted == snapshot(row) and predicted != expected:
            result.append({"case_id": cid, "field": name, "expected": expected, "predicted": predicted,
                           "equivalent": True, "reason": row["condition"]})
    return result
