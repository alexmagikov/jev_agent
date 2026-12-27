"""Snapshot-bound controlled truth and paired inference for the v3.2 holdout."""

from collections import defaultdict
from random import Random

from src.extraction import ExtractionProposal, prepare_fields
from src.research_scoring import matching_reviews, merge_review_catalogue, transitions
from src.semantic_metrics import compare_field, snapshot

PRIMARY_COMPARISONS = tuple(("P0", f"P{i}") for i in range(1, 6))
SECONDARY_COMPARISONS = (("P3", "P4"), ("P4", "P5"), ("P1", "P5"))


def controlled_review(case, label, pair):
    """The negative label applies only to the single preregistered snapshot."""
    cid, field = case.case_id, pair["target"]
    doc_type = label["document_type"]
    gold = snapshot(label["fields"][field])
    proposal = ExtractionProposal.model_validate({"fields": pair["wrong"]})
    wrong = prepare_fields(proposal, case.messages, doc_type).model_dump(mode="json")
    candidate = snapshot(wrong[field])
    if gold == candidate or compare_field(doc_type, field, gold, candidate)[-1] is True:
        raise ValueError(f"{cid}/{field}: controlled mutation does not define a distinct error")
    return {"case_id": cid, "field": field, "expected": gold, "predicted": candidate,
            "equivalent": False, "reason": "Registered controlled substitution"}


def field_changes(gold, initial, final, reviews=()):
    """Use exactly the same bound reviews as the aggregate semantic transitions."""
    reviews = merge_review_catalogue(reviews)
    before_reviews = {(r["case_id"], r["field"]): r["equivalent"]
                      for r in matching_reviews(gold, initial, reviews)}
    after_reviews = {(r["case_id"], r["field"]): r["equivalent"]
                     for r in matching_reviews(gold, final, reviews)}
    changes = []
    for cid, before_doc in initial.items():
        after_doc = final.get(cid)
        if after_doc is None:
            continue
        dt = gold[cid]["document_type"]
        before_fields = before_doc["fields"] if before_doc["document_type"] == dt else {}
        after_fields = after_doc["fields"] if after_doc["document_type"] == dt else {}
        for name, expected in gold[cid]["fields"].items():
            before, after = before_fields.get(name), after_fields.get(name)
            if snapshot(before) == snapshot(after):
                continue
            key = cid, name
            x = before_reviews.get(key, compare_field(dt, name, expected, before)[-1])
            y = after_reviews.get(key, compare_field(dt, name, expected, after)[-1])
            if x is None or y is None:
                change = "unresolved"
            elif after is None:
                change = "missing_final"
            elif not x and y:
                change = "corrected"
            elif x and not y:
                change = "regression"
            else:
                change = "same_correctness"
            changes.append(dict(case_id=cid, field=name, expected=expected, before=before, after=after,
                                semantic_before=x, semantic_after=y, change=change))
    aggregate = transitions(gold, initial, final, reviews)
    semantic = aggregate["semantic"]
    if semantic["corrected"] != sum(r["change"] == "corrected" for r in changes) or (
            semantic["spoiled"] != sum(r["change"] == "regression" for r in changes)):
        raise ValueError("Semantic changes and aggregate counts disagree")
    return changes, aggregate


def paired_interval(baseline, comparison, families, *, draws=10_000, seed=31):
    """Bootstrap document-weighted paired differences, resampling whole families."""
    if baseline.keys() != comparison.keys() or baseline.keys() != families.keys() or draws < 1:
        raise ValueError("Paired inference requires the shared registered dialogue set")
    clusters = defaultdict(list)
    for cid in sorted(families):
        clusters[families[cid]].append((baseline[cid], comparison[cid]))
    blocks = []
    wins = losses = 0
    lower = upper = 0
    for family in sorted(clusters):
        delta = count = 0
        for a,b in clusters[family]:
            lower += int(b is True) - int(a is not False)
            upper += int(b is not False) - int(a is True)
            if a is None or b is None:
                continue
            wins += not a and b
            losses += a and not b
            delta += int(b) - int(a)
            count += 1
        blocks.append((delta, count))
    count = sum(n for _, n in blocks)
    rng = Random(seed)
    estimates = []
    if count:
        for _ in range(draws):
            sample = rng.choices(blocks, k=len(blocks))
            denom = sum(n for _, n in sample)
            if denom:
                estimates.append(sum(v for v, _ in sample) / denom)
    estimates.sort()

    def interval(tail):
        if not estimates:
            return None
        end = len(estimates)-1
        return [estimates[round(end*tail)], estimates[round(end*(1-tail))]]

    total = len(families)
    return dict(planned=total, paired=count, families=len(blocks),
                families_with_resolved_pairs=sum(n > 0 for _, n in blocks),
                wins=wins, losses=losses,
                delta=(wins-losses)/count if count else None,
                full_plan_bounds=[lower/total, upper/total] if total else None,
                ci95=interval(.025), ci99=interval(.005), valid_draws=len(estimates), seed=seed)
