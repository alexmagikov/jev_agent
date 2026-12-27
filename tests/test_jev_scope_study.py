from decimal import Decimal
from types import SimpleNamespace

import pytest

from archive.scripts.history.jev_improvement_study import Budget, billing_rate, expression_tree
from archive.scripts.history.jev_scope_study import CAP, calc_payloads, component_ledger, line_payload, line_scores, load_inputs, ROOT


def test_percentage_ledger_distinguishes_full_and_partial_bases():
    sources = [{"name": "r", "source": {"message_id": "m2", "quote": "7"}}]
    all_lines = expression_tree("(quantity * price + fee) * (100 - r) / 100")
    just_product = expression_tree("quantity * price * (100 - r) / 100 + fee")
    both_ops, both_terms = component_ledger(all_lines, sources)
    partial_ops, partial_terms = component_ledger(just_product, sources)
    assert both_ops == partial_ops == {"op0": {"direction": "decrease", "rate_operand": "r",
                                               "rate_source": sources[0]["source"]}}
    assert [v["applied_percent_operations"] for v in both_terms.values()] == [["op0"], ["op0"]]
    assert [v["applied_percent_operations"] for v in partial_terms.values()] == [["op0"], []]
    _, net = component_ledger(expression_tree("subtotal - fee"), sources)
    assert net["term1"]["sign"] == -1


def test_disagreement_requires_supported_mapping_and_semantic_scope():
    terms = {"term0": {"applied_percent_operations": ["op0"]}, "term1": {"applied_percent_operations": []}}
    mapping = {"term0": .9, "term1": .04, "absent": .02, "unresolved": .04}
    entry = {
        "request": {"state": {"candidate_lines": [{}], "percentage_operations": {"op0": {}},
                              "additive_components": terms},
                    "questions": {"line0.component": {"criteria": dict.fromkeys(mapping)}}},
        "response": {"answers": {"line0.component": {"probabilities": mapping},
                                "line0.billed": {"noul": .95}, "line0.op0.eligible": {"noul": .05}}},
    }
    result = line_scores(entry)
    assert result["line0.op0.overapplied"] == pytest.approx(.90)
    assert result["line0.op0.underapplied"] == pytest.approx(.04)
    entry["response"]["answers"]["line0.component"]["probabilities"] = {
        "term0": .02, "term1": .02, "absent": .02, "unresolved": .94}
    assert line_scores(entry)["line0.op0.overapplied"] < .05


def test_calc_is_exact_published_question_and_line_requests_have_no_metadata():
    jobs, *_ = load_inputs(ROOT)
    calc = calc_payloads(jobs)
    assert len(calc) == 21
    assert all(list(q) == ["amount_rub::total_consistent"] for _, q in calc.values())
    invoice = next(j for j in jobs if j["document_type"] == "invoice_draft" and line_payload(j))
    edited = {**invoice, "case_id": "irrelevant", "variant": "other", "path": "hidden", "mechanism": "hidden",
              "expected": "secret", "root": "secret"}
    assert line_payload(invoice) == line_payload(edited)


def test_current_budget_does_not_inherit_the_previous_point_fifty_cap(tmp_path):
    rate = billing_rate(SimpleNamespace(input_price_per_million=.052, output_price_per_million=0))
    budget = Budget(tmp_path / "budget.json", rate, CAP)
    budget.spent = Decimal(".29")
    with pytest.raises(RuntimeError, match="reserve another"):
        budget.reserve({"a": 1})
