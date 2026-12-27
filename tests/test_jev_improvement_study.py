from decimal import Decimal
from types import SimpleNamespace

import pytest

from archive.scripts.history.jev_contrastive_study import contrastive_request, reassign_adjustment
from archive.scripts.history.jev_improvement_study import Budget, billing_rate, expression_tree, probabilities, request


def candidate(expression):
    amount = {"status": "fillable", "value": 20, "evidence": [],
              "calculation": {"expression": expression, "operands": []} if expression else None}
    return {
        "case_id": "hidden id", "variant": "hidden variant", "path": "hidden target", "root": "hidden root",
        "expected": "hidden gold", "mechanism": "hidden mechanism",
        "state": {"messages": [{"id": "m1", "role": "user", "text": "Подготовь счёт"}]},
        "prepared": {"amount_rub": amount, "items": {"value": None},
                     "vat_mode": {"value": "rate"}, "vat_rate_percent": {"value": 10}},
        "questions": {"amount_rub::status_wrong": {"instructions": {"field": amount, "rules": ["Contract."]}}},
    }


def test_structure_preserves_the_scope_in_each_alternative():
    tree = expression_tree("(quantity * price + installation) * (100 - discount) / 100")
    alternatives = reassign_adjustment(tree)
    assert alternatives["factor_first_term"] == expression_tree(
        "quantity * price * (100 - discount) / 100 + installation")
    assert alternatives["factor_second_term"] == expression_tree(
        "quantity * price + installation * (100 - discount) / 100")
    assert reassign_adjustment(expression_tree("quantity * price")) == {}
    with pytest.raises(ValueError):
        expression_tree("sum(a)")


@pytest.mark.parametrize("primitive", ["atomic", "choice", "blind", "contrastive"])
def test_specialist_payloads_carry_neither_labels_nor_pair_metadata(primitive):
    builder = contrastive_request if primitive == "contrastive" else request
    original = candidate("x+y")
    changed = {**original, "case_id": "secret", "variant": "secret", "expected": 777, "mechanism": "secret"}
    assert builder(original, primitive) == builder(changed, primitive)
    state, _ = builder(original, primitive)
    assert ("candidate" in state) is (primitive != "blind")


def test_budget_reserves_parallel_requests_and_blocks_missing_usage(tmp_path):
    rate = billing_rate(SimpleNamespace(input_price_per_million=.052, output_price_per_million=0))
    budget = Budget(tmp_path / "budget.json", rate)
    budget.spent = Decimal(".49")
    with pytest.raises(RuntimeError, match="reserve"):
        budget.reserve({"a": 1})
    budget.spent = Decimal(".1")
    reserved = budget.reserve({"a": 1})
    budget.finish(reserved, 100)
    assert budget.spent == Decimal(".1") + 100 * rate
    reserved = budget.reserve({"a": 1})
    budget.finish(reserved, None)
    with pytest.raises(RuntimeError):
        budget.reserve({"a": 1})


def test_choice_probability_mass():
    assert probabilities({"probabilities": {"keep": .2, "error": .8}}, ("keep", "error"))["error"] == .8
    with pytest.raises(ValueError):
        probabilities({"probabilities": {"keep": .3, "error": .3}}, ("keep", "error"))
