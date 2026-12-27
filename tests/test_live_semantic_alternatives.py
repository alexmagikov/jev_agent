import asyncio

import pytest

from archive.scripts.history.analyze_live_semantic_alternatives import b1_diagnostics, b2_contributions
from archive.scripts.history.run_live_semantic_alternatives import CappedBudget
from src.providers.budget import APICallBudgetError
from src.research.journal import read_json


def test_cap_rejects_reservation_using_this_runs_limit(tmp_path):
    async def check():
        path = tmp_path / "budget.json"
        budget = CappedBudget(path, {"reported_usd": .1999})
        with pytest.raises(APICallBudgetError):
            await budget.admit({"state": {}, "questions": {"a": {}}})
        saved = read_json(path)
        assert saved["cap_usd"] == .2
        assert saved["reported_usd"] == .1999
        assert saved["reserved_or_unknown_usd"] == 0
    asyncio.run(check())


def test_b2_intersection_and_unique_signals_are_field_level():
    row = {"case_id": "sample", "variant": "natural", "mechanism": None,
           "verdicts": [{"raw": {"B2": {"answers": {
               "items[0].price::soundness": {"noul": .2},
               "items[0].price::completeness": {"noul": .5},
               "items[1].price::soundness": {"noul": .5},
               "items[1].price::completeness": {"noul": .1},
               "subject::soundness": {"noul": .95},
               "subject::completeness": {"noul": .15},
           }}}}]}
    result = b2_contributions([row], {("sample", "natural", "items"): (.9, True),
                                      ("sample", "natural", "subject"): (.85, False)}, "roots", 2)
    assert result["overlap"]["true_error"] == {"both": 1}
    assert result["overlap"]["correct"] == {"completeness": 1}
    assert result["channels"]["soundness"]["fp"] == 0


def test_b1_records_actual_driver_on_nested_root():
    row = {"case_id": "sample", "variant": "wrong", "mechanism": "synthetic",
           "verdicts": [{"scores": {"items": .05, "items[0].price": .9}, "raw": {
               "B1": {"answers": {"items[0].price": {"probabilities": {
                   "entailment": .1, "contradiction": .15, "insufficient_evidence": .75}}}}
           }}]}
    result = b1_diagnostics([row], {("sample", "wrong", "items"): (.9, True)}, "roots")
    assert result["details"][0]["driver"] == "items[0].price"
    assert result["counts"]["tp"] == {"insufficient_evidence": 1}
