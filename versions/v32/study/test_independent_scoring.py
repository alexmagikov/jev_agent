from src.research_scoring import quality_report
from src.semantic_metrics import compare_field
from versions.v32.study.independent_scoring import field_changes, paired_interval


def candidate(value, *, status="fillable"):
    return {"case_id": "I32-011", "document_type": "invoice_draft", "fields": {
        "subject": {"status": status, "value": value},
    }}


def test_controlled_subject_repair_has_one_semantic_truth():
    gold = {"I32-011": candidate("стойка для меню и матовая ламинация")}
    wrong = {"I32-011": candidate("стойка для меню")}
    restored = {"I32-011": candidate("матовая ламинация и стойка для меню")}
    expected = gold["I32-011"]["fields"]["subject"]
    before = wrong["I32-011"]["fields"]["subject"]
    after = restored["I32-011"]["fields"]["subject"]
    assert compare_field("invoice_draft", "subject", expected, before)[-1] is None
    reviewed = [
        {"case_id": "I32-011", "field": "subject", "expected": expected,
         "predicted": before, "equivalent": False, "reason": "Registered omission"},
        {"case_id": "I32-011", "field": "subject", "expected": expected,
         "predicted": after, "equivalent": True, "reason": "Same scope in reversed order"},
    ]
    assert quality_report(gold, wrong, reviewed[:1])["correctness"]["semantic"] == {"I32-011": False}
    changes, aggregate = field_changes(gold, wrong, restored, reviewed)
    assert [r["change"] for r in changes] == ["corrected"]
    assert aggregate["semantic"]["corrected"] == 1
    assert aggregate["normalized"]["corrected"] == 0

    changes, aggregate = field_changes(gold, wrong, wrong, reviewed)
    assert not changes
    assert aggregate["semantic"]["unchanged_incorrect"] == 1
    changes, aggregate = field_changes(gold, wrong, restored, reviewed[:1])
    assert changes[0]["change"] == "unresolved"
    assert aggregate["semantic"]["unresolved"] == 1
    changes, aggregate = field_changes(gold, wrong, {}, reviewed)
    assert not changes
    assert aggregate["semantic"]["missing_final"] == 1


def test_paired_bootstrap_resamples_whole_families():
    keys = ("a1", "a2", "b1", "b2")
    baseline = dict.fromkeys(keys, False)
    comparison = dict(zip(keys, (True, True, False, False), strict=True))
    families = dict(zip(keys, ("a", "a", "b", "b"), strict=True))
    result = paired_interval(baseline, comparison, families, draws=1000)
    assert result["delta"] == .5
    assert result["families"] == 2
    assert result["ci95"] == [0, 1]
    assert (result["wins"], result["losses"]) == (2, 0)
    comparison["b1"] = None
    result = paired_interval(baseline, comparison, families, draws=1000)
    assert result["paired"] == 3
    assert result["full_plan_bounds"] == [.5, .75]
