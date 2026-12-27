import pytest

from archive.scripts.analysis.analyze_threshold_study import Distribution, choose, cohorts, stability, table_for, thresholds
from archive.scripts.analysis.threshold_study_sources import StudyRun
from src.research.scoring import binary_metrics


def distribution(scores, name="run", denominator=None):
    points = {(str(i), "natural", "field"): pair for i, pair in enumerate(scores)}
    return Distribution(name, points, denominator or len(scores))


def test_exact_thresholds_and_ties_match_research_scoring():
    points = [(.761, True), (.761, False), (.8, True), (1., False), (0., False)]
    d = distribution(points, denominator=6)
    assert .761 in thresholds([d])
    for t in (0., .76, .761, .78, .8, .93, 1.):
        ref = binary_metrics(points, t)
        assert all(d.at(t)[k] == ref[k] for k in ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "fpr"))
        assert d.at(t)["coverage"] == pytest.approx(5 / 6)
    assert choose(table_for([d], thresholds([d])), "recall", 0) is None
    assert d.roc_recall(0) == 0


def test_fpr_limit_applies_to_every_repeat():
    a = distribution([(.85, True), (.75, False), (.01, False)])
    b = distribution([(.82, True), (.05, False), (.01, False)])
    grid = thresholds([a, b])
    result = choose(table_for([a, b], grid), "recall", 0)
    assert result["threshold"] == .82
    assert all(r["fp"] == 0 for r in result["runs"])
    report = stability([a, b])
    assert report["common_fields"] == 3
    assert report["flips"]["0.8"] == 0
    assert report["leave_one_repeat_out"][0]["choices"]["recall_at_fpr_0"]["threshold"] == .82


def test_series_do_not_pool_question_versions_polarity_truth_or_candidate():
    def run(name, *, value=12, rule="old", polarity="correctness", wrong=True):
        result = StudyRun(name, "natural", "c-split", "Jev", polarity, "semantic-v3.1")
        result.payloads["V001", "natural"] = ({"value": value}, {"rules": rule}, {}, None)
        result.planned["roots"] = 1
        result.add("roots", "V001", "natural", "f", .8, wrong)
        return result

    groups = cohorts([run("a"), run("b"), run("different questions", rule="new"),
                      run("different candidate", value=13), run("different polarity", polarity="error"),
                      run("different truth", wrong=False)])
    assert sorted(len(g["Jev"]) for g in groups.values()) == [1, 1, 1, 1, 2]
