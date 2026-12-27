import pytest

from archive.scripts.analysis.analyze_adaptive_architecture_cascade import agreement, compare_points, evaluate_cascade, resources
from archive.scripts.analysis.analyze_uncertainty_reverification import near


def test_closed_gate_and_decimal_mean_with_unchanged_scores_outside():
    baseline = {"lo": .75, "hi": .85, "out": .74}
    secondary = {"lo": .85, "hi": .74, "out": .99}
    gated = {key for key, p in baseline.items() if near(p, .05)}
    assert gated == {"lo", "hi"}
    assert evaluate_cascade(baseline, secondary, gated, "mean") == {"lo": .8, "hi": .795, "out": .74}
    assert evaluate_cascade(baseline, secondary, gated, "min") == {"lo": .75, "hi": .74, "out": .74}
    assert evaluate_cascade(baseline, secondary, gated, "max") == {"lo": .85, "hi": .85, "out": .74}


def test_one_batch_for_two_roots_with_descendant_questions():
    batch = {"state": {"messages": ["source"]}, "questions": {"items": {}, "items[0].name": {},
             "amount_rub": {}, "recipient_name": {}}, "input_tokens": 1000, "output_tokens": 100,
             "elapsed_seconds": .5}
    archive = {("V001", "natural"): [batch], ("V002", "natural"): [batch]}
    requested = {("V001", "natural", "items"), ("V001", "natural", "amount_rub")}
    result = resources(requested, archive, {"input_tokens": 1500})
    assert (result["extra_http"], result["subset_questions"], result["full_questions"]) == (1, 3, 4)
    assert result["subset_input_tokens"] < result["full_input_tokens"] == 1000
    assert result["extra_seconds_mean_per_candidate"] == .25
    assert resources(set(), archive, {"input_tokens": 1500})["full_input_tokens"] == 0


def test_overlap_distinguishes_detected_errors_and_wrong_decisions():
    keys = [("V001", "natural", name) for name in ("a", "b", "c", "d", "e")]
    a = dict(zip(keys, ((.95, True), (.7, True), (.3, False), (.83, False), (.2, False)), strict=True))
    b = dict(zip(keys, ((.96, True), (.9, True), (.3, False), (.83, False), (.2, False)), strict=True))
    truth, scores = compare_points({"A1": a, "A3": b})
    report = agreement(scores, truth)
    row, = report["pairs"]
    assert (row["joint_tp"], row["right_only_tp"], row["joint_fp"], row["joint_misclassified"]) == (1, 1, 1, 1)
    assert row["flag_phi"] == pytest.approx(2 / 3)
    assert row["error_phi"] == pytest.approx(.612372436)
    assert report["unique_tp"] == {"A1": 0, "A3": 1}
    b.pop(keys[0])
    with pytest.raises(ValueError, match="must match A1"):
        compare_points({"A1": a, "A3": b})
