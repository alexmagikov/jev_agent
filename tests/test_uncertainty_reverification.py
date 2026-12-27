import pytest

from archive.scripts.analysis.analyze_uncertainty_reverification import aggregate, replay, simulate


def test_closed_radius_and_unchanged_unselected_questions():
    first = {"amount_rub::value_wrong": .78, "subject::value_wrong": .77}
    second = {"amount_rub::value_wrong": .82, "subject::value_wrong": .95}
    pred, asked = replay(first, [second], "question", .02, "R1")
    assert pred == {"amount_rub": .8, "subject": .77}
    assert asked == {"amount_rub::value_wrong"}


def test_question_mean_and_root_mean_can_differ():
    a, b = "amount_rub::status_wrong", "amount_rub::value_wrong"
    first, repeat = {a: .84, b: .76}, {a: .72, b: .82}
    questions, qkeys = replay(first, [repeat], "question", .05, "R1")
    roots, rkeys = replay(first, [repeat], "root", .05, "R1")
    assert qkeys == rkeys == {a, b}
    assert questions["amount_rub"] == .79
    assert roots["amount_rub"] == .83


def test_majority_requires_three_observed_scores():
    with pytest.raises(ValueError):
        aggregate([.81, .95], "R4")
    assert aggregate([.80, .79, .81], "R4") == 1
    assert aggregate([.79, .95, .75], "R4") == 0


def test_multiple_selected_questions_share_one_request():
    def row(scores):
        return {"state": {"example": "document"},
                "questions": {key: {"type": "noul"} for key in scores},
                "check_scores": scores, "elapsed_seconds": .2, "input_tokens": 90, "output_tokens": 6}

    uid = "synthetic", "natural"
    first = row({"amount::status_wrong": .79, "amount::value_wrong": .78})
    second = row({"amount::status_wrong": .81, "amount::value_wrong": .82})
    truth = {(*uid, "amount"): True}
    result = simulate([{uid: first}, {uid: second}], truth, {}, "question", .02, "R1", (0, 1))
    assert result["extra_http"] == 1
    assert result["questions_shipped"] == 2
    assert result["roots_triggered"] == 1
    assert result["projected_input_tokens"] == 90
    assert result["scores"]["tp"] == 1
    assert result["changes"][0]["improved"]
