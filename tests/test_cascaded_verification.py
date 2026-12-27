from types import SimpleNamespace

from archive.scripts.analysis.analyze_cascaded_verification import LUNA, combine, gate, oracle, project


def test_closed_gates_and_policies():
    primary = {"lo": .75, "at": .8, "hi": .85, "out": .74, "certain": 1.}
    assert gate(primary, "K0", .05) == set()
    assert gate(primary, "K2", .05) == {"lo", "at", "hi"}
    assert gate(primary, "K3", 0) == {"at", "hi", "certain"}
    assert gate(primary, "K4", .05) == {"lo"}
    assert gate(primary, "K5", 0) == set(primary)


def test_aggregation_and_separate_luna_threshold():
    primary = {"lo": .75, "hi": .85, "out": .95}
    luna = {"lo": .85, "hi": .72, "out": .02}
    gated = {"lo", "hi"}
    for rule, expected in {
        "mean": (.8, .785, .95), "replace": (.85, .72, .95),
        "min": (.75, .72, .95), "max": (.85, .85, .95),
        "and": (0., 0., 1.), "or": (1., 1., 1.),
    }.items():
        assert tuple(combine(primary, luna, gated, rule, .8).values()) == expected
    assert tuple(combine(primary, luna, gated, "or", .93).values()) == (0., 1., 1.)


def test_oracle_has_union_tp_intersection_fp_and_preserves_ungated_fields():
    primary = {"wrong": .7, "only_jev_fp": .9, "both_fp": .98, "undetected": .1}
    luna = {"wrong": .9, "only_jev_fp": .1, "both_fp": .88, "undetected": .6}
    truth = {"wrong": True, "only_jev_fp": False, "both_fp": False, "undetected": True}
    assert oracle(primary, luna, truth, set(primary)) == {
        "wrong": 1., "only_jev_fp": 0., "both_fp": 1., "undetected": 0.,
    }
    assert oracle(primary, luna, truth, {"wrong"})["only_jev_fp"] == 1.


def test_single_batch_and_shared_state_for_multiple_roots():
    a, b = ("V001", "natural"), ("V002", "natural")
    payload = ({}, {"messages": ["context" * 100]},
               [(k, {}) for k in ("items::status_wrong", "items[0].name::value_wrong",
                                  "sum::status_wrong", "third::status_wrong")], None)
    run = SimpleNamespace(model=LUNA, payloads={a: payload, b: payload}, name="fixture")
    call = {a: (1000, 100, 4.), b: (1100, 110, 6.)}
    recap = project(run, call, {(*a, "items"), (*a, "sum")})
    assert recap["requests"] == 1 and recap["request_fraction"] == .5
    assert recap["subset_questions"] == 3 and recap["full_questions"] == 4
    assert 750 < recap["subset_input"] < recap["full_input"]
    assert recap["seconds_per_candidate"] == 2.
