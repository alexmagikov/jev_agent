import json
from types import SimpleNamespace

import pytest

from archive.experiments import run_final_test
from archive.scripts.history.run_research import request_ceiling


def test_describe_is_offline_and_final_cli_excludes_supplementary_variants(monkeypatch, capsys):
    def unreachable(*args):
        pytest.fail("Test inputs and inference must remain sealed")

    monkeypatch.setattr(run_final_test, "verify_source_lock", unreachable)
    monkeypatch.setattr(run_final_test, "load_job_inputs", unreachable)
    monkeypatch.setattr(run_final_test, "execute", unreachable)
    assert run_final_test.main(["--describe"]) == 0
    profile = json.loads(capsys.readouterr().out)
    assert profile["methods"] == ["P0", "P1", "P2", "P3", "P4", "P5"]
    assert profile["thresholds"] == {"primary": .8, "secondary_offline": .78}
    for arguments in (["--methods", "HJ"], ["--methods", "HL"], ["--live", "--secondary"], ["--live"]):
        with pytest.raises(SystemExit) as failure:
            run_final_test.main(arguments)
        assert failure.value.code == 2


def test_registered_ceiling_matches_matrix():
    profile = run_final_test.read_json(run_final_test.PROFILE)
    count = 0
    for sample, size in profile["samples"].items():
        fresh = sample == "freeze"
        job = SimpleNamespace(seed=None if fresh else (None, object()), unavailable_seed=False)
        for scope in (("end-to-end",) if fresh else ("first-verdict", "end-to-end")):
            args = SimpleNamespace(
                fresh=fresh, scope=scope, methods=["P0"] if fresh else profile["methods"],
                repeats=1 if fresh else profile["test_repeats"], attempts=profile["max_attempts"],
            )
            ceiling = 600 if fresh else size * 3 * (5 if scope == "first-verdict" else 12)
            assert request_ceiling(args, [job] * size) == ceiling
            count += ceiling
    assert count == 12585


def test_default_live_plan_dispatches_only_registered_methods(monkeypatch, tmp_path):
    job = SimpleNamespace(seed=(None, object()), unavailable_seed=False)
    monkeypatch.setattr(run_final_test, "verify_source_lock", lambda: None)
    monkeypatch.setattr(run_final_test, "load_job_inputs", lambda sample, frozen: ([job] * 80, [], {}))
    monkeypatch.setattr(run_final_test, "pinned_settings", lambda profile, methods: (None, None))
    monkeypatch.setattr(run_final_test, "config_for", lambda *args: {})
    dispatched = []

    async def execute(args, jobs, labels, config, llm, jev):
        dispatched.append((args, config))
        assert len(jobs) == 80 and labels is None
        return 0

    monkeypatch.setattr(run_final_test, "execute", execute)
    assert run_final_test.main([
        "--confirm-final-test", "--live", "--sample", "controlled", "--scope", "end-to-end",
        "--max-calls", "2895", "--max-independent-calls", "255", "--output-dir", str(tmp_path / "run"),
    ]) == 0
    args, config = dispatched[0]
    assert tuple(args.methods) == run_final_test.BASE_METHODS
    assert (args.threshold, args.repeats, args.attempts) == (.8, 3, 2)
    assert config["split"] == "test"
    assert config["final_profile"]["sha256"] == run_final_test.input_fingerprint(run_final_test.PROFILE)["sha256"]


def test_secondary_only_rescores_probability_methods_at_locked_threshold():
    profile = run_final_test.read_json(run_final_test.PROFILE)
    gold = {"case_id": "synthetic", "document_type": "invoice_draft",
            "fields": {"amount_rub": {"status": "missing", "value": None}}}
    # The score is below 0.80 but above 0.78.
    rows = [{"method": method, "repeat": 1, "case_id": "synthetic", "target": "amount_rub",
             "mechanism": "synthetic", "variant": variant, "prediction": None, "initial": None,
             "elapsed_seconds": 0, "status": "complete",
             "verdicts": [{"scores": {"amount_rub": score}}]}
            for method in ("P1", "P4") for variant, score in (("correct", .1), ("wrong", .79))]
    config = {"methods": ["P1", "P4"], "split": "test", "repeats": 1, "sample": "controlled",
              "scope": "first-verdict", "threshold": .8}
    primary = run_final_test.build_reports(rows, [gold], [], config, [])
    secondary = run_final_test.secondary_report(rows, [gold], config, [], profile, 2)
    assert primary["runs"]["P4"]["1"]["detection"]["targets"]["tp"] == 0
    assert secondary["threshold"] == .78
    assert set(secondary["runs"]) == {"P4"}
    targets = secondary["runs"]["P4"]["1"]["targets"]
    assert targets["tp"] == 1
    assert "dev_threshold_sweep" not in targets
    assert config["threshold"] == .8
