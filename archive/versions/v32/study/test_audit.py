"""Offline pytest collector and per-node failure comparison. Run from a disposable snapshot."""
import argparse
import csv
import json
import re
import socket
from collections import Counter
from pathlib import Path


def collect(destination):
    import pytest
    records = []

    def reject(*args, **kwargs):
        raise AssertionError("Outbound network disabled during the historical test audit")

    class Audit:
        def pytest_runtest_logreport(self, report):
            if report.when == "call" or report.failed:
                crash = getattr(report.longrepr, "reprcrash", None)
                records.append({"node": report.nodeid, "outcome": report.outcome, "stage": report.when,
                                "message": crash.message if crash else (
                                    str(report.longrepr)[-1200:] if report.failed else None),
                                "location": list(report.location)})

        def pytest_sessionfinish(self, session, exitstatus):
            destination.write_text(json.dumps({"exit": exitstatus, "records": records}, ensure_ascii=False))

    socket.socket.connect = reject
    socket.socket.connect_ex = reject
    return pytest.main(["-q", "--tb=no", "tests"], plugins=[Audit()])


def reason(node, message, *, new=False):
    if re.search(r"FileNotFound|PermissionError|ModuleNotFound|Outbound network disabled", message):
        return "environment_or_missing_asset"
    if "Missing confirmed USD tariffs for deepseek" in message:
        return "new_profile_tariff_guard"
    if new and ("changed from reference" in message or "historical_wire" in node or "SystemExit" in message):
        return "historical_snapshot_incompatible"
    if new:
        return "new_prompt_scope_or_text_assertion"
    if "Unknown noul polarity" in message:
        return "fixture_missing_polarity"
    if "Invalid noul probability" in message:
        return "legacy_parser_malformed_trace"
    if any(fragment in node for fragment in ("test_challenge_dataset", "test_coverage_dataset", "test_evaluation50_dataset")):
        return "legacy_generator_artifact_drift"
    if any(fragment in node for fragment in ("test_audit_costs", "test_audit_resume", "test_audit_recovery",
                                               "test_paired_audit", "test_service_outage")):
        return "legacy_audit_fixture_or_interface"
    if ("has no attribute 'usage'" in message or "unexpected keyword argument 'previous_proposal'" in message):
        return "legacy_audit_fixture_or_interface"
    if ("Error: 'skipped_cases'" in message or "test_field_outcomes" in node or "test_detection_metrics" in node):
        return "legacy_metrics_shape_or_fixture"
    if any(fragment in node for fragment in ("test_plan_v3", "test_assumed_basis_date", "test_basis_date_prompt",
                                               "test_unit_source_boundaries", "test_unit_spelling",
                                               "test_unit_source_priority", "test_recipient_legal_form",
                                               "test_invoice_contract", "test_spelled_amount")):
        return "changed_contract_or_validation_expectation"
    return "legacy_verification_wire_prompt_or_polarity_fixture"


def compare(before_path, after_path, output):
    def index(path):
        result = json.loads(path.read_text())
        return {r["node"]: r for r in result["records"]}
    before, after = index(before_path), index(after_path)
    if before.keys() != after.keys():
        raise ValueError("Compare identical historical test IDs")
    counts = Counter()
    groups = {}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "failures.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(("test_id", "before", "after", "signature_group", "before_signature", "after_signature"))
        for node, b in before.items():
            a = after[node]
            status = b["outcome"], a["outcome"]
            counts[":".join(status)] += 1
            if "failed" not in status:
                continue
            new = b["outcome"] != "failed"
            group = reason(node, (a if new else b)["message"] or "", new=new)
            groups.setdefault(":".join(status), Counter())[group] += 1
            def signature(row):
                return (row.get("message") or "").split("\n", 1)[0].replace("\t", " ")[:280]
            writer.writerow((node, *status, group, signature(b), signature(a)))
    (output / "test-counts.json").write_text(json.dumps({"transitions": counts, "signature_groups": groups},
                                                       indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--collect", type=Path)
    mode.add_argument("--compare", nargs=3, type=Path)
    a = p.parse_args()
    if a.collect:
        raise SystemExit(collect(a.collect))
    compare(*a.compare)
