"""Исторический jev-v2 проверяется отдельно от рабочего C-split v3.1."""

import builtins
import hashlib
import json
from pathlib import Path
import sys
import types

import pytest

from scripts.shared.measure_request_sizes import jev_body
from src.cases.document_type import DocumentMessage
from src.extraction.fields import ExtractionProposal
from src.schemas.document_schemas import InvoiceFields, TransferFields


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "archive/prompts/jev-v2"
CASES = {row["case_id"]: row for line in (ROOT / "data/archive/v2/cases_v2.jsonl").read_text().splitlines()
         if (row := json.loads(line))}
LABELS = {row["case_id"]: row for line in (ROOT / "data/archive/v2/labels_v2.jsonl").read_text().splitlines()
          if (row := json.loads(line))["document_type"] != "none"}

@pytest.fixture
def archived_verifier(monkeypatch):
    rules = types.ModuleType("_test_v2_rules")
    exec(compile((SNAPSHOT / "field_rules.py.txt").read_text(), "v2/field_rules.py", "exec"), rules.__dict__)
    module = types.ModuleType("_test_v2_verification")
    original_import = builtins.__import__

    def archive_import(name, *args, **kwargs):
        if name == "src.client":
            return original_import("src.providers.jev", *args, **kwargs)
        if name == "src.field_rules":
            return rules
        if name == "src.extraction":
            extraction = original_import("src.extraction.fields", *args, **kwargs)
            templates = json.loads((SNAPSHOT / "form_templates.json").read_text())
            return types.SimpleNamespace(**{**vars(extraction), "get_template": templates.__getitem__})
        return original_import(name, *args, **kwargs)

    module.__dict__["__builtins__"] = {**vars(builtins), "__import__": archive_import}
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec(compile((SNAPSHOT / "verification.py.txt").read_text(), "v2/verification.py", "exec"), module.__dict__)
    return module


def test_archived_v2_files_match_manifest():
    manifest = json.loads((SNAPSHOT / "manifest.json").read_text())
    assert manifest["version"] == "jev-v2"
    for name, metadata in manifest["artifacts"].items():
        data = (SNAPSHOT / name).read_bytes()
        assert len(data) == metadata["bytes"], name
        assert hashlib.sha256(data).hexdigest() == metadata["sha256"], name


@pytest.mark.parametrize("case_id", LABELS)
def test_archived_v2_verification_serializes_legacy_questions(case_id, archived_verifier):
    label = LABELS[case_id]
    dt = label["document_type"]
    messages = [DocumentMessage.model_validate(row) for row in CASES[case_id]["messages"]]
    source = {message.id: message.text for message in messages}
    fields = (InvoiceFields if dt == "invoice_draft" else TransferFields).model_validate(label["fields"])
    proposal = ExtractionProposal.model_validate({"fields": {
        name: {"status": row["status"], "value": row["value"],
               "evidence": [{"message_id": mid, "quote": source[mid]} for mid in row["evidence"]]}
        for name, row in label["fields"].items()
    }})
    questions = archived_verifier.build_verification_questions(
        fields, proposal=proposal, document_type=dt, messages=messages,
    )
    state = archived_verifier.VerificationState(messages=messages, document_type=dt, rules=archived_verifier._RULES)
    body = json.loads(jev_body(state, questions, archived_verifier.VerificationResponse))
    assert body["state"] == state.model_dump(mode="json")
    assert body["questions"] == questions.model_dump(mode="json")
    assert body["questions"]
    assert all(q["type"] == "noul" and set(q["criteria"]) == {"true", "false"} for q in body["questions"].values())
    assert not any(key.endswith("::status_wrong") for key in body["questions"])
