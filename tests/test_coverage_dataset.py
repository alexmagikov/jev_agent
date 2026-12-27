"""Набор покрытия: соответствие таксономии, отложенные классы и покрытие статусов; без API."""

from collections import Counter
import hashlib
import json

import pytest

from archive.scripts.dataset import build_coverage_dataset as builder
from src.main import load_cases, load_labels

# Классы таксономии data/archive/coverage/coverage-taxonomy.md; H2 исключён решением Р8, E5 — решением Р1;
# S1–S6 добавлены для статусов.
CLASSES = {*(f"A{n}" for n in range(1, 8)), *(f"B{n}" for n in range(1, 8)), *(f"C{n}" for n in range(1, 7)),
           *(f"D{n}" for n in range(1, 5)), *(f"E{n}" for n in (1, 2, 3, 4, 6, 7)), *(f"F{n}" for n in range(1, 5)),
           *(f"G{n}" for n in range(1, 5)), "H1", "H3", "H4", "I1", "I2", *(f"S{n}" for n in range(1, 7))}
# Поле → статусы, которые в test должны встретиться не меньше 3 раз (таблица в таксономии).
REQUIRED = {
    "recipient_name": ("fillable", "missing", "ambiguous"),
    "recipient_inn": ("fillable", "missing", "invalid", "ambiguous"),
    "recipient_account": ("fillable", "missing", "invalid", "ambiguous"),
    "recipient_bik": ("fillable", "missing", "invalid", "ambiguous"),
    "recipient_email": ("fillable", "missing", "invalid"),
    "subject": ("fillable", "missing", "ambiguous"), "items": ("fillable", "missing", "ambiguous"),
    "amount_rub": ("fillable", "missing", "ambiguous"),
    "vat_mode": ("fillable", "missing"), "vat_rate_percent": ("fillable", "missing"),
    "basis_number": ("fillable", "missing"), "basis_date": ("fillable", "missing", "invalid"),
    "destination_card_masked": ("fillable", "missing", "ambiguous"),
    "destination_bank": ("fillable", "missing", "ambiguous"),
    "source_account_kind": ("fillable", "missing"),
}


@pytest.fixture(scope="module")
def dataset():
    cases = load_cases(builder.DATA / "cases_coverage.jsonl", "all")
    labels = load_labels(builder.DATA / "labels_coverage.jsonl", {case.case_id for case in cases})
    manifest = json.loads((builder.DATA / "coverage.manifest.json").read_text(encoding="utf-8"))
    return cases, {row["case_id"]: row for row in labels}, {row["case_id"]: row for row in manifest["cases"]}, manifest


def test_data_files_match_the_generator():
    for name, contents in builder.build_contents().items():
        assert (builder.DATA / name).read_text(encoding="utf-8") == contents, name


def test_ids_splits_and_manifest(dataset):
    cases, _, meta, manifest = dataset
    ids = [case.case_id for case in cases]
    assert ids == sorted(set(ids)) and all(case_id[0] == "K" for case_id in ids)
    assert not {tag for row in meta.values() for tag in row["tags"]} & set(builder.EXCLUDED)
    assert manifest["splits"] == dict(Counter(case.split for case in cases))
    assert manifest["human_reviewed"] is False and set(manifest["decisions"]) == {f"Р{n}" for n in range(1, 11)}
    assert manifest["input_sha256"] == hashlib.sha256((builder.DATA / "cases_coverage.jsonl").read_bytes()).hexdigest()
    assert manifest["labels_sha256"] == hashlib.sha256((builder.DATA / "labels_coverage.jsonl").read_bytes()).hexdigest()
    assert all(case.split == meta[case.case_id]["split"] for case in cases)


def test_held_out_classes_appear_only_in_test(dataset):
    cases, _, meta, _ = dataset
    dev = {tag for case in cases if case.split == "dev" for tag in meta[case.case_id]["tags"]}
    test = {tag for case in cases if case.split == "test" for tag in meta[case.case_id]["tags"]}
    assert not dev & set(builder.HELD_OUT)
    assert set(builder.HELD_OUT) <= test


def test_every_taxonomy_class_is_in_test(dataset):
    cases, _, meta, _ = dataset
    test = Counter(tag for case in cases if case.split == "test" for tag in meta[case.case_id]["tags"])
    assert set(test) == CLASSES, sorted(CLASSES ^ set(test))
    assert not {tag: count for tag, count in test.items() if count < 3}


def test_every_field_status_pair_occurs_at_least_three_times_in_test(dataset):
    cases, labels, _, _ = dataset
    counts = Counter((name, field["status"]) for case in cases if case.split == "test"
                     for name, field in labels[case.case_id].get("fields", {}).items())
    missing = [(name, status, counts[(name, status)]) for name, statuses in REQUIRED.items()
               for status in statuses if counts[(name, status)] < 3]
    assert not missing
    source_kinds = {labels[case.case_id]["fields"]["source_account_kind"]["value"] for case in cases
                    if case.split == "test" and labels[case.case_id]["document_type"] == "transfer_draft"} - {None}
    assert len(source_kinds) >= 3


def test_inputs_have_no_labels_and_evidence_is_user_only(dataset):
    cases, labels, _, _ = dataset
    for line in (builder.DATA / "cases_coverage.jsonl").read_text(encoding="utf-8").splitlines():
        assert set(json.loads(line)) == {"case_id", "split", "messages"}
    for case in cases:
        users = {message.id for message in case.messages if message.role == "user"}
        for name, field in labels[case.case_id].get("fields", {}).items():
            assert set(field["evidence"]) <= users, (case.case_id, name)
            assert (field["status"] == "missing") == (not field["evidence"]), (case.case_id, name)


def test_dialogues_are_new(dataset):
    cases, _, _, _ = dataset
    openings = {case.messages[0].text for case in cases}
    assert len(openings) == len(cases)
    for name in ("original/cases.jsonl", "v2/cases_v2.jsonl", "tricky35/cases_tricky35.jsonl",
                 "evaluation50/cases_evaluation50.jsonl", "challenge/cases_challenge.jsonl"):
        old = {case.messages[0].text for case in load_cases(builder.DATA.parent / name, "all")}
        assert not openings & old, name
