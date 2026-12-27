from pathlib import Path

import pytest
from pydantic import ValidationError

from src import main
from src.schemas.document_schemas import NoDocumentResult


@pytest.mark.parametrize("split,count", [("dev", 50), ("test", 150)])
def test_corpus_inputs(split, count):
    folder = main.PROJECT_ROOT / "data/ru-banking-dialogues" / split
    args = main.build_parser().parse_args([] if split == "dev" else ["--dataset", str(folder)])
    assert args.input == folder / "cases.jsonl"
    assert args.labels == folder / "labels.jsonl"
    assert args.split == split
    cases = main.select_cases(args.input, args.split, None, None)
    labels = main.load_labels(args.labels, {case.case_id for case in cases})
    assert len(cases) == len(labels) == count


def test_custom_files_and_split():
    args = main.build_parser().parse_args(["--input", "a", "--labels", "b", "--split", "all"])
    assert (args.input, args.labels, args.split) == (Path("a"), Path("b"), "all")
    args = main.build_parser().parse_args(["--dataset", "examples", "--split", "test"])
    assert args.input == Path("examples/cases.jsonl")
    assert args.labels == Path("examples/labels.jsonl")
    assert args.split == "test"


@pytest.mark.parametrize("option", ["--input", "--labels"])
def test_dataset_cannot_mix_with_file_options(option):
    with pytest.raises(SystemExit) as exc:
        main.build_parser().parse_args(["--dataset", "examples", option, "other"])
    assert exc.value.code == 2


def test_no_document_prediction_still_requires_reason():
    with pytest.raises(ValidationError):
        NoDocumentResult.model_validate({"case_id": "a", "document_type": "none", "fields": {}})
