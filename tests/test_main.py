import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src import main as runner
from src.cases.document_type import RequestTypeAnswer
from src.providers.llm import LLMUsage
from src.main import InputCase, classify_cases, load_cases, print_metrics
from src.run_artifacts import write_results
from src.evaluation.metrics import calculate_metrics
from src.schemas.document_schemas import InvoiceFields
from src.settings import LLMSettings


class FakeJev:
    async def ainvoke(self, state: Any, questions: Any, response_model: Any) -> Any:
        cancelled = "Отмена" in state.messages[-1].text
        request_type = "cancelled" if cancelled else "invoice_draft"

        return SimpleNamespace(
            answers=SimpleNamespace(
                request_type=RequestTypeAnswer(
                    choice=request_type,
                    confidence=0.73,
                    probabilities={
                        "invoice_draft": float(not cancelled),
                        "transfer_draft": 0.0,
                        "no_request": 0.0,
                        "other_document": 0.0,
                        "cancelled": float(cancelled),
                    },
                ),
            )
        )


def test_load_cases_filters_split(tmp_path: Path) -> None:
    input_path = tmp_path / "cases.jsonl"
    rows = [
        {
            "case_id": "C001",
            "split": "dev",
            "messages": [{"id": "m1", "role": "user", "text": "Сделай счёт."}],
        },
        {
            "case_id": "C002",
            "split": "test",
            "messages": [{"id": "m1", "role": "user", "text": "Сделай счёт."}],
        },
    ]
    input_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
        encoding="utf-8",
    )

    cases = load_cases(input_path, split="dev")

    assert [case.case_id for case in cases] == ["C001"]


def test_classifies_cases_and_writes_jsonl(tmp_path: Path) -> None:
    cases = [
        InputCase.model_validate(
            {
                "case_id": "C008",
                "split": "dev",
                "messages": [
                    {"id": "m1", "role": "user", "text": "Сделай счёт."},
                    {"id": "m2", "role": "user", "text": "Отмена."},
                ],
            }
        )
    ]

    results = asyncio.run(classify_cases(cases, client=FakeJev()))
    output_path = tmp_path / "document_types.jsonl"
    write_results(results, output_path)

    row = json.loads(output_path.read_text(encoding="utf-8"))
    assert row == {
        "case_id": "C008",
        "document_type": "none",
        "confidence": 0.73,
        "reason": "Пользователь отменил или отложил подготовку ранее запрошенного черновика.",
    }


def test_llm_classification_writes_type_metrics_without_extracting_fields(tmp_path, monkeypatch):
    input_path = tmp_path / "cases.jsonl"
    input_path.write_text(json.dumps({
        "case_id": "C001", "split": "dev",
        "messages": [{"id": "m1", "role": "user", "text": "Подготовь счёт за аренду."}],
    }) + "\n", encoding="utf-8")
    labels_path = tmp_path / "labels.jsonl"
    labels_path.write_text(json.dumps({
        "case_id": "C001",
        "document_type": "invoice_draft",
        "fields": {name: {"status": "missing", "value": None, "evidence": [], "derivation": None}
                   for name in InvoiceFields.model_fields},
    }) + "\n", encoding="utf-8")

    calls = []

    class FakeExtractor:
        usage = LLMUsage(requests=1, responses=1, usage_reports=1, estimated_cost=0.001)

        def __init__(self, settings):
            assert settings.model == "luna-fixture"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        async def classify(self, messages, *, feedback):
            calls.append(messages[0].id)
            assert feedback == []
            return SimpleNamespace(document_type="invoice_draft", confidence=0.96, none_reason=None)

    def unexpected_verifier(*args):
        pytest.fail("Режим классификации LLM не должен создавать клиент Jev")

    monkeypatch.setattr(runner, "AsyncLLMExtractor", FakeExtractor)
    monkeypatch.setattr(runner, "_decision_client", unexpected_verifier)
    monkeypatch.setattr(runner, "LLMSettings", lambda: LLMSettings(
        _env_file=None, LLM_MODEL="luna-fixture", LLM_API_KEY="fixture",
    ))
    args = runner.build_parser().parse_args(["--mode", "classification", "--classifier", "llm"])
    output = asyncio.run(runner.main(
        input_path=input_path, labels_path=labels_path, output_path=tmp_path / "types.jsonl",
        mode=args.mode, classifier=args.classifier,
    ))

    assert calls == ["m1"]
    assert json.loads(output.read_text()) == {
        "case_id": "C001", "document_type": "invoice_draft", "confidence": 0.96,
    }
    metrics = json.loads(output.with_name("metrics.json").read_text())
    assert metrics["document_type_correct"] == 1
    assert metrics["field_metrics_evaluated"] is False
    run = json.loads(output.with_name("run.json").read_text())
    assert run["usage"]["cost_estimate"]["total_usd"] == 0.001


@pytest.mark.parametrize(
    ("predicted", "display", "confidence", "confidence_display"),
    [
        ("none", "none", 0.73, "0.73"),
        ("none", "none", 0.0, "0.00"),
        ("none", "none", None, "н/д"),
        (None, "нет предсказания", None, "н/д"),
    ],
)
def test_print_metrics_shows_document_type_mismatches(
    capsys: pytest.CaptureFixture[str],
    predicted: str | None,
    display: str,
    confidence: float | None,
    confidence_display: str,
) -> None:
    labels = [{"case_id": "C1", "document_type": "invoice_draft", "fields": {}}]
    predictions = (
        [{"case_id": "C1", "document_type": predicted,
          **({"confidence": confidence} if confidence is not None else {})}]
        if predicted is not None else []
    )

    print_metrics(calculate_metrics(labels, predictions))

    output = capsys.readouterr().out
    assert "Несовпадения по типу документа:" in output
    assert (
        f"C1: ожидалось=invoice_draft, предсказано={display}, "
        f"confidence={confidence_display}"
    ) in output


def test_print_metrics_reports_no_document_type_mismatches(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rows = [{"case_id": "C1", "document_type": "none", "fields": {}}]

    print_metrics(calculate_metrics(rows, rows))

    assert "Несовпадений по типу документа нет." in capsys.readouterr().out


def test_load_cases_rejects_duplicate_case_id_from_another_split(tmp_path: Path) -> None:
    input_path = tmp_path / "cases.jsonl"
    rows = [
        {"case_id": "C001", "split": "dev", "messages": [{"id": "m1", "role": "user", "text": "Сделай счёт."}]},
        {"case_id": "C001", "split": "test", "messages": [{"id": "m1", "role": "user", "text": "Отмена."}]},
    ]
    input_path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")

    with pytest.raises(ValueError, match="Повторяющийся case_id"):
        load_cases(input_path, split="dev")
