import pytest

from src.evaluation.metrics import calculate_metrics, field_matches


def field(status: str, value: object = None, evidence: list[str] | None = None) -> dict:
    return {
        "status": status,
        "value": value,
        "evidence": evidence or [],
        "derivation": None,
    }


def test_calculates_end_to_end_document_and_field_metrics() -> None:
    labels = [
        {
            "case_id": "C1",
            "document_type": "invoice_draft",
            "fields": {
                "recipient_name": field("fillable", "ООО Альфа", ["m1"]),
                "amount_rub": field("missing"),
            },
        },
        {
            "case_id": "C2",
            "document_type": "transfer_draft",
            "fields": {
                "amount_rub": field("fillable", 100, ["m2"]),
                "destination_bank": field("missing"),
            },
        },
        {"case_id": "C3", "document_type": "none", "fields": {}},
    ]
    predictions = [
        {
            "case_id": "C1",
            "document_type": "invoice_draft",
            "fields": {
                "recipient_name": field("fillable", "ООО Альфа", ["m1"]),
                "amount_rub": field("fillable", 10, ["m1"]),
            },
        },
        {
            "case_id": "C2",
            "document_type": "invoice_draft",
            "fields": {
                "recipient_name": field("fillable", "ООО Ошибка", ["m2"]),
            },
        },
        {"case_id": "C3", "document_type": "none", "fields": {}},
    ]

    report = calculate_metrics(labels, predictions)

    assert report.total_cases == 3
    assert report.predicted_cases == 3
    assert report.document_type_correct == 2
    assert report.document_type_accuracy == pytest.approx(2 / 3)
    assert report.fields.true_positives == 1
    assert report.fields.false_positives == 2
    assert report.fields.false_negatives == 1
    assert report.fields.precision == pytest.approx(1 / 3)
    assert report.fields.recall == pytest.approx(1 / 2)
    assert report.fields.overfill_rate == pytest.approx(2 / 3)
    assert report.fields.value_accuracy == 1.0
    assert report.fields.evidence_id_exact_match == 1.0
    assert report.by_document_type["transfer_draft"].false_negatives == 1


def test_value_and_evidence_accuracy_use_true_positive_fields() -> None:
    labels = [
        {
            "case_id": "C1",
            "document_type": "invoice_draft",
            "fields": {
                "recipient_name": field("fillable", "ООО Альфа", ["m1"]),
                "amount_rub": field("fillable", 100, ["m1", "m3"]),
            },
        }
    ]
    predictions = [
        {
            "case_id": "C1",
            "document_type": "invoice_draft",
            "fields": {
                "recipient_name": field("fillable", "ООО Альфа", ["m9"]),
                "amount_rub": field("fillable", 200, ["m3", "m1"]),
            },
        }
    ]

    report = calculate_metrics(labels, predictions)

    assert report.fields.value_accuracy == 0.5
    assert report.fields.evidence_id_exact_match == 0.5


def test_missing_prediction_is_wrong_and_produces_false_negatives() -> None:
    labels = [
        {
            "case_id": "C1",
            "document_type": "invoice_draft",
            "fields": {
                "recipient_name": field("fillable", "ООО Альфа", ["m1"]),
            },
        }
    ]

    report = calculate_metrics(labels, [])

    assert report.predicted_cases == 0
    assert report.missing_predictions == ["C1"]
    assert report.document_type_accuracy == 0.0
    assert report.fields.false_negatives == 1
    assert report.fields.value_accuracy is None


def test_rejects_duplicate_case_ids() -> None:
    duplicate_labels = [
        {"case_id": "C1", "document_type": "none", "fields": {}},
        {"case_id": "C1", "document_type": "none", "fields": {}},
    ]

    with pytest.raises(ValueError, match="C1"):
        calculate_metrics(duplicate_labels, [])


def test_lists_document_type_mismatches_by_case_id() -> None:
    labels = [
        {"case_id": "C1", "document_type": "invoice_draft", "fields": {}},
        {"case_id": "C2", "document_type": "transfer_draft", "fields": {}},
        {"case_id": "C3", "document_type": "none", "fields": {}},
        {"case_id": "C4", "document_type": "none", "fields": {}},
    ]
    predictions = [
        {"case_id": "C3", "document_type": "invoice_draft", "confidence": 0.0},
        {"case_id": "C2", "document_type": "transfer_draft"},
        {"case_id": "C1", "document_type": "none", "confidence": 0.73},
    ]

    report = calculate_metrics(labels, predictions)

    assert report.model_dump()["document_type_mismatches"] == [
        {"case_id": "C1", "expected": "invoice_draft", "predicted": "none",
         "confidence": 0.73},
        {"case_id": "C3", "expected": "none", "predicted": "invoice_draft",
         "confidence": 0.0},
        {"case_id": "C4", "expected": "none", "predicted": None,
         "confidence": None},
    ]
    assert report.document_type_correct == 1
    assert report.document_type_accuracy == 0.25
    assert report.missing_predictions == ["C4"]


def test_has_no_document_type_mismatches_when_types_match() -> None:
    rows = [{"case_id": "C1", "document_type": "none", "fields": {}}]

    report = calculate_metrics(rows, rows)

    assert report.document_type_mismatches == []
    assert report.document_type_accuracy == 1.0


@pytest.mark.parametrize(("name", "expected", "actual", "equivalent"), [
    ("destination_bank", "Сбер", "Сбербанк", True),
    # Банк приводится к именительному падежу: родительный «Сбера» не считается вариантом.
    ("destination_bank", "Сбербанк", "Сбера", False),
    ("source_account_kind", "расчётный счёт", "расчётный", True),
    ("destination_bank", "Сбер", "ВТБ", False),
    ("source_account_kind", "расчётный счёт", "накопительный", False),
    ("destination_card_masked", "1234", "01234", False),
])
def test_alias_metric_is_narrow_and_does_not_replace_strict_accuracy(name, expected, actual, equivalent):
    label = {"case_id": "C1", "document_type": "transfer_draft",
             "fields": {name: field("fillable", expected)}}
    prediction = {**label, "fields": {name: field("fillable", actual)}}
    metrics = calculate_metrics([label], [prediction]).fields
    assert metrics.value_accuracy == 0.0
    assert metrics.alias_aware_value_accuracy == float(equivalent)


@pytest.mark.parametrize(("name", "expected", "actual", "same"), [
    # Р9, пересмотр 2026-11-24: первая буква описания и назначения смысла не несёт.
    ("items", [{"description": "Стол", "quantity": 2}], [{"description": "стол", "quantity": 2}], True),
    ("subject", "Монтаж вентиляции", "монтаж вентиляции", True),
    # Регистр внутри названия и в названии покупателя по-прежнему значим.
    ("items", [{"description": "USB-кабель"}], [{"description": "usb-кабель"}], False),
    ("subject", "монтаж вентиляции", "монтаж Вентиляции", False),
    ("recipient_name", "ООО Ромашка", "ооо Ромашка", False),
])
def test_only_the_first_letter_of_description_and_subject_ignores_letter_case(name, expected, actual, same):
    assert field_matches("invoice_draft", name, field("fillable", expected), field("fillable", actual)) is same


def test_alias_metric_does_not_normalize_unrelated_fields_or_unknown_values():
    label = {"case_id": "C1", "document_type": "invoice_draft", "fields": {
        "recipient_name": field("fillable", "Сбер"),
        "items": field("fillable", [{"description": "услуга", "unit": None}]),
    }}
    prediction = {**label, "fields": {
        "recipient_name": field("fillable", "Сбербанк"),
        "items": field("fillable", [{"description": "услуга", "unit": "услуг"}]),
    }}
    metrics = calculate_metrics([label], [prediction]).fields
    assert metrics.alias_aware_value_accuracy == 0.0
    assert calculate_metrics([label], []).fields.alias_aware_value_accuracy is None
