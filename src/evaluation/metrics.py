from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from src.schemas.schemas import DocumentType, Probability
from src.extraction.rules import comparable_value, equivalent_field_values
from src.evaluation.semantic import compare_field, snapshot


type JsonRow = Mapping[str, Any]
type FieldKey = tuple[str, str, str]

SUPPORTED_DOCUMENT_TYPES = ("invoice_draft", "transfer_draft")
ALL_DOCUMENT_TYPES = {*SUPPORTED_DOCUMENT_TYPES, "none"}
FIELD_STATUSES = ("fillable", "missing", "invalid", "ambiguous")
STATUS_OUTCOMES = (*FIELD_STATUSES, "no_prediction", "wrong_document_type", "absent_field")


class FieldMetrics(BaseModel):
    """Метрики определения заполняемых полей и их содержимого."""

    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float | None
    recall: float | None
    value_accuracy: float | None
    alias_aware_value_accuracy: float | None = None # Мягкое сравнение (Сбер/Сбербанк и т.д.)
    evidence_id_exact_match: float | None
    overfill_rate: float | None
    expected_values: int
    predicted_values: int
    correct_values: int
    alias_aware_correct_values: int
    value_precision: float | None
    value_recall: float | None
    alias_aware_value_recall: float | None
    expected_fields: int
    correct_statuses: int
    correct_status_values: int
    status_accuracy: float | None
    field_accuracy: float | None
    status_confusion: dict[str, dict[str, int]]
    normalized_correct_status_values: int = 0
    normalized_field_accuracy: float | None = None
    normalized_value_accuracy: float | None = None
    normalized_value_recall: float | None = None


class DocumentTypeMismatch(BaseModel):
    """Несовпадение типа; predicted=None означает отсутствие предсказания."""

    case_id: str
    expected: DocumentType
    predicted: DocumentType | None
    confidence: Probability | None = None


class AcceptanceMetrics(BaseModel):
    """Принятие результата независимо от правильности его содержимого."""

    accepted_cases: int
    needs_review_cases: int
    unknown_validation_cases: int
    accepted_correct: int
    accepted_incorrect: int
    needs_review_correct: int
    needs_review_incorrect: int
    automatic_acceptance_rate: float | None
    needs_review_rate: float | None
    accepted_error_rate: float | None
    correct_automatic_acceptance_rate: float | None
    correct_outcomes: int | None = None
    expected_review_cases: int | None = None
    correct_review_cases: int | None = None
    unexpected_review_cases: int | None = None


class MetricsReport(BaseModel):
    """Итог сравнения предсказаний c правильными результатами."""

    metrics_version: int = 8
    contract_version: str = "3.1"
    strict_comparison_version: int = 7
    total_cases: int
    predicted_cases: int
    prediction_coverage: float | None
    field_metrics_evaluated: bool
    exact_document_correct: int | None
    exact_document_accuracy: float | None
    acceptance: AcceptanceMetrics | None = None
    missing_predictions: list[str]
    document_type_correct: int
    document_type_accuracy: float
    document_type_mismatches: list[DocumentTypeMismatch]
    fields: FieldMetrics
    by_document_type: dict[str, FieldMetrics]
    normalized_document_correct: int | None = None
    normalized_document_accuracy: float | None = None
    normalized_acceptance: AcceptanceMetrics | None = None
    semantic: dict | None = None


def calculate_metrics(
    labels: Sequence[JsonRow],
    predictions: Sequence[JsonRow],
    *, evaluate_fields: bool = True, reviews: Sequence[JsonRow] = (),
) -> MetricsReport:
    """Сравнивает предсказания с эталонными строками по ``case_id``.

    Поле считается положительным, когда его ``status`` равен ``fillable``.
    Ключ поля включает ``document_type``, поэтому неверная маршрутизация
    одновременно создаёт пропуски для правильного шаблона и лишние заполнения
    для ошибочно выбранного шаблона.

    ``value_accuracy`` использует строгое равенство JSON-значений (буквы «ё» и «е»
    считаются одинаковыми, в том числе внутри позиций), а
    ``evidence_id_exact_match`` — равенство множеств идентификаторов сообщений.
    Обе точности считаются только среди true-positive полей. Если таких полей
    нет, значение метрики равно ``None``.
    ``alias_aware_value_accuracy`` в v8 — нормализованное сравнение по контракту 3.1;
    strict v7 сохранён, но для сравнения старых прогонов нужны те же labels.
    Семантические оценки независимы от Jev; спорные поля остаются неопределёнными.

    ``value_recall`` учитывает все ожидаемые заполненные значения, включая
    пропущенные поля и результаты. ``value_precision`` — все заполненные значения
    предсказания. ``overfill_rate`` учитывает только лишние заполнения по разметке.
    Статусы оцениваются по всем ожидаемым полям; отсутствие результата, неверный
    шаблон и отсутствие поля — отдельные столбцы, не status=missing.
    Полностью верный документ совпадает по типу, набору полей, статусам и значениям;
    evidence, derivation, confidence и текст reason в это сравнение не входят.
    Результат validation не меняет правильность содержимого. acceptance отдельно
    учитывает явные passed и needs_review, а отсутствие статуса — как неизвестное.
    Правильный исход — точное автоматическое принятие или ожидаемая ручная проверка
    документа правильного типа. Ожидание ручной проверки задаёт validation.status эталона.
    Доли принятия и правильного принятия используют все кейсы; доля ошибок среди
    принятых — только passed. При нулевом знаменателе доля полей равна None.
    Для classification передаётся evaluate_fields=False.
    """

    labels_by_id = _index_rows(labels, source="labels")
    predictions_by_id = _index_rows(predictions, source="predictions")

    unexpected_predictions = set(predictions_by_id) - set(labels_by_id)
    if unexpected_predictions:
        case_ids = ", ".join(sorted(unexpected_predictions))
        raise ValueError(f"Предсказания содержат неизвестные case_id: {case_ids}")

    missing_predictions = [
        case_id for case_id in labels_by_id if case_id not in predictions_by_id
    ]
    document_type_mismatches = [
        DocumentTypeMismatch(
            case_id=case_id,
            expected=label["document_type"],
            predicted=predictions_by_id.get(case_id, {}).get("document_type"),
            confidence=predictions_by_id.get(case_id, {}).get("confidence"),
        )
        for case_id, label in labels_by_id.items()
        if predictions_by_id.get(case_id, {}).get("document_type")
        != label["document_type"]
    ]
    document_type_correct = len(labels_by_id) - len(document_type_mismatches)

    label_fields = _all_fields(
        labels_by_id,
        fields_required=True
    )
    predicted_fields = _all_fields(
        predictions_by_id,
        fields_required=False,
    )
    if not evaluate_fields:
        label_fields, predicted_fields = {}, {}
    predicted_types = {case_id: row["document_type"] for case_id, row in predictions_by_id.items()}
    document_correctness = ({case_id: exact_document(label, predictions_by_id.get(case_id))
                             for case_id, label in labels_by_id.items()} if evaluate_fields else {})
    exact_documents = sum(document_correctness.values()) if evaluate_fields else None
    normalized_correctness = ({cid: exact_document(label, predictions_by_id.get(cid), allow_aliases=True)
                               for cid, label in labels_by_id.items()} if evaluate_fields else {})
    normalized_documents = sum(normalized_correctness.values()) if evaluate_fields else None
    if reviews and not evaluate_fields:
        raise ValueError("Semantic reviews require field evaluation")
    semantic = semantic_report(labels_by_id, predictions_by_id, reviews) if evaluate_fields else None

    by_document_type = {
        document_type: _field_metrics(
            _for_document_type(label_fields, document_type),
            _for_document_type(predicted_fields, document_type),
            predicted_types,
        )
        for document_type in SUPPORTED_DOCUMENT_TYPES
    }

    return MetricsReport(
        total_cases=len(labels_by_id),
        predicted_cases=len(predictions_by_id),
        prediction_coverage=_ratio(len(predictions_by_id), len(labels_by_id)),
        field_metrics_evaluated=evaluate_fields,
        exact_document_correct=exact_documents,
        exact_document_accuracy=_ratio(exact_documents, len(labels_by_id)) if evaluate_fields else None,
        acceptance=_acceptance_metrics(labels_by_id, predictions_by_id, document_correctness) if evaluate_fields else None,
        missing_predictions=missing_predictions,
        document_type_correct=document_type_correct,
        document_type_accuracy=_divide(
            document_type_correct,
            len(labels_by_id),
        ),
        document_type_mismatches=document_type_mismatches,
        fields=_field_metrics(label_fields, predicted_fields, predicted_types),
        by_document_type=by_document_type,
        normalized_document_correct=normalized_documents,
        normalized_document_accuracy=_ratio(normalized_documents, len(labels_by_id)) if evaluate_fields else None,
        normalized_acceptance=_acceptance_metrics(labels_by_id, predictions_by_id, normalized_correctness) if evaluate_fields else None,
        semantic=semantic,
    )


def _index_rows(
    rows: Sequence[JsonRow],
    source: str,
) -> dict[str, JsonRow]:
    indexed: dict[str, JsonRow] = {}
    for row_number, row in enumerate(rows, start=1):
        case_id = row.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(
                f"Строка {row_number} в {source} не содержит корректный case_id"
            )
        if case_id in indexed:
            raise ValueError(f"Повторяющийся case_id в {source}: {case_id}")

        document_type = row.get("document_type")
        if document_type not in ALL_DOCUMENT_TYPES:
            raise ValueError(
                f"Некорректный document_type для {case_id}: {document_type!r}"
            )
        indexed[case_id] = row

    return indexed


def _all_fields(
    rows: Mapping[str, JsonRow],
    fields_required: bool,
) -> dict[FieldKey, JsonRow]:
    result: dict[FieldKey, JsonRow] = {}
    for case_id, row in rows.items():
        if fields_required and "fields" not in row:
            raise ValueError(f"В разметке {case_id} отсутствует объект fields")

        fields = row.get("fields", {})
        if not isinstance(fields, Mapping):
            raise ValueError(f"fields для {case_id} должен быть объектом")

        document_type = str(row["document_type"])
        for field_name, field in fields.items():
            if not isinstance(field_name, str) or not isinstance(field, Mapping):
                raise ValueError(f"Некорректное поле в кейсе {case_id}")
            if field.get("status") not in FIELD_STATUSES:
                raise ValueError(f"Некорректный статус поля {case_id}.{field_name}")
            result[(case_id, document_type, field_name)] = field

    return result


def field_matches(document_type: str, name: str, expected: JsonRow, actual: JsonRow | None,
                  *, allow_aliases: bool = False) -> bool:
    """Общее сравнение поля для метрик и переходов парного аудита."""
    if actual is None or actual.get("status") != expected["status"] or "value" not in actual:
        return False
    if allow_aliases:
        return equivalent_field_values(document_type, name, actual["value"], expected.get("value"))
    return comparable_value(name, actual["value"]) == comparable_value(name, expected.get("value"))


def target_path_matches(document_type: str, path: str, expected: JsonRow, actual: JsonRow) -> bool:
    """Сравнивает поле или один атрибут позиции по запланированному пути."""
    root, bracket, suffix = path.partition("[")
    if not bracket:
        return field_matches(document_type, root, expected[root], actual.get(root), allow_aliases=True)

    index, attribute = suffix.split("].", 1)
    index = int(index)
    actual_field = actual.get(root, {})
    expected_items, actual_items = expected[root]["value"], actual_field.get("value")
    if (not isinstance(expected_items, list) or not isinstance(actual_items, list)
            or actual_field.get("status") != "fillable" or index >= min(len(expected_items), len(actual_items))
            or attribute not in actual_items[index]):
        return False
    return equivalent_field_values(document_type, path, expected_items[index][attribute], actual_items[index][attribute])


def exact_document(expected: JsonRow, actual: JsonRow | None, *, allow_aliases: bool = False) -> bool:
    """Сопоставить тип документа, статусы и значения всех ожидаемых полей."""
    if actual is None or actual["document_type"] != expected["document_type"]:
        return False
    target, predicted = expected["fields"], actual.get("fields", {})
    return target.keys() == predicted.keys() and all(
        field_matches(expected["document_type"], name, field, predicted[name], allow_aliases=allow_aliases)
        for name, field in target.items()
    )


def semantic_report(labels: Mapping[str, JsonRow], predictions: Mapping[str, JsonRow],
                    reviews: Sequence[JsonRow] = ()) -> dict:
    """Independent, snapshot-bound adjudication. Unknown text is not a negative label.

    Reviews use case_id/field/expected/predicted/equivalent/reason as in semantic_metrics.
    No API calls; the exact historical and normalized metrics are independent of reviews.
    """
    review_map = {}
    for r in reviews:
        key = (r["case_id"], r["field"])
        if key in review_map or type(r["equivalent"]) is not bool or not isinstance(r.get("reason"), str) or not r["reason"].strip():
            raise ValueError(f"Invalid or duplicate review: {key}")
        review_map[key] = r
    used = set()
    pending = []
    correctness = {}
    field_counts = {True: 0, False: 0, None: 0}
    for cid, label in labels.items():
        actual = predictions.get(cid)
        same_type = actual is not None and actual["document_type"] == label["document_type"]
        target = label["fields"]
        fields = actual.get("fields", {}) if same_type else {}
        values = []
        for name, expected in target.items():
            predicted = fields.get(name)
            if predicted is None or "value" not in predicted:
                semantic = False
            else:
                _, _, semantic = compare_field(label["document_type"], name, dict(expected), dict(predicted))
            key = (cid, name)
            if key in review_map:
                r = review_map[key]
                if snapshot(r["expected"]) != snapshot(dict(expected)) or snapshot(r["predicted"]) != snapshot(dict(predicted) if predicted is not None else None):
                    raise ValueError(f"Stale review: {key}")
                if semantic is not None and semantic != r["equivalent"]:
                    raise ValueError(f"Review conflicts with deterministic contract: {key}")
                semantic = r["equivalent"]
                used.add(key)
            if semantic is None:
                pending.append({"case_id": cid, "document_type": label["document_type"], "field": name,
                                "expected": snapshot(dict(expected)), "predicted": snapshot(dict(predicted)),
                                "equivalent": None, "reason": ""})
            values.append(semantic)
            field_counts[semantic] += 1
        correctness[cid] = (False if not same_type or target.keys() != fields.keys() or False in values
                            else None if None in values else True)
    if set(review_map) != used:
        raise ValueError("Review file contains fields outside this evaluation")
    count = lambda value: sum(v is value for v in correctness.values())
    n = len(labels)
    total_fields = sum(field_counts.values())
    known_correct, unknown = count(True), count(None)
    lower = {cid: v is True for cid, v in correctness.items()}
    upper = {cid: v is not False for cid, v in correctness.items()}
    return {
        "complete": not pending, "document_correctness": correctness, "documents_correct": known_correct, "documents_incorrect": count(False),
        "documents_unresolved": unknown,
        "document_accuracy": _ratio(known_correct, n) if not unknown else None,
        "document_accuracy_bounds": [_ratio(known_correct, n), _ratio(known_correct + unknown, n)],
        "fields_correct": field_counts[True], "fields_incorrect": field_counts[False], "fields_unresolved": field_counts[None],
        "field_accuracy": _ratio(field_counts[True], total_fields) if not field_counts[None] else None,
        "field_accuracy_bounds": [_ratio(field_counts[True], total_fields), _ratio(field_counts[True] + field_counts[None], total_fields)],
        "acceptance": _acceptance_metrics(labels, predictions, lower).model_dump(mode="json") if not unknown else None,
        "correct_outcomes_bounds": [_acceptance_metrics(labels, predictions, lower).correct_outcomes,
                                     _acceptance_metrics(labels, predictions, upper).correct_outcomes],
        "manual_review_required": pending,
    }


def _acceptance_metrics(
    labels: Mapping[str, JsonRow],
    predictions: Mapping[str, JsonRow], correctness: Mapping[str, bool],
) -> AcceptanceMetrics:
    counts = {"passed": [0, 0], "needs_review": [0, 0]}
    unknown = 0
    expected_review = {case_id for case_id, label in labels.items()
                       if isinstance(label.get("validation"), Mapping)
                       and label["validation"].get("status") == "needs_review"}
    correct_auto_outcomes = correct_reviews = unexpected_reviews = 0
    for case_id, prediction in predictions.items():
        validation = prediction.get("validation")
        status = validation.get("status") if isinstance(validation, Mapping) else None
        if status not in ("passed", "needs_review"):
            unknown += 1
            continue
        counts[status][0 if correctness[case_id] else 1] += 1
        if status == "needs_review":
            correct_reviews += (case_id in expected_review
                                and prediction["document_type"] == labels[case_id]["document_type"])
            unexpected_reviews += case_id not in expected_review
        elif case_id not in expected_review:
            correct_auto_outcomes += correctness[case_id]
    accepted_correct, accepted_incorrect = counts["passed"]
    review_correct, review_incorrect = counts["needs_review"]
    accepted = accepted_correct + accepted_incorrect
    review = review_correct + review_incorrect
    return AcceptanceMetrics(
        accepted_cases=accepted, needs_review_cases=review, unknown_validation_cases=unknown,
        accepted_correct=accepted_correct, accepted_incorrect=accepted_incorrect,
        needs_review_correct=review_correct, needs_review_incorrect=review_incorrect,
        automatic_acceptance_rate=_ratio(accepted, len(correctness)),
        needs_review_rate=_ratio(review, len(correctness)),
        accepted_error_rate=_ratio(accepted_incorrect, accepted),
        correct_automatic_acceptance_rate=_ratio(accepted_correct, len(correctness)),
        correct_outcomes=correct_auto_outcomes + correct_reviews,
        expected_review_cases=len(expected_review),
        correct_review_cases=correct_reviews,
        unexpected_review_cases=unexpected_reviews,
    )


def _for_document_type(
    fields: Mapping[FieldKey, JsonRow],
    document_type: DocumentType,
) -> dict[FieldKey, JsonRow]:
    return {
        key: field
        for key, field in fields.items()
        if key[1] == document_type
    }


def _field_metrics(
    labels: Mapping[FieldKey, JsonRow],
    predictions: Mapping[FieldKey, JsonRow],
    predicted_types: Mapping[str, str],
) -> FieldMetrics:
    status_confusion = {status: dict.fromkeys(STATUS_OUTCOMES, 0) for status in FIELD_STATUSES}
    correct_statuses = correct_status_values = normalized_correct_status_values = 0
    for key, expected in labels.items():
        case_id, document_type, name = key
        actual = predictions.get(key)
        if case_id not in predicted_types:
            outcome = "no_prediction"
        elif predicted_types[case_id] != document_type:
            outcome = "wrong_document_type"
        elif actual is None:
            outcome = "absent_field"
        else:
            outcome = actual["status"]
        status_confusion[expected["status"]][outcome] += 1
        correct_statuses += int(outcome == expected["status"])
        correct_status_values += int(field_matches(document_type, name, expected, actual))
        normalized_correct_status_values += int(field_matches(document_type, name, expected, actual, allow_aliases=True))

    label_keys = {key for key, field in labels.items() if field["status"] == "fillable"}
    prediction_keys = {key for key, field in predictions.items() if field["status"] == "fillable"}
    true_positive_keys = label_keys & prediction_keys

    true_positives = len(true_positive_keys)
    false_positives = len(prediction_keys - label_keys)
    false_negatives = len(label_keys - prediction_keys)

    correct_values = sum(
        field_matches(key[1], key[2], labels[key], predictions[key])
        for key in true_positive_keys
    )
    correct_evidence = sum(
        _evidence(predictions[key]) == _evidence(labels[key])
        for key in true_positive_keys
    )
    alias_aware_correct_values = sum(
        field_matches(key[1], key[2], labels[key], predictions[key], allow_aliases=True)
        for key in true_positive_keys
    )

    predicted_positive_count = true_positives + false_positives
    actual_positive_count = true_positives + false_negatives

    return FieldMetrics(
        expected_fields=len(labels),
        correct_statuses=correct_statuses,
        correct_status_values=correct_status_values,
        status_accuracy=_ratio(correct_statuses, len(labels)),
        field_accuracy=_ratio(correct_status_values, len(labels)),
        status_confusion=status_confusion,
        normalized_correct_status_values=normalized_correct_status_values,
        normalized_field_accuracy=_ratio(normalized_correct_status_values, len(labels)),
        normalized_value_accuracy=_ratio(alias_aware_correct_values, true_positives),
        normalized_value_recall=_ratio(alias_aware_correct_values, actual_positive_count),
        expected_values=actual_positive_count,
        predicted_values=predicted_positive_count,
        correct_values=correct_values,
        alias_aware_correct_values=alias_aware_correct_values,
        value_precision=_ratio(correct_values, predicted_positive_count),
        value_recall=_ratio(correct_values, actual_positive_count),
        alias_aware_value_recall=_ratio(alias_aware_correct_values, actual_positive_count),
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        precision=_ratio(true_positives, predicted_positive_count),
        recall=_ratio(true_positives, actual_positive_count),
        value_accuracy=(
            correct_values / true_positives if true_positives else None
        ),
        alias_aware_value_accuracy=(
            alias_aware_correct_values / true_positives if true_positives else None
        ),
        evidence_id_exact_match=(
            correct_evidence / true_positives if true_positives else None
        ),
        overfill_rate=_ratio(false_positives, predicted_positive_count),
    )


def _evidence(field: JsonRow) -> set[str]:
    evidence = field.get("evidence", [])
    if not isinstance(evidence, list) or not all(
        isinstance(message_id, str) for message_id in evidence
    ):
        raise ValueError("evidence должен быть списком строк")
    return set(evidence)


def _divide(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None
