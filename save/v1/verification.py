"""Architecture B: общая смысловая проверка статуса, значения и полноты."""

import logging
from dataclasses import dataclass
from typing import Literal, NamedTuple

from pydantic import BaseModel, JsonValue, RootModel

from src.cases.document_type import DocumentMessage
from src.client import DecisionModelClient
from src.extraction import (
    ExtractionProposal, PreparedFields, SupportedDocumentType, get_template, requisite_format_context,
    requisite_source_candidates, unaccounted_user_numbers,
)
from src.field_rules import (
    VERIFICATION_COMMON_RULE, VERIFICATION_STATUS_RULE, VERIFICATION_FIELD_RULES,
    VERIFICATION_INVOICE_RULES, VERIFICATION_ITEM_ATTRIBUTE_RULES,
)
from src.schemas.document_schemas import FIELDS_BY_TYPE, field_root
from src.schemas.schemas import Probability


logger = logging.getLogger(__name__)


class VerificationError(RuntimeError):
    """Ответ верификатора не содержит ожидаемый набор проверок."""


def parse_check_key(key: str) -> tuple[str, str]:
    """Имя вопроса к Jev «путь::проверка» → (путь, проверка): items[0].quantity::value_wrong."""
    path, check = key.split("::", 1)
    return path, check


@dataclass(frozen=True)
class Remark:
    """Сработавшая проверка Jev: какое поле, какая проверка, оценка и текст вопроса."""

    path: str
    check: str
    score: float
    verifier: str
    question: str

    def __str__(self) -> str:
        # Этот текст уходит LLM в feedback ремонта и в ValidationIssue.message.
        return (f"{self.path}::{self.check}: {self.verifier} обнаружил возможную ошибку "
                f"({self.score:.2f}). {self.question}")


class NoulQuestion(BaseModel):
    type: Literal["noul"] = "noul"
    instructions: dict[str, JsonValue]
    criteria: dict[Literal["true", "false"], str]


class NoulAnswer(BaseModel):
    noul: Probability


class VerificationResponse(BaseModel):
    answers: dict[str, NoulAnswer]


class VerificationState(BaseModel):
    messages: list[DocumentMessage]
    document_type: SupportedDocumentType
    rules: str


class VerificationQuestions(RootModel[dict[str, NoulQuestion]]):
    pass


# Сохранены формат API, пути полей и существующие имена status_wrong,
# value_wrong и missing_supported. Специализированных вопросов больше нет.
_COMMON_RULES = VERIFICATION_COMMON_RULE
_RULES = _COMMON_RULES


class _Check(NamedTuple):
    question: str
    criteria: dict[str, str]

    def at(self, path: str) -> '_Check':
        return _Check(self.question.format(path=f"`{path}`"), self.criteria)


_STATUS_CHECK = _Check(
    "Is the current status of {path} wrong under the supplied rules and the current dialogue? "
    "Judge only which status is required, not the correctness of a non-null value.",
    {
        "true": "The field requires a different status: fillable, missing, invalid or ambiguous.",
        "false": "The candidate status is justified, even if a separate value error exists.",
    },
)

_VALUE_WRONG = _Check(
    "Is the proposed value of {path} incorrect for the user's current request under the field rules? "
    "Compare the actual candidate to the supported current value, including ownership, "
    "later corrections, unresolved alternatives, allowed normalization and calculations. "
    "If no definite value is supported, a definite candidate is wrong. "
    "Do not flag only a different citation when the status and value are correct.",
    {
        "true": "The candidate value is wrong, unsupported, incomplete, obsolete, wrongly attributed "
                "or unjustifiably definite, or its calculation does not represent the required value.",
        "false": "The candidate matches the current supported value under the field rules, including "
                 "permitted normalization, aliases and valid semantic calculation.",
    },
)

_MISSING_SUPPORTED = _Check(
    "Does the current dialogue support a usable, unambiguous value for {path} that the null candidate omits? "
    "Use the field rules, current selection, ownership, corrections and justified calculations. "
    "A mentioned number or name alone does not establish support. "
    "Do not infer missing data or guess unresolved, provisional, withdrawn or malformed values.",
    {
        "true": "An unambiguous current usable value required by the contract was omitted.",
        "false": "No unambiguous usable value is omitted; null is justified for this question.",
    },
)

_ITEMS_VALUE_WRONG = _Check(
    "Is the list {path} wrong in its composition? Compare candidate lines to all currently "
    "selected billed lines: check omissions, extra or withdrawn lines and unjustified duplicates. "
    "Match line identities, not order. Do not judge individual descriptions, quantities, units "
    "or prices; their correctness is assessed separately.",
    {
        "true": "At least one active billed line is absent, or an extra, withdrawn or duplicated line is present.",
        "false": "The list contains exactly the active billed lines; no line is omitted or added. "
                 "An isolated error in an attribute does not count in this question.",
    },
)

_ITEM_VALUE_WRONG = _Check(
    "Is the proposed attribute value of {path} incorrect for this single billed line? "
    "Match the line to the current user request and compare this attribute to its supported value. "
    "Apply the supplied rules, later corrections and any calculation. "
    "Do not judge other attributes, other lines or the overall list status.",
    {
        "true": "This attribute differs from its supported current value, is unsupported, "
                "or is definite although the rules require null.",
        "false": "This attribute is supported and correct under the rules. Other attributes or "
                 "lines do not affect this verdict.",
    },
)

_ITEM_ATTRIBUTE_MISSING = _Check(
    "Does the current dialogue support an unambiguous value for the null attribute {path} "
    "of this specific billed line? Check the attribute's role, current values and possible calculation. "
    "If the value is not uniquely supported, null is correct. The list's fillable status "
    "does not require every attribute to be known.",
    {
        "true": "A supported usable value for this attribute of this line was omitted.",
        "false": "No unambiguous usable value for this attribute is omitted; null is justified.",
    },
)

_ATTRIBUTE_MEANINGS = {
    "description": "Наименование этой позиции счёта",
    "quantity": "Количество товара/услуги в этой позиции счёта",
    "unit": "Единица измерения количества этой позиции счёта",
    "unit_price_rub": "Цена за одну единицу этой позиции счёта в рублях, не сумма строки",
}


def _field_checks(name: str, field: dict, invoice: bool) -> dict[str, _Check]:
    """Два общих вопроса на поле: статус и значение (или пропуск)."""
    checks = {"status_wrong": _STATUS_CHECK}
    if field["status"] == "fillable":
        checks["value_wrong"] = _ITEMS_VALUE_WRONG if name == "items" else _VALUE_WRONG
    else:
        checks["missing_supported"] = _MISSING_SUPPORTED
    return checks


def _item_attribute_checks(attribute: str, value: object) -> dict[str, _Check]:
    if value is None:
        return {"missing_supported": _ITEM_ATTRIBUTE_MISSING}
    return {"value_wrong": _ITEM_VALUE_WRONG}


def _build_verification_checks(
    prepared: dict, proposal: ExtractionProposal | None, *, invoice: bool,
) -> dict[str, _Check]:
    """Формулы проверяются общим value_wrong, а не отдельными вопросами."""
    checks = {}
    for name, field in prepared.items():
        for check, spec in _field_checks(name, field, invoice).items():
            checks[f"{name}::{check}"] = spec.at(name)
        if name == "items" and field["status"] == "fillable":
            for index, item in enumerate(field["value"]):
                for attribute in _ATTRIBUTE_MEANINGS:
                    path = f"items[{index}].{attribute}"
                    for check, spec in _item_attribute_checks(attribute, item[attribute]).items():
                        checks[f"{path}::{check}"] = spec.at(path)
    return checks


def _gets_number_hints(path: str, check: str) -> bool:
    return check in ("status_wrong", "value_wrong", "missing_supported") and (
        path in ("amount_rub", "items") or path.endswith((".quantity", ".unit_price_rub"))
    )


def _claim(
    path: str, check: str, meaning: str, current: dict, raw: dict | None,
    format_check: dict | None, source_candidates: list[dict] | None,
) -> dict:
    claim = {
        "path": path, "meaning": meaning,
        "status": current["status"], "value": current["value"],
        "evidence": raw["evidence"] if raw is not None else [
            {"message_id": mid} for mid in current["evidence"]
        ],
        "calculation": raw["calculation"] if raw is not None else None,
        "derivation": current["derivation"],
    }
    if format_check is not None:
        claim["format_check"] = format_check
    if source_candidates is not None and check in ("status_wrong", "missing_supported"):
        claim["valid_source_candidates"] = source_candidates

    if path.startswith("items["):
        index = int(path.split("[", 1)[1].split("]", 1)[0])
        attribute = path.rsplit(".", 1)[1]
        claim["meaning"] = _ATTRIBUTE_MEANINGS[attribute]
        claim["parent_status"] = claim.pop("status")
        claim["item"] = current["value"][index]
        claim["value"] = claim["item"][attribute]
        claim["item_index"] = index
        if attribute == "description":
            claim["extracted_items"] = current["value"]
        calculation_name = {"quantity": "quantity_calculation",
                            "unit_price_rub": "unit_price_calculation"}.get(attribute)
        # Как и в исходной архитектуре, raw и prepared должны сохранять порядок строк.
        claim["calculation"] = raw["value"][index].get(calculation_name) if (
            raw is not None and calculation_name
        ) else None
        claim.pop("derivation")
    elif path == "items" and raw is not None and isinstance(raw["value"], list):
        claim["item_calculations"] = [
            {name: item.get(name) for name in ("quantity_calculation", "unit_price_calculation")}
            for item in raw["value"]
        ]
    return claim


def _question_rules(path: str, check: str, invoice: bool, status: str, format_check: dict | None) -> list[str]:
    name = field_root(path)
    if path.startswith("items["):
        return list(VERIFICATION_ITEM_ATTRIBUTE_RULES[path.rsplit(".", 1)[1]])
    rules = list(VERIFICATION_FIELD_RULES.get(name, ()))
    if invoice:
        rules.extend(VERIFICATION_INVOICE_RULES.get(name, ()))
        if name.startswith("recipient_"):
            rules.append("For this invoice the recipient is the buyer/customer being billed, not the seller.")
    if check == "status_wrong":
        rules.append(VERIFICATION_STATUS_RULE)
    return rules


def build_verification_questions(
    fields: PreparedFields, *, proposal: ExtractionProposal | None = None,
    document_type: SupportedDocumentType | None = None,
    messages: list[DocumentMessage] | None = None,
) -> VerificationQuestions:
    """Сохраняет контекст и подсказки Python, но не отфильтровывает смысловые вопросы."""
    document_type = document_type or next(
        kind for kind, model in FIELDS_BY_TYPE.items() if isinstance(fields, model)
    )
    invoice = document_type == "invoice_draft"
    meanings = get_template(document_type)["fields"]
    prepared = fields.model_dump(mode="json")
    candidates = {
        name: requisite_source_candidates(name, messages)
        for name, field in prepared.items()
        if messages is not None and field["status"] != "fillable"
    }
    hints = unaccounted_user_numbers(proposal, fields, messages) if (
        proposal is not None and messages is not None
    ) else []
    raw_fields = {
        name: proposal.fields[name].model_dump(mode="json") for name in prepared
    } if proposal is not None else {}

    questions = {}
    for key, spec in _build_verification_checks(prepared, proposal, invoice=invoice).items():
        path, check = parse_check_key(key)
        name = field_root(path)
        current = prepared[name]
        raw = raw_fields.get(name)
        format_check = requisite_format_context(name, raw["value"] if raw is not None else None)
        claim = _claim(path, check, meanings[name], current, raw, format_check, candidates.get(name))
        if hints and _gets_number_hints(path, check):
            claim["unaccounted_user_numbers"] = hints
        rules = _question_rules(path, check, invoice, current["status"], format_check)
        questions[key] = NoulQuestion(
            instructions={"question": spec.question, "field": claim, "rules": rules},
            criteria=spec.criteria,
        )
    return VerificationQuestions(questions)


async def verify_fields(
    messages: list[DocumentMessage],
    document_type: SupportedDocumentType,
    proposal: ExtractionProposal,
    fields: PreparedFields,
    client: DecisionModelClient,
    wrong_threshold: float = 0.8,
) -> list[Remark]:
    """Задаёт Jev вопросы по полям и возвращает проверки с оценкой не ниже порога."""
    if not 0 < wrong_threshold < 1:
        raise ValueError("Порог проверки должен находиться между 0 и 1")

    questions = build_verification_questions(fields, proposal=proposal, document_type=document_type, messages=messages)
    response = await client.ainvoke(
        state=VerificationState(
            messages=messages,
            document_type=document_type,
            rules=_RULES if document_type == "invoice_draft" else _COMMON_RULES,
        ),
        questions=questions,
        response_model=VerificationResponse,
    )

    verifier = getattr(client, "name", "Decision model")
    if set(response.answers) != set(questions.root):
        raise VerificationError(f"{verifier} вернул неполный или неожиданный набор проверок")

    logger.debug("%s: оценки ошибок, порог=%.2f:%s", verifier, wrong_threshold,
                 "".join(f"\n  {key}: {answer.noul:.3f}" for key, answer in response.answers.items()))

    return [
        Remark(*parse_check_key(key), score=answer.noul, verifier=verifier,
               question=questions.root[key].instructions["question"])
        for key, answer in response.answers.items()
        if answer.noul >= wrong_threshold
    ]
