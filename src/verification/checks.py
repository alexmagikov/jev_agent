"""Смысловая проверка."""

import logging
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, NamedTuple

from pydantic import BaseModel, JsonValue, RootModel

from src.cases.document_type import DocumentMessage
from src.providers.jev import DecisionModelClient
from src.extraction.fields import (
    ExtractionProposal, PreparedFields, SupportedDocumentType, get_template, requisite_format_context,
    requisite_source_candidates, literal_requisite_facts, unaccounted_user_numbers,
)
from src.extraction.rules import (
    VERIFICATION_COMMON_RULE, VERIFICATION_STATUS_RULE, VERIFICATION_FIELD_RULES,
    VERIFICATION_INVOICE_RULES, VERIFICATION_ITEM_ATTRIBUTE_RULES,
    LEGACY_RECIPIENT_NAME_RULE, LEGACY_INVOICE_SUBJECT_RULE, TRANSFER_AMOUNT_RULE,
    VERIFICATION_TRANSFER_RULE, VERIFICATION_TRANSFER_STATUS_RULE,
)
from src.schemas.document_schemas import FIELDS_BY_TYPE, field_root
from src.schemas.schemas import Probability
from src.verification.scores import error_probability


logger = logging.getLogger(__name__)

VerifierArchitecture = Literal["c-split-original", "c-split", "c-split-calc", "c-split-refined", "c-split-value-refined", "c-split-status-refined", "c-split-negative", "c-split-numeric-focus"]
VERIFIER_ARCHITECTURES = ("c-split-original", "c-split", "c-split-calc", "c-split-refined", "c-split-value-refined", "c-split-status-refined", "c-split-numeric-focus")
# Keep legacy CLI choices unchanged: their loggers assume correctness polarity.
FIRST_VERDICT_ARCHITECTURES = (*VERIFIER_ARCHITECTURES, "c-split-negative")
VERIFIER_VARIANT: VerifierArchitecture = "c-split"

NUMERIC_FOCUS_RULE = (
    "Identify current applicable numerical inputs and their semantic roles. "
    "Check that the calculation includes all required components and excludes unrelated ones. "
    "Verify the applicability and scope of taxes, discounts and payment conditions. "
    "Detect contradictions between directly stated amounts and derived totals. "
    "Distinguish missing information from ambiguity. "
    "Trust Python’s arithmetic, but independently verify the semantic correctness of operands, operations and their scope. "
    "Do not invent numerical relationships."
)

def verifier_noul_semantics(architecture: VerifierArchitecture) -> Literal["correctness", "error"]:
    """Вернуть полярность Noul: для negative оценивается ошибка, для остальных — корректность."""
    if architecture not in FIRST_VERDICT_ARCHITECTURES:
        raise ValueError(f"Unknown verifier architecture: {architecture}")
    return "error" if architecture == "c-split-negative" else "correctness"


def negative_state_rules(rules: str) -> str:
    """Заменить инструкцию полярности, проверив единственность исходной формулировки."""
    old = ("A high probability means the candidate is correct for instructions.question. "
           "Answer true when the candidate satisfies this question and false otherwise. ")
    if rules.count(old) != 1:
        raise ValueError("Unexpected shared polarity instruction")
    return rules.replace(old, "A high probability means the candidate is incorrect for instructions.question. "
                         "Answer true when the candidate has the error described in this question and false otherwise. ")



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
    # Architecture C: probability of a TRUE (correctness) answer.
    noul: Probability

    @property
    def error_probability(self) -> float:
        """Convert the raw positive answer to the original error-score convention."""
        return error_probability(float(self.noul))


class VerificationResponse(BaseModel):
    answers: dict[str, NoulAnswer]


class VerificationState(BaseModel):
    messages: list[DocumentMessage]
    document_type: SupportedDocumentType
    rules: str


class VerificationQuestions(RootModel[dict[str, NoulQuestion]]):
    pass


# Сохранены формат API, пути полей и существующие имена status_wrong,
# value_wrong и missing_supported. Имена — идентификаторы ошибок,
# а noul теперь оценивает правильность. Remark.score остаётся оценкой ошибки.
_COMMON_RULES = VERIFICATION_COMMON_RULE
_RULES = _COMMON_RULES


class _Check(NamedTuple):
    question: str
    criteria: dict[str, str]

    def at(self, path: str) -> '_Check':
        return _Check(self.question.format(path=f"`{path}`"), self.criteria)


# All questions are positive propositions: true = correct, false = error.
# Keep question keys, polarity and candidate coverage from Architecture C.
_STATUS_CHECK = _Check(
    "Is the current status of {path} correct under the supplied rules and the current dialogue? "
    "Judge only which status is required, not the correctness of a non-null value.",
    {
        "true": "The candidate status is justified, even if a separate value error exists.",
        "false": "The field requires a different status: fillable, missing, invalid or ambiguous.",
    },
)

_VALUE_WRONG = _Check(
    "Is the proposed value of {path} correct for the user's current request under the field rules? "
    "Compare the actual candidate to the supported current value, including ownership, "
    "later corrections, unresolved alternatives, allowed normalization and semantic calculation plans. "
    "For calculations, Python evaluates arithmetic; judge operand selection, operation and scope only. "
    "A definite candidate is correct only when a definite value is supported. "
    "A different citation alone does not affect correctness when the status and value are correct.",
    {
        "true": "The candidate matches the current supported value under the field rules, including "
                "permitted normalization, aliases and valid semantic calculation.",
        "false": "The candidate value is wrong, unsupported, incomplete, obsolete, wrongly attributed "
                 "or unjustifiably definite, or its calculation does not represent the required value.",
    },
)

_MISSING_SUPPORTED = _Check(
    "Is the null candidate for {path} justified by the current dialogue? "
    "Use the field rules, current selection, ownership, corrections and justified calculations. "
    "Null is correct when no usable, unambiguous current value is supported. "
    "A mentioned number or name alone does not establish support. "
    "Do not infer missing data or guess unresolved, provisional, withdrawn or malformed values. "
    "For an invalid/null requisite, do not treat a malformed number as usable. "
    "Only a distinct current applicable format-valid alternative can make this null unjustified.",
    {
        "true": "No unambiguous usable value is omitted; null is justified for this question.",
        "false": "An unambiguous current usable value required by the contract was omitted.",
    },
)

# These still use status_wrong/value_wrong/missing_supported keys, with positive
# polarity. Keep a semantic status check even when a numeric fill is impossible.
_LITERAL_STATUS_NO_VALID = _Check(
    "Python found no complete format-valid literal for {path}. "
    "Do not consider fillable or require a number. Is the candidate nonfillable status "
    "semantically justified by the current buyer's dialogue? "
    "Decide only whether current applicable unusable data was supplied (invalid), "
    "no applicable data was supplied (missing), or applicable data have unresolved meaning/alternatives (ambiguous).",
    {
        "true": "The nonfillable status reflects the current buyer's data. In particular, invalid/null is correct "
                "when a current buyer requisite is explicitly supplied but malformed, with no usable alternative.",
        "false": "The current nonfillable status is semantically wrong: for example invalid data refer to another party, "
                 "a superseded source or an unresolved choice; or missing omits a current explicitly malformed requisite. "
                 "Never false merely because the source fails the format or because a value is null.",
    },
)

_LITERAL_STATUS_WITH_VALID = _Check(
    "Given Python's format-valid candidates for {path}, is the current status semantically correct? "
    "Determine which candidates or malformed sources actually belong to the current buyer, are current "
    "and are selected. Do not assess the digits or format again.",
    {
        "true": "Status reflects the applicable current source: fillable for a definite usable value, "
                "invalid for a definite malformed source with no applicable valid alternative, missing when absent, "
                "ambiguous for unresolved applicable alternatives.",
        "false": "Status is inconsistent with the applicable current buyer sources, their selection or ambiguity.",
    },
)

_LITERAL_VALUE = _Check(
    "Is the Python-format-validated value of {path} the currently selected requisite of the buyer? "
    "Check semantic ownership, selection, corrections, confirmation and unresolved alternatives only. "
    "Do not re-check digit count, formatting, exact copying or arithmetic.",
    {
        "true": "The value is the current definite buyer requisite.",
        "false": "The value belongs to another role, is obsolete, is not selected, or is not definite under the dialogue.",
    },
)

_LITERAL_MISSING = _Check(
    "Is leaving {path} null justified? Consider only Python's format-valid candidates "
    "and determine whether any one is unambiguously applicable and current for the buyer. "
    "Do not invent, reconstruct, pad or trim a malformed number.",
    {
        "true": "No format-valid candidate is unambiguously current and applicable to the buyer.",
        "false": "A format-valid candidate in the supplied inventory is unambiguously the current buyer requisite and was omitted.",
    },
)

_ITEMS_VALUE_WRONG = _Check(
    "Is the list {path} correct in its composition? Compare candidate lines to all currently "
    "selected billed lines: check omissions, extra or withdrawn lines and unjustified duplicates. "
    "Match line identities, not order. Do not judge individual descriptions, quantities, units "
    "or prices; their correctness is assessed separately.",
    {
        "true": "The list contains exactly the active billed lines; no line is omitted or added. "
                "An isolated error in an attribute does not count in this question.",
        "false": "At least one active billed line is absent, or an extra, withdrawn or duplicated line is present.",
    },
)

_ITEM_VALUE_WRONG = _Check(
    "Is the proposed attribute value of {path} correct for this single billed line? "
    "Match the line to the current user request and compare this attribute to its supported value. "
    "Apply the supplied rules, later corrections and semantic correctness of any calculation plan. "
    "Do not repeat Python arithmetic or format checks. "
    "Do not judge other attributes, other lines or the overall list status.",
    {
        "true": "This attribute is supported and correct under the rules. Other attributes or "
                "lines do not affect this verdict.",
        "false": "This attribute differs from its supported current value, is unsupported, "
                 "or is definite although the rules require null.",
    },
)

_ITEM_ATTRIBUTE_MISSING = _Check(
    "Is the null attribute {path} justified for this specific billed line under the current dialogue? "
    "Check the attribute's role, current values and possible calculation. "
    "For a price, establish per-unit versus whole-line scope before requiring a value. "
    "If the value is not uniquely supported, null is correct. The list's fillable status "
    "does not require every attribute to be known.",
    {
        "true": "No unambiguous usable value for this attribute is omitted; null is justified.",
        "false": "A supported usable value for this attribute of this line was omitted.",
    },
)

# Invert only the proposition and response labels, including literal checks.
# Retain the remaining guidance, field contract and scope verbatim.
_NEGATIVE_QUESTION_PAIRS = (
    ("Is the current status of {path} correct under the supplied rules and the current dialogue?",
     "Is the current status of {path} incorrect under the supplied rules and the current dialogue?"),
    ("Is the proposed value of {path} correct for the user's current request under the field rules?",
     "Is the proposed value of {path} incorrect for the user's current request under the field rules?"),
    ("Is the null candidate for {path} justified by the current dialogue?",
     "Is the null candidate for {path} unjustified by the current dialogue?"),
    ("Is the candidate nonfillable status semantically justified by the current buyer's dialogue?",
     "Is the candidate nonfillable status semantically unjustified by the current buyer's dialogue?"),
    ("Given Python's format-valid candidates for {path}, is the current status semantically correct?",
     "Given Python's format-valid candidates for {path}, is the current status semantically incorrect?"),
    ("Is the Python-format-validated value of {path} the currently selected requisite of the buyer?",
     "Is the Python-format-validated value of {path} not the currently selected requisite of the buyer?"),
    ("Is leaving {path} null justified?", "Is leaving {path} null unjustified?"),
    ("Is the list {path} correct in its composition?", "Is the list {path} incorrect in its composition?"),
    ("Is the proposed attribute value of {path} correct for this single billed line?",
     "Is the proposed attribute value of {path} incorrect for this single billed line?"),
    ("Is the null attribute {path} justified for this specific billed line under the current dialogue?",
     "Is the null attribute {path} unjustified for this specific billed line under the current dialogue?"),
)


def _negative_check(spec: _Check, path: str) -> _Check:
    matches = [(a.format(path=f"`{path}`"), b.format(path=f"`{path}`"))
               for a, b in _NEGATIVE_QUESTION_PAIRS
               if a.format(path=f"`{path}`") in spec.question]
    if len(matches) != 1:
        raise ValueError(f"Unexpected positive question for polarity inversion: {path}")
    old, new = matches[0]
    return _Check(spec.question.replace(old, new, 1), {
        "true": spec.criteria["false"].replace("Never false merely", "Never true merely"),
        "false": spec.criteria["true"],
    })


# C-split-refined: text-only ablation. The original C-split templates above,
# literal requisite checks, question keys, contexts and positive polarity stay intact.
# No case-specific examples or gold information are used here.
_REFINED_STATUS_CHECK = _Check(
    "Does the candidate status of {path} match the information available for this field "
    "in the user's current request? Determine the required status from the dialogue and "
    "field rules first, then compare it with the candidate status. Distinguish no applicable "
    "information (missing), applicable but unusable data (invalid), unresolved applicable "
    "information (ambiguous), and a definite usable value, directly supported or derivable "
    "(fillable). Apply the field-specific rules to decide between these statuses. "
    "Judge status only, not a separate value error or readiness to issue the document.",
    {
        "true": "The candidate status is the status required by the current applicable data "
                "and field rules, even if a separate value error exists.",
        "false": "The current applicable data and field rules require a different status.",
    },
)

_REFINED_VALUE_WRONG = _Check(
    "Does the candidate value of {path} match the value required by the user's current request? "
    "Determine the supported value from the dialogue and field rules before comparing the candidate. "
    "Respect ownership, current selection, corrections, withdrawals and unresolved alternatives. "
    "For a calculated value, check the operand roles, operations, applicable scope and completeness: "
    "every required component and adjustment must be included, and only applicable ones. "
    "Python has evaluated the arithmetic; judge the meaning of the calculation. "
    "For a directly stated value, apply the field rules to any conflicting applicable data as well. "
    "A definite value requires definite support. Accept permitted normalization and aliases; "
    "a different citation alone is not a value error.",
    {
        "true": "The candidate agrees with the current supported value, including any permitted "
                "normalization, aliases and semantically complete applicable calculation.",
        "false": "The candidate differs from the supported value, lacks definite support, or "
                 "uses a calculation whose operands, operations, scope or completeness do not "
                 "represent the requested value.",
    },
)

_REFINED_MISSING_SUPPORTED = _Check(
    "Is leaving {path} null correct under the current request and field rules? Determine whether "
    "a definite usable value is supported by the dialogue, directly or through an unambiguous "
    "permitted calculation. Respect ownership, selection, corrections and withdrawals. A mentioned "
    "number or name alone is not support. Null is correct when no such value is available; "
    "do not guess unresolved, provisional, withdrawn or malformed values. For an invalid/null "
    "requisite, only a distinct current applicable format-valid alternative can justify filling it.",
    {
        "true": "No unambiguous usable current value required by the field rules is omitted.",
        "false": "An unambiguous usable current value required by the field rules is available "
                 "but omitted, including a value supported by a permitted calculation.",
    },
)

_REFINED_ITEMS_VALUE_WRONG = _Check(
    "Does the candidate list {path} contain exactly the active billed lines in the user's current "
    "request? Identify the selected goods and services from the dialogue and field rules before "
    "matching the candidate line identities. Check missing lines, extra or withdrawn lines and "
    "unjustified duplicates. Ignore order and isolated errors in descriptions, quantities, units "
    "or prices; those attributes are checked separately.",
    {
        "true": "The candidate contains all and only the active billed lines with no unjustified "
                "duplicates. An isolated attribute error does not count here.",
        "false": "An active billed line is omitted, or an extra, withdrawn or unjustifiably "
                 "duplicated line is present.",
    },
)

_REFINED_ITEM_VALUE_WRONG = _Check(
    "Does the candidate attribute value of {path} match the supported attribute of this specific "
    "billed line? Identify the line in the current request, determine the attribute under its field "
    "rules and later corrections, then compare the candidate. For a calculated attribute, judge "
    "whether the inputs, operation, scope and completeness represent this attribute, not another "
    "line or attribute. Accept permitted normalization. Do not repeat Python arithmetic or format "
    "checks. Judge only this attribute, not other attributes, other lines or the list status.",
    {
        "true": "This attribute agrees with its supported current value under the rules. Other "
                "attributes or lines do not affect the verdict.",
        "false": "This attribute differs from its supported current value, lacks definite support, "
                 "or uses a semantically incorrect calculation for this attribute.",
    },
)

_REFINED_ITEM_ATTRIBUTE_MISSING = _Check(
    "Is leaving the attribute {path} null justified for this specific billed line? Determine whether "
    "its current value is directly supported or unambiguously derivable under the supplied rules. "
    "For a price, distinguish a per-unit price from a whole-line fee; a permitted same-line "
    "calculation can support a unit price. Do not infer quantity from the number of named lines "
    "or allocate unrelated totals. If no definite usable value is supported, null is correct. "
    "A fillable list does not require every attribute to be known. Judge this attribute only.",
    {
        "true": "No unambiguous usable value for this attribute of this line is omitted.",
        "false": "A supported usable value for this attribute of this line is available, directly "
                 "or by a permitted calculation, but omitted.",
    },
)


def _refined_check(path: str, check: str) -> _Check:
    """Select only text templates; preserve question selection in the common builder."""
    if path.startswith("items["):
        spec = (_REFINED_ITEM_ATTRIBUTE_MISSING if check == "missing_supported"
                else _REFINED_ITEM_VALUE_WRONG)
    elif check == "status_wrong":
        spec = _REFINED_STATUS_CHECK
    elif check == "missing_supported":
        spec = _REFINED_MISSING_SUPPORTED
    elif path == "items":
        spec = _REFINED_ITEMS_VALUE_WRONG
    else:
        spec = _REFINED_VALUE_WRONG
    return spec.at(path)


_CALC_CHECKS = {
    "operands_correct": _Check(
        "Are the chosen operands for {path} the current applicable inputs in the right roles?",
        {"true": "Each operand refers to the right source and role.",
         "false": "At least one operand uses a wrong role, stale value or inapplicable source."},
    ),
    "operation_correct": _Check(
        "Does the operation for {path} implement the requested numerical relationship?",
        {"true": "The mathematical operation fits the request.",
         "false": "The operation implements a different relationship."},
    ),
    "scope_correct": _Check(
        "For adjustments present in the plan for {path}, are their bases, applicable lines and price basis correct?",
        {"true": "Present adjustments use the right scope and price basis, or the plan contains no adjustments to assess.",
         "false": "A present adjustment is applied to the wrong scope, uses the wrong price basis or is applied twice."},
    ),
    "calculation_complete": _Check(
        "Does the computation of {path} include every applicable component of the requested amount?",
        {"true": "The plan includes all applicable lines, charges and adjustments.",
         "false": "A required component is left out or an unrelated component is included."},
    ),
    "total_consistent": _Check(
        "Is the proposed {path} consistent with the billed lines and the agreed payment conditions?",
        {"true": "No supported contradiction: the amount agrees, a stated applicable condition explains the difference, or line prices are not comparable.",
         "false": "Comparable lines contradict the amount without an applicable stated explanation."},
    ),
}


def _line_total_facts(prepared: dict) -> dict | None:
    items = prepared.get("items", {}).get("value")
    if not items:
        return None
    products = []
    for item in items:
        quantity, price = item["quantity"], item["unit_price_rub"]
        products.append(None if quantity is None or price is None else Decimal(str(quantity)) * Decimal(str(price)))
    known = [number for number in products if number is not None]
    if not known:
        return None
    subtotal = sum(known) if len(known) == len(products) else None
    amount = prepared["amount_rub"]["value"]
    return {
        "candidate_lines": items,
        "quantity_times_unit_price_by_line": [None if number is None else str(number) for number in products],
        "sum_if_all_candidate_lines_priced": str(subtotal) if subtotal is not None else None,
        "candidate_total_minus_line_sum": str(Decimal(str(amount)) - subtotal)
        if subtotal is not None and amount is not None else None,
        "interpretation": "Mechanical products of candidate values. Applicability, price basis, "
                          "whole-line fees without unit prices and payment adjustments remain semantic.",
    }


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
            raw is not None and calculation_name and isinstance(raw.get("value"), list)
            and index < len(raw["value"]) and isinstance(raw["value"][index], dict)
        ) else None
        claim.pop("derivation")
    elif path == "items" and raw is not None and isinstance(raw["value"], list):
        claim["item_calculations"] = [
            {name: item.get(name) for name in ("quantity_calculation", "unit_price_calculation")}
            for item in raw["value"]
        ]
    return claim


def _question_rules(path: str, check: str, invoice: bool, architecture: VerifierArchitecture) -> list[str]:
    name = field_root(path)
    if path.startswith("items["):
        return list(VERIFICATION_ITEM_ATTRIBUTE_RULES[path.rsplit(".", 1)[1]])
    original = architecture == "c-split-original"
    rules = list(VERIFICATION_FIELD_RULES.get(name, ()))
    if original and name == "recipient_name":
        rules = [LEGACY_RECIPIENT_NAME_RULE]
    if invoice:
        rules.extend(VERIFICATION_INVOICE_RULES.get(name, ()))
        if original and name == "subject":
            rules[0] = LEGACY_INVOICE_SUBJECT_RULE
        if name.startswith("recipient_"):
            rules.append("For this invoice the recipient is the buyer/customer being billed, not the seller.")
    elif not original and name == "amount_rub":
        rules.append(TRANSFER_AMOUNT_RULE)
    if check == "status_wrong":
        rules.append(VERIFICATION_STATUS_RULE if invoice or original else VERIFICATION_TRANSFER_STATUS_RULE)
    return rules


def build_verification_questions(
    fields: PreparedFields, *, proposal: ExtractionProposal | None = None,
    document_type: SupportedDocumentType | None = None,
    messages: list[DocumentMessage] | None = None,
    architecture: VerifierArchitecture = VERIFIER_VARIANT,
) -> VerificationQuestions:
    """Filter impossible literal fills using Python facts; keep semantic status coverage."""
    document_type = document_type or next(
        kind for kind, model in FIELDS_BY_TYPE.items() if isinstance(fields, model)
    )
    if architecture not in FIRST_VERDICT_ARCHITECTURES:
        raise ValueError(f"Unknown verifier architecture: {architecture}")
    invoice = document_type == "invoice_draft"
    meanings = get_template(document_type)["fields"]
    prepared = fields.model_dump(mode="json")
    hints = unaccounted_user_numbers(proposal, fields, messages) if (
        proposal is not None and messages is not None
    ) else []
    raw_fields = {
        name: proposal.fields[name].model_dump(mode="json") for name in prepared
    } if proposal is not None else {}

    literal_facts = {
        name: facts for name in prepared
        if messages is not None and (facts := literal_requisite_facts(
            name, messages, proposal.fields.get(name) if proposal is not None else None
        )) is not None
    }
    candidates = {
        name: requisite_source_candidates(name, messages)
        for name, field in prepared.items()
        if messages is not None and field["status"] != "fillable" and name not in literal_facts
    }
    checks = _build_verification_checks(prepared, proposal, invoice=invoice)
    line_facts = None
    if architecture == "c-split-calc":
        line_facts = _line_total_facts(prepared) if invoice else None
        for key in tuple(checks):
            path, check = parse_check_key(key)
            if check != "value_wrong" or (path != "amount_rub" and not path.endswith((".quantity", ".unit_price_rub"))):
                continue
            name = field_root(path)
            claim = _claim(path, check, meanings[name], prepared[name], raw_fields.get(name), None, None)
            applicable = []
            if claim["calculation"] is not None:
                applicable.extend(("operands_correct", "operation_correct"))
                if path == "amount_rub" and len(claim["calculation"]["operands"]) > 1:
                    applicable.extend(("scope_correct", "calculation_complete"))
            if path == "amount_rub" and line_facts is not None:
                applicable.append("total_consistent")
            for kind in applicable:
                checks[f"{path}::{kind}"] = _CALC_CHECKS[kind].at(path)

    questions = {}
    for key, spec in checks.items():
        path, check = parse_check_key(key)
        name = field_root(path)
        current = prepared[name]
        raw = raw_fields.get(name)
        facts = literal_facts.get(name)
        if architecture == "c-split-refined":
            spec = _refined_check(path, check)
        elif (architecture == "c-split-value-refined" and check == "value_wrong"
              and path != "items" and not path.startswith("items[")):
            spec = _REFINED_VALUE_WRONG.at(path)
        elif architecture == "c-split-status-refined" and check == "status_wrong":
            spec = _REFINED_STATUS_CHECK.at(path)
        # Literal-specific templates deliberately override refined general text.
        if facts is not None:
            possible = facts["fillable_format_possible"]
            if check == "missing_supported" and not possible:
                # No legal literal fill exists; omission of such a value cannot
                # be a semantic error. Never remove the root status question.
                continue
            if check == "status_wrong":
                spec = (_LITERAL_STATUS_NO_VALID if not possible and current["status"] != "fillable"
                        else _LITERAL_STATUS_WITH_VALID).at(path)
            elif check == "value_wrong":
                spec = _LITERAL_VALUE.at(path)
            elif check == "missing_supported":
                spec = _LITERAL_MISSING.at(path)
        if architecture == "c-split-negative":
            spec = _negative_check(spec, path)
        format_check = requisite_format_context(name, raw["value"] if raw is not None else None)
        claim = _claim(path, check, meanings[name], current, raw, format_check,
                       None if facts is not None else candidates.get(name))
        if facts is not None:
            claim["python_requisite_facts"] = facts
        if claim.get("calculation") is not None:
            claim["calculation_scope"] = "Python evaluated the formula; judge semantic operand roles, operation and scope only."
        if hints and _gets_number_hints(path, check):
            claim["unaccounted_user_numbers"] = hints
        if path == "amount_rub" and line_facts is not None and check in (
            "scope_correct", "calculation_complete", "total_consistent",
        ):
            claim["python_line_facts"] = line_facts
        rules = _question_rules(path, check, invoice, architecture)
        if architecture == "c-split-numeric-focus" and invoice and (
            path == "amount_rub" or path.endswith((".unit_price_rub", ".quantity"))
        ):
            rules.append(NUMERIC_FOCUS_RULE)
        if facts is not None and check == "status_wrong":
            rules = [rule for rule in rules if rule != VERIFICATION_STATUS_RULE]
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
    *, architecture: VerifierArchitecture = VERIFIER_VARIANT,
) -> list[Remark]:
    """Задаёт Jev вопросы по полям и возвращает проверки с оценкой не ниже порога."""
    if not 0 < wrong_threshold < 1:
        raise ValueError("Порог проверки должен находиться между 0 и 1")

    questions = build_verification_questions(
        fields, proposal=proposal, document_type=document_type, messages=messages, architecture=architecture,
    )
    rules = (_RULES if document_type == "invoice_draft" or architecture == "c-split-original"
             else VERIFICATION_TRANSFER_RULE)
    semantics = verifier_noul_semantics(architecture)
    if semantics == "error":
        rules = negative_state_rules(rules)
    response = await client.ainvoke(
        state=VerificationState(
            messages=messages,
            document_type=document_type,
            rules=rules,
        ),
        questions=questions,
        response_model=VerificationResponse,
    )

    verifier = getattr(client, "name", "Decision model")
    if set(response.answers) != set(questions.root):
        raise VerificationError(f"{verifier} вернул неполный или неожиданный набор проверок")

    # Interpret raw P(criteria.true) exactly once, with explicit architecture polarity.
    error_scores = {key: error_probability(float(answer.noul), semantics)
                    for key, answer in response.answers.items()}
    logger.debug("%s: оценки ошибок, порог=%.2f:%s", verifier, wrong_threshold,
                 "".join(f"\n  {key}: {score:.3f}" for key, score in error_scores.items()))
    logger.debug("%s: исходные оценки (noul, %s):%s", verifier, semantics,
                 "".join(f"\n  {key}: {answer.noul:.3f}" for key, answer in response.answers.items()))

    return [
        Remark(*parse_check_key(key), score=score, verifier=verifier,
               question=("Positive answer to the error check: " if semantics == "error"
                         else "Negative answer to the correctness check: ")
                        + questions.root[key].instructions["question"])
        for key, score in error_scores.items()
        if score >= wrong_threshold
    ]
