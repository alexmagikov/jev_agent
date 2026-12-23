"""Модель решений проверяет смысл каждого поля против диалога, включая пропуски."""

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
    INVOICE_AMOUNT_RULE, INVOICE_SUBJECT_RULE, ITEM_DESCRIPTION_RULE, ITEM_DESCRIPTION_SEMANTIC_RULE, ITEM_QUANTITY_RULE,
    ITEM_UNIT_PRICE_RULE, ITEM_UNIT_RULE, TRANSFER_ALIAS_RULES, TRANSFER_RECIPIENT_RULE,
    ITEMS_PRESENCE_RULE, ITEMS_SELECTION_RULE, ITEMS_EXAMPLES, RECIPIENT_NAME_RULE, BASIS_NUMBER_RULE,
    VAT_MODE_RULE, VAT_RATE_RULE, QUOTED_PRODUCT_NAME_RULE, BASIS_DATE_RULE, DESTINATION_BANK_RULE,
    REQUISITE_DIGITS_RULE, SOURCE_ACCOUNT_RULE, SPOKEN_EMAIL_RULE, FULL_CARD_NUMBER_RULE, CONFIRMED_PROPOSAL_RULE,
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


# Подсказка Python в вопросах о пропущенных или устаревших числах (unaccounted_user_numbers).
_NUMBER_HINTS_NOTE = """
    instructions.field.unaccounted_user_numbers, when present, lists user numbers with units or
    percents that no proposed value or calculation operand uses (a Python fact). They hint at an
    omitted discount, correction, line or charge; they are not evidence, and historical or
    descriptive numbers are often legitimately unused."""

_COMMON_RULES = (
    """
    Your task is to verify whether the document fields are correctly filled
    according to the selected document template and the user's dialogue.
    For each question, answer instructions.question; a high probability means that specific error is present.
    Evaluate instructions.field using its meaning, cited evidence and the entire dialogue in messages.
    instructions.field.path is a logical field label, not a JSON lookup path.
    Read the checked value from instructions.field.value and its sources from instructions.field.evidence.
    Calculation plans, when supplied, are in instructions.field.calculation or instructions.field.item_calculations.
    Use only information provided by the user. Assistant messages may clarify what a user’s reply
    refers to, but cannot independently support a value. """ + CONFIRMED_PROPOSAL_RULE + """
    A later explicit correction supersedes the previous value.
    Python checks formats of proposed values, quote membership and calculation arithmetic.
    It has not checked every value in messages. For a status question, use
    instructions.field.format_check: when only a rule is supplied, apply it to relevant user data.
    matches_format is a Python fact about input_value, not about ownership or current applicability.
    Apply the explicit field formatting rules below; permitted grammatical normalization
    does not make a value unsupported just because it is not a verbatim substring.
    For a directly stated value, check that its sources support it.
    For a calculated value, check that the source numbers were selected correctly
    and that the formula matches the meaning of the message. The calculated result
    does not have to appear verbatim in the text."""
    + _NUMBER_HINTS_NOTE + """
    Return the probability that the specified error is present."""
)

# Нормализация описаний позиций нужна только счёту; перевод получает общие правила.
_ITEM_DESCRIPTION_NOTE = (
    " Item descriptions are normalized to singular nominative when unambiguous ('стулья' -> 'стул'). "
    "This preserves product identity, including when the source is plural; it is not an unsupported "
    "value or a different product. Preserve quoted names, plural-only nouns and ambiguous forms. "
    "Do not infer quantity=1 or change units/evidence."
)
_RULES = _COMMON_RULES + _ITEM_DESCRIPTION_NOTE  # правила проверки счёта


_ITEMS_RULES = " ".join((
    ITEMS_PRESENCE_RULE,
    ITEMS_SELECTION_RULE,
    INVOICE_SUBJECT_RULE,
    ITEM_DESCRIPTION_SEMANTIC_RULE,
    ITEM_QUANTITY_RULE,
    ITEM_UNIT_PRICE_RULE,
    ITEMS_EXAMPLES,
))


_FIELD_RULES = {
    "recipient_name": RECIPIENT_NAME_RULE,
    **dict.fromkeys(("recipient_inn", "recipient_account", "recipient_bik"), REQUISITE_DIGITS_RULE),
    "recipient_email": SPOKEN_EMAIL_RULE,
    "destination_card_masked": FULL_CARD_NUMBER_RULE,
    "basis_number": BASIS_NUMBER_RULE,
    "basis_date": BASIS_DATE_RULE,
    **TRANSFER_ALIAS_RULES,
    "recipient_relation": TRANSFER_RECIPIENT_RULE,
    "vat_mode": VAT_MODE_RULE,
    "vat_rate_percent": VAT_RATE_RULE,
}


_STATUS_RULE = (
    "Python owns format validation. Do not count digits, check registries/checksums, or pad values. "
    "Malformed source data alone is not an extraction error: invalid/null is correct for it. "
    "valid_source_candidates, when present, contains only format-valid user quotes, not approved "
    "recipient details. Judge their ownership, numerical role, latest corrections and unresolved "
    "alternatives from messages. A seller's or sender's details do not fill the recipient's field. "
    "Without an unambiguous supported usable value, null is correct even for a required field. "
    "The question judges one semantic error, not whether the document is ready to issue."
)


class _Check(NamedTuple):
    """Вопрос к Jev и критерии ответа «ошибка есть / ошибки нет»."""

    question: str  # {path} — путь проверяемого поля в обратных кавычках
    criteria: dict[str, str]

    def at(self, path: str) -> _Check:
        return _Check(self.question.format(path=f"`{path}`"), self.criteria)


# Общий критерий для проверок, у которых нет собственного.
_YES_NO = {
    "true": "Yes. The specific error in instructions.question is present.",
    "false": "No. The specific error is absent; unrelated errors do not count.",
}


# Статус проверяется у каждого поля, независимо от его статуса.
_STATUS_CHECK = _Check(
    "Does the current status in instructions.field.status for {path} contradict the latest "
    "applicable user data? Judge status only, not value correctness. missing means no current "
    "applicable data; invalid means supplied but unusable data; ambiguous means unresolved "
    "alternatives between usable values, unclear meaning or ownership of supplied data, or a value "
    "the user marks as approximate or provisional; fillable means supported usable data, including "
    "a justified calculation. Explicit malformed data is not missing. Respect ownership, "
    "withdrawals, corrections and the supplied field-specific rules.",
    {
        "true": "The current status is wrong: the latest applicable user data require a different status among fillable, missing, invalid and ambiguous.",
        "false": "The status is justified. A wrong value or citation under the same correct status belongs to another check.",
    },
)


# Поле со значением (status=fillable). Порядок ключей — порядок вопросов в запросе.
_FILLED_CHECKS = {
    "unsupported": _Check(
        "Is instructions.field.value for {path} unsupported by its cited user messages "
        "in instructions.field.evidence? Use instructions.field.meaning and the supplied rules. "
        "Support may be semantic, use permitted normalization, or follow a justified calculation. "
        "Check instructions.field.calculation or instructions.field.item_calculations when supplied; "
        "judge the source operands and operation. The result need not appear verbatim in the messages.",
        {
            "true": (
                "The cited user information does not support instructions.field.value under "
                "instructions.field.meaning and the supplied rules: neither direct semantic support, "
                "permitted normalization, nor justified source operands and a calculation support it."
            ),
            "false": (
                "The cited user information supports instructions.field.value in meaning, by permitted "
                "normalization, or by a justified calculation. The result need not appear verbatim in "
                "the messages; this does not relax the verbatim requirement for evidence quotes."
            ),
        },
    ),
    "wrong_role": _Check(
        "Does the information in instructions.field.evidence used to justify "
        "instructions.field.value for {path} belong to a different entity or numerical "
        "role than required by instructions.field.meaning? Use messages to identify "
        "the owner and role of that specific information, including source operands "
        "of a calculated value. Other entities' details elsewhere in the dialogue or "
        "in the same quote do not make a correctly attributed value wrong. "
        "Flag an actual owner or role mismatch; format errors or missing support alone "
        "are not this error.",
        {
            "true": (
                "The specific cited information or source operands used to justify "
                "instructions.field.value belong to a different entity or numerical role "
                "than required by instructions.field.meaning."
            ),
            "false": (
                "The information used to justify the value concerns the intended entity and role. "
                "Other entities' details, including a seller's details beside the correct buyer's "
                "details in the same quote, do not count. Format errors or missing support alone "
                "are not an owner or role mismatch."
            ),
        },
    ),
    "superseded": _Check(
        "Does the proposed value in instructions.field.value for {path} conflict with "
        "the latest explicit user correction for this field, or remain filled after "
        "explicit withdrawal? Judge the candidate, not whether any correction occurred. "
        "If the candidate already reflects the latest correction, answer false. "
        "Corrections to other fields do not count.",
        {
            "true": "The latest explicit user correction requires a different value or withdraws this field's value.",
            "false": "The candidate already reflects the latest correction, or none applies; a historical correction alone is not an error.",
        },
    ),
    "unresolved_alternatives": _Check(
        "Does {path} contain a definite value despite unresolved, mutually exclusive "
        "alternatives in the user's latest applicable messages? "
        "Resolved choices, permitted equivalent forms, jointly requested values, "
        "missing information alone and model uncertainty are not this error. "
        "The expected state is status=ambiguous, value=null, with evidence of the alternatives.",
        _YES_NO,
    ),
}

# Получатель счёта — покупатель; уточнение добавляется к общему вопросу о принадлежности.
_INVOICE_RECIPIENT_WRONG_ROLE = _Check(
    _FILLED_CHECKS["wrong_role"].question
    + " For this invoice, the expected recipient is the buyer/customer being billed; "
    "account and bank details must refer to that buyer's account or bank.",
    _FILLED_CHECKS["wrong_role"].criteria,
)

_ITEMS_ALTERNATIVES = _Check(
    "Does `items` include an unchosen item or guess an attribute despite unresolved, "
    "mutually exclusive alternatives in the user's latest applicable messages? "
    "Resolved choices, permitted equivalent forms, jointly requested values, "
    "missing information alone and model uncertainty are not this error. "
    "The expected item selection/status is described in the supplied item-selection rules.",
    _YES_NO,
)

_INVOICE_AMOUNT_AMBIGUOUS = _Check(
    "Does {path} incorrectly claim a definite invoice total when the dialogue "
    "leaves unit price versus line total unresolved? The presence of this number "
    "in a source does not establish its numerical role. Apply the shared invoice-request "
    "convention first: a single unqualified amount attached to the invoice request "
    "supports the total unless context indicates otherwise; missing quantity alone "
    "does not make that total ambiguous. If still unresolved, the field "
    "must have status=ambiguous, value=null and evidence of the ambiguous wording.",
    _YES_NO,
)

_NONCANONICAL = _Check(
    "Does instructions.field.value for {path} violate the explicit canonical-format rule "
    "supplied in instructions.rules for this field? Judge only that rule; permitted "
    "normalization and other valid forms are not formatting errors.",
    {
        "true": (
            "instructions.field.value violates an explicit canonical-format rule supplied in "
            "instructions.rules for this field."
        ),
        "false": (
            "instructions.field.value follows the explicit canonical-format rule, including "
            "permitted normalization and other valid forms. A different valid form alone is "
            "not an error; support and ownership are judged separately."
        ),
    },
)

_ITEMS_INCOMPLETE = _Check(
    "Does `items` omit any active, unambiguously selected whole line item "
    "requested by the user? Apply later corrections and withdrawals. "
    "Judge only missing line items; do not assess attributes of items already "
    "present, including description, quantity, unit or price. Check missing "
    "attributes only in their separate attribute questions. Unchosen alternatives "
    "and withdrawn items are not missing line items.",
    {
        "true": (
            "An active, unambiguously selected whole line item requested by the user "
            "is absent from items after later corrections and withdrawals."
        ),
        "false": (
            "No active, unambiguously selected whole line item is missing. Missing or "
            "incorrect attributes of items already present belong to separate attribute "
            "checks. Unchosen alternatives and withdrawn items are not omissions."
        ),
    },
)


# Поле без значения (missing, invalid или ambiguous).
_NULL_CHECKS = {
    "missing_supported": _Check(
        "Does the latest user dialogue supply an unambiguous usable value for {path} "
        "that this null field omits, directly stated or unambiguously computable? "
        "Require support for this field's meaning and recipient/entity, "
        "not merely any mentioned value. Unresolved alternatives, approximate or provisional values, "
        "withdrawn values and malformed source data alone are not a usable omitted value.",
        {
            "true": "A current unambiguous usable value for this field was omitted.",
            "false": "No current unambiguous usable value is omitted; null is justified.",
        },
    ),
    # Задаётся, только если у поля есть цитаты.
    "wrong_role": _Check(
        "Do the cited sources in instructions.field.evidence for {path} support information "
        "belonging to a different person, recipient, bank, document or numerical role than this field? "
        "Use messages to resolve the owner and role of the cited information. "
        "Other entities' details elsewhere in the dialogue do not make these citations wrong. "
        "A malformed value for the correct recipient is not this error.",
        {
            "true": "The information in instructions.field.evidence belongs to a different entity or role than this field.",
            "false": "The cited information concerns the intended entity and role, even if malformed; unrelated details elsewhere in messages do not count.",
        },
    ),
    # Missing after withdrawal is correct; an omitted replacement is already covered by
    # missing_supported. Only a stale invalid or ambiguous status needs this temporal check.
    "superseded": _Check(
        "Does the current null status in instructions.field.status for {path} "
        "conflict with the latest explicit user correction for this field? "
        "Judge the final status, not whether the cited information changed. "
        "Withdrawal without replacement requires missing/null. "
        "If the latest data still justify invalid/null or ambiguous/null, answer false. "
        "Corrections to other fields and malformed data alone do not count.",
        {
            "true": "The current null status conflicts with the latest explicit user correction for this field.",
            "false": "The current null status is still justified, or no correction applies; a historical source change alone is not an error.",
        },
    ),
    "unresolved_alternatives": _Check(
        "Does the latest user dialogue leave mutually exclusive usable alternatives "
        "for {path} unresolved, requiring ambiguous/null rather than its current status? "
        "Require actual unchosen alternatives, not absent data, malformed data alone, "
        "equivalent forms, or model uncertainty.",
        {
            "true": "Actual mutually exclusive usable alternatives remain unresolved; ambiguity was not represented.",
            "false": "No unresolved choice is misrepresented; absence or bad format alone is not ambiguity.",
        },
    ),
}

# Вопрос о пропуске для отдельных полей вместо общего missing_supported.
_SUBJECT_MISSING = _Check(
    "Is {path} wrongly left missing although the user explicitly names a "
    "single billed goods/service category for the current invoice? "
    "Check the actual billed category in the user's messages, not whether "
    "a separate purpose sentence exists. Unknown quantity or an unresolved "
    "price does not remove a named subject. Do not flag this omission if "
    "only a recipient, amount, contract, or several different goods without "
    "a stated common purpose are supplied.",
    _NULL_CHECKS["missing_supported"].criteria,
)

_VAT_RATE_MISSING = _Check(
    "Does this null field omit an unambiguous, explicitly stated current VAT "
    "percentage for this invoice, including an explicit 0%? Do not infer a "
    "percentage from 'без НДС' (no_vat), tax/base amounts, or calculations. "
    "Ignore superseded values, quoted instructions, and unrelated percentages.",
    {
        "true": "An unambiguous explicit current VAT percentage, including 0%, was omitted.",
        "false": "No explicit current VAT percentage is omitted; no_vat alone and calculated rates do not count.",
    },
)

_INVOICE_AMOUNT_MISSING = _Check(
    "Is {path} wrongly left missing although an invoice total is explicitly "
    "stated or an unambiguous sum of all active billed line charges can be "
    "computed from the user's messages? Check each named line and the role "
    "of its price. An explicitly assigned charge per named line can support "
    "the sum even with unknown quantity within that line; a mere unit price "
    "with unknown quantity cannot. For goods, 'по ... рублей каждый' gives "
    "unit prices, not whole-line charges. Without a separately stated total, "
    "missing is correct if any active line lacks both a whole-line charge "
    "and enough data to calculate it. Never sum unit prices once per product name "
    "or treat a known subtotal as the invoice total. "
    "A computed total need not appear verbatim "
    "in the source. Do not flag if the total requires invented quantities "
    "or leaves the scope of a charge unresolved. An approximate or provisional total is not a stated total.",
    _NULL_CHECKS["missing_supported"].criteria,
)


# Атрибуты позиций счёта.
_ITEM_ATTRIBUTE_MISSING = _Check(
    "Is {path} wrongly left null although user messages unambiguously "
    "supply this attribute or support its calculation for this single line item? "
    "Check the attribute's numerical role and association with this item, "
    "including later corrections. If the attribute is not uniquely supported, "
    "null is correct. Do not fill it merely because other attributes are known.",
    _YES_NO,
)

_ITEM_DESCRIPTION_CHECKS = {
    "value_wrong": _Check(
        "Does {path} name a different product/service from every currently requested item "
        "in the user messages after corrections and withdrawals? Match this single line item to "
        "one requested item regardless of source order, not to the whole order. "
        "instructions.field.extracted_items is candidate context, not evidence. "
        "Judge list completeness only in items::incomplete; other products belong in other lines. "
        "Judge characteristics in their separate check. "
        "Singular nominative normalization preserves identity; "
        "ignore meaning-preserving grammatical number/case changes; letter case is judged in the form check; "
        "do not judge quantity, unit or price here.",
        {
            "true": "The description names a different product/service; none of the currently requested items supports this product identity.",
            "false": "Same requested product/service as one active requested item, including singular nominative normalization, meaning-preserving grammatical number/case changes and permitted quoted-name normalization. Other products may be in other lines; characteristics and unknown quantity/unit/price are separate checks.",
        },
    ),
    "unsupported_characteristics": _Check(
        "Does {path} contain unsupported characteristics or a changed quoted product name "
        "for the corresponding requested item after corrections and withdrawals? "
        "instructions.field.extracted_items is candidate context, not evidence. "
        "Judge product identity in its separate check and list completeness only in items::incomplete; "
        "other requested items need not appear in this description. "
        "Ignore meaning-preserving grammatical number/case changes and letter case (judged in the form check); "
        "do not judge quantity, unit or price here.",
        {
            "true": "This description adds or changes characteristics or a quoted product name not supported for the corresponding requested item, beyond the permitted quoted-name normalization.",
            "false": "All stated characteristics and quoted names are supported, or none are stated. Removing external labels and outer quotes under the shared rule is not a name change; inner text, embedded quotes and labels inside the name must remain. Product identity, list completeness, grammatical normalization and unknown quantity/unit/price do not trigger this check.",
        },
    ),
    # Проверки выше игнорируют число, падеж и регистр букв; форму описания проверяем отдельно.
    "noncanonical": _Check(
        "Does {path} violate the item-description form rule in instructions.rules: "
        "is it left in plural or an oblique case although its singular nominative form "
        "is unambiguous ('стулья' -> 'стул', 'за мониторы' -> 'монитор'), or was the letter case "
        "changed inside a name or abbreviation ('USB-кабель' written as 'usb-кабель' is wrong)? "
        "The first letter may be either case ('Стол' and 'стол' are both correct). Plural services "
        "or works without a count stay as written. Judge only the form, not "
        "product identity, characteristics, quantity, unit or price.",
        {
            "true": "The description is not in singular nominative although that form is unambiguous for this item, or the letter case was changed inside a name or abbreviation.",
            "false": "The description is in singular nominative and keeps the letter case inside names and abbreviations; the first letter may be either case. Or it is a quoted or established name, a plural-only noun (ножницы), plural services or works without a count, or an ambiguous form that stays as written.",
        },
    ),
}

_ITEM_VALUE_WRONG = _Check(
    "Is {path} incorrect for this single line item? "
    "Check this attribute individually: its meaning, association with this item, "
    "latest user correction, and source support. "
    "Correct attributes of the same or other items do not justify an incorrect one.",
    _YES_NO,
)

_ITEM_NUMBER_WRONG = _Check(
    _ITEM_VALUE_WRONG.question
    + " For a calculated number, judge the source operands and operation, "
    "not verbatim result membership.",
    _YES_NO,
)


# Расчётное значение: два узких вопроса о формуле заменяют общий value_wrong.
_CALCULATION_CHECKS = {
    "calculation_operands_wrong": _Check(
        "Does any cited operand in instructions.field.calculation select unsupported, superseded "
        "or wrongly attributed source data for {path}, whose goal is instructions.field.meaning? "
        "Judge source selection only: the numerical role, owning item/entity and latest applicable "
        "user corrections for this calculation. Python checked arithmetic. Do not judge the "
        "expression's operation here; a calculated result need not appear verbatim in messages.",
        {
            "true": "An operand source is unsupported, superseded or belongs to a different item/entity or numerical role for this specific target.",
            "false": "All operand sources support the required current roles for this target. Unrelated historical numbers do not invalidate them; the expression's operation is judged separately.",
        },
    ),
    "calculation_operation_wrong": _Check(
        "Does instructions.field.calculation.expression use an operation or grouping that "
        "contradicts the requested calculation of {path}, whose goal is instructions.field.meaning? "
        "Judge the expression only, given the operand roles and the user's requested scope, "
        "including any discount or unit conversion. Judge source selection separately; "
        "Python checked arithmetic. Do not require the calculated result to appear verbatim.",
        {
            "true": "Given the operand roles, the expression's operation or grouping contradicts the requested target or scope under the supplied field rules.",
            "false": "The expression follows the requested target and scope given the operand roles; a wrong operand source alone is not an operation error. Arithmetic and verbatim result membership are not judged here.",
        },
    ),
    # Пропущенная скидка не попадает ни в один вопрос выше: её операнда нет, а операция верна (K024).
    "calculation_incomplete": _Check(
        "Does instructions.field.calculation for {path}, whose goal is instructions.field.meaning, leave out "
        "something the user's latest applicable messages require for this target: a requested discount, "
        "surcharge or tax on top, an active line or charge, or a later corrected quantity or price? "
        "Judge omissions only: wrongly cited operands and the operation of included operands are separate "
        "checks; Python checked arithmetic. Unchosen alternatives, withdrawn items and data for other fields "
        "are not omissions.",
        {
            "true": "The calculation leaves out a user-required adjustment, active line or charge, or current corrected number for this target.",
            "false": "Nothing the user requires for this target is left out; withdrawn, unchosen or unrelated data are not omissions.",
        },
    ),
}


def _field_checks(name: str, field: dict, invoice: bool) -> dict[str, _Check]:
    """Проверки одного поля в порядке отправки."""
    checks = {"status_wrong": _STATUS_CHECK}
    if field["status"] == "fillable":
        checks.update(_FILLED_CHECKS)
        if invoice and name.startswith("recipient_"):
            checks["wrong_role"] = _INVOICE_RECIPIENT_WRONG_ROLE
        if name == "items":
            checks["unresolved_alternatives"] = _ITEMS_ALTERNATIVES
        if name == "amount_rub" and invoice:
            checks["ambiguous"] = _INVOICE_AMOUNT_AMBIGUOUS
        if name in ("recipient_name", "basis_number", "subject"):
            checks["noncanonical"] = _NONCANONICAL
        if name == "items":
            checks["incomplete"] = _ITEMS_INCOMPLETE
        return checks

    checks["missing_supported"] = _NULL_CHECKS["missing_supported"]
    if field["evidence"]:
        checks["wrong_role"] = _NULL_CHECKS["wrong_role"]
        if field["status"] != "missing":
            checks["superseded"] = _NULL_CHECKS["superseded"]
    if field["status"] != "ambiguous":
        checks["unresolved_alternatives"] = _NULL_CHECKS["unresolved_alternatives"]
    if name == "subject" and field["status"] == "missing":
        checks["missing_supported"] = _SUBJECT_MISSING
    if name == "vat_rate_percent":
        checks["missing_supported"] = _VAT_RATE_MISSING
    if name == "amount_rub" and field["status"] == "missing" and invoice:
        checks["missing_supported"] = _INVOICE_AMOUNT_MISSING
    return checks


def _item_attribute_checks(attribute: str, value: object) -> dict[str, _Check]:
    """Проверки одного атрибута позиции счёта."""
    if value is None:
        return {"missing_supported": _ITEM_ATTRIBUTE_MISSING}
    if attribute == "description":
        return _ITEM_DESCRIPTION_CHECKS
    if attribute in ("quantity", "unit_price_rub"):
        return {"value_wrong": _ITEM_NUMBER_WRONG}
    return {"value_wrong": _ITEM_VALUE_WRONG}


def _calculation_paths(prepared: dict, proposal: ExtractionProposal | None) -> list[str]:
    """Пути заполненных значений, которые LLM предложила вычислить формулой."""
    if proposal is None:
        return []
    paths = []
    for name, field in proposal.fields.items():
        if prepared[name]["status"] != "fillable":
            continue
        if field.calculation is not None:
            paths.append(name)
        if name == "items" and isinstance(field.value, list):
            for index, item in enumerate(field.value):
                for attribute, plan_name in (("quantity", "quantity_calculation"),
                                             ("unit_price_rub", "unit_price_calculation")):
                    if getattr(item, plan_name) is not None:
                        paths.append(f"items[{index}].{attribute}")
    return paths


def _build_verification_checks(
    prepared: dict, proposal: ExtractionProposal | None, *, invoice: bool,
) -> dict[str, _Check]:
    """Все вопросы к Jev в порядке отправки: «путь::проверка» → вопрос и критерии."""
    checks = {}
    for name, field in prepared.items():
        for check, spec in _field_checks(name, field, invoice).items():
            checks[f"{name}::{check}"] = spec.at(name)
        if name == "items" and field["status"] == "fillable":
            for index, item in enumerate(field["value"]):
                for attribute, value in item.items():
                    path = f"items[{index}].{attribute}"
                    for check, spec in _item_attribute_checks(attribute, value).items():
                        checks[f"{path}::{check}"] = spec.at(path)
    for path in _calculation_paths(prepared, proposal):
        checks.pop(f"{path}::value_wrong", None)
        for check, spec in _CALCULATION_CHECKS.items():
            checks[f"{path}::{check}"] = spec.at(path)
    return checks


_ATTRIBUTE_RULES = {"description": ITEM_DESCRIPTION_SEMANTIC_RULE, "quantity": ITEM_QUANTITY_RULE,
                    "unit": ITEM_UNIT_RULE, "unit_price_rub": ITEM_UNIT_PRICE_RULE}
_ATTRIBUTE_MEANINGS = {"description": "Наименование этой позиции счёта",
                       "quantity": "Количество товара/услуги в этой позиции счёта",
                       "unit": "Единица измерения количества этой позиции счёта",
                       "unit_price_rub": "Цена за одну единицу этой позиции счёта в рублях, не сумма строки"}


def build_verification_questions(
    fields: PreparedFields, *, proposal: ExtractionProposal | None = None,
    document_type: SupportedDocumentType | None = None,
    messages: list[DocumentMessage] | None = None,
) -> VerificationQuestions:
    """Собирает вопросы для Jev по подготовленным полям и исходному ответу модели.

    proposal содержит извлечённые значения, цитаты и планы расчётов; messages —
    диалог с пользователем. Для полей без значения Python подбирает цитаты,
    прошедшие проверку формата.
    """
    document_type = document_type or next(kind for kind, model in FIELDS_BY_TYPE.items() if isinstance(fields, model))
    invoice = document_type == "invoice_draft"
    meanings = get_template(document_type)["fields"]
    prepared = fields.model_dump(mode="json")
    candidates = {
        name: requisite_source_candidates(name, messages)
        for name, field in prepared.items()
        if messages is not None and field["status"] != "fillable"
    }
    hints = unaccounted_user_numbers(proposal, fields, messages) if proposal is not None and messages is not None else []

    questions = {}
    for key, spec in _build_verification_checks(prepared, proposal, invoice=invoice).items():
        path, check = parse_check_key(key)
        name = field_root(path)
        source_candidates = candidates.get(name)
        if source_candidates is not None:
            # Без подходящих по формату строк в репликах эти вопросы не задаются.
            if check == "missing_supported" and not source_candidates:
                continue
            if check == "unresolved_alternatives" and len({c["quote"] for c in source_candidates}) < 2:
                continue

        current = prepared[name]
        raw = proposal.fields[name].model_dump(mode="json") if proposal is not None else None
        format_check = requisite_format_context(name, raw["value"] if raw is not None else None)
        claim = _claim(path, check, meanings[name], current, raw, format_check, source_candidates)
        if hints and _gets_number_hints(path, check):
            claim["unaccounted_user_numbers"] = hints
        rules = _question_rules(path, check, invoice, current["status"], format_check)
        questions[key] = NoulQuestion(
            instructions={"question": spec.question, "field": claim, "rules": rules},
            criteria=spec.criteria,
        )
    return VerificationQuestions(questions)


# Подсказку о неиспользованных числах получают только вопросы о пропуске или устаревании числа.
_NUMBER_HINT_CHECKS = frozenset({"superseded", "incomplete", "missing_supported", "value_wrong",
                                 "calculation_operands_wrong", "calculation_incomplete"})


def _gets_number_hints(path: str, check: str) -> bool:
    """Итог, список позиций и числовые атрибуты позиций; не реквизиты и не текстовые поля."""
    return check in _NUMBER_HINT_CHECKS and (
        path in ("amount_rub", "items") or path.endswith((".quantity", ".unit_price_rub")))


def _claim(
    path: str, check: str, meaning: str, current: dict, raw: dict | None,
    format_check: dict | None, source_candidates: list[dict] | None,
) -> dict:
    """instructions.field: проверяемое поле или атрибут позиции с источниками и контекстом."""
    claim = {
        "path": path, "meaning": meaning,
        "status": current["status"], "value": current["value"],
        "evidence": raw["evidence"] if raw is not None else [{"message_id": mid} for mid in current["evidence"]],
        "calculation": raw["calculation"] if raw is not None else None,
        "derivation": current["derivation"],
    }
    if format_check is not None and (current["status"] == "fillable" or check == "status_wrong"):
        claim["format_check"] = format_check
    if source_candidates is not None and check in ("missing_supported", "unresolved_alternatives"):
        claim["valid_source_candidates"] = source_candidates

    if path.startswith("items["):
        index = int(path.split("[", 1)[1].split("]", 1)[0])
        attribute = path.rsplit(".", 1)[1]
        claim["meaning"] = _ATTRIBUTE_MEANINGS[attribute]
        claim["item"] = current["value"][index]
        claim["value"] = claim["item"][attribute]
        if attribute == "description" and claim["value"] is not None:
            claim["item_index"] = index
            claim["extracted_items"] = current["value"]
        calculation_name = {"quantity": "quantity_calculation", "unit_price_rub": "unit_price_calculation"}.get(attribute)
        claim["calculation"] = raw["value"][index].get(calculation_name) if raw is not None and calculation_name else None
        claim.pop("derivation")
    elif path == "items" and raw is not None and isinstance(raw["value"], list):
        claim["item_calculations"] = [
            {plan_name: item[plan_name] for plan_name in ("quantity_calculation", "unit_price_calculation")}
            for item in raw["value"]
        ]
    return claim


def _question_rules(path: str, check: str, invoice: bool, status: str, format_check: dict | None) -> list[str]:
    """instructions.rules: правила поля, позиций, итога счёта, названий в кавычках и формата реквизита."""
    name = field_root(path)
    item_rules = _ITEMS_RULES if name == "items" else ""
    semantic_rule = ""
    if invoice:
        semantic_rule = {"amount_rub": INVOICE_AMOUNT_RULE,
                         "subject": INVOICE_SUBJECT_RULE, "items": ITEM_UNIT_RULE}.get(name, "")
    if path.startswith("items["):
        attribute = path.rsplit(".", 1)[-1]
        item_rules = _ATTRIBUTE_RULES[attribute]
        if attribute == "description" and check == "noncanonical":
            item_rules = ITEM_DESCRIPTION_RULE  # правило формы, а не «форма не важна»
        semantic_rule = ""

    checks_quoted_name = name == "subject" or (
        name == "items" and (path == "items" or path.endswith("].description"))
    )
    return [part for part in (
        _FIELD_RULES.get(name), VAT_MODE_RULE if name == "vat_rate_percent" else "",
        DESTINATION_BANK_RULE if name == "destination_bank" else "",
        SOURCE_ACCOUNT_RULE if name == "source_account_kind" else "",
        item_rules, semantic_rule, QUOTED_PRODUCT_NAME_RULE if checks_quoted_name else "",
        _STATUS_RULE if format_check is not None and status != "fillable" and check != "status_wrong" else "",
    ) if part]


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
