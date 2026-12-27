"""Alternative first-verdict decompositions of the frozen C-split field contract."""
import json

from src.extraction.fields import get_template, literal_requisite_facts, requisite_format_context
from src.extraction.rules import VERIFICATION_COMMON_RULE, VERIFICATION_TRANSFER_RULE
from src.verification.hybrid import JevTypedClient, checked_answers
from src.research.methods import first_verdict
from src.schemas.document_schemas import field_root
from src.verification.checks import VerificationState, _question_rules, build_verification_questions
from src.verification.scores import error_probability

ARCHITECTURES = ("A0", "A1", "A2", "A3")
STATUS_CRITERIA = {
    "fillable": "The current dialogue supports a usable, unambiguous value under the field rules.",
    "missing": "There are no current applicable data for this field.",
    "invalid": "The current applicable data are explicitly supplied but unusable under the field's format rules.",
    "ambiguous": "Current applicable data are supplied but meaning, ownership, alternatives or approximation remain unresolved.",
}
DIAGNOSTICS = {
    "correct": "Every applicable criterion supports the candidate.",
    "status_error": "The status criterion fails; the separate content criterion passes or was not applicable.",
    "content_error": "The status criterion passes or was not applicable; the separate content criterion fails.",
    "both_errors": "Both the status criterion and the separate content criterion fail.",
}
DOMAIN_START = "Use the user's current applicable request"


def state_for(messages, document_type):
    """Собрать общий контекст диалога и правила выбранного типа документа."""
    rules = VERIFICATION_COMMON_RULE if document_type == "invoice_draft" else VERIFICATION_TRANSFER_RULE
    return VerificationState(messages=messages, document_type=document_type, rules=rules).model_dump(mode="json")


def choice_state(state, introduction):
    """Сменить инструкцию проверки, сохранив предметные правила контекста."""
    domain_rules = state["rules"][state["rules"].index(DOMAIN_START):]
    return {**state, "rules": introduction + " " + domain_rules}


def c_split_questions(messages, document_type, proposal, fields):
    """Сформировать исходные вопросы C-split для подготовленного документа."""
    return build_verification_questions(
        fields, proposal=proposal, document_type=document_type, messages=messages, architecture="c-split",
    ).model_dump(mode="json")


def joined_questions(base, diagnostic):
    """Объединить проверки статуса и содержимого в один вопрос на поле."""
    by_path = {}
    for key, question in base.items():
        path, kind = key.split("::", 1)
        by_path.setdefault(path, {})[kind] = question

    requests = {}
    for path, group in by_path.items():
        claim, rules, checks = {}, [], {}
        for kind, question in group.items():
            instructions = question["instructions"]
            for name, value in instructions["field"].items():
                if name in claim and claim[name] != value:
                    raise ValueError(f"Inconsistent C-split claim at {path}: {name}")
                claim[name] = value
            rules.extend(instructions["rules"])
            checks["status" if kind == "status_wrong" else "content"] = {
                "question": instructions["question"], "criteria": question["criteria"],
            }
        instructions = {
            "question": ("Choose exactly one joint outcome for the applicable status and content criteria."
                         if diagnostic else
                         "Is this field fully correct? Return one judgment covering all applicable criteria."),
            "field": claim, "rules": list(dict.fromkeys(rules)), "applicable_criteria": checks,
        }
        if diagnostic:
            criteria = {name: meaning for name, meaning in DIAGNOSTICS.items()
                        if (name != "status_error" or "status" in checks)
                        and (name != "content_error" or "content" in checks)
                        and (name != "both_errors" or len(checks) == 2)}
            requests[path] = {"type": "choice", "instructions": json.dumps(instructions, ensure_ascii=False),
                              "criteria": criteria}
        else:
            requests[path] = {
                "type": "noul", "instructions": instructions,
                "criteria": {"true": "All applicable criteria pass.", "false": "At least one applicable criterion fails."},
            }
    return requests


def blind_status_questions(messages, document_type):
    """Спросить о статусах полей по диалогу без предъявления черновика."""
    invoice = document_type == "invoice_draft"
    requests = {}
    for path, meaning in get_template(document_type)["fields"].items():
        context = {"path": path, "meaning": meaning,
                   "rules": _question_rules(path, "status_wrong", invoice, "c-split")}
        if facts := literal_requisite_facts(path, messages):
            context["python_requisite_facts"] = {k: v for k, v in facts.items() if k != "cited_numeric_fragments"}
        if format_rule := requisite_format_context(path):
            context["format_check"] = format_rule
        instructions = (
            "Assign exactly one current status using only the dialogue and this field contract. "
            "No candidate is supplied. For a list classify the list, even when some attributes are unknown. "
            + json.dumps(context, ensure_ascii=False)
        )
        requests[path] = {"type": "choice", "instructions": instructions, "criteria": STATUS_CRITERIA}
    return requests


def choice_error(answer, correct):
    """Преобразовать нормализованную оценку правильного варианта в оценку ошибки."""
    values = answer["probabilities"]
    return error_probability(values[correct] / sum(values.values()))


def value_questions(base, prepared, status_answers=None):
    """Оставить проверки значений для полей со статусом fillable."""
    applicable = {name for name, value in prepared.items() if value["status"] == "fillable"}
    if status_answers is not None:
        applicable = {name for name in applicable if max(
            status_answers[name]["probabilities"], key=status_answers[name]["probabilities"].get,
        ) == "fillable"}
    return {key: question for key, question in base.items()
            if key.split("::", 1)[1] != "status_wrong" and field_root(key.split("::", 1)[0]) in applicable}


def prepared_plan(method, messages, document_type, proposal, fields, *, status_answers=None):
    """Build wire payloads offline too; field and dialogue information is all this layer receives."""
    state = state_for(messages, document_type)
    base = c_split_questions(messages, document_type, proposal, fields)
    if method == "A1":
        return {"baseline": (state, base)}
    if method == "A0":
        return {"joint": (state, joined_questions(base, False))}
    if method == "A3":
        diagnostic = choice_state(state, "Read the candidate and choose one mutually exclusive diagnosis per path.")
        return {"diagnostic": (diagnostic, joined_questions(base, True))}
    blind = choice_state(state, "Infer the field status from the dialogue alone. No candidate is supplied.")
    plan = {"status": (blind, blind_status_questions(messages, document_type))}
    if questions := value_questions(base, fields.model_dump(mode="json"), status_answers):
        plan["value"] = (state, questions)
    return plan


async def evaluate(method, messages, document_type, proposal, fields, client, phase):
    """Выполнить этапы выбранной архитектуры и вернуть оценки полей вместе с ответами."""
    if method not in ARCHITECTURES:
        raise ValueError(f"Unknown decision architecture: {method}")
    if method == "A1":
        baseline = await first_verdict("P5", messages, document_type, proposal, fields, None, client, phase, .8)
        return baseline.scores, {"verification": baseline.raw}

    typed, stages = JevTypedClient(client), {}
    plan = prepared_plan(method, messages, document_type, proposal, fields)

    async def query(stage):
        state, questions = plan[stage]
        with phase(stage):
            answers = checked_answers(questions, await typed.evaluate(state, questions))
        stages[stage] = {"state": state, "questions": questions, "answers": answers}
        return answers

    if method == "A0":
        return {key: error_probability(answer["noul"]) for key, answer in (await query("joint")).items()}, stages
    if method == "A3":
        return {key: choice_error(answer, "correct") for key, answer in (await query("diagnostic")).items()}, stages
    status = await query("status")
    prepared = fields.model_dump(mode="json")
    scores = {key: choice_error(answer, prepared[key]["status"]) for key, answer in status.items()}
    plan = prepared_plan(method, messages, document_type, proposal, fields, status_answers=status)
    if "value" in plan:
        for key, answer in (await query("value")).items():
            path = key.split("::", 1)[0]
            scores[path] = max(scores.get(path, 0), error_probability(answer["noul"]))
    return scores, stages
