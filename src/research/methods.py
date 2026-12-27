"""Experimental verification methods on the existing v3.1 extraction contract."""
from dataclasses import dataclass, field

from pydantic import BaseModel

from src.evaluation.audit import round_error_scores
from src.extraction.fields import get_proposal_model, get_proposal_schema, get_template, prepare_fields
from src.extraction.rules import equivalent_field_values
from src.providers.llm import (
    EXTRACTION_TEMPLATES_EN, LLMResponseError, _add_repair_context, build_extraction_prompt,
)
from src.evaluation.metrics import field_matches
from src.pipeline import (
    _best_candidate, _document_result, _review_candidate, process_document,
    process_selected_document,
)
from src.extraction.repairs import merge_repair, plan_repair, repair_roots
from src.schemas.extraction_schemas import ExtractionError, ExtractionProposal
from src.verification.checks import Remark, verify_fields
from src.verification.scores import NOUL_SEMANTICS

BASE_METHODS = ("P0", "P1", "P2", "P3", "P4", "P5")
HYBRID_METHODS = ("HJ", "HL")
METHODS = (*BASE_METHODS, *HYBRID_METHODS)
PROBABILISTIC = ("P4", "P5", *HYBRID_METHODS)
SCOPES = ("first-verdict", "end-to-end")
ATTRIBUTES = ("description", "quantity", "unit", "unit_price_rub")


class Finding(BaseModel):
    path: str
    reason: str


class HolisticVerdict(BaseModel):
    errors: list[Finding]


REFINE = {
    "ru": "Теперь проверь свой предыдущий черновик целиком по исходному диалогу. "
          "Верни полный черновик той же схемы, исправив только обоснованные ошибки. "
          "Сохрани остальные значения, статусы, цитаты и расчёты.",
    "en": "Now review your previous draft as a whole against the original dialogue. "
          "Return a full draft in the same schema, correcting only supported errors. "
          "Preserve the other values, statuses, quotations and calculations.",
}
RESOLVE = {
    "ru": "Черновики previous_proposal и second_proposal получены независимо. "
          "Разреши расхождения в repair_paths по первичным репликам. Любой из черновиков может ошибаться. "
          "Можно сохранить первый вариант или исправить его. Соблюдай указанную область ремонта.",
    "en": "The previous_proposal and second_proposal drafts were produced independently. "
          "Resolve disagreements in repair_paths using the original dialogue. Either draft may be wrong. "
          "You may retain the first draft or correct it. Respect the specified repair scope.",
}
JUDGE = {
    "ru": "Задача этого запроса — смысловая проверка подготовленного черновика целиком по исходному "
          "диалогу. Применяй изложенные выше правила полей. Вместо ответа извлечения верни только "
          "JSON по judge_schema со списком ошибок {path, reason}. Используй только allowed_paths, "
          "по одному замечанию на путь. Учитывай пропуски и поздние поправки. Не считай ошибками "
          "обоснованные null и смысловые эквиваленты. Если ошибок нет, верни пустой список.",
    "en": "Review the entire prepared draft against the original dialogue using the field rules above. "
          "Instead of an extraction answer, return only JSON matching judge_schema with errors "
          "{path, reason}. Use only allowed_paths, one finding per path. Consider omissions and "
          "later corrections. Supported nulls and semantic equivalents are valid. Return an empty list if no errors.",
}


def differing_paths(document_type, first, second):
    """Compare v3.1 statuses and normalized values, identifying aligned item attributes."""
    paths = []
    for name, old in first.items():
        new = second[name]
        if field_matches(document_type, name, old, new, allow_aliases=True):
            continue
        left, right = old["value"], new["value"]
        if (name == "items" and old["status"] == new["status"] == "fillable"
                and isinstance(left, list) and isinstance(right, list) and len(left) == len(right)):
            paths.extend(f"items[{i}].{key}" for i, (a, b) in enumerate(zip(left, right, strict=True))
                         for key in ATTRIBUTES if not equivalent_field_values(
                             document_type, f"items[{i}].{key}", a[key], b[key]))
        else:
            paths.append(name)
    return paths


def allowed_paths(fields):
    """Перечислить корневые поля и доступные атрибуты позиций заказа."""
    items = fields.get("items", {}).get("value") or []
    return [*fields, *(f"items[{i}].{key}" for i in range(len(items)) for key in ATTRIBUTES)]


def binary_verdict(method, fields, paths, reasons=None):
    """Представить список спорных полей как вердикт с бинарными оценками."""
    reasons = reasons or {}
    remarks = [Remark(path, "disagreement" if method == "P2" else "whole_document",
                      1.0, method, reasons.get(path, "Проверь значение и его статус по диалогу."))
               for path in paths]
    return Verdict(remarks, {p: float(p in paths) for p in allowed_paths(fields)})


@dataclass
class Verdict:
    remarks: list[Remark]
    scores: dict[str, float]  # path, collapsed across checks (root aggregation at scoring time)
    raw: dict | None = None
    proposal: ExtractionProposal | None = None


class CaptureDecision:
    def __init__(self, client):
        self.client = client
        self.name = client.name
        self.entry = None

    async def ainvoke(self, state, questions, response_model):
        response = await self.client.ainvoke(state, questions, response_model)
        self.entry = {"state": state.model_dump(mode="json"), "questions": questions.model_dump(mode="json"),
                      "answers": response.model_dump(mode="json")["answers"], "noul_semantics": NOUL_SEMANTICS}
        return response


def prompt_input(messages, document_type):
    """Сериализовать диалог и тип документа для исследовательского запроса."""
    return {"document_type": document_type, "messages": [m.model_dump(mode="json") for m in messages]}


async def first_verdict(method, messages, dt, proposal, prepared, llm, verifier, phase, threshold):
    """Получить первую оценку черновика способом, заданным методом эксперимента."""
    fields = prepared.model_dump(mode="json")
    if method == "P0":
        return binary_verdict(method, fields, [])
    if method in HYBRID_METHODS:
        with phase("verification"):
            result = await verifier.evaluate(messages, dt, proposal, prepared, threshold)
        return Verdict(result.remarks, result.scores, result.raw)
    if method in PROBABILISTIC:
        capture = CaptureDecision(verifier)
        with phase("verification"):
            remarks = await verify_fields(messages, dt, proposal, prepared, capture, threshold, architecture="c-split")
        scores = {}
        for checks in round_error_scores(capture.entry, fields).values():
            for key, probability in checks.items():
                path = key.split("::", 1)[0]
                scores[path] = max(scores.get(path, 0), probability)
        return Verdict(remarks, scores, capture.entry)

    language = llm.settings.prompt_language
    user = prompt_input(messages, dt)
    if method == "P3":
        schema = HolisticVerdict.model_json_schema()
        for obj in (schema, schema["$defs"]["Finding"]):
            obj["additionalProperties"] = False
        paths = allowed_paths(fields)
        schema["$defs"]["Finding"]["properties"]["path"]["enum"] = paths
        user.update(prepared_draft=fields, draft_sources=proposal.model_dump(mode="json"),
                    allowed_paths=paths, judge_schema=schema)
        with phase("verification"):
            reply = await llm.complete_json(build_extraction_prompt(dt, language) + "\n\n" + JUDGE[language],
                                            user, HolisticVerdict, schema, "research_holistic_judge")
        reasons = {e.path: e.reason for e in reply.errors}
        if len(reasons) != len(reply.errors) or any(p not in paths or not r.strip() for p, r in reasons.items()):
            raise LLMResponseError("Некорректный список замечаний P3", code="invalid_judge_paths")
        return binary_verdict(method, fields, list(reasons), reasons)

    if method == "P2":
        # No draft, comparison context, previous feedback or ground truth on the second extraction.
        with phase("independent_extraction"):
            second = await llm.extract(messages, dt)
    else:
        schema = get_proposal_schema(dt)
        template = EXTRACTION_TEMPLATES_EN[dt] if language == "en" else get_template(dt)
        user.update(template=template, output_schema=schema, previous_draft=proposal.model_dump(mode="json"),
                    prepared_draft=fields)
        with phase("self_refinement"):
            reply = await llm.complete_json(build_extraction_prompt(dt, language) + "\n\n" + REFINE[language],
                                            user, get_proposal_model(dt), schema, "research_self_refine")
        second = ExtractionProposal.model_validate(reply.model_dump())
    checked = prepare_fields(second, messages, dt)
    paths = differing_paths(dt, fields, checked.model_dump(mode="json"))
    verdict = binary_verdict(method, fields, paths)
    verdict.proposal = second
    return verdict


async def resolve_disagreements(messages, dt, proposal, prepared, verdict, llm):
    """Разрешить различия двух извлечений и объединить исправления с первым черновиком."""
    language = llm.settings.prompt_language
    paths = plan_repair(proposal, [r.path for r in verdict.remarks])
    roots = repair_roots(paths)
    template = EXTRACTION_TEMPLATES_EN[dt] if language == "en" else get_template(dt)
    user = {**prompt_input(messages, dt), "template": template, "feedback": [],
            "second_proposal": verdict.proposal.model_dump(mode="json")}
    _add_repair_context(user, dt, messages, proposal, roots, paths, prepared, language=language)
    reply = await llm.complete_json(build_extraction_prompt(dt, language) + "\n\n" + RESOLVE[language],
                                    user, ExtractionProposal, user["output_schema"], "research_resolver")
    if not set(roots) <= set(reply.fields):
        raise LLMResponseError("Неполный ответ разрешения расхождений", code="missing_repair_fields")
    return merge_repair(proposal, reply, paths)


@dataclass
class Trial:
    """Сохранить исходный черновик, вердикты, итоговый документ и статус обработки."""
    decision: dict | None = None
    seed_proposal: dict | None = None
    initial: dict | None = None
    prediction: dict | None = None
    verdicts: list[dict] = field(default_factory=list)
    status: str = "complete"
    failure_code: str | None = None


def render(case_id, decision, messages, proposal, fields, remarks=(), *, verified=False):
    """Собрать итоговый документ с результатом программной и смысловой проверки."""
    reviewed = _review_candidate(proposal, fields, list(remarks), messages, decision.document_type)
    fields, validation = reviewed
    if remarks:
        validation.status = "needs_review"
    elif verified:
        validation.semantic_status = "passed"
    return _document_result(case_id, decision, fields, validation).model_dump(mode="json")


async def run_trial(method, scope, case, seed, llm, verifier, phase, *, threshold=.8, attempts=2):
    """Only dialogue and optional archived (decision, proposal) cross the inference boundary."""
    trial = Trial()
    candidates = []
    decisions = []
    with phase("initial_extraction"):
        if seed is None:
            base = await process_document(
                case.case_id, case.messages, None, llm, use_verifier=False, max_attempts=attempts,
                on_decision=decisions.append, on_candidate=lambda proposal, _: candidates.append(proposal))
        else:
            decision, proposal = seed
            decisions.append(decision)
            base = await process_selected_document(case.case_id, case.messages, decision, None, llm,
                                                   use_verifier=False, max_attempts=1, initial_proposal=proposal,
                                                   on_candidate=lambda p, _: candidates.append(p))
    decision = decisions[0]
    trial.decision = decision.model_dump(mode="json")
    trial.initial = trial.prediction = base.model_dump(mode="json")
    if not candidates:
        return trial

    messages, dt = case.messages, decision.document_type
    proposal = candidates[-1]
    trial.seed_proposal = proposal.model_dump(mode="json")
    prepared = prepare_fields(proposal, messages, dt)
    history = []
    for index in range(attempts):
        try:
            verdict = await first_verdict(method, messages, dt, proposal, prepared, llm, verifier, phase, threshold)
            history.append((proposal, prepared, verdict.remarks))
            trial.verdicts.append({"scores": verdict.scores, "raw": verdict.raw,
                                   "remarks": [vars(r) for r in verdict.remarks]})
            trial.prediction = render(case.case_id, decision, messages, proposal, prepared, verdict.remarks,
                                      verified=method != "P0")
            if not verdict.remarks or scope == "first-verdict" or index == attempts - 1:
                break
            if method == "P1":
                corrected = verdict.proposal
            elif method == "P2":
                with phase("disagreement_resolution"):
                    corrected = await resolve_disagreements(messages, dt, proposal, prepared, verdict, llm)
            else:
                paths = plan_repair(proposal, [r.path for r in verdict.remarks])
                with phase("targeted_repair"):
                    reply = await llm.extract(messages, dt, feedback=[str(r) for r in verdict.remarks],
                                              previous_proposal=proposal, previous_checked_fields=prepared,
                                              repair_fields=repair_roots(paths), repair_paths=paths)
                corrected = merge_repair(proposal, reply, paths)
            prepared = prepare_fields(corrected, messages, dt)
            proposal = corrected
            if method in ("P1", "P2"):
                trial.prediction = render(case.case_id, decision, messages, proposal, prepared)
                break
        except (LLMResponseError, ExtractionError) as error:
            trial.status = "invalid_verdict_or_repair"
            trial.failure_code = error.code
            if not history:
                # A failed check is an abstention, never a successful automatic acceptance.
                trial.prediction = None
            break
    if history and method not in ("P1", "P2") and trial.prediction["validation"]["semantic_status"] == "needs_review":
        fields, validation = _best_candidate(history, messages, dt)
        validation.status = "needs_review"
        trial.prediction = _document_result(case.case_id, decision, fields, validation).model_dump(mode="json")
    return trial
