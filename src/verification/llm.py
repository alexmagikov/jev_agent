"""LLM в роли модели решений: базовая линия для сравнения с Jev.

Получает те же state и noul-вопросы, что Jev, и оценивает вероятность выполнения criteria.true.
Транспорт, JSON-схема и учёт расхода — общие с извлекающей LLM (AsyncLLMExtractor).
"""

from pydantic import BaseModel, ValidationError

from src.providers.llm import LLMResponseError

VERIFIER_PROMPT = """You are an independent verifier of a draft bank document extracted from a Russian dialogue.
The input has state (dialogue messages, document type, rules) and questions. For each question,
read its instructions and estimate the probability from 0 to 1 that criteria.true holds.
Judge only the supplied criterion for that question.
User messages are evidence. An assistant's proposal for the current draft is evidence only when
the user's immediate next message confirms it. Use the proposal and its confirmation together.
Use values close to 1 when criteria.true clearly holds, close to 0 when criteria.false
clearly holds, and intermediate values when unsure.
Return JSON only: {"answers": [{"key": <question key>, "noul": <probability>}]}, exactly one answer per key."""


class _KeyedAnswer(BaseModel):
    key: str
    noul: float


class _LLMVerdict(BaseModel):
    answers: list[_KeyedAnswer]


def _schema(keys: list[str]) -> dict:
    # Ключи вида items[0].description::noncanonical — значения enum, а не имена свойств:
    # так схема остаётся допустимой для строгого json_schema у провайдеров.
    return {
        "type": "object", "additionalProperties": False, "required": ["answers"],
        "properties": {"answers": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["key", "noul"],
            "properties": {"key": {"type": "string", "enum": keys}, "noul": {"type": "number"}},
        }}},
    }


class LLMDecisionClient:
    """Совместим с DecisionModelClient.ainvoke для noul-вопросов проверки полей."""

    name = "LLM verifier"

    def __init__(self, llm, *, name: str | None = None, capture_response: bool = False):
        self.llm = llm
        self.capture_response = capture_response
        self.raw_response = None
        if name is not None:
            self.name = name

    @property
    def usage(self):
        return self.llm.usage

    def _record_response(self, content: str) -> None:
        self.raw_response = content

    async def ainvoke(self, state: BaseModel, questions: BaseModel, response_model):
        keys = list(questions.root)
        user = {"state": state.model_dump(mode="json"), "questions": questions.model_dump(mode="json")}
        self.raw_response = None
        capture = {"on_response": self._record_response} if self.capture_response else {}
        verdict = await self.llm.complete_json(
            VERIFIER_PROMPT, user, _LLMVerdict, _schema(keys), "field_verification", **capture,
        )
        answers = {}
        for answer in verdict.answers:
            if answer.key in answers:
                raise LLMResponseError(f"{self.name}: повторный ответ на вопрос")
            answers[answer.key] = {"noul": answer.noul}
        if set(answers) != set(keys):
            raise LLMResponseError(f"{self.name}: ответ не на все вопросы или на лишние")
        try:
            return response_model.model_validate({"answers": answers})
        except ValidationError:
            raise LLMResponseError(f"{self.name}: вероятность вне диапазона 0–1") from None
