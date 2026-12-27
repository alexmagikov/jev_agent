"""LLM в роли модели решений: те же вопросы, что у Jev, ответ — вероятность ошибки; без API."""

import asyncio

import pytest

from src.cases.document_type import DocumentMessage
from src.providers.llm import LLMResponseError
from src.verification.llm import VERIFIER_PROMPT, LLMDecisionClient
from src.verification.checks import NoulQuestion, VerificationQuestions, VerificationResponse, VerificationState

QUESTIONS = VerificationQuestions({
    "amount_rub::value_wrong": NoulQuestion(instructions={"question": "Is amount wrong?"},
                                            criteria={"true": "wrong", "false": "right"}),
    "items[0].description::noncanonical": NoulQuestion(instructions={"question": "Is it noncanonical?"},
                                                       criteria={"true": "yes", "false": "no"}),
})
STATE = VerificationState(messages=[DocumentMessage(id="m1", role="user", text="Счёт на 100 рублей")],
                          document_type="invoice_draft", rules="rules")


class FakeLLM:
    """Записывает запрос и возвращает подготовленные ответы вместо HTTP."""

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    async def complete_json(self, system, user, response_model, schema, schema_name):
        self.calls.append({"system": system, "user": user, "schema": schema, "name": schema_name})
        return response_model.model_validate({"answers": self.answers})


def ask(fake):
    return asyncio.run(LLMDecisionClient(fake, name="qwen").ainvoke(STATE, QUESTIONS, VerificationResponse))


def test_llm_gets_the_same_state_and_questions_as_jev_and_returns_probabilities():
    fake = FakeLLM([{"key": "amount_rub::value_wrong", "noul": 0.9},
                    {"key": "items[0].description::noncanonical", "noul": 0.1}])
    response = ask(fake)
    assert {key: answer.noul for key, answer in response.answers.items()} == {
        "amount_rub::value_wrong": 0.9, "items[0].description::noncanonical": 0.1}
    [call] = fake.calls
    assert call["system"] == VERIFIER_PROMPT
    assert call["user"]["state"] == STATE.model_dump(mode="json")
    assert call["user"]["questions"] == QUESTIONS.model_dump(mode="json")
    # Ключи с точками и скобками идут как значения enum, а не как имена свойств схемы.
    key_schema = call["schema"]["properties"]["answers"]["items"]["properties"]["key"]
    assert key_schema["enum"] == list(QUESTIONS.root)


@pytest.mark.parametrize("answers", [
    [{"key": "amount_rub::value_wrong", "noul": 0.9}],
    [{"key": "amount_rub::value_wrong", "noul": 0.9}, {"key": "amount_rub::value_wrong", "noul": 0.2},
     {"key": "items[0].description::noncanonical", "noul": 0.1}],
])
def test_missing_or_duplicate_answers_are_rejected(answers):
    with pytest.raises(LLMResponseError):
        ask(FakeLLM(answers))


def test_probability_outside_zero_one_is_rejected():
    with pytest.raises(LLMResponseError):
        ask(FakeLLM([{"key": "amount_rub::value_wrong", "noul": 1.5},
                     {"key": "items[0].description::noncanonical", "noul": 0.1}]))


def test_budgeted_transport_captures_response_and_never_resends():
    import json
    from types import MethodType

    from src.providers.budget import APICallBudget, APICallBudgetError, BudgetedExtractor, budgeted_llm_verifier
    from src.settings import LLMSettings

    raw = json.dumps({"answers": [{"key": key, "noul": .2} for key in QUESTIONS.root]})
    sent = []

    async def transport(self, payload):
        sent.append(json.loads(payload["messages"][-1]["content"]))
        self.usage.responses += 1
        return json.dumps({
            "choices": [{"message": {"content": raw}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 10},
        }).encode()

    async def run():
        from unittest.mock import patch
        from src.providers.llm import AsyncLLMExtractor

        settings = LLMSettings(_env_file=None, LLM_MODEL="fake-luna", LLM_API_KEY="fake",
                               LLM_RESPONSE_FORMAT="json_object",
                               LLM_INPUT_PRICE_PER_MILLION=.1, LLM_OUTPUT_PRICE_PER_MILLION=.5)
        budget = APICallBudget(1)
        client = budgeted_llm_verifier(settings, budget, retries=0)
        assert isinstance(client.llm, BudgetedExtractor)
        with patch.object(AsyncLLMExtractor, "_send", transport):
            response = await client.ainvoke(STATE, QUESTIONS, VerificationResponse)
            assert all(answer.error_probability == .8 for answer in response.answers.values())
            assert client.raw_response == raw
            assert client.usage.input_tokens == 40
            assert client.usage.output_tokens == 10
            assert client.usage.estimated_cost == pytest.approx(.000009)
            with pytest.raises(APICallBudgetError):
                await client.ainvoke(STATE, QUESTIONS, VerificationResponse)
        assert client.llm.sent == budget.used == 1

    asyncio.run(run())
    assert sent == [{"state": STATE.model_dump(mode="json"), "questions": QUESTIONS.model_dump(mode="json")}]


def test_ranking_metrics_average_precision_groups_ties():
    from archive.scripts.history.run_controlled_probes import ranking_metrics

    assert ranking_metrics([(.9, True), (.9, False), (.5, False)]) == {
        "roc_auc": .75, "average_precision": .5,
    }
    assert ranking_metrics([]) == {"roc_auc": None, "average_precision": None}
