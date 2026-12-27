"""Общие лимиты фактических вызовов для режимов и парного аудита."""

import asyncio
from dataclasses import dataclass

from typesafe_sdk import TypeSafeAPIConnectionError, TypeSafeAPIError

from src.providers.jev import DecisionModelClient, DecisionModelError, decision_sdk_options
from src.providers.llm import AsyncLLMExtractor
from src.verification.llm import LLMDecisionClient


class APICallBudgetError(RuntimeError):
    """Лимит исчерпан до следующего HTTP-запроса."""


@dataclass
class APICallBudget:
    """Общий счётчик HTTP-попыток, включая сетевые повторы разных клиентов."""

    maximum: int
    used: int = 0

    def __post_init__(self) -> None:
        if self.maximum < 1:
            raise ValueError("Бюджет должен быть положительным")

    def spend(self) -> None:
        """Зарезервировать одну попытку перед отправкой запроса."""
        if self.used >= self.maximum:
            raise APICallBudgetError("Бюджет API-вызовов исчерпан")
        self.used += 1


class BudgetedExtractor(AsyncLLMExtractor):
    """Извлекающая LLM, списывающая бюджет перед каждой HTTP-попыткой."""

    def __init__(self, settings, budget, **kwargs):
        super().__init__(settings, **kwargs)
        self.budget = budget
        self.sent = 0  # Запросы этого клиента: общий бюджет делят фазы, идущие одновременно.

    async def _send(self, payload):
        self.budget.spend()
        self.sent += 1
        return await super()._send(payload)


def budgeted_llm_verifier(settings, budget, *, retries):
    """Создать генеративный верификатор с общим бюджетом запросов и заданными повторами."""
    settings = settings.model_copy(update={"max_retries": retries, "rate_limit_retries": retries})
    return LLMDecisionClient(BudgetedExtractor(settings, budget), name=settings.model, capture_response=True)


class BudgetedDecisionModel(DecisionModelClient):
    """Внутренние повторы SDK выключены; каждый явный повтор расходует бюджет."""

    def __init__(self, settings, budget, *, api_retries=2):
        if not 0 <= api_retries <= 5:
            raise ValueError("Число сетевых повторов должно быть от 0 до 5")
        options = decision_sdk_options(settings, max_retries=0)
        super().__init__(options.pop("api_key"), sdk_options=options, name=settings.model)
        self.budget = budget
        self.api_retries = api_retries

    async def ainvoke(self, state, questions, response_model):
        for retry in range(self.api_retries + 1):
            self.budget.spend()
            try:
                return await super().ainvoke(state, questions, response_model)
            except DecisionModelError as error:
                # Базовый клиент скрывает ответ API через raise ... from None.
                # Контекст нужен только для политики повторов/остановки, не для отчётов.
                cause = error.__cause__ or error.__context__
                connection_failed = isinstance(cause, TypeSafeAPIConnectionError)
                retryable_status = (
                    isinstance(cause, TypeSafeAPIError)
                    and (cause.status == 408 or cause.status >= 500)
                )
                attempts_exhausted = retry == self.api_retries
                if attempts_exhausted or not (connection_failed or retryable_status):
                    raise error from cause
                await asyncio.sleep(min(2 ** retry, 30))
