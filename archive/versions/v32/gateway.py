"""DeepSeek Messages profile using the existing extractor, verifier and repair client."""

import json
import os
from pathlib import Path
from collections.abc import Mapping
from decimal import Decimal
from urllib.parse import urlsplit

from src.settings import LLMSettings

BASE_URL = "https://claude.gigaparsers.ru/v1"
MODEL = "deepseek-v4.1-flash"


def deepseek_settings(env: Mapping[str, str] | None = None, rates=None) -> LLMSettings:
    env = os.environ if env is None else env
    # The original CLI accepted arbitrary URLs. This profile supports one explicit route.
    base = env.get("DEEPSEEK_BASE_URL", BASE_URL).rstrip("/").removesuffix("/messages")
    host = urlsplit(base)
    if base != BASE_URL or host.username or host.password:
        raise ValueError(f"DEEPSEEK_BASE_URL must use the registered gateway {BASE_URL}")
    model = env.get("DEEPSEEK_MODEL", MODEL)
    if model != MODEL:
        raise ValueError(f"DEEPSEEK_MODEL must be {MODEL}")
    key = env.get("DEEPSEEK_API_KEY")
    if not key:
        raise ValueError("DEEPSEEK_API_KEY must be supplied in the process environment")
    if rates is None:
        rates = tuple(env.get("DEEPSEEK_" + key) for key in ("INPUT_PRICE_PER_MILLION", "OUTPUT_PRICE_PER_MILLION"))
    return LLMSettings(_env_file=None, **{
        "LLM_API_KEY": key, "LLM_MODEL": model, "LLM_BASE_URL": base,
        "LLM_API_PROTOCOL": "anthropic", "LLM_PROMPT_LANGUAGE": "ru",
        "LLM_RESPONSE_FORMAT": "text", "LLM_JSON_MODE": False,
        "LLM_OPENCODE_SESSION": env.get("DEEPSEEK_OPENCODE_SESSION"),
        "LLM_MAX_OUTPUT_TOKENS": int(env.get("DEEPSEEK_MAX_OUTPUT_TOKENS", "4096")),
        "LLM_TIMEOUT_SECONDS": float(env.get("DEEPSEEK_TIMEOUT_SECONDS", "120")),
        "LLM_TEMPERATURE": None, "LLM_MAX_RETRIES": 0, "LLM_RATE_LIMIT_RETRIES": 0,
        "LLM_MIN_REQUEST_INTERVAL_SECONDS": 7.5,
        "LLM_INPUT_PRICE_PER_MILLION": float(rates[0]) if rates[0] is not None else None,
        "LLM_OUTPUT_PRICE_PER_MILLION": float(rates[1]) if rates[1] is not None else None,
    })


def routerai_settings(env=None) -> LLMSettings:
    """RouterAI variant of the registered DeepSeek model."""
    env = os.environ if env is None else env
    key = env.get("ROUTERAI_API_KEY") or env.get("ROUTER_AI_API_KEY")
    if not key:
        raise ValueError("ROUTERAI_API_KEY must be supplied in the process environment")
    return LLMSettings(
        _env_file=None, LLM_API_KEY=key, LLM_MODEL="deepseek/deepseek-v4.1-flash",
        LLM_BASE_URL="https://routerai.ru/api/v1", LLM_API_PROTOCOL="openai",
        LLM_PROMPT_LANGUAGE="ru", LLM_RESPONSE_FORMAT="text", LLM_JSON_MODE=False,
        LLM_TOKEN_LIMIT_PARAMETER="max_tokens", LLM_MAX_OUTPUT_TOKENS=4096,
        LLM_TEMPERATURE=None, LLM_TIMEOUT_SECONDS=120, LLM_MAX_RETRIES=0,
        LLM_RATE_LIMIT_RETRIES=0, LLM_MIN_REQUEST_INTERVAL_SECONDS=0,
    )


def confirmed_rates(rate_card, provider):
    card = rate_card.get(provider, {})
    if not card.get("source") or not card.get("verified_on"):
        raise ValueError(f"Missing confirmed USD tariffs for {provider}")
    try:
        values = tuple(Decimal(str(card[key])) for key in ("input_per_million", "output_per_million"))
    except (KeyError, ArithmeticError, ValueError):
        raise ValueError(f"Invalid confirmed USD tariffs for {provider}") from None
    if any(not v.is_finite() or v < 0 for v in values):
        raise ValueError(f"Invalid confirmed USD tariffs for {provider}")
    return values


def configured_llm(env=None, *, rate_card=None):
    """Select a profile without mutating the legacy settings or .env file."""
    env = os.environ if env is None else env
    provider = env.get("JEV_V32_LLM_PROVIDER", "deepseek")
    if provider == "luna":
        return LLMSettings()
    if provider != "deepseek":
        raise ValueError("JEV_V32_LLM_PROVIDER must be deepseek or luna")
    # The project CLI can make paid calls, so it must halt before constructing a client.
    if rate_card is None and (path := env.get("JEV_V32_RATE_CARD")):
        rate_card = json.loads(Path(path).read_text())
    return deepseek_settings(env, confirmed_rates(rate_card or {}, provider))
