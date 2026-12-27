"""Publish a token/request envelope. Calculate dollars only from a route-specific rate card."""

import argparse
import asyncio
import json
from decimal import Decimal
from pathlib import Path

import httpx2

from src.field_rules import CONTRACT_VERSION
from src.llm import AsyncLLMExtractor, LLMResponseError
from src.main import load_cases
from src.settings import LLMSettings

from versions.v32.data_migration import ROOT, by_id, rows
from versions.v32.gateway import confirmed_rates, deepseek_settings

CELLS = {"E1": ("luna", "3.1"), "E2": ("deepseek", "3.1"),
         "E3": ("luna", "3.2"), "E4": ("deepseek", "3.2")}
MILLION = Decimal(1_000_000)


def estimate(rate_card, envelope):
    result = {}
    for cell, (provider, contract) in CELLS.items():
        usage = envelope.get(cell, {})
        maximums = (usage.get("input_token_upper"), usage.get("output_token_upper"))
        rates = None
        try:
            rates = confirmed_rates(rate_card, provider)
        except ValueError:
            pass
        priced = rates and all(type(n) is int and n >= 0 for n in maximums)
        cost = sum(n * r for n, r in zip(maximums, rates, strict=True)) / MILLION if priced else None
        result[cell] = {"provider": provider, "contract": contract, "dialogues": 50,
                        "classifications_nominal": 50, "extractions_nominal": 46,
                        "absolute_logical_call_cap": 200,
                        "cost_usd_upper_estimate": str(cost) if cost is not None else None,
                        "input_token_upper": maximums[0], "output_token_upper": maximums[1]}
    return result


async def measure_nominal_wire(cell):
    provider, contract = CELLS[cell]
    if contract != CONTRACT_VERSION:
        raise ValueError(f"{cell} requires the {contract} runtime")
    classification, extraction = [], []
    work = classification

    def capture(request):
        work.append(len(request.content))
        payload = {"stop_reason": "max_tokens", "content": []} if provider == "deepseek" else {
            "choices": [{"finish_reason": "length", "message": {"content": ""}}]}
        return httpx2.Response(200, json=payload)

    cfg = (deepseek_settings({"DEEPSEEK_API_KEY": "offline"}).model_copy(
        update={"min_request_interval_seconds": 0}) if provider == "deepseek" else
           LLMSettings(_env_file=None, LLM_API_KEY="offline", LLM_MODEL="gpt-6-luna",
                       LLM_API_PROTOCOL="openai", LLM_PROMPT_LANGUAGE="ru", LLM_RESPONSE_FORMAT="json_object",
                       LLM_MAX_OUTPUT_TOKENS=4096, LLM_MAX_RETRIES=0, LLM_RATE_LIMIT_RETRIES=0,
                       LLM_BASE_URL="https://api.openai.com/v1", LLM_TEMPERATURE=None,
                       LLM_TOKEN_LIMIT_PARAMETER="max_completion_tokens"))
    path = ROOT / "data/v3.2"
    cases = load_cases(path / "cases_dev.jsonl", "dev")
    labels = by_id(rows(path / "labels_dev.jsonl"))
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(capture)) as transport:
        llm = AsyncLLMExtractor(cfg, client=transport)
        for case in cases:
            work = classification
            try:
                await llm.classify(case.messages)
            except LLMResponseError as error:
                if error.code != "output_token_limit":
                    raise
            doc_type = labels[case.case_id]["document_type"]
            if doc_type == "none":
                continue
            work = extraction
            try:
                await llm.extract(case.messages, doc_type)
            except LLMResponseError as error:
                if error.code != "output_token_limit":
                    raise
    if len(classification) != 50 or len(extraction) != 46:
        raise ValueError("Unexpected nominal dry-run requests")
    return {"by_stage": {phase: {"requests": len(sizes), "body_bytes_total": sum(sizes),
                                  "max_body_bytes": max(sizes)}
                         for phase, sizes in (("classification", classification), ("extraction", extraction))},
            "input_token_upper": sum(2 * n + 8192 for n in classification + extraction),
            "output_token_upper": (len(classification) + len(extraction)) * cfg.max_output_tokens,
            "scope": "Nominal local reservation proxy, excluding retries. No API tokenizer was called."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rates", type=Path)
    parser.add_argument("--envelope", type=Path)
    parser.add_argument("--measure", choices=CELLS)
    args = parser.parse_args()
    load = lambda file: json.loads(file.read_text()) if file else {}
    if args.measure:
        print(json.dumps(asyncio.run(measure_nominal_wire(args.measure)), indent=2))
    else:
        print(json.dumps(estimate(load(args.rates), load(args.envelope)), indent=2))
