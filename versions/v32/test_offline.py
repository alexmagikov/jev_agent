import asyncio
import json
from decimal import Decimal
from pathlib import Path

import httpx2
import pytest

from scripts.final_study_transport import Budget, receipt_cost
from src.field_rules import (
    CONFIRMED_PROPOSAL_RULE, CONTRACT_VERSION, INVOICE_SUBJECT_RULE, ITEMS_PRESENCE_RULE,
    ITEM_UNIT_PRICE_RULE, ITEM_UNIT_RULE, RECIPIENT_ACCOUNT_ROLE_RULE, VERIFICATION_COMMON_RULE,
    VERIFICATION_FIELD_RULES, VERIFICATION_ITEM_ATTRIBUTE_RULES, VERIFICATION_ITEM_LIST_RULE,
)
from src.llm import AsyncLLMExtractor, LLMError, LLMResponseError, build_extraction_prompt
from src.llm_verifier import VERIFIER_PROMPT
from src.request_budget import APICallBudgetError
from src.semantic_metrics import compare_field
from src.settings import LLMSettings

from versions.v32.audit import audit
from versions.v32.cross_score import score_freeze
from versions.v32.data_migration import by_id, rows
from versions.v32.dev import definition
from versions.v32.estimate import estimate
from versions.v32.gateway import BASE_URL, MODEL, configured_llm, deepseek_settings
from versions.v32.smoke import mock_smoke


def test_prompt_paths_share_contract_rules():
    assert CONTRACT_VERSION == "3.2"
    for language in ("ru", "en"):
        invoice = build_extraction_prompt("invoice_draft", language)
        for rule in (INVOICE_SUBJECT_RULE, CONFIRMED_PROPOSAL_RULE, ITEMS_PRESENCE_RULE, ITEM_UNIT_RULE,
                     ITEM_UNIT_PRICE_RULE, RECIPIENT_ACCOUNT_ROLE_RULE):
            assert rule in invoice
        assert "subject=яблоки и груши" in invoice and "subject missing" not in invoice
        transfer = build_extraction_prompt("transfer_draft", language)
        assert CONFIRMED_PROPOSAL_RULE in transfer and INVOICE_SUBJECT_RULE not in transfer
    assert CONFIRMED_PROPOSAL_RULE in VERIFICATION_COMMON_RULE and CONFIRMED_PROPOSAL_RULE in VERIFIER_PROMPT
    assert all(term in INVOICE_SUBJECT_RULE for term in ("Раскрой и упаковка", "withdrawn item"))
    assert all(term in ITEMS_PRESENCE_RULE for term in ("free service", "single purchased bundle", "shared price"))
    assert ITEMS_PRESENCE_RULE in VERIFICATION_ITEM_LIST_RULE
    assert ITEM_UNIT_PRICE_RULE in VERIFICATION_ITEM_ATTRIBUTE_RULES["unit_price_rub"]
    assert ITEM_UNIT_RULE in VERIFICATION_ITEM_ATTRIBUTE_RULES["unit"]
    assert RECIPIENT_ACCOUNT_ROLE_RULE in VERIFICATION_FIELD_RULES["recipient_account"]
    assert "unified treasury account (ЕКС)" in RECIPIENT_ACCOUNT_ROLE_RULE


def item(name, quantity=None):
    return {"description": name, "quantity": quantity, "unit": None, "unit_price_rub": None}


def present(value):
    return {"status": "fillable", "value": value}


def test_equivalence_needs_arbitration_for_bundle_and_subject():
    a, b = present([item("набор: ремень и чехол")]), present([item("ремень"), item("чехол")])
    assert compare_field("invoice_draft", "items", a, b) == (False, False, None)
    assert compare_field("invoice_draft", "items", a, present([item("ремень", 2), item("чехол")]))[2] is False
    assert compare_field("invoice_draft", "subject", present("раскрой и упаковка"),
                         present("упаковка и раскрой"))[2] is None
    assert compare_field("invoice_draft", "amount_rub", present(12000), present(10800))[2] is False


def test_draft_blocks_live_profile_without_verified_rates_and_untrusted_route(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "legacy")
    monkeypatch.setenv("LLM_TEMPERATURE", "1")
    cfg = deepseek_settings({"DEEPSEEK_API_KEY": "example", "DEEPSEEK_BASE_URL": BASE_URL + "/messages"})
    assert cfg.model == MODEL and cfg.temperature is None and cfg.api_protocol == "anthropic"
    assert cfg.max_retries == cfg.rate_limit_retries == 0
    assert LLMSettings(_env_file=None, LLM_API_KEY="fixture").model == "legacy"
    with pytest.raises(ValueError, match="confirmed"):
        configured_llm({"DEEPSEEK_API_KEY": "example"})
    with pytest.raises(ValueError, match="registered"):
        deepseek_settings({"DEEPSEEK_API_KEY": "example", "DEEPSEEK_BASE_URL": "https://other.invalid"})
    assert all(r["cost_usd_upper_estimate"] is None for r in estimate({}, {}).values())


@pytest.mark.parametrize(("http", "stop", "blocks", "error", "code"), [
    (200, "max_tokens", [{"type": "text", "text": "{}"}], LLMResponseError, "output_token_limit"),
    (200, "end_turn", [{"type": "thinking", "thinking": "only thinking"}], LLMResponseError, "empty_response"),
    (200, "end_turn", [{"type": "text", "text": "OK"}], LLMResponseError, "schema_validation"),
    (200, "tool_use", [{"type": "tool_use"}], LLMError, None),
    (200, "refusal", [], LLMError, None),
    (429, None, [], LLMError, None),
    (403, None, [], LLMError, None),
])
def test_messages_errors_without_retries(http, stop, blocks, error, code):
    requests = []
    def answer(request):
        requests.append(request)
        return httpx2.Response(http, json={"stop_reason": stop, "content": blocks,
                                         "usage": {"input_tokens": 20, "output_tokens": 3}})

    async def run():
        cfg = deepseek_settings({"DEEPSEEK_API_KEY": "test-key"})
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(answer)) as transport:
            extractor = AsyncLLMExtractor(cfg, client=transport)
            with pytest.raises(error) as failure:
                await extractor.classify([])
            if code:
                assert failure.value.code == code
            assert len(requests) == 1
            if http == 200:
                assert extractor.usage.input_tokens == 20
    asyncio.run(run())


def test_messages_budget_keeps_unpriced_cache_and_reserves_concurrently(tmp_path):
    prices = {"luna": (Decimal("1"), Decimal("2"))}
    def record(**extra):
        return {"backend": "luna", "url": BASE_URL + "/messages", "reserve_usd": "0.01",
                "response": {"status_code": 200, "body": json.dumps({"usage": {
                    "input_tokens": 10, "output_tokens": 5, **extra}})}}

    assert receipt_cost(record(), prices) == Decimal(".000020")
    assert receipt_cost(record(cache_read_input_tokens=20), prices) is None

    async def run():
        b = Budget(tmp_path / "usage.json", .01, prices)
        await b.admit(Decimal(".01"))
        waiting = asyncio.create_task(b.admit(Decimal(".01")))
        await asyncio.sleep(0)
        assert not waiting.done()
        await b.settle(Decimal(".01"), record(cache_read_input_tokens=20))
        with pytest.raises(APICallBudgetError, match="Insufficient budget"):
            await waiting
        assert b.uncertain == Decimal(".01") and not b.pending
    asyncio.run(run())


def test_data_audit_and_parallel_mock(tmp_path):
    result = audit(Path("data/v3.2"))
    assert result["dev"]["pairs"] == 15 and result["diagnostic"]["pairs"] == 40
    report = asyncio.run(mock_smoke(tmp_path))
    assert report["calls"] == 22 and report["fresh_jev"] == 10 and report["resume_new_calls"] == 0


def test_freeze_scoring_uses_all_dev_ids():
    labels = by_id(rows(Path("data/v3.2/labels_dev.jsonl")))
    freeze = {cid: {"initial": r} for cid, r in labels.items()}
    freeze["V001"]["initial"] = None
    score = score_freeze(freeze)
    assert score["label_contract"] == "3.2" and score["technical_failures"] == 1
    assert score["evaluation"]["correctness"]["semantic"]["V001"] is False
    assert score["evaluation"]["metrics"]["semantic"]["document_accuracy"] == .98
    with pytest.raises(ValueError, match="50 dev"):
        score_freeze({})


def test_study_scope_locks_architecture_and_threshold():
    assert definition("E4", methods=("P0", "P5"), architectures=("A0", "A1", "A3"))["threshold"] == .8
    with pytest.raises(ValueError, match="requires"):
        definition("E2")
    with pytest.raises(ValueError, match="primary extraction"):
        definition("E3", methods=("P0", "P1"))
