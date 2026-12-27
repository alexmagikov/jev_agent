"""Replay archived Luna extraction and run the paired DeepSeek/Jev dev experiment."""
import argparse
import asyncio
import json
import os
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import httpx2
from typesafe_sdk import AsyncTypeSafeClient

from scripts.shared.audit_jev import AuditDecisionModel
from archive.scripts.history.resume_live_verifier_comparison import RecoveryBudget
from archive.scripts.history.run_live_e2e_dev import E2EJournal
from archive.scripts.history.run_live_verifier_comparison import ConcurrentJournal, rates_for
from archive.scripts.history.run_research import DEFAULT_SEED, ROOT, load_inputs
from src.providers.jev import decision_sdk_options
from src.extraction.fields import prepare_fields
from src.providers.llm import LLMError, LLMResponseError
from src.research.journal import ResearchExtractor, ResearchJournal, read_json, write_json
from src.research.methods import run_trial
from src.providers.budget import APICallBudgetError
from src.run_artifacts import input_fingerprint, public_settings
from src.schemas.extraction_schemas import ExtractionError, ExtractionProposal
from src.settings import DecisionModelSettings, LLMSettings

ARCHIVE = ROOT / "experiments/jev-live-e2e-dev-20261205-r1"
PROFILE = ROOT / "archive/configs/deepseek-routerai-dev.env.example"
ROUTER = "https://routerai.ru/api/v1"
RUB_CAP = 65


class Replay(ResearchExtractor):
    async def _request(self, payload):
        if payload != self.saved_payload:
            raise ValueError("Archived Luna request differs from the current payload")
        return self.saved_content


class NonReasoningExtractor(ResearchExtractor):
    async def _request(self, payload):
        return await super()._request({**payload, "reasoning": {"enabled": False}})


def router_charge(body, reply=None):
    payload = json.loads(body)
    if reply and reply["status_code"] in (400, 401, 402, 403, 404, 429):
        return 0.
    usage = json.loads(reply["body"]).get("usage", {}) if reply and reply["status_code"] == 200 else {}
    return (16 * usage.get("prompt_tokens", 2 * len(body.encode()) + 8192)
            + 50 * usage.get("completion_tokens", payload["max_tokens"])) / 1e6


class RouterJournal(ConcurrentJournal):
    async def on_request(self, request):
        body = (await request.aread()).decode()
        committed = sum(router_charge(record["request_body"], record["response"]) for record in self.requests())
        if committed + router_charge(body) > RUB_CAP:
            raise APICallBudgetError("DeepSeek ruble budget exhausted")
        await ResearchJournal.on_request(self, request)

    on_response = ResearchJournal.on_response


def sources():
    args = SimpleNamespace(sample="natural", fresh=False, seed_trace=DEFAULT_SEED)
    jobs, labels, inputs = load_inputs(args)
    archived = {}
    for path in sorted((ARCHIVE / "requests").glob("*.json")):
        row = read_json(path)
        if row["phase"] != "independent_extraction" or not row["trial"].endswith("-P2"):
            continue
        reply = row["response"]
        if reply is not None and reply["status_code"] == 200:
            cid = row["trial"].split("-")[1]
            if cid in archived:
                raise ValueError("Duplicate successful Luna extraction")
            archived[cid] = (path, row)
    if archived.keys() != {job.case.case_id for job in jobs if job.seed[1] is not None}:
        raise ValueError("Archive differs from classified dev cohort")
    return jobs, labels, inputs, archived


def valid_seed(job, proposal):
    decision = job.seed[0]
    prepare_fields(proposal, job.case.messages, decision.document_type)
    return proposal.model_dump(mode="json")


def verify_router_response(reply):
    payload = json.loads(reply["body"])
    msg = payload["choices"][0]["message"]
    tokens = payload["usage"].get("completion_tokens_details", {}) or {}
    if tokens.get("reasoning_tokens") not in (0, None) or any(
        msg.get(k) for k in ("reasoning", "reasoning_details", "reasoning_content")
    ):
        raise ValueError("RouterAI returned reasoning despite the explicit disable flag")
    if not payload.get("model", "").startswith("deepseek/deepseek-v4.1-flash"):
        raise ValueError("Unexpected RouterAI model returned")
    provider = payload.get("provider")
    if provider and "deepinfra" not in str(provider).lower():
        raise ValueError("Unexpected RouterAI provider returned")
    return {"model": payload["model"], "provider": provider, "reasoning_tokens": tokens.get("reasoning_tokens")}


async def extract_all(output, jobs, archive, luna_settings, deep_settings, smoke_only):
    (output / "deepseek").mkdir(exist_ok=True)
    journal = RouterJournal(output / "deepseek", 48, None)
    inputs = output / "initial"
    inputs.mkdir(exist_ok=True)
    async with httpx2.AsyncClient(event_hooks=journal.hooks) as http:
        deep = NonReasoningExtractor(deep_settings, journal, client=http)
        smoke = {}
        for job in jobs:
            if job.seed[1] is not None:
                smoke.setdefault(job.seed[0].document_type, job)
        async def extract_one(arm, job):
            cid = job.case.case_id
            path = inputs / f"{arm}-{cid}.json"
            if path.exists():
                return read_json(path)
            decision, old = job.seed
            row = {"case_id": cid, "proposal": None, "failure": None, "elapsed_seconds": None}
            if old is not None:
                journal.trial = f"{arm}-{cid}"
                extractor = Replay(luna_settings, journal) if arm == "luna" else deep
                if arm == "luna":
                    _, archived = archive[cid]
                    extractor.saved_payload = json.loads(archived["request_body"])
                    extractor.saved_content = json.loads(archived["response"]["body"])["choices"][0]["message"]["content"]
                    row["elapsed_seconds"] = archived["response"]["elapsed_seconds"]
                started = perf_counter()
                try:
                    with journal.phase("initial_extraction"):
                        proposal = await extractor.extract(job.case.messages, decision.document_type)
                    row["proposal"] = valid_seed(job, proposal)
                except (ExtractionError, LLMResponseError) as error:
                    row["failure"] = error.code
                except LLMError as error:
                    row["failure"] = f"http_{error.status_code}" if error.status_code else type(error).__name__
                if arm == "deepseek":
                    row["elapsed_seconds"] = perf_counter() - started
                    replies = [entry["response"] for entry in journal.requests() if entry["trial"] == journal.trial]
                    reply = replies[-1] if replies else None
                    if reply and reply["status_code"] == 200:
                        row["provider"] = verify_router_response(reply)
                    elif reply and reply["status_code"] in (400, 401, 402, 403, 404, 429):
                        row["failure"] = f"http_{reply['status_code']}"
                        write_json(path, row)
                        raise ValueError(f"{cid}: RouterAI returned HTTP {reply['status_code']}")
            write_json(path, row)
            return row

        for job in smoke.values():
            row = await extract_one("deepseek", job)
            print(f"Smoke {job.case.case_id}: {row.get('provider')} / {row['failure']}", flush=True)
            if row["failure"] or row["proposal"] is None:
                raise ValueError("DeepSeek smoke did not pass the common validation")
        if smoke_only:
            return
        for offset in range(0, len(jobs), 5):
            batch = jobs[offset:offset+5]
            await asyncio.gather(*(extract_one(arm, job) for job in batch for arm in ("luna", "deepseek")))
            print(f"Initial extraction: {offset+len(batch)}/{len(jobs)} dialogues", flush=True)


async def verify_all(output, jobs, luna, decision, retry_unanswered):
    trials = output / "trials"
    trials.mkdir(exist_ok=True)
    budget_path = output / "budget.json"
    prior = read_json(budget_path) if budget_path.exists() else {"reported_usd": 0, "reserved_or_unknown_usd": 0}
    budget = RecoveryBudget(budget_path, rates_for((luna, decision)), prior)
    journal = E2EJournal(output, 300, budget)
    async with (httpx2.AsyncClient(event_hooks=journal.hooks) as llm_http,
                httpx2.AsyncClient(event_hooks=journal.hooks) as jev_http,
                AsyncTypeSafeClient(**decision_sdk_options(decision, max_retries=0), http_client=jev_http) as sdk):
        repair = ResearchExtractor(luna, journal, client=llm_http)
        jev = AuditDecisionModel(sdk)
        jev.name = decision.model
        limiter = asyncio.Semaphore(5)

        async def one(job, arm):
            cid = job.case.case_id
            key = f"{arm}-{cid}"
            path = trials / f"{key}.json"
            async with limiter:
                if budget.stop:
                    return
                if path.exists():
                    if not retry_unanswered:
                        return
                    old = read_json(path)
                    attempts = [r for r in journal.requests() if r["trial"] == key]
                    if (old["failure_code"] != "TypeSafeAPITimeoutError" or len(attempts) != 1
                            or attempts[0]["phase"] != "verification" or attempts[0]["response"] is not None):
                        return
                    recovery = output / "unanswered-trials"
                    recovery.mkdir(exist_ok=True)
                    write_json(recovery / path.name, old)
                initial = read_json(output / "initial" / f"{key}.json")
                row = {"case_id": cid, "method": arm, "variant": "natural",
                       "status": "invalid_initial", "failure_code": initial["failure"],
                       "initial": None, "prediction": None, "verdicts": []}
                if not initial["failure"]:
                    data = initial["proposal"]
                    seed = job.seed[0], ExtractionProposal.model_validate(data) if data is not None else None
                    journal.trial = key
                    started = perf_counter()
                    try:
                        result = await run_trial("P5", "end-to-end", job.case, seed, repair, jev,
                                                 journal.phase, threshold=.8, attempts=2)
                    except APICallBudgetError:
                        journal.hold_unanswered()
                        return
                    except Exception as error:
                        journal.hold_unanswered()
                        row.update(status="technical_verification_failure", failure_code=type(error).__name__)
                        baseline = await run_trial("P0", "end-to-end", job.case, seed, repair, jev, journal.phase)
                        row["initial"] = baseline.initial
                    else:
                        row.update(asdict(result))
                    row["elapsed_seconds"] = perf_counter() - started
                write_json(path, row)

        for index in range(0, len(jobs), 10):
            await asyncio.gather(*(one(job, arm) for job in jobs[index:index+10] for arm in ("luna", "deepseek")))
            print(f"P5 checkpoints: {len(list(trials.glob('*.json')))}/100", flush=True)
            if budget.stop:
                break


async def run(output, smoke_only, retry_unanswered=False):
    jobs, _, paths, archived = sources()
    previous = read_json(ARCHIVE / "config.json")
    luna = LLMSettings().model_copy(update=previous["llm"] | {"timeout_seconds": 60})
    decision = DecisionModelSettings().model_copy(update=previous["decision"] | {"timeout_seconds": 60})
    key = os.getenv("ROUTERAI_API_KEY") or decision.api_key.get_secret_value()
    deep = LLMSettings(_env_file=PROFILE).model_copy(update={
        "api_key": type(decision.api_key)(key), "base_url": ROUTER,
    })
    config = {"inputs": [input_fingerprint(p) for p in paths],
              "archive": [input_fingerprint(p) for p, _ in archived.values()],
              "luna": public_settings(luna), "decision": public_settings(decision), "deepseek": public_settings(deep),
              "threshold": .8, "deepseek_cap_rub": RUB_CAP,
              "deepseek_uncached_rub_per_million": [16, 50], "reasoning": {"enabled": False}}
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError("Experiment configuration changed")
    write_json(config_path, config)
    await extract_all(output, jobs, archived, luna, deep, smoke_only)
    if not smoke_only:
        await verify_all(output, jobs, luna, decision, retry_unanswered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--retry-unanswered", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.output_dir, args.smoke_only, args.retry_unanswered))
