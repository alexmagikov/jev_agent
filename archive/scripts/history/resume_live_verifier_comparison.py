"""Continue the same dev run from its live request checkpoints, keeping all prompts and scores."""
import argparse
import asyncio
import json
from contextlib import AsyncExitStack
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from time import perf_counter

import httpx2
from typesafe_sdk import AsyncTypeSafeClient, TypeSafeAPIConnectionError

from archive.scripts.history.analyze_live_verifier_comparison import classify_request
from scripts.shared.audit_jev import AuditDecisionModel
from archive.experiments.run_final_verifier import PROFILE, pinned_settings, verify_source_lock
from archive.scripts.history.run_live_verifier_comparison import (
    CAP, METHODS, PORTION, ConcurrentJournal, DollarBudget, arguments, rates_for,
)
from archive.scripts.history.run_research import config_for, load_inputs, request_ceiling, result_rows, schedule
from src.providers.jev import decision_sdk_options
from src.verification.hybrid import HybridVerifier, JevTypedClient, LunaTypedClient, checked_answers
from src.providers.llm import LLMResponseError, LLMUnavailableError
from src.verification.llm import LLMDecisionClient
from src.research.journal import ResearchExtractor, ResearchJournal, read_json, write_json
from src.research.methods import run_trial
from src.providers.budget import APICallBudgetError
from src.run_artifacts import input_fingerprint
from src.verification.checks import VerificationError

WORKERS = 6


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON properties in provider reply")
    return result


def decode_luna_answers(content, questions):
    """Normalize documented keys/arrays without manufacturing or changing probabilities."""
    envelope = json.loads(content, object_pairs_hook=unique_object)
    if not isinstance(envelope, dict):
        raise ValueError("Expected object")
    rows = envelope.get("answers", envelope)
    if isinstance(rows, dict):
        pairs = list(rows.items())
    else:
        pairs = []
        for row in rows:
            identifiers = [row[name] for name in ("key", "question_id", "id") if name in row]
            if len(identifiers) != 1:
                raise ValueError("Missing or repeated question identifier fields")
            pairs.append((identifiers[0], row))
    indexed = unique_object(pairs)
    if set(indexed) != set(questions):
        raise ValueError("Answer set does not match request")
    parsed = {}
    for key, row in indexed.items():
        fields = {k: v for k, v in row.items() if k not in ("key", "question_id", "id")}
        aliases = fields.keys() & {"values", "probabilities"}
        if aliases and (len(aliases) != 1 or len(fields) != 1):
            raise ValueError("Conflicting probability containers")
        values = fields[next(iter(aliases))] if aliases else fields
        if isinstance(values, list):
            items = []
            for entry in values:
                names = [entry[name] for name in ("label", "option") if name in entry]
                if len(names) != 1:
                    raise ValueError("Invalid option identifier")
                items.append((names[0], entry["probability"]))
            values = unique_object(items)
        if questions[key]["type"] == "noul":
            if set(values) != {"noul"}:
                raise ValueError("Unexpected Noul fields")
            parsed[key] = {"noul": values["noul"]}
        else:
            parsed[key] = {"probabilities": values}
    return checked_answers(questions, parsed)


def openai_content(record):
    reply = json.loads(record["response"]["body"])["choices"][0]
    if reply["finish_reason"] != "stop" or reply["message"].get("refusal"):
        raise ValueError("Unusable provider response")
    return reply["message"]["content"]


def saved_payload(record):
    body = json.loads(record["request_body"])
    if "state" in body:
        return body["state"], body["questions"]
    embedded = json.loads(body["messages"][-1]["content"])
    return embedded["state"], embedded["questions"]


def stage_key(questions):
    keys = set(questions)
    if keys == {"comparison"}:
        return "choice"
    if keys == {"amount_rub::total_consistent"}:
        return "calc"
    if keys and all(key.startswith(("line", "term")) for key in keys):
        return "lines"
    return "c-split"


class CurrentRunCache:
    def __init__(self, paths, journal):
        self.journal = journal
        self.entries = {}
        self.recovered = []
        for path in paths:
            for f in sorted((path / "requests").glob("*.json")):
                self.add(read_json(f), path.parent.name)

    def add(self, record, origin):
        if record["response"] and record["response"]["status_code"] == 200:
            self.entries.setdefault((record["trial"], classify_request(record)), []).append((origin, record))

    def get(self, state, questions):
        stage = stage_key(questions)
        for origin, record in reversed(self.entries.get((self.journal.trial, stage), [])):
            if saved_payload(record) != (state, questions):
                raise VerificationError("Live checkpoint does not match reconstructed request")
            try:
                if self.journal.trial.rsplit("-", 1)[1] in ("P4", "HL"):
                    result = decode_luna_answers(openai_content(record), questions)
                else:
                    result = checked_answers(questions, json.loads(record["response"]["body"])["answers"])
            except (ValueError, KeyError, TypeError, AttributeError, VerificationError):
                continue
            self.recovered.append({"trial": self.journal.trial, "stage": stage, "origin": origin,
                                   "request_number": record["number"]})
            return result
        return None


class ResumeDecision:
    def __init__(self, decision, cache):
        self.delegate = decision
        self.cache = cache
        self.name = decision.name

    async def ainvoke(self, state, questions, response_model):
        s, q = state.model_dump(mode="json"), questions.model_dump(mode="json")
        answer = self.cache.get(s, q)
        return (response_model.model_validate({"answers": answer}) if answer is not None
                else await self.delegate.ainvoke(state, questions, response_model))


class LunaWireAdapter:
    def __init__(self, llm):
        self.llm = llm

    async def complete_json(self, system, user, model, schema, schema_name):
        captured = []
        try:
            return await self.llm.complete_json(system, user, model, schema, schema_name, on_response=captured.append)
        except LLMResponseError as error:
            if error.code != "schema_validation" or len(captured) != 1:
                raise
            try:
                answers = decode_luna_answers(captured[0], user["questions"])
            except (ValueError, KeyError, TypeError, AttributeError, VerificationError):
                raise error from None
            return model.model_validate({"answers": [
                {"key": key, "values": [{"label": label, "probability": p}
                                        for label, p in answer.get("probabilities", answer).items()]}
                for key, answer in answers.items()
            ]})


class ResumeTyped:
    def __init__(self, typed, cache):
        self.delegate = typed
        self.cache = cache

    async def evaluate(self, state, questions):
        answers = self.cache.get(state, questions)
        return answers if answers is not None else await self.delegate.evaluate(state, questions)


class RecoveryBudget(DollarBudget):
    def __init__(self, path, rates, prior):
        super().__init__(path, rates)
        self.reported = Decimal(str(prior["reported_usd"]))
        self.uncertain = Decimal(str(prior["reserved_or_unknown_usd"]))
        self.released = asyncio.Event()
        self.save()

    async def wait_reserve(self, backend, body, size):
        inp, out = self.rates[backend]
        if backend == "jev":
            # Each independent System One question sees the shared state and its own
            # instructions, not a copy of every other question in the HTTP body.
            state_size = len(json.dumps(body["state"], ensure_ascii=False).encode())
            tokens = sum(
                2 * (state_size + len(json.dumps({key: q}, ensure_ascii=False).encode())) + 8192
                for key, q in body["questions"].items())
            maximum = tokens * inp
        else:
            maximum = (2 * size + 8192) * inp + body["max_completion_tokens"] * out
        while True:
            if self.stop or self.reported + self.uncertain + maximum > CAP:
                self.stop = self.stop or "Known usage plus held reserves cannot fund next request"
                self.save()
                raise APICallBudgetError(self.stop)
            if self.reported + self.uncertain + self.pending + maximum <= CAP:
                self.pending += maximum
                self.save()
                return maximum
            self.released.clear()
            await self.released.wait()

    def settle(self, backend, reserve, response):
        super().settle(backend, reserve, response)
        self.released.set()

    def unavailable(self, reserve):
        self.pending -= reserve
        self.uncertain += reserve
        self.save()
        self.released.set()


class RecoveryJournal(ConcurrentJournal):
    def __init__(self, directory, maximum, budget):
        super().__init__(directory, maximum, budget)
        self.active = {}
        self.cache = None

    async def on_request(self, request):
        body = await request.aread()
        method = self.trial.rsplit("-", 1)[1]
        backend = "luna" if method in ("P4", "HL") else "jev"
        reserve = await self.budget.wait_reserve(backend, json.loads(body), len(body))
        self.active[self.trial] = backend, reserve
        await ResearchJournal.on_request(self, request)
        request.extensions["recovery_trial"] = self.trial
        request.extensions["recovery_path"] = request.extensions["research_request"][0]

    async def on_response(self, response):
        await ResearchJournal.on_response(self, response)
        trial = response.request.extensions["recovery_trial"]
        path = response.request.extensions["recovery_path"]
        record = read_json(path)
        backend, reserve = self.active.pop(trial)
        self.budget.settle(backend, reserve, record["response"])
        self.cache.add(record, "continuation")

    def handle_unavailable(self):
        if self.trial in self.active:
            _, reserve = self.active.pop(self.trial)
            self.budget.unavailable(reserve)


async def finish_slice(sample, source, prior_slices, output, budget, llm_settings, jev_settings):
    args = arguments(sample, output)
    jobs, _, paths = load_inputs(args)
    work = list(schedule(args, jobs))
    original = read_json(source / "config.json")
    if original["inputs"] != config_for(args, paths, llm_settings, jev_settings)["inputs"]:
        raise ValueError("Frozen sources differ from the original live run")
    old = {r["key"]: r for r in result_rows(source, work)}
    for continuation in prior_slices:
        old.update({r["key"]: r for r in result_rows(continuation, work)})
    output.mkdir()
    (output / "trials").mkdir()
    todo = []
    for item in work:
        key, _, _, method = item
        row = old.get(key)
        if row and row["status"] == "complete":
            write_json(output / "trials" / (key + ".json"), row)
        else:
            todo.append(item)
    args.max_calls = request_ceiling(args, jobs)
    config = config_for(args, paths, llm_settings, jev_settings)
    for client in ("llm", "decision"):
        if config[client] != original[client]:
            raise ValueError("Provider settings changed between initial run and continuation")
    config.update(live_baseline=True, threshold_sweep=False, concurrency=WORKERS,
                  prior_config=input_fingerprint(source / "config.json"),
                  recovery_runner=input_fingerprint(Path(__file__)))
    write_json(output / "config.json", config)
    journal = RecoveryJournal(output, args.max_calls, budget)
    journal.cache = CurrentRunCache([source, *prior_slices], journal)
    failures = {}
    started = perf_counter()
    async with AsyncExitStack() as stack:
        llm_http = await stack.enter_async_context(httpx2.AsyncClient(event_hooks=journal.hooks))
        jev_http = await stack.enter_async_context(httpx2.AsyncClient(event_hooks=journal.hooks))
        sdk = await stack.enter_async_context(AsyncTypeSafeClient(
            **decision_sdk_options(jev_settings, max_retries=0), http_client=jev_http))
        llm = ResearchExtractor(llm_settings, journal, client=llm_http)
        jev = AuditDecisionModel(sdk)
        jev.name = jev_settings.model
        luna = LLMDecisionClient(llm, name=llm_settings.model)
        base_luna, base_jev = (ResumeDecision(c, journal.cache) for c in (luna, jev))
        verifiers = {"P4": base_luna, "P5": base_jev,
                     "HL": HybridVerifier(base_luna, ResumeTyped(LunaTypedClient(LunaWireAdapter(llm)), journal.cache)),
                     "HJ": HybridVerifier(base_jev, ResumeTyped(JevTypedClient(jev), journal.cache))}
        limiter = asyncio.Semaphore(WORKERS)

        async def run(item):
            key, repeat, job, method = item
            async with limiter:
                if budget.stop:
                    return
                journal.trial = key
                wall = perf_counter()
                for attempt in (1, 2):
                    try:
                        trial = asdict(await run_trial(method, args.scope, job.case, job.seed, llm,
                                                      verifiers[method], journal.phase, threshold=.8, attempts=2))
                        break
                    except (TypeSafeAPIConnectionError, LLMUnavailableError) as error:
                        journal.handle_unavailable()
                        if attempt == 1 and not budget.stop and getattr(error, "status_code", None) is None:
                            continue
                        failures[key] = type(error).__name__
                        return
                    except Exception as error:
                        journal.handle_unavailable()
                        failures[key] = type(error).__name__
                        return
                row = {**trial, "key": key, "repeat": repeat, "method": method,
                       "case_id": job.case.case_id, "variant": job.variant, "target": job.target,
                       "mechanism": job.mechanism, "elapsed_seconds": perf_counter() - wall,
                       "continued_through_checkpoint": True}
                write_json(output / "trials" / (key + ".json"), row)
                if trial["status"] != "complete":
                    failures[key] = trial["status"]

        for offset in range(0, len(todo), WORKERS):
            await asyncio.gather(*(run(item) for item in todo[offset:offset+WORKERS]))
            print(f"{sample} recovery {min(offset+WORKERS,len(todo))}/{len(todo)}, "
                  f"{journal.used} new HTTP tries, ${budget.reported:.5f}", flush=True)
            if budget.stop:
                break
    write_json(output / "replay_index.json", journal.cache.recovered)
    latest = list(result_rows(output, work))
    status = {"planned": len(work), "checkpointed": len(latest), "continued_trials": len(todo),
              "complete": len(latest) == len(work) and not failures, "failures": failures,
              "budget_stop": budget.stop, "wall_seconds": perf_counter() - started}
    write_json(output / "status.json", status)
    return status


async def study(source, name, previous):
    verify_source_lock()
    prior = read_json((source / previous[-1] if previous else source) / "budget.json")
    llm, jev = pinned_settings(read_json(PROFILE), METHODS)
    output = source / name
    output.mkdir()
    budget = RecoveryBudget(output / "budget.json", rates_for((llm, jev)), prior)
    status = {}
    for sample in PORTION:
        prior_slices = [source / directory / sample for directory in previous
                        if (source / directory / sample / "config.json").is_file()]
        status[sample] = await finish_slice(sample, source / sample, prior_slices, output / sample, budget, llm, jev)
        write_json(output / "run.json", status)
        if not status[sample]["complete"] or budget.stop:
            return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continue-live", type=Path, required=True)
    parser.add_argument("--name", default="recovery")
    parser.add_argument("--previous", action="append", default=[])
    args = parser.parse_args()
    return asyncio.run(study(args.continue_live, args.name, args.previous))


if __name__ == "__main__":
    raise SystemExit(main())
