"""Per-task HTTP receipts and shared monetary admission for the final study."""
import asyncio
import base64
import hashlib
import json
from contextvars import ContextVar
from decimal import Decimal
from time import perf_counter

import httpx2

from src.research.journal import read_json, write_json
from src.providers.budget import APICallBudgetError

CURRENT = ContextVar("final_study_task")
TRANSIENT = {429, 500, 502, 503, 504}
PROVIDER_STOP = {401, 402, 403}
UNBILLED = {400, 404, 422, 429} | PROVIDER_STOP
MILLION = Decimal(1_000_000)


class ReplayMissing(RuntimeError):
    """An offline projection has no saved successful response."""


class ProviderStop(APICallBudgetError):
    """Authentication or payment failure requires operator intervention."""


def receipt_cost(record, prices):
    reply = record.get("response")
    if not reply or reply["status_code"] not in UNBILLED | {200}:
        return None
    try:
        usage = json.loads(reply["body"])["usage"]
        keys = ("input_tokens", "output_tokens") if record["backend"] == "jev" else (
            "prompt_tokens", "completion_tokens")
        values = [usage[k] for k in keys]
        if all(type(n) is int and n >= 0 for n in values):
            return sum(n * p for n, p in zip(values, prices[record["backend"]], strict=True)) / MILLION
    except (ValueError, KeyError, TypeError):
        if reply["status_code"] in UNBILLED:
            return Decimal(0)
    return None


def reservation(backend, body, raw_bytes, prices):
    price_in, price_out = prices[backend]
    if backend == "jev":
        state = len(json.dumps(body["state"], ensure_ascii=False).encode())
        inp = sum(2 * (state + len(json.dumps({k: q}, ensure_ascii=False).encode())) + 8192
                  for k, q in body["questions"].items())
        out = inp if price_out else 0
    else:
        inp = 2 * raw_bytes + 8192
        out = body.get("max_completion_tokens", body.get("max_tokens"))
        if not isinstance(out, int) or out <= 0:
            raise ValueError("Unbounded Luna request")
    return (inp * price_in + out * price_out) / MILLION


class Budget:
    def __init__(self, path, cap, prices, previous=()):
        self.path, self.cap, self.prices = path, Decimal(str(cap)), prices
        self.confirmed = self.uncertain = self.pending = Decimal(0)
        self.stop = None
        self.condition = asyncio.Condition()
        for row in previous:
            self.account(row)
        self.save()

    def account(self, row):
        actual = receipt_cost(row, self.prices)
        if actual is None:
            self.uncertain += Decimal(row["reserve_usd"])
        else:
            self.confirmed += actual
            if actual > Decimal(row["reserve_usd"]):
                self.stop = "Observed provider usage exceeds request reservation"

    def save(self):
        write_json(self.path, {"cap_usd": str(self.cap), "usage_priced_usd": str(self.confirmed),
                               "unknown_upper_estimate_usd": str(self.uncertain),
                               "inflight_reservation_usd": str(self.pending),
                               "upper_estimate_usd": str(self.confirmed + self.uncertain + self.pending),
                               "stop": self.stop})

    async def admit(self, estimate):
        async with self.condition:
            while not self.stop:
                remaining = self.cap - self.confirmed - self.uncertain
                if estimate > remaining and not self.pending:
                    self.stop = "Insufficient budget for next reservation"
                    break
                if self.pending + estimate <= remaining:
                    self.pending += estimate
                    self.save()
                    return
                await self.condition.wait()
            self.save()
            self.condition.notify_all()
            raise APICallBudgetError(self.stop)

    async def settle(self, estimate, record):
        async with self.condition:
            self.pending -= estimate
            if record is not None:
                self.account(record)
            self.save()
            self.condition.notify_all()


def restored_response(request, receipt):
    raw = base64.b64decode(receipt["base64"]) if "base64" in receipt else receipt["body"].encode()
    return httpx2.Response(receipt["status_code"], content=raw, headers=receipt["headers"], request=request)


class JournalTransport(httpx2.AsyncBaseTransport):
    def __init__(self, backend, delegate, budget, concurrency, min_interval=0):
        self.backend, self.delegate, self.budget = backend, delegate, budget
        self.slots = asyncio.Semaphore(concurrency)
        self.pace, self.next_request, self.min_interval = asyncio.Lock(), 0., min_interval

    async def aclose(self):
        await self.delegate.aclose()

    async def handle_async_request(self, request):
        task = CURRENT.get()
        task["ordinal"] += 1
        seq = task["ordinal"]
        raw = await request.aread()
        body = json.loads(raw)
        digest = hashlib.sha256(raw).hexdigest()
        if request.url.query or request.method != "POST":
            raise ValueError("Unexpected paid request URL or method")
        url = str(request.url)
        path = task["directory"]
        previous = sorted(path.glob(f"{seq:03d}-[12].json"))
        if previous:
            old = read_attempt(previous[-1])
            if (old["body_sha256"], old["url"], old["phase"], old["backend"]) != (
                    digest, url, task["phase"], self.backend):
                raise ValueError("Archived request differs within the same task")
            reply = old["response"]
            provider_stop = reply and reply["status_code"] in PROVIDER_STOP
            if provider_stop and (task.get("offline") or len(previous) == 2):
                raise ProviderStop(f"{self.backend} rejected credentials or payment ({reply['status_code']})")
            if reply and not provider_stop and (reply["status_code"] not in TRANSIENT or len(previous) == 2):
                task["reused_calls"] += 1
                return restored_response(request, reply)
            if task.get("offline"):
                raise ReplayMissing("First response was not saved")
            if len(previous) == 2:
                raise httpx2.ReadTimeout("Archived attempts exhausted", request=request)
            if reply and reply["status_code"] == 429:
                delay = retry_delay(reply)
                if delay is None:
                    return restored_response(request, reply)
                await asyncio.sleep(delay)
        if task.get("offline"):
            raise ReplayMissing("First request was not saved")
        estimate = reservation(self.backend, body, len(raw), self.budget.prices)
        for attempt in range(len(previous) + 1, 3):
            queued = perf_counter()
            async with self.slots:
                await self.budget.admit(estimate)
                record = {"trial": task["id"], "phase": task["phase"], "backend": self.backend,
                          "task_id": task.get("task_id", task["id"]),
                          "ordinal": seq, "attempt": attempt, "url": url, "request_body": raw.decode(),
                          "body_sha256": digest, "reserve_usd": str(estimate), "response": None}
                destination = path / f"{seq:03d}-{attempt}.json"
                saved = None
                error = None
                try:
                    async with self.pace:
                        while (pause := self.next_request - perf_counter()) > 0:
                            await asyncio.sleep(pause)
                        self.next_request = perf_counter() + self.min_interval
                    if self.budget.stop is not None:
                        raise APICallBudgetError(self.budget.stop)
                    started = perf_counter()
                    task["provider_wait_seconds"] += started - queued
                    write_json(destination, record)
                    saved = record
                    response = await self.delegate.handle_async_request(request)
                    try:
                        data = await response.aread()
                        receipt = {"status_code": response.status_code,
                                   "headers": {key: response.headers[key] for key in ("content-type", "retry-after",
                                                "x-request-id") if key in response.headers},
                                   "elapsed_seconds": perf_counter() - started}
                        try:
                            receipt["body"] = data.decode()
                        except UnicodeDecodeError:
                            receipt["base64"] = base64.b64encode(data).decode()
                        write_json(destination.with_suffix(".response.json"), receipt)
                        record = {**record, "response": receipt}
                        saved = record
                        if receipt["status_code"] == 429 and (pause := retry_delay(receipt)) is not None:
                            self.next_request = max(self.next_request, perf_counter() + pause)
                        if receipt["status_code"] in PROVIDER_STOP:
                            self.budget.stop = f"{self.backend} rejected credentials or payment ({receipt['status_code']})"
                            raise ProviderStop(self.budget.stop)
                    finally:
                        await response.aclose()
                except httpx2.TransportError as exc:
                    error = exc
                finally:
                    await self.budget.settle(estimate, saved)
            if error is not None:
                if attempt == 2 or saved is not None and saved["response"]:
                    raise error
                await asyncio.sleep(.5)
                continue
            delay = retry_delay(receipt)
            if attempt == 2 or delay is None:
                return restored_response(request, receipt)
            await asyncio.sleep(delay)


def retry_delay(receipt):
    if receipt["status_code"] not in TRANSIENT:
        return None
    value = receipt["headers"].get("retry-after")
    if value is None:
        return 2. if receipt["status_code"] == 429 else .5
    try:
        result = float(value)
        return result if 0 <= result <= 30 else None
    except ValueError:
        return None


def read_attempt(path):
    row = read_json(path)
    response = path.with_suffix(".response.json")
    if response.exists():
        row["response"] = read_json(response)
    return row


def receipts(directory):
    return [read_attempt(path) for path in sorted(directory.rglob("[0-9][0-9][0-9]-[12].json"))]
