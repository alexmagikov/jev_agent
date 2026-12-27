"""Per-request accounting and per-trial checkpoints for sequential research runs."""
import json
from base64 import b64encode
from contextlib import contextmanager
from time import perf_counter

from src.providers.llm import AsyncLLMExtractor
from src.providers.budget import APICallBudgetError
from src.run_artifacts import write_text_atomic


def read_json(path):
    """Прочитать JSON-файл в кодировке UTF-8."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    """Атомарно сохранить JSON, отклоняя бесконечности и NaN."""
    write_text_atomic(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", path)


def load_jsonl(path):
    """Прочитать непустые строки JSONL в порядке их записи."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class ResearchJournal:
    """Reserve each HTTP attempt on disk before sending, including after resume."""

    def __init__(self, directory, *, maximum, independent_maximum):
        self.directory = directory
        self.maximum = maximum
        self.independent_maximum = independent_maximum
        self.entries = directory / "requests"
        self.entries.mkdir(exist_ok=True)
        self.used = 0
        self.independent = 0
        for row in self.requests():
            self.used += 1
            if row["phase"] == "independent_extraction":
                self.independent += 1
            if row["number"] != self.used:
                raise ValueError("Request journal is incomplete or inconsistent")
        self.trial = None
        self.current_phase = None

    def requests(self):
        for path in sorted(self.entries.glob("*.json")):
            yield read_json(path)

    @contextmanager
    def phase(self, phase):
        """Привязать запросы к этапу и восстановить прежний этап при выходе."""
        previous_phase = self.current_phase
        self.current_phase = phase
        try:
            yield
        finally:
            self.current_phase = previous_phase

    async def on_request(self, request):
        if self.trial is None or self.current_phase is None or request.method != "POST":
            raise RuntimeError("Unexpected call outside a budgeted research phase")
        is_independent_extraction = self.current_phase == "independent_extraction"
        total_budget_exhausted = self.used >= self.maximum
        independent_budget_exhausted = (
            is_independent_extraction and self.independent >= self.independent_maximum
        )
        if total_budget_exhausted or independent_budget_exhausted:
            raise APICallBudgetError(f"Budget exhausted for {self.current_phase}")
        body = (await request.aread()).decode("utf-8")
        number = self.used + 1
        path = self.entries / f"{number:09d}.json"
        data = {"number": number, "trial": self.trial, "phase": self.current_phase,
                "method": request.method, "url": str(request.url), "request_body": body, "response": None}
        write_json(path, data)
        self.used = number
        self.independent += is_independent_extraction
        # Header credentials and session IDs are never serialized.
        request.extensions["research_request"] = (path, data, perf_counter())

    async def on_response(self, response):
        path, data, started = response.request.extensions.pop("research_request")
        body = await response.aread()
        try:
            text, encoding = body.decode("utf-8"), "utf-8"
        except UnicodeDecodeError:
            text, encoding = b64encode(body).decode("ascii"), "base64"
        data["response"] = {"status_code": response.status_code, "body": text,
                            "encoding": encoding, "elapsed_seconds": perf_counter() - started}
        write_json(path, data)

    @property
    def hooks(self):
        return {"request": [self.on_request], "response": [self.on_response]}


class ResearchExtractor(AsyncLLMExtractor):
    """Помечать запрос классификации соответствующим этапом исследовательского журнала."""
    def __init__(self, settings, journal, **kwargs):
        super().__init__(settings, **kwargs)
        self.journal = journal

    async def classify(self, messages, feedback=None):
        with self.journal.phase("classification"):
            return await super().classify(messages, feedback)
