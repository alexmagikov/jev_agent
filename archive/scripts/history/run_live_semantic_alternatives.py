"""One capped B1/B2 live first-verdict pass over the frozen A0–A3 dev inputs."""
import argparse
import asyncio
import fcntl
import json
from decimal import Decimal
from time import perf_counter
from pathlib import Path

import httpx2
from typesafe_sdk import AsyncTypeSafeClient, TypeSafeError

from scripts.shared.audit_jev import AuditDecisionModel
from archive.scripts.history.run_decision_architectures import ARCHITECTURES, Journal, StudyBudget, datasets, planned, units
from archive.scripts.history.semantic_verification_alternatives import ARCHIVE, METHODS, RATE, evaluate, estimate
from src.providers.jev import decision_sdk_options
from src.providers.budget import APICallBudgetError
from src.research.journal import read_json, write_json
from src.run_artifacts import input_fingerprint, public_settings
from src.settings import DecisionModelSettings
from src.verification.checks import VerificationError

CAP = Decimal("0.20")
WORKERS = 8


class CappedBudget(StudyBudget):
    def save(self):
        write_json(self.path, {"cap_usd": float(CAP), "reported_usd": float(self.reported),
                               "reserved_or_unknown_usd": float(self.pending + self.uncertain),
                               "stop": self.stop})

    async def admit(self, body):
        # Shared state may be billed once per question. Reserve byte count and protocol headroom.
        reserve = (units(body["state"], body["questions"]) + 4096 * len(body["questions"])) * RATE
        while not self.stop:
            available = CAP - self.reported - self.uncertain
            if reserve > available:
                self.stop = "Cannot reserve the next request under $0.20"
                self.save()
                break
            if reserve <= available - self.pending:
                self.pending += reserve
                self.save()
                return reserve
            self.released.clear()
            await self.released.wait()
        raise APICallBudgetError(self.stop)


def archive_inputs(bundles, paths):
    config_file = ARCHIVE.with_name("config.json")
    config = read_json(config_file)
    if config["inputs"][:len(paths)] != [input_fingerprint(p) for p in paths]:
        raise ValueError("Archived and current frozen candidate inputs differ")
    archived = []
    for key, _, _, (job, dt, _, fields), method in planned(bundles, tuple(bundles), ARCHITECTURES, 1):
        p = ARCHIVE.parent / "trials" / (key + ".json")
        row = read_json(p)
        if (row["key"] != key or row["method"] != method or row["status"] != "complete"
                or row["initial"] != {"document_type": dt, "fields": fields.model_dump(mode="json")}):
            raise ValueError(f"Archived comparison candidate differs: {key}")
        state = next(iter(row["verdicts"][0]["raw"].values()))["state"]
        if state["messages"] != [m.model_dump(mode="json") for m in job.case.messages]:
            raise ValueError(f"Archived comparison dialogue differs: {key}")
        archived.append(input_fingerprint(p))
    return config, [input_fingerprint(config_file), input_fingerprint(ARCHIVE), *archived]


async def run(output, resume, live):
    bundles, paths = datasets()
    original, archive = archive_inputs(bundles, paths)
    expected = estimate()
    print(json.dumps(expected), flush=True)
    if not live:
        print("Verified 304 archived A0–A3 candidate/question contexts. No model calls.")
        return 0
    settings = DecisionModelSettings().model_copy(update=original["decision"])
    if settings.base_url != original["base_url"]:
        raise ValueError("Decision endpoint differs from archived A0–A3")
    work = list(planned(bundles, tuple(bundles), METHODS, 1))
    config = {"architectures": list(METHODS), "threshold": original["threshold"], "cap": float(CAP),
              "decision": public_settings(settings), "base_url": settings.base_url,
              "inputs": [input_fingerprint(p) for p in paths], "archive": archive,
              "architecture_source": input_fingerprint(Path(__file__).with_name("semantic_verification_alternatives.py")),
              "runner": input_fingerprint(Path(__file__)), "workers": WORKERS, "expected": expected}
    output.mkdir(parents=True, exist_ok=resume)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trials = output / "trials"
        if resume:
            if read_json(output / "config.json") != config:
                raise ValueError("Frozen experiment configuration changed")
            prior = read_json(output / "budget.json")
        else:
            trials.mkdir()
            write_json(output / "config.json", config)
            prior = {}
        budget = CappedBudget(output / "budget.json", prior)
        journal = Journal(output, len(work), budget)
        done = sum((trials / (x[0] + ".json")).is_file() for x in work)
        pending = iter(item for item in work if not (trials / (item[0] + ".json")).exists())

        async def worker(client):
            nonlocal done
            for key, sample, repeat, (job, dt, proposal, fields), method in pending:
                if budget.stop:
                    return
                journal.trial = key
                started = perf_counter()
                initial = {"document_type": dt, "fields": fields.model_dump(mode="json")}
                row = {"key": key, "sample": sample, "repeat": repeat, "method": method, "case_id": job.case.case_id,
                       "variant": job.variant, "target": job.target, "mechanism": job.mechanism, "initial": initial,
                       "prediction": initial, "verdicts": []}
                try:
                    scores, raw = await evaluate(method, job.case.messages, dt, proposal, fields, client, journal.phase)
                    row.update(status="complete", verdicts=[{"scores": scores, "raw": raw}])
                except APICallBudgetError:
                    return
                except (TypeSafeError, httpx2.HTTPError, VerificationError) as error:
                    journal.timeout()
                    row.update(status="failed_verdict", failure=type(error).__name__)
                row["elapsed_seconds"] = perf_counter() - started
                write_json(trials / (key + ".json"), row)
                done += 1
                if done % 16 == 0:
                    print(f"{done}/{len(work)} checkpoints · ${budget.reported:.6f}", flush=True)

        started = perf_counter()
        async with httpx2.AsyncClient(event_hooks=journal.hooks) as http:
            async with AsyncTypeSafeClient(**decision_sdk_options(settings, max_retries=0), http_client=http) as sdk:
                client = AuditDecisionModel(sdk)
                client.name = settings.model
                await asyncio.gather(*(worker(client) for _ in range(WORKERS)))
        write_json(output / "run.json", {"scheduled": len(work), "checkpointed": done, "attempts": journal.used,
                                         "reported_usd": float(budget.reported), "stop": budget.stop,
                                         "models": sorted(client.models), "elapsed_seconds": perf_counter() - started})
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.live and args.output_dir is None or args.resume and not args.live:
        parser.error("--live requires --output-dir; --resume requires --live")
    return asyncio.run(run(args.output_dir, args.resume, args.live))


if __name__ == "__main__":
    raise SystemExit(main())
