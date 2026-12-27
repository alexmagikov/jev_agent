"""Два раздельных эксперимента при фиксированных настройках и общем бюджете."""

import argparse
import asyncio
from contextlib import AsyncExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

from typesafe_sdk import AsyncTypeSafeClient

from scripts.shared.paths import ROOT, registered_path
from scripts.shared.audit_jev import (
    MAX_CONSECUTIVE_OUTAGES, AuditDecisionModel, api_failure, audit_cases, build_report, build_cost_comparison,
    service_stop, service_unavailable,
)
from src.verification.checks import VERIFIER_VARIANT, VerificationQuestions
from src.verification.scores import NOUL_SEMANTICS, error_probability
from src.providers.llm import LLMError
from src.providers.jev import decision_sdk_options
from src.main import DEFAULT_INPUT_PATH, DEFAULT_LABELS_PATH, load_cases, load_labels, estimate_usage_costs
from src.evaluation.metrics import calculate_metrics
from src.evaluation.audit import first_verdict_rows
from src.pipeline import PipelineError, process_document
from src.providers.budget import APICallBudget, APICallBudgetError, BudgetedDecisionModel, BudgetedExtractor, budgeted_llm_verifier
from src.run_artifacts import RunArtifacts, write_text_atomic, input_fingerprint, public_settings
from src.settings import DecisionModelSettings, LLMSettings, PipelineSettings



class ExperimentChangedError(RuntimeError):
    """Исходники или входные данные изменены после фиксации протокола."""

    def __init__(self, changed_files: list[str]):
        self.changed_files = changed_files
        self.report_path: Path | None = None
        super().__init__("После начала эксперимента изменились файлы: " + ", ".join(changed_files))


@dataclass
class Plan:
    cases: list
    labels: list
    llm: LLMSettings
    decision: DecisionModelSettings
    pipeline: PipelineSettings
    config: dict
    fingerprints: dict


def _json(path, value):
    write_text_atomic(json.dumps(value, ensure_ascii=False, indent=2) + "\n", path)


def prepare_plan(args):
    """Сборка полного описания эксперимента"""
    if min(args.rounds, args.limit, args.max_llm_calls, args.max_verifier_calls) < 1 or not 0 <= args.api_retries <= 5:
        raise ValueError("Неверные лимиты эксперимента")
    
    cases = load_cases(args.input, args.split)
    if args.case_ids:
        if set(args.case_ids) - {case.case_id for case in cases}:
            raise ValueError("Выбранные case_id отсутствуют в указанном split")
        
        cases = [case for case in cases if case.case_id in set(args.case_ids)]
    
    cases = cases[:args.limit]
    if not cases:
        raise ValueError("В выбранной выборке нет кейсов")
    
    labels = load_labels(args.labels, {case.case_id for case in cases})
    llm = LLMSettings().model_copy(update={"max_retries": args.api_retries, "rate_limit_retries": args.api_retries})
    decision = DecisionModelSettings().model_copy(update={"max_retries": 0})
    pipeline = PipelineSettings()
    sources = sorted((ROOT / "src").rglob("*.py")) + [
        ROOT / "scripts/shared/audit_jev.py", ROOT / "scripts/experiments/analyze_experiment.py", Path(__file__).resolve(), ROOT / "data/form_templates.json",
        ROOT / "pyproject.toml", ROOT / "uv.lock",
    ]

    for name in ("document-output-contract.md", "experiment-protocol.md"):
        contract = registered_path(f"docs/{name}")
        if contract.exists():
            sources.append(contract)
    
    fingerprints = {path.resolve(): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in [*sources, args.input, args.labels]}
    config = {
        "protocol_version": 2, "contract_version": "3.1", "metrics_version": 8, "python": sys.version, "rounds": args.rounds,
        "case_ids": [case.case_id for case in cases], "split": args.split,
        "verifier_architecture": VERIFIER_VARIANT,
        "verifier": getattr(args, "verifier", "jev"),
        "verifier_settings": public_settings(llm if getattr(args, "verifier", "jev") == "llm" else decision),
        "full_classifier_model": decision.model,
        "input": input_fingerprint(args.input), "labels": input_fingerprint(args.labels),
        "experiments": {"modes": "independent LLM/Decision classification and extraction; full also verifies; both allow partial",
                        "paired": "shared LLM classification and candidate; strict repair audit (allow_partial=False)"},
        "order": "llm-only/full concurrent; paired audit waits for llm-only seeds",
        "settings": {"llm": public_settings(llm), "decision": public_settings(decision),
                     "pipeline": {"max_attempts": pipeline.max_attempts, "wrong_threshold": pipeline.wrong_threshold,
                                  # Контракт 3.1: отсутствующий год не восстанавливается.
                                  "reference_date": None}},
        "api_retries": args.api_retries,
        "budgets": {"llm": args.max_llm_calls, "verifier": args.max_verifier_calls,
                    "scope": "entire experiment, all rounds and retries"},
        "source_sha256": {str(path.relative_to(ROOT)): fingerprints[path.resolve()] for path in sources},
        "endpoints_sha256": hashlib.sha256(json.dumps([llm.base_url, decision.base_url]).encode()).hexdigest(),
        "statistics": "descriptive per-round and pooled counts; repeated cases are not independent samples",
    }
    return Plan(cases, labels, llm, decision, pipeline, config, fingerprints)


def assert_unchanged(plan):
    changed_files = []
    for path, expected in plan.fingerprints.items():
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            changed_files.append(str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path))
    if changed_files:
        raise ExperimentChangedError(changed_files)


def _prefixed(row, number):
    return {**row, "case_id": f"r{number:03d}/{row['case_id']}"}


def summarize(plan, phases, budgets, *, status, stop_reason=None):
    """Описывает, какие результаты получились."""
    labels = [_prefixed(label, number) for number in range(1, plan.config["rounds"] + 1) for label in plan.labels]
    modes = {mode: calculate_metrics(labels, [
        _prefixed(row, phase["round"]) for phase in phases if phase["mode"] == mode
        for row in phase.get("_predictions", [])
    ]).model_dump(mode="json") for mode in ("llm-only", "full")}
    records = []
    for phase in phases:
        if phase["mode"] != "paired":
            continue
        for record in phase.get("_records", []):
            copy = _prefixed(deepcopy(record), phase["round"])
            for side in ("before", "after"):
                if copy.get(side) is not None:
                    copy[side] = _prefixed(copy[side], phase["round"])
            records.append(copy)
    attempted = {record["case_id"] for record in records}
    not_attempted = [label["case_id"] for label in labels if label["case_id"] not in attempted]
    placeholders = [{"case_id": cid, "before": None, "after": None, "status": "not_attempted", "jev_rounds": []}
                    for cid in not_attempted]
    paired = build_report([*records, *placeholders], labels)
    paired.update(attempted_cases=len(records), not_attempted=not_attempted,
                  metrics_scope="all planned case-round pairs, including unattempted")
    costs = {}
    for mode, name in (("llm-only", "llm-only_usd"), ("full", "full_usd"), ("paired", "paired_audit_usd")):
        values = [phase.get("actual_cost_usd", 0) for phase in phases if phase["mode"] == mode]
        costs[name] = sum(values) if all(value is not None for value in values) else None
    values = list(costs.values())
    costs["actual_total_usd"] = sum(values) if all(value is not None for value in values) else None
    costs["known_subtotal_usd"] = sum(phase.get("known_cost_subtotal_usd", 0) for phase in phases)
    costs["is_lower_bound"] = any(phase.get("cost_is_lower_bound", False) for phase in phases)
    costs["note"] = ("Actual executed requests only; the shared paired baseline is counted once. USD estimates from usage/rates. "
                     "is_lower_bound: some requests got no response and may also have been billed.")
    return {"status": status, "stop_reason": stop_reason, "verifier": plan.config.get("verifier", "jev"), "calls": {name: budget.used for name, budget in budgets.items()},
            "phases": [{key: value for key, value in phase.items() if not key.startswith("_")} for phase in phases],
            "mode_comparison": modes, "paired_audit": paired, "costs": costs,
            "paired_semantic_note": "Audit v2: first prepared candidate, explicit raw noul polarity; normalized root metrics and independent semantic adjudication.",
            "note": "All planned cases are in denominators. completed describes execution, not correctness of predictions."}


class FullModeVerifier:
    """Keep the original classifier and record the per-field verifier exchange."""

    def __init__(self, classifier, verifier, provider, stream):
        self.classifier = classifier
        self.verifier = verifier
        self.name = verifier.name
        self.provider = provider
        self.stream = stream
        self.case_id = None

    async def ainvoke(self, state, questions, response_model):
        if not isinstance(questions, VerificationQuestions):
            return await self.classifier.ainvoke(state, questions, response_model)
        row = {"case_id": self.case_id, "verifier": self.provider, "model": self.name,
               "verifier_architecture": VERIFIER_VARIANT, "noul_semantics": NOUL_SEMANTICS,
               "state": state.model_dump(mode="json"), "questions": questions.model_dump(mode="json")}
        try:
            response = await self.verifier.ainvoke(state, questions, response_model)
            row["answers"] = response.model_dump(mode="json")["answers"]
            row["error_scores"] = {key: error_probability(answer["noul"], NOUL_SEMANTICS)
                                   for key, answer in row["answers"].items()}
            return response
        except Exception as error:
            row["error_type"] = type(error).__name__
            raise
        finally:
            raw = getattr(self.verifier, "raw_response", None)
            if raw is not None:
                row["raw_response"] = raw
            self.stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.stream.flush()


async def run_mode(plan, phase, directory, budgets, api_retries, *, on_start=None, seeds=None):
    """Выполняет одну фазу эксперимента; в seeds собирает исходные ответы для парного аудита."""
    started = perf_counter()
    mode = phase["mode"]
    provider = plan.config.get("verifier", "jev")
    classifier = BudgetedDecisionModel(plan.decision, budgets["verifier"], api_retries=api_retries) if mode == "full" else None
    llm_verifier = (budgeted_llm_verifier(plan.llm, budgets["verifier"], retries=api_retries)
                    if classifier is not None and provider == "llm" else None)
    verifier = None
    extractor = BudgetedExtractor(plan.llm, budgets["llm"])
    run = RunArtifacts(directory / "predictions.jsonl", {**plan.config, "mode": mode})
    phase["run_directory"] = str(run.directory)
    results, errors = [], []
    outages = 0
    phase["status"] = "running"

    def checkpoint():
        processed = {row.case_id for row in results} | {error["case_id"] for error in errors}
        metrics = calculate_metrics([label for label in plan.labels if label["case_id"] in processed],
                                    [row.model_dump(mode="json") for row in results])
        # Блокировка бюджетом до _send не является платным HTTP-запросом.
        usage = replace(extractor.usage, requests=extractor.sent)
        costs = estimate_usage_costs(usage, classifier.usage if classifier else None,
                                     decision_settings=plan.decision, include_decision=classifier is not None)
        components = [costs["llm_usd"], costs["decision_usd"]]
        verifier_usage = None
        if llm_verifier is not None:
            verifier_usage = replace(llm_verifier.usage, requests=llm_verifier.llm.sent)
            verifier_costs = estimate_usage_costs(verifier_usage, None)
            costs["verifier_llm_usd"] = verifier_costs["llm_usd"]
            costs["unanswered_requests"]["verifier_llm"] = verifier_costs["unanswered_requests"]["llm"]
            costs["is_lower_bound"] |= verifier_costs["is_lower_bound"]
            components.append(costs["verifier_llm_usd"])
            costs["total_usd"] = sum(components) if all(value is not None for value in components) else None
        run.checkpoint(results, errors, metrics, status=phase["status"], failure_kind=phase.get("stop_reason"),
                       usage={"llm": asdict(usage), "decision": asdict(classifier.usage) if classifier else None,
                              "verifier_llm": asdict(verifier_usage) if verifier_usage else None,
                              "cost_estimate": costs, "elapsed_seconds": perf_counter() - started})
        phase.update(actual_cost_usd=costs["total_usd"], elapsed_seconds=perf_counter() - started,
                     cost_is_lower_bound=costs["is_lower_bound"],
                     known_cost_subtotal_usd=sum(value for value in components if value is not None),
                     metrics=metrics.model_dump(mode="json"), _predictions=[row.model_dump(mode="json") for row in results])

    checkpoint()
    if on_start:
        on_start()
    try:
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(extractor)
            if classifier is not None:
                if llm_verifier is not None:
                    await stack.enter_async_context(llm_verifier.llm)
                stream = stack.enter_context((run.directory / "verification-trace.jsonl").open("x", encoding="utf-8"))
                verifier = FullModeVerifier(classifier, llm_verifier or classifier, provider, stream)
            for case in plan.cases:
                assert_unchanged(plan)
                # llm-only отдаёт парному аудиту решение о типе и первый ответ, прошедший Python.
                captured = {}
                hooks = {} if seeds is None else {
                    "on_decision": lambda decision, captured=captured: captured.setdefault("decision", decision),
                    "on_candidate": lambda proposal, fields, captured=captured: captured.setdefault("proposal", proposal),
                }
                if verifier is not None:
                    verifier.case_id = case.case_id
                try:
                    result = await process_document(case.case_id, case.messages, verifier, extractor,
                        use_verifier=mode == "full", max_attempts=plan.pipeline.max_attempts,
                        wrong_threshold=plan.pipeline.wrong_threshold,
                        reference_date=None, **hooks)
                except APICallBudgetError:
                    errors.append({"case_id": case.case_id, "error": "budget_exhausted", "kind": "budget_exhausted"})
                    phase.update(status="stopped", stop_reason="budget_exhausted")
                except (PipelineError, LLMError) as error:
                    # kind отделяет сбой сервиса от ошибки модели: первый исключается из анализа.
                    errors.append({"case_id": case.case_id, "error": type(error).__name__,
                                   "kind": "api_error" if api_failure(error) else "case_error"})
                    outages = outages + 1 if service_unavailable(error) else 0
                    if service_stop(error):
                        phase.update(status="stopped", stop_reason="service_error")
                    elif outages >= MAX_CONSECUTIVE_OUTAGES:
                        phase.update(status="stopped", stop_reason="service_unavailable")
                else:
                    results.append(result)
                    outages = 0
                decision = captured.get("decision")
                if seeds is not None and decision is not None and (decision.document_type == "none" or "proposal" in captured):
                    seeds[case.case_id] = (decision, captured.get("proposal"))
                checkpoint()
                assert_unchanged(plan)
                if phase["status"] == "stopped":
                    break
        if phase["status"] != "stopped":
            phase["status"] = "completed"
    except BaseException as error:
        phase.update(status="interrupted", stop_reason=type(error).__name__)
        raise
    finally:
        checkpoint()


async def run_paired(plan, phase, directory, budgets, api_retries, *, on_start=None, seeds=None):
    """Проводит парный аудит в одном раунде; исходный ответ берёт из llm-only (seeds), иначе извлекает сам."""
    directory.mkdir(parents=True, exist_ok=False)
    latest, events = {}, []
    started = perf_counter()
    phase["report_path"] = str(directory / "report.json")
    phase["status"] = "running"
    if on_start:
        on_start()
    try:
        with (directory / "trace.jsonl").open("x", encoding="utf-8") as trace:
            def checkpoint(record):
                latest[record["case_id"]] = deepcopy(record)
                trace.write(json.dumps(record, ensure_ascii=False) + "\n")
                trace.flush()
                assert_unchanged(plan)
            async with AsyncExitStack() as stack:
                if plan.config.get("verifier") == "llm":
                    verifier = budgeted_llm_verifier(plan.llm, budgets["verifier"], retries=api_retries)
                    await stack.enter_async_context(verifier.llm)
                else:
                    sdk = await stack.enter_async_context(AsyncTypeSafeClient(**decision_sdk_options(plan.decision, max_retries=0)))
                    verifier = AuditDecisionModel(sdk)
                    verifier.name = plan.decision.model
                async with BudgetedExtractor(plan.llm, budgets["llm"]) as extractor:
                    await audit_cases(plan.cases, extractor, verifier, max_attempts=plan.pipeline.max_attempts,
                        wrong_threshold=plan.pipeline.wrong_threshold, api_retries=api_retries, initial_seeds=seeds,
                        verifier_budget=budgets["verifier"], on_event=checkpoint, on_usage=events.append,
                        reference_date=None)
        if any(record.get("status") == "budget_exhausted" for record in latest.values()):
            phase.update(status="stopped", stop_reason="budget_exhausted")
        elif any(record.get("status") == "api_error" for record in latest.values()) or len(latest) < len(plan.cases):
            phase.update(status="stopped", stop_reason="api_error")
        else:
            phase["status"] = "completed"
    except BaseException as error:
        phase.update(status="interrupted", stop_reason=type(error).__name__)
        raise
    finally:
        phase["_records"] = list(latest.values())
        missing = [label["case_id"] for label in plan.labels if label["case_id"] not in latest]
        placeholders = [{"case_id":cid,"before":None,"after":None,"status":"not_attempted","jev_rounds":[]} for cid in missing]
        report = build_report([*phase["_records"],*placeholders], plan.labels)
        report.update(attempted_cases=len(latest), not_attempted=missing, metrics_scope="all selected cases",
                      verifier=plan.config.get("verifier", "jev"), verifier_settings=plan.config.get("verifier_settings"),
                      elapsed_seconds=perf_counter() - started)
        for filename, rows in (("first_verdict_rows.jsonl", first_verdict_rows([*phase["_records"],*placeholders],plan.labels)[0]),
                               ("first_verdict_review_required.jsonl", report["error_detection"]["manual_review_required"])):
            (directory/filename).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8")
        # Цена исходных ответов из llm-only уже учтена в её фазе: здесь только новые запросы.
        report["cost_comparison"] = build_cost_comparison(events, plan.decision, reused_baseline=bool(seeds))
        reused = sum(case.case_id in (seeds or {}) for case in plan.cases)
        report["baseline_source"] = {"llm-only": reused, "own_extraction": len(plan.cases) - reused}
        phase.update(actual_cost_usd=report["cost_comparison"]["audit_total_usd"],
                     cost_is_lower_bound=report["cost_comparison"]["is_lower_bound"],
                     known_cost_subtotal_usd=report["cost_comparison"]["known_subtotal_usd"],
                     elapsed_seconds=perf_counter() - started)
        _json(directory / "report.json", report)


async def run_experiment(args):
    plan = prepare_plan(args)
    if not args.live:
        preview = {key: value for key, value in plan.config.items() if key != "source_sha256"}
        preview["snapshot_source_files"] = len(plan.config["source_sha256"])
        print(json.dumps(preview, ensure_ascii=False, indent=2))
        print("Это план без запросов. Для запуска используйте --live. Лимиты вызовов не являются денежным потолком.")
        return None
    
    assert_unchanged(plan)
    root = args.output_dir or Path("experiments") / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "-" + uuid4().hex[:8])
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    _json(root / "config.json", plan.config)
    for name in plan.config["source_sha256"]:
        target = root / "snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    protocol = registered_path("docs/experiment-protocol.md")
    if protocol.exists():
        (root / "protocol.md").write_bytes(protocol.read_bytes())
    for filename, rows in (("cases.jsonl", [case.model_dump(mode="json") for case in plan.cases]), ("labels.jsonl", plan.labels)):
        (root / filename).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    phases = [{"round": number, "mode": mode, "status": "not_started"}
              for number in range(1, args.rounds + 1)
              for mode in (("llm-only", "full", "paired") if number % 2 else ("full", "llm-only", "paired"))]
    budgets = {"llm": APICallBudget(args.max_llm_calls), "verifier": APICallBudget(args.max_verifier_calls)}
    status, stop_reason = "running", None
    changed_files = []
    destination = root / "report.json"

    def save():
        report = summarize(plan, phases, budgets, status=status, stop_reason=stop_reason)
        if changed_files:
            report["changed_files"] = changed_files
        _json(destination, report)

    async def run_phase(phase, seeds, llm_only=None):
        directory = root / f"round-{phase['round']:03d}" / phase["mode"]
        if phase["mode"] == "paired":
            # Аудит ждёт llm-only: её решения о типе и первые ответы — его исходные ответы.
            try:
                if llm_only is not None:
                    await llm_only
            except BaseException as error:
                phase.update(status="interrupted", stop_reason=type(error).__name__)
                raise
            await run_paired(plan, phase, directory, budgets, args.api_retries, on_start=save, seeds=seeds)
        else:
            await run_mode(plan, phase, directory, budgets, args.api_retries, on_start=save,
                           seeds=seeds if phase["mode"] == "llm-only" else None)
        save()

    save()
    try:
        for number in range(1, args.rounds + 1):
            assert_unchanged(plan)
            if any(budget.used >= budget.maximum for budget in budgets.values()):
                status, stop_reason = "stopped", "budget_exhausted"
                break
            # llm-only и full идут одновременно, парный аудит — после llm-only на её ответах;
            # каждая фаза останавливается по своим ошибкам, бюджет вызовов общий.
            current = [phase for phase in phases if phase["round"] == number]
            for phase in current:
                print(f"Раунд {number}/{args.rounds}: {phase['mode']}", flush=True)
                phase["status"] = "running"
            save()
            seeds, by_mode = {}, {}
            for phase in current:  # paired в списке раунда последний
                by_mode[phase["mode"]] = asyncio.create_task(run_phase(phase, seeds, by_mode.get("llm-only")))
            tasks = list(by_mode.values())
            try:
                await asyncio.gather(*tasks)
            except BaseException:
                # Сбой одной фазы (например, изменились исходники) отменяет остальные.
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            stopped = next((phase for phase in current if phase["status"] == "stopped"), None)
            if stopped is not None:
                status, stop_reason = "stopped", stopped["stop_reason"]
                break
        else:
            assert_unchanged(plan)
            status = "completed"
    except BaseException as error:
        status, stop_reason = "interrupted", type(error).__name__
        if isinstance(error, ExperimentChangedError):
            changed_files = error.changed_files
            error.report_path = destination
        raise
    finally:
        save()
    final = json.loads(destination.read_text(encoding="utf-8"))
    costs = final["costs"]
    bound = ""
    if costs["is_lower_bound"]:
        bound = (" (нижняя граница: были запросы без ответа)" if costs["actual_total_usd"] is not None
                 else f" (известная часть: {costs['known_subtotal_usd']}; были запросы без ответа)")
    print(f"Эксперимент: {status}. Вызовы: {final['calls']}. Стоимость USD: {costs['actual_total_usd']}{bound}")
    print(f"Отчёт: {destination}")
    return destination


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifier", choices=("jev", "llm"), default="jev")
    parser.add_argument("--live", action="store_true", help="Разрешить платные запросы; без флага показывается только план")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH)
    parser.add_argument("--split", choices=("all", "dev", "test"), default="dev")
    parser.add_argument("--case-id", dest="case_ids", action="append")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--api-retries", type=int, default=2)
    parser.add_argument("--max-llm-calls", type=int, default=60)
    parser.add_argument("--max-verifier-calls", type=int, default=30)
    parser.add_argument("--output-dir", type=Path)
    return parser


def main(argv=None):
    try:
        path = asyncio.run(run_experiment(build_parser().parse_args(argv)))
    except ExperimentChangedError as error:
        message = str(error)
        if error.report_path is not None:
            message += f"\nЧастичные результаты сохранены. Отчёт: {error.report_path}"
        raise SystemExit(message) from None
    except Exception as error:
        raise SystemExit(f"Эксперимент остановлен: {type(error).__name__}; подробности ответа API не выводятся.") from None
    if path and json.loads(path.read_text(encoding="utf-8"))["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
