"""Предрегистрированный анализ эксперимента (archive/docs/experiment-protocol.md), без запросов к API.

Единица анализа — кейс. Для каждого кейса и режима берётся доля раундов с полностью
правильным документом. Кейс со сбоем API хотя бы в одном режиме или раунде исключается
из сравнения парно; прочие необработанные кейсы считаются ошибкой. Главная оценка —
разница full − llm-only с 95% интервалом парного бутстрепа по кейсам. Дополнительно:
точный тест Макнемара по первому раунду и pass^k по всем раундам.

Запуск: python -m scripts.experiments.analyze_experiment experiments/<id>
"""

import argparse
import json
import random
from math import comb
from pathlib import Path

from scripts.shared.paths import ROOT
from src.evaluation.metrics import exact_document, semantic_report
from src.run_artifacts import load_run

MODES = ("llm-only", "full")
SEED = 20261028
RESAMPLES = 10_000
MAX_EXCLUDED_SHARE = 0.10  # больше исключённых — сравнение не предъявляется как итоговое


def mcnemar_exact(full_only: int, llm_only_only: int) -> float:
    """Двусторонний точный тест: при равенстве режимов расхождения делятся 50/50."""
    discordant = full_only + llm_only_only
    if not discordant:
        return 1.0
    tail = sum(comb(discordant, i) for i in range(min(full_only, llm_only_only) + 1)) / 2 ** discordant
    return min(1.0, 2 * tail)


def pass_hat_k(outcomes: list[list[bool]], k: int) -> float:
    """Вероятность, что все k раундов кейса успешны, в среднем по кейсам (τ-bench)."""
    return sum(comb(sum(rounds), k) / comb(len(rounds), k) for rounds in outcomes) / len(outcomes)


def bootstrap_difference(full: list[float], llm_only: list[float], *, resamples: int = RESAMPLES,
                         seed: int = SEED) -> tuple[float, float, float]:
    """Средняя разница долей по кейсам и перцентильный 95% интервал; кейс выбирается целиком."""
    differences = [a - b for a, b in zip(full, llm_only, strict=True)]
    size = len(differences)
    rng = random.Random(seed)
    means = sorted(sum(differences[i] for i in rng.choices(range(size), k=size)) / size
                   for _ in range(resamples))
    quantile = lambda share: means[round(share * (resamples - 1))]
    return sum(differences) / size, quantile(0.025), quantile(0.975)


def verdict(low: float, high: float) -> str:
    if low > 0:
        return "full лучше"
    if high < 0:
        return "llm-only лучше"
    return "разница не установлена"


def _run_directory(experiment: Path, phase: dict) -> Path:
    saved = Path(phase["run_directory"])
    if saved.exists():
        return saved
    # Каталог эксперимента могли перенести: ищем тот же запуск по относительному пути.
    return experiment / f"round-{phase['round']:03d}" / phase["mode"] / "predictions.runs" / saved.name


def case_outcomes(experiment: Path, *, allow_aliases: bool = False) -> tuple[dict, dict, dict, set, dict]:
    """Правильность документа и «тихие» ошибки (принят без проверки, но неверен) по раундам."""
    report = json.loads((experiment / "report.json").read_text(encoding="utf-8"))
    config = json.loads((experiment / "config.json").read_text(encoding="utf-8"))
    labels = {row["case_id"]: row for row in (json.loads(line) for line in
              (experiment / "labels.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())}
    outcomes = {mode: {case_id: [False] * config["rounds"] for case_id in labels} for mode in MODES}
    silent = {mode: {case_id: [False] * config["rounds"] for case_id in labels} for mode in MODES}
    api_errors = set()
    for phase in report["phases"]:
        if phase["mode"] in MODES and phase.get("run_directory"):
            bundle = load_run(_run_directory(experiment, phase))
            for row in bundle["predictions"]:
                correct = exact_document(labels[row["case_id"]], row, allow_aliases=allow_aliases)
                accepted = (row.get("validation") or {}).get("status") == "passed"
                outcomes[phase["mode"]][row["case_id"]][phase["round"] - 1] = correct
                silent[phase["mode"]][row["case_id"]][phase["round"] - 1] = accepted and not correct
            api_errors |= {error["case_id"] for error in bundle["errors"] if error.get("kind") == "api_error"}
    return outcomes, labels, report, api_errors, silent


def _difference(outcomes: dict, case_ids: list[str], *, lower_is_better: bool = False) -> dict:
    shares = {mode: [sum(outcomes[mode][cid]) / len(outcomes[mode][cid]) for cid in case_ids] for mode in MODES}
    estimate, low, high = bootstrap_difference(shares["full"], shares["llm-only"])
    # Для тихих ошибок меньше — лучше: интервал ниже нуля означает, что full лучше.
    decision = verdict(-high, -low) if lower_is_better else verdict(low, high)
    return {"estimate": estimate, "ci95": [low, high], "verdict": decision}


def _semantic_analysis(experiment: Path, report: dict, labels: dict, case_ids: list[str], rounds: int,
                       reviews: Path | None) -> dict:
    """Offline review of actual predictions, keyed by mode and round/case, never by Jev scores."""
    allowed = set(case_ids)
    expected = {f"r{n:03d}/{cid}": {**labels[cid], "case_id": f"r{n:03d}/{cid}"}
                for n in range(1, rounds + 1) for cid in case_ids}
    predictions = {mode: {} for mode in MODES}
    for phase in report["phases"]:
        mode = phase["mode"]
        if mode not in MODES or not phase.get("run_directory"):
            continue
        for row in load_run(_run_directory(experiment, phase))["predictions"]:
            if row["case_id"] not in allowed:
                continue
            cid = f"r{phase['round']:03d}/{row['case_id']}"
            if cid not in expected:
                raise ValueError(f"Unknown round/case: {cid}")
            value = {**row, "case_id": cid}
            if cid in predictions[mode] and predictions[mode][cid] != value:
                raise ValueError(f"Conflicting saved predictions for {mode}: {cid}")
            predictions[mode][cid] = value
    annotations = {mode: [] for mode in MODES}
    if reviews:
        for line in reviews.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                annotations[row["mode"]].append(row)
    scored = {mode: semantic_report(expected, predictions[mode], annotations[mode]) for mode in MODES}
    pending = [{"mode": mode, **row} for mode in MODES for row in scored[mode]["manual_review_required"]]
    (experiment / "semantic_review_required.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pending), encoding="utf-8")
    result = {"complete": not pending, "by_mode": scored, "manual_review_count": len(pending)}
    if not pending:
        outcomes = {mode: {cid: [scored[mode]["document_correctness"][f"r{n:03d}/{cid}"]
                                 for n in range(1, rounds + 1)] for cid in case_ids} for mode in MODES}
        silent = {mode: {cid: [(predictions[mode].get(f"r{n:03d}/{cid}", {}).get("validation") or {}).get("status") == "passed"
                              and not outcomes[mode][cid][n-1] for n in range(1, rounds+1)]
                         for cid in case_ids} for mode in MODES}
        result["difference"] = _difference(outcomes, case_ids)
        result["silent_error_difference"] = _difference(silent, case_ids, lower_is_better=True)
    return result


def analyze(experiment: Path, manifest: Path | None = None, *, reviews: Path | None = None) -> dict:
    outcomes, labels, report, api_errors, silent = case_outcomes(experiment)
    excluded = sorted(api_errors)
    case_ids = [case_id for case_id in labels if case_id not in api_errors]
    if not case_ids:
        raise ValueError("Все кейсы исключены из-за сбоев API: сравнивать нечего")
    rounds = len(next(iter(outcomes["full"].values())))
    full_first = {cid: outcomes["full"][cid][0] for cid in case_ids}
    llm_first = {cid: outcomes["llm-only"][cid][0] for cid in case_ids}
    full_only = sum(full_first[cid] and not llm_first[cid] for cid in case_ids)
    llm_only_only = sum(llm_first[cid] and not full_first[cid] for cid in case_ids)
    result = {
        "status": report["status"], "cases": len(case_ids), "rounds": rounds, "excluded_api_error": excluded,
        "accuracy": {mode: sum(sum(outcomes[mode][cid]) for cid in case_ids) / (len(case_ids) * rounds) for mode in MODES},
        "difference": _difference(outcomes, case_ids),
        "mcnemar_round1": {"full_only": full_only, "llm_only_only": llm_only_only,
                           "p_value": mcnemar_exact(full_only, llm_only_only)},
        "pass_hat_k": {"k": rounds, **{mode: pass_hat_k([outcomes[mode][cid] for cid in case_ids], rounds)
                                       for mode in MODES}},
        "silent_errors": {
            "definition": "document accepted without review (validation passed) but not exactly correct",
            "rate": {mode: sum(sum(silent[mode][cid]) for cid in case_ids) / (len(case_ids) * rounds) for mode in MODES},
            "difference": _difference(silent, case_ids, lower_is_better=True),
        },
        "bootstrap": {"resamples": RESAMPLES, "seed": SEED, "unit": "case"},
    }
    normalized, _, _, _, normalized_silent = case_outcomes(experiment, allow_aliases=True)
    result["normalized"] = {
        "accuracy": {mode: sum(sum(normalized[mode][cid]) for cid in case_ids) / (len(case_ids) * rounds) for mode in MODES},
        "difference": _difference(normalized, case_ids),
        "silent_errors": {"rate": {mode: sum(sum(normalized_silent[mode][cid]) for cid in case_ids) / (len(case_ids) * rounds) for mode in MODES},
                          "difference": _difference(normalized_silent, case_ids, lower_is_better=True)},
    }
    result["semantic"] = _semantic_analysis(experiment, report, labels, case_ids, rounds, reviews)
    result["metrics_contract"] = "3.1; strict historical comparator v7, normalized v8; semantic independent adjudication"
    # Подгруппы — только описательно, без выводов о значимости.
    groups = {}
    manifest = manifest or ROOT / "data/archive/evaluation50/evaluation50.manifest.json"
    if manifest.exists():
        for item in json.loads(manifest.read_text(encoding="utf-8"))["cases"]:
            # evaluation50 хранит группу в group, challenge — семейство первым тегом.
            group = item.get("group") or (item.get("tags") or [None])[0]
            if item["case_id"] in case_ids and group:
                groups.setdefault(group, []).append(item["case_id"])
    for cid in case_ids:
        groups.setdefault(labels[cid]["document_type"], []).append(cid)
    result["subgroups_descriptive"] = {name: {"cases": len(ids), **_difference(outcomes, ids)}
                                       for name, ids in groups.items()}
    warnings = []
    if report["status"] != "completed":
        warnings.append("Эксперимент не завершён: по протоколу его нельзя предъявлять как итоговое сравнение.")
    if len(excluded) > MAX_EXCLUDED_SHARE * len(labels):
        warnings.append(f"Из-за сбоев API исключено {len(excluded)} из {len(labels)} кейсов (больше 10%): "
                        "по протоколу сравнение не предъявляется как итоговое.")
    if warnings:
        result["warning"] = " ".join(warnings)
    (experiment / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, help="Каталог experiments/<id> с report.json")
    parser.add_argument("--manifest", type=Path, help="Манифест с группами кейсов (по умолчанию evaluation50)")
    parser.add_argument("--reviews", type=Path, help="Независимые оценки из semantic_review_required.jsonl: equivalent=true/false и reason")
    args = parser.parse_args(argv)
    result = analyze(args.experiment, args.manifest, reviews=args.reviews)
    diff = result["difference"]
    print(f"Кейсов: {result['cases']}, раундов: {result['rounds']}, статус эксперимента: {result['status']}")
    if result["excluded_api_error"]:
        print(f"Исключены из-за сбоев API (парно): {', '.join(result['excluded_api_error'])}")
    print("Полностью правильные документы: " + ", ".join(f"{m} {result['accuracy'][m]:.1%}" for m in MODES))
    print(f"Разница full − llm-only: {diff['estimate']:+.1%}, 95% ДИ [{diff['ci95'][0]:+.1%}; {diff['ci95'][1]:+.1%}]"
          f" → {diff['verdict']}")
    mc = result["mcnemar_round1"]
    print(f"Макнемар (раунд 1): только full верно — {mc['full_only']}, только llm-only — {mc['llm_only_only']}, "
          f"p = {mc['p_value']:.3f}")
    se = result["silent_errors"]
    print("Тихие ошибки (принят без проверки, но неверен): " + ", ".join(f"{m} {se['rate'][m]:.1%}" for m in MODES)
          + f"; разница {se['difference']['estimate']:+.1%}, 95% ДИ [{se['difference']['ci95'][0]:+.1%}; "
          f"{se['difference']['ci95'][1]:+.1%}] → {se['difference']['verdict']}")
    ph = result["pass_hat_k"]
    print(f"pass^{ph['k']}: llm-only {ph['llm-only']:.1%}, full {ph['full']:.1%}")
    for name, group in result["subgroups_descriptive"].items():
        print(f"  {name} ({group['cases']}): {group['estimate']:+.1%} [{group['ci95'][0]:+.1%}; {group['ci95'][1]:+.1%}]")
    if "warning" in result:
        print(result["warning"])
    print("Нормализованная точность: " + ", ".join(f"{m} {result['normalized']['accuracy'][m]:.1%}" for m in MODES))
    sem = result["semantic"]
    print("Семантическая точность (границы до завершения независимой разметки): " + ", ".join(
        f"{m} [{sem['by_mode'][m]['document_accuracy_bounds'][0]:.1%}; {sem['by_mode'][m]['document_accuracy_bounds'][1]:.1%}]" for m in MODES))
    print(f"Полей на независимую проверку: {sem['manual_review_count']}")
    print(f"Сохранено: {args.experiment / 'analysis.json'}")


if __name__ == "__main__":
    main()
