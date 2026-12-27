"""Summarize saved experiments offline without recalculating outputs from models."""
import argparse
import csv
from html import escape
from pathlib import Path

from archive.scripts.history.t_decision_experiment import ROOT, archived_results, collect, load_inputs
from src.research.journal import read_json, write_json
from src.research.scoring import calibration

ARCHIVE = ROOT / "experiments"
NATURAL = "v3-natural-luna-20261202T152108Z/comparison.json"
STABILITY = "v3-verifier-stability-20261202T154942Z/report.json"
LANGUAGE = "v3-prompt-language-20261204-repeats.25ZbO3/comparison.json"
SWEEP = "v3-threshold-sweep-20261202/thresholds.csv"
VARIANTS = {
    "original": ("v3-controlled-comparison-20261202T140943Z/c-split-original", "v3-natural-c-split-original"),
    "c-split": ("v3-controlled-comparison-20261202T140943Z/c-split", "v3-natural-c-split"),
    "calc": ("v3-controlled-comparison-20261202T140943Z/c-split-calc", "v3-natural-c-split-calc"),
    **{x: (f"{x}-controlled-r1", f"{x}-natural-r1") for x in
       ("negative", "refined", "value-refined", "status-refined", "numeric-focus")},
}
COLORS = ("#2363a5", "#b25232", "#2e785d", "#8b568d")


def load(relative):
    return read_json(ARCHIVE / relative)


def inventory():
    rows = []
    for path in sorted(ARCHIVE.rglob("*.json")):
        relative = path.relative_to(ARCHIVE)
        if "snapshot" in relative.parts or path.name not in {"report.json", "comparison.json", "metrics.json"}:
            continue
        data = read_json(path)
        keys = ("split", "contract_version", "verifier_architecture", "verifier_model", "llm_model",
                "total_cases", "attempted_cases", "complete_pairs", "exact_document_accuracy",
                "normalized_document_accuracy", "elapsed_seconds", "complete")
        row = {"source": str(relative), **{k: data[k] for k in keys if k in data}}
        config = data.get("config", {})
        if isinstance(config, dict):
            row.update({k: config[k] for k in ("architecture", "model", "threshold", "contract_version") if k in config})
        rows.append(row)
    return rows


def percent(value):
    return f"{value:.2%}" if value is not None else "—"


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def svg(path, title, xlabel, ylabel, series):
    """Dependency-free, normalized axes for saved empirical curves."""
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="420" viewBox="0 0 760 420" '
             'role="img" aria-labelledby="title">', '<rect width="100%" height="100%" fill="white"/>',
             f'<title id="title">{escape(title)}</title>', '<g font-family="sans-serif" fill="#192c40">']
    parts.append(f'<text x="64" y="30" font-size="19">{escape(title)}</text>')
    for i in range(6):
        x, y = 65 + i * 120, 330 - i * 53
        parts.extend([f'<path d="M {x} 65 V 330 M 65 {y} H 665" stroke="#e0e5ea"/>',
                      f'<text x="{x}" y="350" text-anchor="middle" font-size="12">{i/5:g}</text>',
                      f'<text x="53" y="{y+4}" text-anchor="end" font-size="12">{i/5:g}</text>'])
    parts.extend([f'<text x="365" y="374" text-anchor="middle">{escape(xlabel)}</text>',
                  f'<text transform="translate(18 200) rotate(-90)" text-anchor="middle">{escape(ylabel)}</text>'])
    for i, (name, points) in enumerate(series.items()):
        color = COLORS[i % len(COLORS)]
        coords = [(65 + x * 600, 330 - y * 265) for x, y in points if x is not None and y is not None]
        if coords:
            line = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
            parts.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2.5"/>')
            if len(coords) <= 10:
                parts.extend(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"/>' for x, y in coords)
        parts.append(f'<text x="{65+175*i}" y="402" fill="{color}">{escape(name)}</text>')
    parts.append("</g></svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def roc_pr(points):
    thresholds = sorted({p for p, _ in points}, reverse=True)
    positives = sum(y for _, y in points)
    negatives = len(points) - positives
    roc, pr = [(0, 0)], [(0, 1)]
    for t in thresholds:
        tp = sum(p >= t and y for p, y in points)
        fp = sum(p >= t and not y for p, y in points)
        roc.append((fp / negatives, tp / positives))
        pr.append((tp / positives, tp / (tp + fp)))
    return roc, pr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    archived = inventory()
    jobs, gold, reviews, baselines = load_inputs(ROOT)  # checks candidate and question identity
    archived_natural = load(NATURAL)["verifiers"]
    matched = {}
    roc, pr, reliability = {}, {}, {}
    for model, baseline in baselines.items():
        fixed, points, mechanisms = collect(jobs, archived_results(jobs, baseline), gold, reviews, .8)
        matched[model] = {"fixed": fixed, "mechanisms": mechanisms,
                          "natural_pipeline": archived_natural["jev" if model.startswith("Jev") else "llm"]}
        roc[model], pr[model] = roc_pr(points["natural_roots"])
        matched[model]["calibration"] = calibration(points["natural_roots"])
        reliability[model] = [(b["confidence"], b["frequency"]) for b in matched[model]["calibration"]["bins"]]

    stability = load(STABILITY)
    language = load(LANGUAGE)
    variants = []
    for name, (controlled, natural) in VARIANTS.items():
        a, b = load(f"{controlled}/report.json"), load(f"{natural}/report.json")
        detection = b.get("first_verdict", b.get("error_detection"))
        if detection["threshold"] != .8 or a["config"]["threshold"] != .8:
            raise ValueError(f"{name}: incompatible operating threshold")
        variants.append({"short_name": name, "architecture": a["config"]["architecture"],
                         "controlled_source": controlled, "natural_source": natural,
                         "pairs": a["pair_successes"], "complete_pairs": a["complete_pairs"],
                         "natural_fields": detection["evaluated_fields"], "semantic": detection["semantic_reviewed"]})

    write_json(output / "summary.json", {"inventory": archived, "matched": matched, "architectures": variants,
                                       "stability": stability, "prompt_language": language})
    svg(output / "natural-roc.svg", "Jev и Luna · ROC на естественных полях", "FPR", "Recall", roc)
    svg(output / "natural-pr.svg", "Jev и Luna · PR на естественных полях", "Recall", "Precision", pr)
    svg(output / "natural-calibration.svg", "Калибровка на естественных полях", "Оценка ошибки", "Частота ошибки",
        {**reliability, "Идеальная калибровка": [(0, 0), (1, 1)]})
    with (ARCHIVE / SWEEP).open(encoding="utf-8", newline="") as stream:
        sweep = list(csv.DictReader(stream))
    series = {name: [(float(row["threshold"]), float(row["f1_mean"])) for row in sweep
                     if row["model"] == key and row["scope"] == "natural_roots" and row["f1_mean"]]
              for name, key in (("Jev", "jev"), ("Luna", "luna"))}
    svg(output / "stability-f1.svg", "Средний F1 трёх повторов по порогу", "Порог", "F1", series)
    svg(output / "language-accuracy.svg", "Семантическая точность документов · три повтора",
        "Повтор (0,5 = 2-й)", "Точность", {lang.upper(): [(i / 2, language["runs"][f"{lang}{i+1}"]["accuracy"]["semantic_doc"])
                                                          for i in range(3)] for lang in ("ru", "en")})

    comparison = []
    pipeline = []
    for model, r in matched.items():
        values = r["fixed"]["natural_roots"]
        det = r["natural_pipeline"]["first_verdict"]["semantic_reviewed"]
        comparison.append([model, sum(values[k] for k in ("tp", "fp", "fn", "tn")),
                           "/".join(str(values[k]) for k in ("tp", "fp", "fn", "tn")),
                           percent(values["f1"]), percent(det["roc_auc"]), percent(det["average_precision"]),
                           percent(r["fixed"]["controlled_targets"]["pair_success_rate"])])
        audit = r["natural_pipeline"]
        before, after = (audit["document_accuracy_counts"][k]["semantic_correct"] for k in ("before", "after"))
        pipeline.append([model, before, after, audit["complete_cases"], audit["field_changes"]["corrected"],
                         audit["field_changes"]["regressed"], f'{audit["elapsed_seconds"]:.1f}',
                         f'{audit["cost_comparison"]["audit_total_usd"]:.6f}'])
    mechanisms = [[mechanism, *(f'{r["mechanisms"][mechanism]["success"]:.0%}' for r in matched.values())]
                  for mechanism in matched["Jev 1.14"]["mechanisms"]]

    families = [[r["architecture"], f'{r["pairs"]}/{r["complete_pairs"]}', r["natural_fields"],
                 "/".join(str(r["semantic"][k]) for k in ("tp", "fp", "fn", "tn")), percent(r["semantic"]["f1"])]
                for r in variants]
    repeat_rows = [[name, r["questions"]["changed"], r["root_fields"]["changed"],
                    percent(r["root_fields"]["pair_disagreement_rate"]),
                    percent(r["metrics"]["semantic_reviewed"]["f1"]["mean"]),
                    percent(r["metrics"]["semantic_reviewed"]["f1"]["sample_sd"])]
                   for name, r in stability["models"].items()]
    language_rows = [[name.upper(), *(percent(r["accuracy"][f"{m}_doc"]) for m in ("strict", "normalized", "semantic")),
                      percent(r["accuracy"]["semantic_field"]), len(r["errors"])]
                     for name, r in language["runs"].items()]
    report = f"""# Сохранённые эксперименты jev-agent

## Jev и Luna на одинаковых кандидатах

Проверены совпадение диалогов, подготовленных полей, состояния и порядка вопросов C-split, версия 3.1 и положительная полярность. Порог 0,8. Естественная оценка включает 454 поля и 4 смысловые ошибки по независимой разметке. Контролируемый срез состоит из 15 пар. Успех пары требует обнаружить подмену и пропустить правильный целевой путь.

{table(["Модель", "Корни", "TP/FP/FN/TN", "F1", "ROC-AUC", "AP", "Успех пар"], comparison)}

Точность и затраты ниже относятся к архивному ремонту поверх замороженных кандидатов. Время и цена включают только архивный аудит. Первичное извлечение было сделано ранее. Сохранённые числа исправлений и регрессий используют архивное строгое сравнение полей.

{table(["Модель", "Смысловых документов до /50", "После /50", "Завершено", "Исправлено", "Регрессий", "Секунды", "USD аудита"], pipeline)}

При фиксированном пороге Jev в этом запуске лучше обнаруживал естественные ошибки, а Luna распознала больше контролируемых пар. На естественном срезе всего четыре положительных поля, поэтому один пропуск меняет полноту на 25 п. п.

{table(["Механизм (3 пары)", "Jev", "Luna"], mechanisms)}

[ROC](natural-roc.svg) · [Precision–Recall](natural-pr.svg) · [Калибровка](natural-calibration.svg)

## Варианты C-split на dev

Пары оцениваются по целевому пути. Строки показывают первые вердикты при 0,8. В естественном срезе для трёх ранних строк историческая версия оценки оставила 3 положительных поля и 3 нерассмотренных расхождения. В остальных строках используются 4 смысловые ошибки на 454 размеченных корнях. F1 между этими группами напрямую несопоставим. Часть архивов включает ремонт, поэтому их время и стоимость относятся к разным объёмам работы.

{table(["Архитектура", "Успех пар", "Корни", "TP/FP/FN/TN", "F1"], families)}

При полном покрытии разметки положительные варианты refined, value-refined, status-refined и numeric-focus дали F1 66,67%. У refined было больше верных обнаружений и два ложных замечания. Данных для устойчивого выбора варианта мало.

## Повторяемость верификаторов

Три отдельных повтора при тех же 46 кандидатах, 1 004 вопросах и 454 корнях. «Изменились» означает пересечение порога 0,8 хотя бы в одном повторе. Непрерывные оценки могут меняться и при неизменном бинарном решении. Парная доля использует три попарных сравнения по каждому корню.

{table(["Модель", "Изменились вопросы", "Изменились корни", "Парные расхождения", "Средний F1", "SD F1"], repeat_rows)}

На повторах средний F1 Luna оказался выше её результата в первом архивном сравнении. Исторический запуск и серия повторов учитываются раздельно.

[Средний F1 по порогу](stability-f1.svg)

## Язык извлечения

Шесть прогонов Luna llm-only на 50 dev-диалогах. Исходная классификация и оценка остаются в архивном режиме. В первых двух прогонах RU1/EN1 полная перезапись system prompts отсутствует. Повторы и разметка позволяют проверить качество и пересечения ошибок. Они имеют общие диалоги и не являются шестью независимыми выборками.

{table(["Прогон", "Стр. документы", "Норм. документы", "Смысл. документы", "Смысл. поля", "Смысловые ошибки"], language_rows)}

Устойчивого преимущества EN не обнаружено. Семантическая точность документов RU 96% ± 2 п. п., EN 94% ± 2 п. п. SD рассчитано по трём прогонам каждого языка. Ошибка V026 в поле subject повторилась во всех трёх EN-прогонах. Ни одно поле не было ошибочным во всех трёх RU-прогонах. V127 в поле amount_rub повторялось в обоих языках. Все пересечения сохранены в summary.json.

[Точность по повторам](language-accuracy.svg)

## Остальные артефакты и границы

В summary.json приведён реестр {len(archived)} локальных отчётов и сравнений, включая пилоты, другие наборы и повторные запуски. Эти записи нельзя объединить с основными таблицами без проверки совпадения исходной выборки, разметки, модели и политики обработки отказов. Отдельно учтены отсутствующие метрики. История T-Decision-1 содержит ноутбук и раннер. Готовых отчётов T-Decision-1 с инференсом в просмотренном архиве нет.
"""
    (output / "report.md").write_text(report, encoding="utf-8")
    print(output / "report.md")


if __name__ == "__main__":
    main()
