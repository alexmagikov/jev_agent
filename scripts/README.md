# Скрипты JEV

Запускайте модули из корня `jev-agent`. Для рабочих модулей используйте префикс `scripts.`, для архивных групп — `archive.scripts.`, для зарегистрированных протоколов — `archive.experiments.`.
В исторических документах и манифестах путь `configs/` соответствует нынешнему `archive/configs/`.

| Группа | Модули и назначение |
| --- | --- |
| [Архив dataset](../archive/scripts/dataset/) | `build_*_dataset` собирают v2, challenge, coverage, evaluation50, tricky35 и ru_invoice. `score_ru_invoice` оценивает сохранённый эксперимент по внешнему набору. `plan_dataset_v3`, `check_dataset_v3`, `audit_dataset_v3_test` и `jev_probe_pairs` работают с планом, разметкой и контролируемыми парами v3. |
| `experiments` | `run_experiment` и `analyze_experiment` запускают и разбирают обычный эксперимент. `jev_injection` отвечает за внесённые ошибки и их оценку. |
| [Архив](../archive/experiments/) | [Конфигурации](../archive/configs/), `run_final_test`, `run_final_verifier`, `run_final_architectures` и семейство `*final_study*` реализуют зарегистрированные протоколы, расчёт бюджета, обработку трасс и запись контрольных точек. |
| [Архив analysis](../archive/scripts/analysis/) | `analyze_threshold_study` и `threshold_study_sources` исследуют пороги по архивным трассам. `analyze_uncertainty_reverification`, `analyze_adaptive_architecture_cascade` и `analyze_cascaded_verification` рассчитывают повторные проверки и каскады. |
| `shared` | `audit_jev` выполняет парный аудит и читает сохранённые трассы. `measure_request_sizes` сериализует запросы локально. `paths` содержит корень проекта и проверку зарегистрированных файлов. |
| [Архив history](../archive/scripts/history/) | Раннеры и анализаторы dev-серий по архитектурам, сравнению верификаторов, E2E, извлечению, семантическим альтернативам и T-Decision. Здесь же контрольные пробы, варианты первого вердикта, исследования качества вопросов Jev и инструменты восстановления ранее записанных запусков. |

Для гибридного верификатора общие проверки вынесены в [hybrid_checks.py](../src/verification/hybrid_checks.py), расчёт ранговых метрик — в [audit.py](../src/evaluation/audit.py). Ранний вариант скрипта первой проверки, прежде сохранённый как `scripts/AGENTS.md`, доступен [в архиве](../archive/scripts/history/run_first_verdict.py.txt).

## Офлайн-команды

```bash
PYTHON="$PWD/.venv/bin/python"
"$PYTHON" -B -m archive.scripts.dataset.build_evaluation50_dataset --check
"$PYTHON" -B -m archive.scripts.dataset.check_dataset_v3 --split dev \
  --probe-pairs data/archive/v3/jev_probe_pairs_dev.jsonl
"$PYTHON" -B -m archive.scripts.dataset.audit_dataset_v3_test
"$PYTHON" -B -m scripts.shared.measure_request_sizes
"$PYTHON" -B -m scripts.experiments.run_experiment --split dev --limit 5
"$PYTHON" -B -m scripts.experiments.analyze_experiment "experiments/имя-запуска"
"$PYTHON" -B -m archive.experiments.run_final_study --smoke-test
"$PYTHON" -B -m archive.experiments.run_final_study --dry-run \
  --output .scratch/final-study-dry-run
"$PYTHON" -B -m archive.experiments.run_final_study_dev_smoke --dry-run
"$PYTHON" -B -m archive.scripts.history.run_first_verdict \
  --seed-trace experiments/v3-natural-c-split/trace.jsonl \
  --architecture c-split-negative
```

В последней команде прежний refined-раннер соответствует `--architecture c-split-refined`, варианту по умолчанию. Варианты `c-split-value-refined`, `c-split-status-refined` и `c-split-numeric-focus` выбираются тем же флагом.

## Зарегистрированные исследования и v3.2

Снимок в [archive/versions/v31](../archive/versions/v31) хранит исходные модули приложения и скрипты с прежней структурой каталогов. В [registered](../archive/versions/registered/) сохранены соответствующие манифестам версии `src/main.py`, `src/audit_scoring.py` и `versions/v32/study/run_architectures.py`. Проверяйте исторические манифесты из собранной копии. Существующее расхождение в профиле финального верификатора описано в [журнале T-Decision](../archive/docs/historical-t-decision-hash.md).

```bash
PYTHON="$PWD/.venv/bin/python"
"$PYTHON" -B -m archive.scripts.history.checkout --output .scratch/historical-v31
(
  cd .scratch/historical-v31
  sha256sum --check --quiet versions/v32/base-source.sha256
  sha256sum --check --quiet versions/v32/release.sha256
  "$PYTHON" -B -m scripts.run_final_study --smoke-test
  LLM_API_KEY=offline LLM_MODEL=gpt-6-luna \
    DECISION_API_KEY=offline DECISION_MODEL=typesafe/jev-1.14 \
    "$PYTHON" -B -m scripts.run_final_study --dry-run --output offline-preflight
)
```

В исторической копии ссылки внутри `experiments/` указывают на архивные входы. Для вывода используйте новый каталог. Записанные конфигурации с абсолютными путями требуют исходного пути при сверке конфигурации возобновления.

Для подготовки обеих версий используйте историческую копию из предыдущего шага.

```bash
PYTHON="$PWD/.venv/bin/python"
(cd .scratch/historical-v31 && "$PYTHON" -B -m versions.v32.prepare --output ../v32-reorganized)
(cd .scratch/historical-v31 && "$PYTHON" -B -m versions.v32.prepare --contract 3.1 --output ../v31-reorganized)
(cd .scratch/v32-reorganized && "$PYTHON" -B -m versions.v32.audit)
(cd .scratch/v32-reorganized && "$PYTHON" -B -m versions.v32.smoke)
(cd .scratch/v32-reorganized && "$PYTHON" -B -m versions.v32.dev --cell E4 --dry-run)
(cd .scratch/v31-reorganized && "$PYTHON" -B -m versions.v32.dev --cell E2 --dry-run)
```

[Протокол миграции v3.2](../archive/docs/migration-v3.2.md) · [Сетевой smoke, смета и команды dev](../archive/versions/v32/study/network-readiness.md).

## Дерево модулей

```text
scripts/
├── experiments/
│   ├── analyze_experiment.py
│   ├── jev_injection.py
│   └── run_experiment.py
└── shared/
    ├── audit_jev.py
    ├── measure_request_sizes.py
    └── paths.py

archive/scripts/
├── dataset/
│   ├── audit_dataset_v3_test.py
│   ├── build_challenge_dataset.py
│   ├── build_coverage_dataset.py
│   ├── build_dataset_v2.py
│   ├── build_evaluation50_dataset.py
│   ├── build_ru_invoice_dataset.py
│   ├── build_tricky35_dataset.py
│   ├── check_dataset_v3.py
│   ├── jev_probe_pairs.py
│   ├── plan_dataset_v3.py
│   └── score_ru_invoice.py
├── analysis/
│   ├── analyze_adaptive_architecture_cascade.py
│   ├── analyze_cascaded_verification.py
│   ├── analyze_threshold_study.py
│   ├── analyze_uncertainty_reverification.py
│   └── threshold_study_sources.py
└── history/
    ├── analyze_decision_architectures.py
    ├── analyze_extractor_verification_dev.py
    ├── analyze_jev_improvement.py
    ├── analyze_live_e2e_dev.py
    ├── analyze_live_semantic_alternatives.py
    ├── analyze_live_verifier_comparison.py
    ├── analyze_research_archive.py
    ├── checkout.py
    ├── jev_contrastive_study.py
    ├── jev_improvement_study.py
    ├── jev_scope_study.py
    ├── resume_live_verifier_comparison.py
    ├── run_controlled_probes.py
    ├── run_decision_architectures.py
    ├── run_extractor_verification_dev.py
    ├── run_first_verdict.py
    ├── run_live_e2e_dev.py
    ├── run_live_semantic_alternatives.py
    ├── run_live_verifier_comparison.py
    ├── run_negative_controlled.py
    ├── run_research.py
    ├── semantic_verification_alternatives.py
    ├── sweep_numeric_focus.py
    ├── t_decision_experiment.py
    └── t_decision_runtime.py
```
