# Ночной отчёт по jev-agent

## Что готово

- В отдельном экспериментальном контуре реализованы P1 Self-Refine, P2 Independent Extraction и P3 Holistic LLM-as-a-Judge. P0 использует штатный llm-only с Python, P4 и P5 используют исходный положительный C-split через Luna и Jev.
- Единый dev-раннер поддерживает замороженные кандидаты, независимые повторы, first-verdict, end-to-end и дополнительный свежий end-to-end. HTTP-журнал записывает точные тела запросов и ответов без заголовков авторизации. Бюджет независимого извлечения P2 считается отдельно. Чекпоинт сохраняется для каждого кандидата и метода. При восстановлении завершённые записи пропускаются, незавершённый кандидат начинается заново. Предыдущие HTTP-попытки остаются в бюджете.
- Отчёт включает строгую, нормализованную и семантическую точность, детекцию, калибровку, переходы полей, покрытие, selective risk, стоимость, задержку и парные статистические сравнения. Семантические расхождения с неизвестным решением можно разметить независимо и пересчитать офлайн.
- Повторно проверены архивные Jev/Luna на одинаковых входах, варианты C-split, устойчивость верификаторов и шесть RU/EN-прогонов. Сохранены таблицы, пять графиков и реестр архивных отчётов. Готовых результатов T-Decision-1 в локальном архиве не найдено.

[Научный протокол](research-protocol.md) · [Архивный отчёт и графики](research-archive/report.md)

## Файлы

| Файл | Назначение |
| --- | --- |
| [archive/scripts/history/run_research.py](../archive/scripts/history/run_research.py) | Планирование, запуск dev, проверка SHA-256, восстановление и офлайн-пересчёт |
| [src/research_methods.py](../src/research_methods.py) | Реализации P1–P3 и запуск всех шести методов на общих компонентах |
| [src/research_journal.py](../src/research_journal.py) | HTTP-бюджет по фазам и журнал точных тел запросов и ответов |
| [src/research_scoring.py](../src/research_scoring.py) | Итоговое качество, детекция, калибровка, статистика, расход и задержка |
| [archive/scripts/history/analyze_research_archive.py](../archive/scripts/history/analyze_research_archive.py) | Воспроизводимый офлайн-анализ истории |
| [tests/test_research.py](../tests/test_research.py) | Тесты методов, HTTP-трассы, отсутствия утечки, бюджета, восстановления и статистики |
| [docs/research-archive](research-archive/report.md) | Сводный отчёт, SVG-графики и машинно-читаемые данные |
| [.gitignore](../.gitignore) | Разрешение на отслеживание новых исследовательских документов |

## Проверки и ограничения

Предварительная проверка нашла 50 естественных диалогов, 46 сохранённых черновиков, 454 корневых поля и 15 контролируемых пар. Для архивного сравнения дополнительно проверены подготовленные кандидаты и порядок вопросов C-split. Проверки проводились локально. Реальные API и модели не запускались, исторические результаты не перезаписывались, test не использовался.

Целевой набор прошёл 86 проверок, включая 14 новых mock- и интеграционных тестов. Полный pytest останавливается при сборе на импорте `_NUMBER_HINTS_NOTE` в `tests/test_jev_v2_prompts.py`. Отдельный расширенный запуск показал 161 пройденную и 27 упавших проверок. Падения относятся к существующим тестам, в том числе к ожиданиям версии метрик, полярности и области ремонта. Эти файлы не входят в изменения.

При неполной смысловой разметке отчёт показывает границы точности и выгружает снимки для независимого решения. Неизвестный тариф и отсутствующие данные usage сохраняются как отсутствующие значения. Модуль запуска использует блокировку файлов Linux. Live-совместимость текущих аккаунтов и тарифов проверится только при запуске пользователем.

## Команды dev

Выполнять из корня `jev-agent`. В локальной конфигурации задать ключи и адреса сервисов, `LLM_MODEL=gpt-6-luna`, `DECISION_MODEL=typesafe/jev-1.14` и `LLM_PROMPT_LANGUAGE=ru`. Для оценки USD указать реальные входные и выходные тарифы обоих провайдеров. Настройки извлечения и верификации Luna берутся из одной конфигурации. Первые команды используют локальные данные.

```bash
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_research.py
.venv/bin/python -B -m archive.scripts.history.run_research --sample controlled --scope first-verdict
.venv/bin/python -B -m archive.scripts.history.run_research --sample natural --scope first-verdict
.venv/bin/python -B -m archive.scripts.history.run_research --sample natural --scope end-to-end
.venv/bin/python -B -m archive.scripts.history.analyze_research_archive --output-dir .scratch/research-archive-new
```

Команды с `--live` выполняют реальные платные запросы. Укажите новый общий суффикс, чтобы отделить прогоны. Порог везде 0,8, число повторов 3. Лимиты включают небольшой резерв на прерванные попытки, а не являются прогнозом цены.

```bash
tag="$(date -u +%Y%m%dT%H%M%SZ)"

.venv/bin/python -B -m archive.scripts.history.run_research --live --sample controlled --scope first-verdict \
  --max-calls 480 --max-independent-calls 100 --output-dir "experiments/research-${tag}-controlled-first"

.venv/bin/python -B -m archive.scripts.history.run_research --live --sample natural --scope first-verdict \
  --max-calls 735 --max-independent-calls 150 --output-dir "experiments/research-${tag}-natural-first"

.venv/bin/python -B -m archive.scripts.history.run_research --live --sample natural --scope end-to-end --attempts 2 \
  --max-calls 1720 --max-independent-calls 150 --output-dir "experiments/research-${tag}-natural-e2e"

.venv/bin/python -B -m archive.scripts.history.run_research --live --sample controlled --scope end-to-end --attempts 2 \
  --max-calls 1120 --max-independent-calls 100 --output-dir "experiments/research-${tag}-controlled-e2e"
```

Для отдельного замера полной стоимости с новой классификацией и извлечением запустить дополнительный свежий end-to-end. Этот режим измеряет каждый метод от входного диалога, поэтому стартовые кандидаты могут различаться.

```bash
.venv/bin/python -B -m archive.scripts.history.run_research --live --sample natural --scope end-to-end --fresh --repeats 1 \
  --max-calls 1850 --max-independent-calls 55 --output-dir "experiments/research-${tag}-fresh-e2e"
```

Для восстановления повторить исходную команду с тем же каталогом и суффиксом, добавив `--resume`. Явно проверить `stop`, `scheduled_trials` и `complete_checkpoints` в `report.json`. Для вероятностных методов выбранные на контролируемых dev пороги доступны в `controlled_dev_thresholds`. Если нужны end-to-end результаты при этих порогах, запускать отдельно с `--methods P4` или `--methods P5` и соответствующим `--threshold`. Свежие и замороженные измерения сравнивать отдельно.

Заполненные независимым разметчиком записи `manual_review_required` с полями `case_id`, `field`, `expected`, `predicted`, `equivalent` и `reason` сохранить в JSONL. Пересчитать без API и без изменения исходного отчёта.

```bash
.venv/bin/python -B -m archive.scripts.history.run_research \
  --score-run "experiments/research-${tag}-natural-e2e" --reviews independent-review.jsonl \
  --output-dir "experiments/research-${tag}-natural-e2e-reviewed"
```
