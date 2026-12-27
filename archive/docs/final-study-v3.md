# Финальный протокол исследования · редакция v3

Изменение зарегистрировано 5 декабря 2026 года до открытия test. Исследование архитектур проводилось только на dev. Для этой редакции API не вызывались и test не открывался.

**C-split остаётся основной архитектурой P4/P5.** При 0,80 на natural dev она получила F1 0,667 и 0 FP, а A3 дала лучший результат на controlled dev, 13/15 против 11/15 у C-split. A0 и C-split дважды получили 11/15 без FP на controlled. A0 потребовал на 38% меньше вопросов, а A2 нашла три из четырёх естественных ошибок ценой четырёх FP. Эти наблюдения обосновывают сохранение основной архитектуры и отдельное сравнение альтернатив. Превосходство C-split на всех сценариях не установлено. [Математика, результаты и трассы dev](decision-architectures-study.md)

| Блок | Методы | Режим | Статус |
|---|---|---|---|
| Основное сравнение | P0–P5 | End-to-end, порог 0,80 для P4/P5 | Первичная семантическая точность документов и пять сравнений с P0 |
| Диагностика основного сравнения | P0–P5 | First-verdict по существующему протоколу | Источник первого вердикта P5 и существующего офлайн-анализа 0,78 для P4/P5 |
| Дополнительное сравнение архитектур Jev | A0 Joint Noul, A1 C-split, A3 Diagnostic Choice | First-verdict, порог 0,80 | A0/A3 запрашиваются, A1 берётся из first-verdict P5 |
| Архив dev | A2 Status-First | Сохранённый dev-прогон | Результаты и код сохранены |
| Отдельные исследования | HJ, HL, T-Decision-1 | Собственные протоколы | За пределами указанных test-команд |

Для основной серии сохраняются прежние срезы и бюджеты. Один слепой RU-freeze на 150 диалогах, затем три повтора на natural, controlled из 40 пар и пяти clean-контролях. Дополнительная серия использует те же кандидаты и индексы повторов. Для каждой записи A1 проверяются хеши входов и конфигурации, модель Jev, контракт, порог, стадия, сырой и подготовленный кандидат, точные `state` и `questions`, ответы и восстановленный балл. Ссылка на исходный HTTP-запрос сохраняется с SHA-256. В каждом повторе A1 получает первый вердикт P5 с тем же номером повтора. При несовпадении запуск останавливается для проверки артефактов. Пропущенный вердикт P5 отражается в покрытии и не заменяется новым запросом A1.

В дополнительном анализе сравниваются TP, FP, FN, TN, Precision, Recall, F1, AP, ROC-AUC и покрытие. Естественные ошибки оцениваются на семантических корнях, контролируемые — на целевом пути и всех корнях, clean — по FP и доле документов без замечаний. Для качества используется пересечение валидных ответов трёх методов внутри повтора. В отчёте сохраняются полный знаменатель и число валидных ответов каждого метода. Задержка и стоимость A1 берутся из P5 с отдельной колонкой нулевого добавочного расхода. Дополнительное сравнение описательное. Порог 0,80 фиксирован, оптимизация прекращена. Ранее зарегистрированное 0,78 остаётся вторичным офлайн-пересчётом P4/P5 основной серии. [Основной научный протокол](research-protocol.md) · [Зафиксированный основной профиль v2](final-test-protocol.md)

## Смета и лимиты

Оценка основной серии v2 составляет $7,83 по фактическим dev-расходам и $11,87 при ремонте всех кандидатов. Дополнительная смета масштабирует суммарный расход A0 и A3 первого dev-прогона до трёх test-повторов. Используются $0,06228544 на 46 natural-кандидатах и $0,04506954 на 30 controlled-кандидатах. Для clean применяется ставка controlled, для natural — верхний сценарий наличия 150 кандидатов. Тариф Jev составляет $0,052 за 1 млн входных токенов.

| Блок | Оценка, USD | Верхняя граница запросов до резерва |
|---|---:|---:|
| Основная серия с общей инициализацией | $7,83 | 12 585 |
| A0 и A3, natural | $0,61 | 900 |
| A0 и A3, controlled | $0,36 | 480 |
| A0 и A3, clean | $0,02 | 30 |
| A1 из P5 | $0,00 дополнительно | 0 |
| Весь план | **$8,82** | **13 995** |

Сценарий ремонта всех кандидатов основной серии даёт около **$12,87** с дополнительным сравнением. Лимиты команд включают небольшой резерв на прерывания и ограничивают число вызовов. Денежные значения зависят от фактических токенов и usage. Число новых запросов A1 равно нулю, что экономит до 705 обращений относительно отдельного запуска A1.

## Порядок запуска и восстановления

Шаг 0 выполняется офлайн из корня репозитория.

```bash
sha256sum --check configs/final-test-p0-p5-v2.sha256
sha256sum --check configs/final-study-v3.sha256
sha256sum --check configs/decision-architectures-dev-20261205.sha256
.venv/bin/python -B -m scripts.run_final_test --describe
.venv/bin/python -B -m scripts.run_final_architectures --describe
```

Следующие команды предназначены для будущего разрешённого запуска. Используйте один `tag` на всю серию и сохраните его вместе с командами.

```bash
set -e
export LLM_PROMPT_LANGUAGE=ru LLM_MODEL=gpt-6-luna DECISION_MODEL=typesafe/jev-1.14
tag="$(date -u +%Y%m%dT%H%M%SZ)"
base="experiments/final-study-v3-${tag}"

.venv/bin/python -B -m scripts.run_final_test --confirm-final-test --live \
  --sample freeze --max-calls 625 --output-dir "${base}-freeze"

for scope in first-verdict end-to-end; do
  case "$scope" in
    first-verdict) n_cap=2275; c_cap=1215; x_cap=80 ;;
    end-to-end)    n_cap=5425; c_cap=2895; x_cap=185 ;;
  esac
  .venv/bin/python -B -m scripts.run_final_test --confirm-final-test --live \
    --sample natural --scope "$scope" --frozen "${base}-freeze" \
    --max-calls "$n_cap" --max-independent-calls 465 --output-dir "${base}-natural-${scope}"
  .venv/bin/python -B -m scripts.run_final_test --confirm-final-test --live \
    --sample controlled --scope "$scope" --max-calls "$c_cap" \
    --max-independent-calls 255 --output-dir "${base}-controlled-${scope}"
  .venv/bin/python -B -m scripts.run_final_test --confirm-final-test --live \
    --sample clean --scope "$scope" --max-calls "$x_cap" \
    --max-independent-calls 20 --output-dir "${base}-clean-${scope}"
done

for sample in natural controlled clean; do
  case "$sample" in
    natural) cap=925 ;;
    controlled) cap=495 ;;
    clean) cap=35 ;;
  esac
  .venv/bin/python -B -m scripts.run_final_architectures --confirm-final-test --live \
    --p5-run "${base}-${sample}-first-verdict" --max-calls "$cap" \
    --output-dir "${base}-${sample}-architectures"
done
```

При прерывании сохраните каталоги и журналы. Повторите только остановившуюся команду с исходным `base`, теми же аргументами и добавленным `--resume`. Завершённые чекпойнты пропускаются. Зарезервированные HTTP-попытки, включая запросы без сохранённого ответа, остаются в счётчике. Прерванный до чекпойнта запрос может быть отправлен вновь в пределах исходного лимита. После восстановления продолжите с первого ещё не запущенного блока. При исчерпании лимита сохраните частичный результат и журнал. Смена модели, данных или исходного каталога P5 требует отдельного решения по протоколу.

Офлайн-скоринг после закрытия трасс. Слепые решения по новым эквивалентностям добавляются через `--reviews independent-review.jsonl` и новый выходной каталог. Все анализы переиспользуют сохранённые ответы.

```bash
for sample in natural controlled clean; do
  for scope in first-verdict end-to-end; do
    run="${base}-${sample}-${scope}"
    .venv/bin/python -B -m scripts.run_final_test --confirm-final-test \
      --score-run "$run" --output-dir "${run}-scored"
  done
  run="${base}-${sample}-architectures"
  .venv/bin/python -B -m scripts.run_final_architectures --confirm-final-test \
    --p5-run "${base}-${sample}-first-verdict" \
    --score-run "$run" --output-dir "${run}-scored"
done
```

[Регистрация v3](../configs/final-study-v3.json) · [Раннер дополнительного сравнения](../scripts/run_final_architectures.py)
