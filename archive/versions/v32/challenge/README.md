# Challenge v3.2: подготовка P0 DeepSeek / Qwen

- [Протокол, профили, ограничения, смета и команды](../../../docs/challenge-dev-extractor-study.md)
- [30 dev-диалогов, эталоны и аудит](../../../data/challenge-v3.2-dev/README.md)
- `p0.py` — dry-run/live orchestration поверх неизменённого frozen P0.
- `scoring.py` — офлайн-оценка, раздельные исходы и snapshot-bound reviews.
- `comparison.py` — общая таблица завершённых моделей без новых запросов.
- `audit_dev.py` — схема, арифметика, источники, T/S/D и дубликаты.
- `selftest.py` — mock integration в временных каталогах, без сетевого доступа.
- `profiles.json` — Qwen/PrimeIntellect и DeepSeek/BytePlus; только параметры транспорта.
- `*-endpoints.json` — публичные GET-снимки, цены в RUB/token.
- `pilot17.json` — те же 17 исторических dev ID, без нового отбора.
- `estimate.py` и `estimate.json` — офлайн-смета, не результаты моделей.
- `runtime.sha256` — точные исходники применённого v3.2 runtime.
- `package.sha256` — отдельный manifest новых материалов; исторический release не меняется.

По умолчанию CLI выполняет только dry-run. Платные этапы подготовлены к согласованию и не запускались. Не выполняйте `author_dev.py` после утверждения/начала исследования: это рецепт авторства первого снимка, а не инструмент адаптации сценариев по ответам модели.
