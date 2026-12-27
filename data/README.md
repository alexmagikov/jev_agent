# Данные курсовой работы

Основной корпус — [ru-banking-dialogues](ru-banking-dialogues/README.md).
Его выборка [Test](ru-banking-dialogues/test/) содержит 150 синтетических
диалогов из 30 сценарных семейств. Из них 110 относятся к выставлению счетов,
30 — к переводам между своими счетами, в 10 случаях документ не требуется.

| Файл | Содержание |
|---|---|
| [Dev](ru-banking-dialogues/dev/) | 50 диалогов для разработки |
| [Test](ru-banking-dialogues/test/) | Диалоги, эталоны, допустимые варианты ответов, цитаты и план сценариев |
| [Controlled](ru-banking-dialogues/controlled/) | 40 контрастных пар на основе Test |
| [Hard Controlled](ru-banking-dialogues/hard-controlled/) | 50 усложнённых контрастных пар |
| [manifest.sha256](ru-banking-dialogues/manifest.sha256) | Контрольные суммы JSONL всех четырёх разделов |
| [form_templates.json](form_templates.json) | Общие шаблоны документов |

В [итоговых результатах Natural](../experiments/README.md) учтены уточнения
авторской разметки из [реестра решений](ru-banking-dialogues/test/accepted-values.jsonl). Исходные метки в Test сохранены.

## Архив

Предварительные версии Test
и ранние наборы находятся в [archive/](archive/README.md).
По умолчанию CLI использует [Dev](ru-banking-dialogues/dev/).
Для исходных кейсов курса укажите `--dataset data/archive/original --split all`.
Другие варианты описаны в [руководстве](../README.md#выбор-данных).
В исторических манифестах и версиях кода сохранены прежние пути.
Для запуска старых скриптов с исходной структурой каталогов можно
распаковать снимок проекта из корня репозитория во временный каталог.

```sh
dir=$(mktemp -d)
git archive cfa9f0227506c1db423dc510b86f560b75fc4130 | tar -x -C "$dir"
cd "$dir"
```
