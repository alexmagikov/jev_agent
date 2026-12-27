"""Лимиты фактического контекста: символы, без оценки токенов или качества моделей."""
import json
from pathlib import Path

from scripts.shared.measure_request_sizes import c001_proposal
from src.cases.document_type import DocumentMessage
from src.extraction.fields import prepare_fields
from src.extraction.rules import QUOTED_PRODUCT_NAME_RULE
from src.providers.llm import build_extraction_prompt
from src.verification.checks import build_verification_questions


def test_invoice_extraction_prompt_stays_under_character_budget():
    # Полное правило даты добавило 687 символов: текущий промпт — 13184.
    # Округление до копеек и запасной вариант для ФИО с примером: текущий промпт — 13322.
    # Ревью промптов (покупатель, длины счёта и БИК, падеж subject, НДС, константы): 13804.
    # Услуги и работы во множественном числе без количества сохраняются: 14128.
    # Итог по строкам q1 * p1 + q2 * p2 и цитата возвращённого значения (challenge dev): 14313.
    # Coverage dev: реквизиты группами цифр, строка скидки, собственный номер счёта: 14625.
    # Регистр букв в описании позиции (Р9), не грамматический падеж: 14773.
    # Разбор пропусков Jev: приблизительные значения (Р7), относительная дата (Р6), «счёт ООО X» —
    # покупатель, регистр названия из строчных: 15485.
    # Р29: название без правовой формы — в именительном падеже, правовая форма не выдумывается: 15627.
    # Р30: явный итог против полных позиций без объяснения разницы — ambiguous: 15883.
    # Регистр первой буквы описания свободен (Р9 в редакции 2026-11-24): 15842.
    # Р24: почта, продиктованная словами, пишется адресом; цитата — сами слова: 15986.
    # Ревью промптов: исключения из дословного копирования, константа 1000 для «17к»: 16155.
    # Р34: подтверждённое предложение ассистента — источник: 16327.
    # Р34: пример подтверждения покупателя и НДС в текущем черновике: 16509.
    assert len(build_extraction_prompt("invoice_draft")) <= 16600


def test_c001_verification_questions_stay_under_character_budget():
    path = Path(__file__).resolve().parents[1] / "data/archive/original/cases.jsonl"
    case = next(row for line in path.read_text().splitlines()
                if (row := json.loads(line))["case_id"] == "C001")
    messages = [DocumentMessage.model_validate(message) for message in case["messages"]]
    proposal = c001_proposal()
    prepared = prepare_fields(proposal, messages, "invoice_draft")
    questions = build_verification_questions(prepared, proposal=proposal, messages=messages)
    status_checks = {key: question for key, question in questions.root.items() if key.endswith("::status_wrong")}
    specific_checks = {key: question for key, question in questions.root.items() if not key.endswith("::status_wrong")}
    # Явные пути и критерии wrong_role/incomplete/unsupported/noncanonical расширили вопросы.
    # Общее правило даты добавлено к вопросам basis_date.
    # Измеренные размеры C001: 70748 / 74728 / 77296 символов для трёх групп ниже.
    # Фиксированные пределы оставляют небольшой запас; status_wrong проверяется отдельно.
    # Общая нормализация названий учитывается отдельно от остальных правил.
    # Запасной вариант для ФИО повторяется в вопросах recipient_name: 71083 / 75063 / 77631.
    # Ревью промптов: падеж subject в правилах позиций, пример subject, «С НДС»: 73257 / 77237 / 79805.
    # Проверка формы описания позиции (description::noncanonical): 73257 / 78661 / 81443.
    # Правило для услуг без количества в этой проверке: 73257 / 79089 / 81871.
    # Coverage dev: реквизиты группами цифр, строка скидки, номер счёта, смысл «покупатель»: 74447 / 80279 / 83061.
    # Регистр букв в правилах описания позиций (Р9): 75382 / 81736 / 84518.
    # Регистр букв в вопросе о форме описания, а не только в правилах (пропуски K109, invoice-030): 75382 / 82041 / 84823.
    # Разбор пропусков Jev: правило покупателя в вопросах recipient_name, Р6, Р7, пояснение подсказок: 77281 / 83940 / 86722.
    # Пример регистра в вопросе о форме описан как ошибка, нумерованные списки в правиле регистра: 77431 / 84345 / 87127.
    # Р29 в правиле покупателя, оно повторяется в вопросах recipient_name: 77991 / 84905 / 87687.
    # Р30 в правиле суммы, оно повторяется в вопросах amount_rub: 79271 / 86185 / 88967.
    base_checks = {key: question.model_dump(mode="json") for key, question in specific_checks.items()}
    for question in base_checks.values():
        question["instructions"]["rules"] = [rule for rule in question["instructions"]["rules"]
                                               if rule != QUOTED_PRODUCT_NAME_RULE]
    other_checks = {key: question for key, question in base_checks.items() if ".description::" not in key}
    assert len(type(questions).model_validate(other_checks).model_dump_json()) <= 79400
    assert len(type(questions).model_validate(base_checks).model_dump_json()) <= 86300
    assert len(type(questions).model_validate(specific_checks).model_dump_json()) <= 89100
    assert len(status_checks) == len(type(prepared).model_fields)
    # Правило даты получает и basis_date::status_wrong; текущая группа — 20516 символов.
    # Определение ambiguous с неясной принадлежностью данных во всех status_wrong: 21673.
    # Coverage dev: правило групп цифр и смысл «покупатель» в status_wrong реквизитов: 22400.
    # Регистр букв в правилах позиций для items::status_wrong: 22587.
    # «Приблизительное» в определении ambiguous и правило покупателя для recipient_name: 23632.
    # Р29 в правиле покупателя для recipient_name::status_wrong: 23774.
    # Р30 в правиле суммы для amount_rub::status_wrong: 24030.
    assert len(type(questions).model_validate(status_checks).model_dump_json()) <= 24150
