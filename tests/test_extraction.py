import asyncio
import json
from decimal import Decimal

import pytest
import httpx2

from src.cases.document_type import DocumentMessage
from src.schemas.document_schemas import InvoiceFields, TransferFields
from src.extraction.fields import ExtractionError, ExtractionProposal, get_proposal_model, prepare_fields
from src.providers.llm import AsyncLLMExtractor, LLMError
from src.settings import LLMSettings


def proposal(document_type="invoice_draft", **overrides):
    model = InvoiceFields if document_type == "invoice_draft" else TransferFields
    fields = {
        name: {"status": "missing", "value": None, "evidence": []}
        for name in model.model_fields
    }
    fields.update(overrides)
    return {"fields": fields}


def filled(value, quote, message_id="m1"):
    return {
        "status": "fillable", "value": value,
        "evidence": [{"message_id": message_id, "quote": quote}],
    }


def prepare(data, text, document_type="invoice_draft", role="user"):
    return prepare_fields(
        ExtractionProposal.model_validate(data),
        [DocumentMessage(id="m1", role=role, text=text)],
        document_type,
    )


def test_python_computes_total_from_sourced_operands():
    data = proposal(amount_rub=filled(None, "3 стула по 4000"))
    data["fields"]["amount_rub"]["calculation"] = {
        "expression": "quantity * price",
        "operands": [
            {"name": "quantity", "source": {"message_id": "m1", "quote": "3"}},
            {"name": "price", "source": {"message_id": "m1", "quote": "4000"}},
        ],
    }
    result = prepare(data, "3 стула по 4000")
    assert result.amount_rub.value == 12000
    assert result.amount_rub.evidence == ["m1"]
    assert "quantity * price" in result.amount_rub.derivation
    assert "4000" in result.amount_rub.derivation


def test_python_computes_unit_price_without_changing_total():
    data = proposal(
        amount_rub=filled(100, "100 рублей за 5 штук"),
        items=filled([{
            "description": "Абрикосы", "quantity": 5,
            "unit": "штук", "unit_price_rub": None,
        }], "Абрикосы: 100 рублей за 5 штук"),
    )
    data["fields"]["items"]["value"][0]["unit_price_calculation"] = {
        "expression": "total / quantity",
        "operands": [
            {"name": "total", "source": {"message_id": "m1", "quote": "100"}},
            {"name": "quantity", "source": {"message_id": "m1", "quote": "5"}},
        ],
    }
    result = prepare(data, "Абрикосы: 100 рублей за 5 штук")
    assert result.items.value[0].unit_price_rub == 20
    assert result.amount_rub.value == 100
    assert result.items.derivation is not None


@pytest.mark.parametrize("expression", [
    "__import__('os').system('id')", "a ** 1000000", "a / 0", "a + unknown", "a + 999",
])
def test_rejects_unsafe_or_unsupported_calculation(expression):
    data = proposal(amount_rub=filled(None, "10"))
    data["fields"]["amount_rub"]["calculation"] = {
        "expression": expression,
        "operands": [{"name": "a", "source": {"message_id": "m1", "quote": "10"}}],
    }
    with pytest.raises(ExtractionError):
        prepare(data, "Счёт на 10 рублей")


@pytest.mark.parametrize("quote,role", [("выдумано", "user"), ("100", "assistant")])
def test_invalid_evidence_is_extractor_error_not_missing(quote, role):
    with pytest.raises(ExtractionError):
        prepare(proposal(amount_rub=filled(100, quote)), "100 рублей", role=role)


def test_invalid_inn_is_invalid_data_with_evidence():
    result = prepare(proposal(recipient_inn=filled("12345", "ИНН 12345")), "ИНН 12345")
    assert result.recipient_inn.status == "invalid"
    assert result.recipient_inn.value is None
    assert result.recipient_inn.evidence == ["m1"]


def test_synthetic_inn_is_not_checked_against_registry_or_checksum():
    result = prepare(
        proposal(recipient_inn=filled("7701234567", "ИНН 7701234567")), "ИНН 7701234567"
    )
    assert result.recipient_inn.status == "fillable"


def test_card_cannot_be_invented_or_unmasked():
    with pytest.raises(ExtractionError):
        prepare(
            proposal("transfer_draft", destination_card_masked=filled("123456789012", "****9012")),
            "На ****9012", "transfer_draft",
        )


@pytest.mark.parametrize("rate", [0, 20])
def test_explicit_vat_rate_is_preserved_and_nulls_survive(rate):
    text = f"НДС {rate}%"
    data = proposal(
        vat_mode=filled("rate", text), vat_rate_percent=filled(rate, text),
    )
    get_proposal_model("invoice_draft").model_validate(data)
    result = prepare(data, text)
    assert result.vat_mode.value == "rate"
    assert result.vat_rate_percent.value == rate
    assert result.vat_rate_percent.derivation is None
    assert result.recipient_name.model_dump() == {
        "status": "missing", "value": None, "evidence": [], "derivation": None,
    }


@pytest.mark.parametrize("boundary", ["llm_schema", "python_preparation"])
def test_vat_rate_cannot_be_calculated_from_tax_and_base_amounts(boundary):
    from pydantic import ValidationError

    text = "Сумма без НДС 100 рублей, сумма НДС 20 рублей"
    data = proposal(vat_rate_percent=filled(None, text))
    data["fields"]["vat_rate_percent"]["calculation"] = {
        "expression": "tax / base * 100",
        "operands": [
            {"name": "tax", "source": {"message_id": "m1", "quote": "20"}},
            {"name": "base", "source": {"message_id": "m1", "quote": "100"}},
        ],
    }
    expected_error = ValidationError if boundary == "llm_schema" else ExtractionError
    with pytest.raises(expected_error, match="vat_rate_percent"):
        if boundary == "llm_schema":
            get_proposal_model("invoice_draft").model_validate(data)
        else:
            prepare(data, text)


def test_missing_template_field_is_not_silently_filled():
    data = proposal()
    del data["fields"]["recipient_name"]
    with pytest.raises(ExtractionError):
        prepare(data, "Сделай счёт")


def test_unsourced_numeric_value_is_rejected():
    with pytest.raises(ExtractionError):
        prepare(proposal(amount_rub=filled(500, "100 рублей")), "100 рублей")


@pytest.mark.parametrize("description", ["", " ", "\t\n "])
def test_blank_item_description_gets_a_precise_python_repair_path(description):
    data = proposal(items=filled([{
        "description": description, "quantity": 2, "unit": "шт", "unit_price_rub": 500,
    }], "2 шт по 500 рублей"))
    with pytest.raises(ExtractionError) as raised:
        prepare(data, "Счёт: 2 шт по 500 рублей")
    assert raised.value.code == "missing_value"
    assert raised.value.repair_paths == ("items[0].description",)


def test_rubles_and_kopecks_are_normalized():
    result = prepare(
        proposal("transfer_draft", amount_rub=filled(1000.21, "1000 рублей 21 копейку")),
        "Переведи 1000 рублей 21 копейку", "transfer_draft",
    )
    assert Decimal(str(result.amount_rub.value)) == Decimal("1000.21")


def test_operand_cannot_be_a_truncated_number():
    data = proposal(amount_rub=filled(None, "1200 рублей"))
    data["fields"]["amount_rub"]["calculation"] = {
        "expression": "a",
        "operands": [{"name": "a", "source": {"message_id": "m1", "quote": "200"}}],
    }
    with pytest.raises(ExtractionError):
        prepare(data, "Счёт на 1200 рублей")


@pytest.mark.parametrize("base_url", [
    "http://example.com/v1", "https://user:password@example.com/v1",
    "https://example.com/v1?key=example", "file:///tmp/model",
])
def test_llm_url_rejects_unsafe_configuration(base_url):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        LLMSettings(_env_file=None, LLM_API_KEY="test", LLM_MODEL="small", LLM_BASE_URL=base_url)


def test_llm_sends_only_selected_template_and_parses_json():
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json={"choices": [{
            "finish_reason": "stop", "message": {"content": json.dumps(proposal("transfer_draft"))},
        }]})

    settings = LLMSettings(_env_file=None, LLM_API_KEY="test", LLM_MODEL="small-model")
    async def run():
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as client:
            async with AsyncLLMExtractor(settings, client=client) as extractor:
                return await extractor.extract(
                    [DocumentMessage(id="m1", role="user", text="Переведи себе")], "transfer_draft"
                )

    result = asyncio.run(run())
    assert set(result.fields) == set(TransferFields.model_fields)
    request = requests[0]
    assert request["model"] == "small-model"
    assert request["response_format"] == {"type": "json_object"}
    user = json.loads(request["messages"][1]["content"])
    assert set(user["template"]["fields"]) == set(TransferFields.model_fields)
    assert "labels" not in user


@pytest.mark.parametrize("choice", [
    {"finish_reason": "length", "message": {"content": "{}"}},
    {"finish_reason": "stop", "message": {"refusal": "Refused", "content": None}},
    {"finish_reason": "stop", "message": {"content": "not json"}},
    {"finish_reason": "stop", "message": None},
])
def test_llm_failures_are_explicit(choice):
    settings = LLMSettings(_env_file=None, LLM_API_KEY="test", LLM_MODEL="small-model")
    async def run():
        transport = httpx2.MockTransport(lambda request: httpx2.Response(200, json={"choices": [choice]}))
        async with httpx2.AsyncClient(transport=transport) as client:
            async with AsyncLLMExtractor(settings, client=client) as extractor:
                return await extractor.extract(
                    [DocumentMessage(id="m1", role="user", text="Счёт")], "invoice_draft"
                )

    with pytest.raises(LLMError):
        asyncio.run(run())


@pytest.mark.parametrize("text, value, status", [
    ("100 рублей 50 копеек", 100.5, "fillable"),
    ("-100 рублей 50 копеек", -100.5, "invalid"),
    ("-0 рублей 50 копеек", -0.5, "invalid"),
])
def test_signed_rubles_and_kopecks_keep_the_sign_of_the_whole_amount(text, value, status):
    result = prepare(proposal("transfer_draft", amount_rub=filled(value, text)), text, "transfer_draft")
    assert result.amount_rub.status == status
    assert result.amount_rub.value == (value if status == "fillable" else None)


def test_negative_zero_rubles_cannot_support_a_positive_amount():
    text = "-0 рублей 50 копеек"
    with pytest.raises(ExtractionError):
        prepare(proposal("transfer_draft", amount_rub=filled(0.5, text)), text, "transfer_draft")


def _total_from(quote_a, quote_b, text):
    data = proposal(amount_rub=filled(None, text))
    data["fields"]["amount_rub"]["calculation"] = {"expression": "a + b", "operands": [
        {"name": "a", "source": {"message_id": "m1", "quote": quote_a}},
        {"name": "b", "source": {"message_id": "m1", "quote": quote_b}},
    ]}
    return data


def test_phrase_operand_feedback_asks_for_one_number_per_operand():
    # Ремонт получает этот текст: фраза вместо числа — не «часть числа».
    text = "кресла — 5 шт. по 8700 рублей, мониторы по 15 500 рублей"
    with pytest.raises(ExtractionError) as error:
        prepare(_total_from("5 шт. по 8700 рублей", "15 500", text), text)
    assert error.value.code == "invalid_operand"
    assert "ровно одно число" in str(error.value) and "q1 * p1 + q2 * p2" in str(error.value)


def test_part_of_number_operand_keeps_its_own_feedback():
    text = "кресла по 8700 рублей"
    with pytest.raises(ExtractionError) as error:
        prepare(_total_from("700", "8700", text), text)
    assert error.value.code == "invalid_operand" and "частью числа" in str(error.value)


def test_literal_equal_to_a_declared_operand_counts_as_that_operand():
    # K001 coverage: операнд «32» объявлен с цитатой, но в expression вписано само число.
    text = "Скинь себе 32 тыщ на карту ****4831 в ВТБ"
    data = proposal("transfer_draft", amount_rub=filled(None, "32 тыщ"))
    data["fields"]["amount_rub"]["calculation"] = {"expression": "32 * 1000", "operands": [
        {"name": "total", "source": {"message_id": "m1", "quote": "32"}},
    ]}
    prepared = prepare(data, text, "transfer_draft")
    assert prepared.amount_rub.value == 32000
    assert "total=32" in prepared.amount_rub.derivation


@pytest.mark.parametrize(("written", "number"), [("17к", "17"), ("17К", "17"), ("15k", "15"), ("17 к", "17")])
def test_thousands_written_as_k_support_a_times_1000_formula(written, number):
    # K043 coverage: «на 17к» — число вплотную к «к» не находилось, формула отклонялась, итог стал invalid.
    text = f"Выставь счёт ООО Морской бриз за разработку сайта на {written}, без НДС."
    data = proposal(amount_rub=filled(None, written))
    data["fields"]["amount_rub"]["calculation"] = {"expression": "total * 1000", "operands": [
        {"name": "total", "source": {"message_id": "m1", "quote": number}},
    ]}
    assert prepare(data, text).amount_rub.value == int(number) * 1000


def test_k_after_a_number_is_not_mistaken_for_other_units():
    # «кг», «км», «кв.» — свои единицы, не тысячи; «5кв» — не число с единицей.
    from src.extraction.fields import NUMBERS

    assert [match.group() for match in NUMBERS.finditer("12кг и 3км, 5кв")] == ["12", "3"]


def test_thousands_written_as_k_count_in_unused_number_hints():
    from src.extraction.fields import unaccounted_user_numbers

    text = "Выставь счёт ООО Вектор на 17к за монтаж"
    messages = [DocumentMessage(id="m1", role="user", text=text)]
    missing = ExtractionProposal.model_validate(proposal())
    hints = unaccounted_user_numbers(missing, prepare_fields(missing, messages, "invoice_draft"), messages)
    assert [hint["number"] for hint in hints] == ["17"]
    used = proposal(amount_rub=filled(None, "17к"))
    used["fields"]["amount_rub"]["calculation"] = {"expression": "total * 1000", "operands": [
        {"name": "total", "source": {"message_id": "m1", "quote": "17"}},
    ]}
    counted = ExtractionProposal.model_validate(used)
    assert unaccounted_user_numbers(counted, prepare_fields(counted, messages, "invoice_draft"), messages) == []


def test_literal_without_a_matching_operand_is_still_rejected():
    # 15% записано как 0.15: такого операнда нет — число не подтверждено цитатой.
    text = "мониторы — 2 шт. по 15 800 рублей, скидка 15%"
    data = proposal(amount_rub=filled(None, text))
    data["fields"]["amount_rub"]["calculation"] = {"expression": "q * p * (1 - 0.15)", "operands": [
        {"name": "q", "source": {"message_id": "m1", "quote": "2"}},
        {"name": "p", "source": {"message_id": "m1", "quote": "15 800"}},
    ]}
    with pytest.raises(ExtractionError) as error:
        prepare(data, text)
    assert error.value.code == "invalid_calculation"


def test_literal_number_feedback_asks_to_move_it_into_an_operand():
    # Ремонт получает этот текст: процент скидки должен стать операндом с цитатой, а не числом в expression.
    text = "мониторы — 14 шт. по 15 800 рублей, скидка 5% в итоге"
    data = proposal(amount_rub=filled(None, text))
    data["fields"]["amount_rub"]["calculation"] = {"expression": "q * p - q * p * 5 / 100", "operands": [
        {"name": "q", "source": {"message_id": "m1", "quote": "14"}},
        {"name": "p", "source": {"message_id": "m1", "quote": "15 800"}},
    ]}
    with pytest.raises(ExtractionError) as error:
        prepare(data, text)
    assert error.value.code == "invalid_calculation"
    assert "0, 1, 60, 100, 1000" in str(error.value) and "отдельным операндом" in str(error.value)
