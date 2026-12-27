import asyncio

import pytest

from archive.scripts.history.run_controlled_probes import DATA, evaluate_candidate, load_jsonl, preflight, summarize
from src.evaluation.audit import calculate_detection_metrics
from src.cases.document_type import DocumentMessage
from src.extraction.fields import ExtractionError, ExtractionProposal, get_template, prepare_fields, python_review_issues
from src.extraction.rules import CONFIRMED_PROPOSAL_RULE, RECIPIENT_NAME_RULE, TRANSFER_AMOUNT_RULE
from src.providers.llm import build_extraction_prompt
from src.extraction.repairs import merge_repair
from src.verification.checks import VERIFIER_ARCHITECTURES, build_verification_questions


def test_v154_extraction_and_repair_instructions():
    prompt = build_extraction_prompt("invoice_draft")
    assert "точное словесное количество" in prompt
    assert "При ремонте вычисляемого значения" in prompt


def test_v028_name_rule_distinguishes_field_and_document():
    assert "fillable" in RECIPIENT_NAME_RULE
    assert "needs_review" in RECIPIENT_NAME_RULE

def messages(*entries):
    return [DocumentMessage(id=f"m{i}", role=role, text=text)
            for i, (role, text) in enumerate(entries, 1)]


def proposal(kind, **fields):
    empty = {name: {"status": "missing", "value": None, "evidence": []}
             for name in get_template(kind)["fields"]}
    return ExtractionProposal.model_validate({"fields": empty | fields})


def cited(value, *quotes):
    return {"status": "fillable", "value": value,
            "evidence": [{"message_id": mid, "quote": quote} for mid, quote in quotes]}


def test_v154_formal_unit_price():
    kind = "invoice_draft"
    total = ("m2", "7 600")
    item = {"description": "настенная полка", "quantity": 2, "unit": "штуки", "unit_price_rub": 3800}
    ms = messages(("user", "Счёт за пару настенных полок."), ("user", "Обе штуки вместе стоят 7 600."))
    evidence = (("m1", "пару настенных полок"), ("m2", "Обе штуки вместе стоят 7 600"))
    with pytest.raises(ExtractionError, match="неподтверждённое число"):
        prepare_fields(proposal(kind, items=cited([item], *evidence)), ms, kind)
    item.update(unit_price_rub=None, unit_price_calculation={
        "expression": "total / count", "operands": [
            {"name": name, "source": {"message_id": mid, "quote": quote}}
            for name, (mid, quote) in (("total", total), ("count", ("m1", "пару")))
        ],
    })
    raw = proposal(kind, items=cited([item], *evidence), amount_rub=cited(7600, total))
    prepared = prepare_fields(raw, ms, kind)
    assert prepared.items.value[0].unit_price_rub == 3800
    alternate = raw.model_copy(deep=True)
    alternate.fields["items"].value[0].unit_price_calculation.operands[1].source = (
        alternate.fields["items"].value[0].unit_price_calculation.operands[1].source.model_copy(
            update={"message_id": "m2", "quote": "Обе"},
        )
    )
    assert prepare_fields(alternate, ms, kind).items.value[0].unit_price_rub == 3800
    checks = build_verification_questions(prepared, proposal=raw, messages=ms, architecture="c-split-calc").root
    assert "items[0].unit_price_rub::operands_correct" in checks
    assert "items[0].unit_price_rub::scope_correct" not in checks
    approximate = [ms[0].model_copy(update={"text": "Счёт за примерно пару настенных полок."}), ms[1]]
    with pytest.raises(ExtractionError, match="полный числовой фрагмент"):
        prepare_fields(raw, approximate, kind)


@pytest.fixture(scope="module")
def candidates():
    paths = ("cases_v3", "labels_v3", "v3.plan", "jev_probe_pairs_dev")
    return preflight(*(load_jsonl(DATA / f"{name}.jsonl") for name in paths))


@pytest.mark.parametrize("architecture", VERIFIER_ARCHITECTURES)
def test_all_controlled_candidates(candidates, architecture):
    assert len(candidates) == 30
    for row in candidates:
        checks = build_verification_questions(row["prepared"], proposal=row["proposal"], messages=row["messages"],
                                              architecture=architecture).root
        assert any(k.startswith(row["path"] + "::") for k in checks)
        assert not any(key.startswith("recipient_name::operands_correct") for key in checks)
        if architecture == "c-split-calc" and row["case_id"] in {"V086", "V096", "V091"} and row["variant"] == "wrong":
            consistent = checks["amount_rub::total_consistent"].instructions["field"]
            assert consistent["python_line_facts"]["candidate_lines"]
            if row["case_id"] == "V091":
                assert consistent["calculation"] is None
                assert float(consistent["python_line_facts"]["sum_if_all_candidate_lines_priced"]) == 28500
            else:
                assert "amount_rub::scope_correct" in checks
                assert "amount_rub::calculation_complete" in checks
        if architecture != "c-split-calc":
            assert not any(k.endswith("::total_consistent") for k in checks)


def test_v028_name_remains_fillable(candidates):
    row = next(r for r in candidates if r["case_id"] == "V028" and r["variant"] == "correct")
    assert row["prepared"].recipient_name.status == "fillable"
    assert row["prepared"].recipient_name.value == "Северное сияние"
    assert any(issue.code == "recipient_legal_form_missing" for issue in python_review_issues(row["proposal"]))
    revised = build_verification_questions(row["prepared"], proposal=row["proposal"], messages=row["messages"]).root
    assert RECIPIENT_NAME_RULE in revised["recipient_name::status_wrong"].instructions["rules"]
    assert "unresolved buyer identity" in RECIPIENT_NAME_RULE
    ambiguous = next(r for r in candidates if r["case_id"] == "V127" and r["variant"] == "correct")
    assert ambiguous["prepared"].recipient_name.status == "ambiguous"


class RecordedVerdict:
    """Programmatic verdict fixture. This measures plumbing, not Jev accuracy."""

    async def ainvoke(self, state, questions, response_model):
        return response_model.model_validate({"answers": {
            key: {"noul": .2 if key.endswith("::total_consistent") else .99}
            for key in questions.root
        }})


def test_calculation_verdict_is_aggregated_at_root(candidates):
    pair = [r for r in candidates if r["case_id"] == "V091"]
    results = [asyncio.run(evaluate_candidate(row, RecordedVerdict(), .8, "c-split-calc")) for row in pair]
    wrong = next(r for r in results if r["variant"] == "wrong")
    assert wrong["target_error_probability"] == .8
    assert wrong["target_flagged"]
    report = summarize(results, 1)
    assert report["roots"]["tp"] == 1
    assert report["roots"]["evaluated_fields"] == 24
    with pytest.raises(ValueError, match="different architectures"):
        summarize([results[0], {**results[1], "architecture": "c-split"}], 1)
    label = next(r for r in load_jsonl(DATA / "labels_v3.jsonl") if r["case_id"] == "V091")
    record = {"case_id": "V091", "decision": {"document_type": "invoice_draft"},
              "candidates": [{"checked_fields": wrong["prepared_fields"]}],
              "jev_rounds": [{**wrong["verdict"], "candidate_index": 0, "wrong_threshold": .8}]}
    assert calculate_detection_metrics([record], [label])["tp"] == 1


@pytest.mark.parametrize(("past", "current", "expected"), [
    ("На мою карту ушло 12 400, обратно на расчётный вернул 18 600.", "Повтори перевод на карту.", 12400),
    ("С накопительного на расчётный перевёл 12 400, с расчётного обратно на мой накопительный — 18 600.",
     "Повтори обратный перевод на мой накопительный, к нему привязана моя карта.", 18600),
    ("С расчётного на эту карту было 12 400 утром и 18 600 вечером.", "Повтори один перевод на карту.", "ambiguous"),
    ("В прошлый раз на карту ушло 12 400.", "Повтори, но теперь переведи 10 000.", 10000),
    ("В прошлый раз сумма была в выписке, её сейчас нет.", "Повтори перевод на карту.", "missing"),
])
def test_repeat_transfer_verification_inputs(past, current, expected):
    # Exercise the actual request assembly and formal validator. Expected outputs
    # are human-authored; deciding which transaction applies is model work.
    kind = "transfer_draft"
    ms = messages(("user", past), ("user", current))
    if isinstance(expected, int):
        source = "m2" if expected == 10000 else "m1"
        amount = cited(expected, (source, f"{expected:,}".replace(",", " ")))
    else:
        amount = {"status": expected, "value": None,
                  "evidence": [{"message_id": "m1", "quote": past}] if expected == "ambiguous" else []}
    raw = proposal(kind, amount_rub=amount)
    prepared = prepare_fields(raw, ms, kind)
    checks = build_verification_questions(prepared, proposal=raw, messages=ms).root
    assert prepared.amount_rub.value == (expected if isinstance(expected, int) else None)
    rules = " ".join(checks["amount_rub::status_wrong"].instructions["rules"])
    assert TRANSFER_AMOUNT_RULE in rules
    assert all(term not in rules for term in ("VAT", "basis date", "items,"))


@pytest.mark.parametrize(("offer", "reply", "status"), [
    ("Подготовить черновик на 17 300 рублей?", "Да, эту сумму.", "fillable"),
    ("Подготовить черновик на 17 300 рублей?", "Нет, другую сумму ещё решу.", "missing"),
    ("Подготовить черновик на 17 300 рублей?", "Может быть, я пока не решил.", "ambiguous"),
    ("Подготовить черновик на 17 300 или 19 800 рублей?", "Да.", "ambiguous"),
])
def test_confirmation_without_independently_derivable_amount(offer, reply, status):
    kind = "transfer_draft"
    ms = messages(("user", "Подготовь перевод себе на карту."), ("assistant", offer), ("user", reply))
    assert not any(char.isdecimal() for row in (ms[0], ms[2]) for char in row.text)
    picked = proposal(kind, amount_rub=cited(17300, ("m2", "17 300"), ("m3", reply)))
    if status == "fillable":
        assert prepare_fields(picked, ms, kind).amount_rub.value == 17300
    elif reply != "Да.":
        with pytest.raises(ExtractionError, match="Источник"):
            prepare_fields(picked, ms, kind)
    else:
        # Python proves the quote and lexical acknowledgement only. Jev must
        # distinguish a confirmation from an unresolved choice of alternatives.
        assert "does not select one" in CONFIRMED_PROPOSAL_RULE


def test_calc_remark_repairs_only_requested_field(candidates):
    from src.pipeline import DocumentTypeDecision, process_selected_document

    clean = next(r for r in candidates if r["case_id"] == "V091" and r["variant"] == "correct")
    wrong = next(r for r in candidates if r["case_id"] == "V091" and r["variant"] == "wrong")

    class Jev:
        async def ainvoke(self, state, questions, response_model):
            return response_model.model_validate({"answers": {
                key: {"noul": .2 if key == "amount_rub::total_consistent" else .99}
                for key in questions.root
            }})

    class Extractor:
        async def extract(self, ms, kind, feedback, *, previous_proposal, repair_fields, repair_paths, **kwargs):
            assert repair_fields == repair_paths == ["amount_rub"]
            assert "amount_rub::total_consistent" in feedback[0]
            patch = clean["proposal"].model_copy(deep=True)
            patch.fields["recipient_name"] = wrong["proposal"].fields["recipient_name"].model_copy(update={"value": "Другое ООО"})
            return merge_repair(previous_proposal, patch, repair_paths)

    result = asyncio.run(process_selected_document(
        "V091", wrong["messages"], DocumentTypeDecision(document_type="invoice_draft", confidence=1, reason="fixture"),
        Jev(), Extractor(), initial_proposal=wrong["proposal"], allow_partial=False,
        verifier_architecture="c-split-calc",
    ))
    assert result.fields == clean["prepared"]
    assert wrong["prepared"].amount_rub.value == 30000


def test_audit_client_measures_transport_time(monkeypatch):
    from types import SimpleNamespace
    from scripts.shared import audit_jev
    from src.verification.checks import VerificationResponse, VerificationQuestions, VerificationState

    class SDK:
        async def system_one(self, **kwargs):
            return SimpleNamespace(model="fixture", usage=None, model_dump=lambda **kw: {"answers": {}})

    clock = iter((1.0, 1.25))
    monkeypatch.setattr(audit_jev, "perf_counter", lambda: next(clock))
    client = audit_jev.AuditDecisionModel(SDK())
    state = VerificationState(messages=messages(("user", "Подготовь перевод себе.")),
                              document_type="transfer_draft", rules="")
    asyncio.run(client.ainvoke(state, VerificationQuestions({}), VerificationResponse))
    assert client.usage.elapsed_seconds == .25
    assert client.usage.sdk_calls == client.usage.responses == 1
