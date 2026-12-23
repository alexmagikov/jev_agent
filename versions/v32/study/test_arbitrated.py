import asyncio
import json
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import pytest

from src.cases.document_type import DocumentMessage
from src.extraction import ExtractionProposal, prepare_fields
from src.llm import build_extraction_prompt
from src.schemas.extraction_schemas import ExtractionError
from src.verification import VerificationError
from versions.v32.approved_equivalences import resolved_reviews
from versions.v32.data_migration import by_id, rows
from versions.v32.study.architectures import ALL, evaluate_bound, replay_bound
from versions.v32.study.bound_report import score_batch, verdict_path
from versions.v32.study.architectures import build_request

DATA = Path("data/v3.2")


def specimen(cid, split="diagnostic"):
    messages = [DocumentMessage.model_validate(m)
                for m in by_id(rows(DATA / f"cases_{split}.jsonl"))[cid]["messages"]]
    sources = "gold_sources_diagnostic.jsonl" if split == "diagnostic" else "controlled_dev.jsonl"
    record = by_id(rows(DATA / sources))[cid]
    return messages, record.get("fields", record.get("correct"))


def test_confirmations_stay_in_scope():
    for language in ("ru", "en"):
        transfer = build_extraction_prompt("transfer_draft", language)
        assert "НДС" not in transfer and "VAT" not in transfer
        assert "unless the user limits the scope" in transfer
        assert "Покупатель X. Добавить НДС?" in build_extraction_prompt("invoice_draft", language)


def test_pronominal_context_is_not_a_literal_or_operand():
    messages, fields = specimen("V010")
    proposal = ExtractionProposal.model_validate({"fields": fields})
    assert prepare_fields(proposal, messages, "invoice_draft").items.evidence == ["m4", "m5", "m6"]
    changed = deepcopy(fields)
    changed["items"]["evidence"] = [q for q in changed["items"]["evidence"] if q["message_id"] != "m6"]
    with pytest.raises(ExtractionError, match="Источник"):
        prepare_fields(ExtractionProposal.model_validate({"fields": changed}), messages, "invoice_draft")
    invented = deepcopy(fields)
    invented["items"]["value"][0]["quantity"] = 9
    messages[4] = messages[4].model_copy(update={"text": "Крепёж к рейкам включать, 9 шт.?"})
    invented["items"]["evidence"][1]["quote"] = messages[4].text
    with pytest.raises(ExtractionError, match="неподтверждённое число"):
        prepare_fields(ExtractionProposal.model_validate({"fields": invented}), messages, "invoice_draft")
    invented["items"]["value"][0].update(quantity=None, quantity_calculation={
        "expression": "x", "operands": [{"name": "x", "source": {"message_id": "m5", "quote": "9"}}],
    })
    with pytest.raises(ExtractionError, match="Источник"):
        prepare_fields(ExtractionProposal.model_validate({"fields": invented}), messages, "invoice_draft")


def test_treasury_fields_and_controlled_isolation():
    for cid, value in (("V093", "03224643000000062263"),
                       ("V106", "03224643000000092056"), ("V108", "03224643000000074664")):
        messages, fields = specimen(cid)
        correct = prepare_fields(ExtractionProposal.model_validate({"fields": fields}), messages, "invoice_draft")
        assert correct.recipient_account.value == value and correct.recipient_account.status == "fillable"
        if cid == "V106":
            pair = by_id(rows(DATA / "controlled_diagnostic.jsonl"))[cid]
            corrupt = {**pair["correct"], "recipient_account": pair["replacement"]}
            wrong = prepare_fields(ExtractionProposal.model_validate({"fields": corrupt}), messages, "invoice_draft")
            assert wrong.recipient_account.value == "40102810445370032932"
            assert {k for k, v in correct.model_dump().items() if v != wrong.model_dump()[k]} == {"recipient_account"}


def test_arbitrated_basis_vat_and_approved_equivalences():
    labels = by_id(rows(DATA / "labels_diagnostic.jsonl"))
    assert labels["V121"]["fields"]["basis_number"]["value"] == "К-47"
    assert labels["V121"]["fields"]["basis_date"]["value"] == "2026-11-18"
    assert labels["V133"]["fields"]["basis_number"] == {
        "status": "missing", "value": None, "evidence": [], "derivation": None,
    }
    assert len(labels["V128"]["fields"]["items"]["value"]) == 2
    assert labels["V128"]["fields"]["vat_rate_percent"]["status"] == "ambiguous"
    predictions = {cid: deepcopy(labels[cid]) for cid in ("V010", "V089", "V092")}
    for row in rows(DATA / "equivalences-proposed.jsonl"):
        if row.get("approval") == "resolved_in_review":
            predictions[row["case_id"]]["fields"][row["field"]]["value"] = row["value"]
    reviews = resolved_reviews(DATA / "equivalences-proposed.jsonl", labels, predictions)
    assert {r["case_id"] for r in reviews} == {"V010", "V089", "V092"}


class Accept:
    name = "mock"

    async def ainvoke(self, state, questions, response_model):
        answers = {}
        for key, question in questions.model_dump(mode="json").items():
            if question["type"] == "noul":
                answers[key] = {"noul": .98}
            else:
                options = question["criteria"]
                selected = next(iter(options))
                answers[key] = {"probabilities": {option: float(option == selected) for option in options}}
        return response_model.model_validate({"answers": answers})


def test_all_architectures_capture_and_replay():
    messages, raw = specimen("V001", "dev")
    p = ExtractionProposal.model_validate({"fields": raw})
    fields = prepare_fields(p, messages, "invoice_draft")
    args = messages, "invoice_draft", p, fields

    async def run():
        for method in ALL:
            entry = await evaluate_bound("candidate", method, *args, Accept(), nullcontext)
            assert entry["status"] == "complete", (method, entry.get("failure_code"))
            assert await replay_bound(entry, "candidate", method, *args, nullcontext) == entry["scores"]
            with pytest.raises(VerificationError, match="misbound"):
                await replay_bound(entry, "another", method, *args, nullcontext)
            changed = deepcopy(entry)
            changed["calls"][0]["questions"].pop(next(iter(changed["calls"][0]["questions"])))
            with pytest.raises(VerificationError, match="questions"):
                await replay_bound(changed, "candidate", method, *args, nullcontext)
            changed = deepcopy(entry)
            changed["calls"][0]["response"]["answers"].clear()
            with pytest.raises(VerificationError, match="modified"):
                await replay_bound(changed, "candidate", method, *args, nullcontext)
            reworded = deepcopy(messages)
            reworded[0] = reworded[0].model_copy(update={"text": reworded[0].text + " "})
            with pytest.raises(VerificationError, match="misbound"):
                await replay_bound(entry, "candidate", method, reworded, *args[1:], nullcontext)
        native = build_request("B2", *args)[1]
        matched = build_request("B2", *args, match_context=True)[1]
        assert "format_check" not in native["recipient_inn::soundness"]["instructions"]["field"]
        assert "format_check" in matched["recipient_inn::soundness"]["instructions"]["field"]
    asyncio.run(run())


def test_malformed_provider_batch_is_recorded_without_scores():
    messages, raw = specimen("V001", "dev")
    p = ExtractionProposal.model_validate({"fields": raw})
    fields = prepare_fields(p, messages, "invoice_draft")

    class Invalid(Accept):
        async def ainvoke(self, state, questions, response_model):
            return response_model.model_validate({"answers": {key: {"noul": 1.1}
                                                  for key in questions.model_dump()}})

    record = asyncio.run(evaluate_bound("bad", "B2", messages, "invoice_draft", p, fields, Invalid(), nullcontext))
    assert record["status"] == "unavailable" and "scores" not in record
    assert len(record["calls"]) == 1


def test_corrupt_marks_unavailable_while_other_verdict_is_scored(tmp_path):
    labels = by_id(rows(DATA / "labels_dev.jsonl"))
    cases = []
    async def run():
        for case_id in ("V001", "V003"):
            messages, raw = specimen(case_id, "dev")
            dt = labels[case_id]["document_type"]
            p = ExtractionProposal.model_validate({"fields": raw})
            fields = prepare_fields(p, messages, dt)
            cases.append({"candidate_id": case_id, "case_id": case_id, "slice": "natural",
                          "document_type": dt, "messages": [m.model_dump() for m in messages],
                          "proposal": p.model_dump(mode="json")})
            record = await evaluate_bound(case_id, "A1", messages, dt, p, fields, Accept(), nullcontext)
            path = verdict_path(tmp_path, case_id, "A1", "native")
            if case_id == "V003":
                path.write_text("{broken")
            else:
                assert record["status"] == "complete"
                path.write_text(json.dumps(record))
        return await score_batch(cases, "A1", tmp_path, labels)
    report = asyncio.run(run())["natural"]
    assert report["planned_candidates"] == 2 and report["scored_candidates"] == 1
    assert report["unavailable"] == [{"candidate_id": "V003", "reason": "JSONDecodeError"}]
    metrics = report["metrics"]["semantic_reviewed"]
    assert metrics["tn"] == 12 and metrics["fn"] == 0
