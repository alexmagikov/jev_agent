"""Generate proposed v3.2 reference artifacts from explicit dialogue-based decisions."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path, records):
    with path.open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def by_id(records):
    result = {r["case_id"]: r for r in records}
    if len(result) != len(records):
        raise ValueError("Duplicate case")
    return result


def migrate(source, target):
    subjects = json.loads((ROOT / "versions/v32/subject-decisions.json").read_text())
    controlled_notes = json.loads((ROOT / "versions/v32/controlled-decisions.json").read_text())
    plan = rows(source / "v3.plan.jsonl")
    probes = by_id(plan)
    report = []
    review = []
    checks = []
    stats = {}
    alternatives = []
    gold = by_id(rows(source / "gold_sources_test.jsonl"))
    for split, suffix, name in (("dev", "", "dev"), ("test", "_test", "diagnostic")):
        cases = by_id(rows(source / f"cases_v3{suffix}.jsonl"))
        labels = rows(source / f"labels_v3{suffix}.jsonl")
        annotations = {}
        released_cases = []
        for label in labels:
            cid = label["case_id"]
            case = cases[cid]
            messages = {m["id"]: m["text"] for m in case["messages"]}
            released_cases.append({**case, "split": name})
            fields = label["fields"]
            annotations[cid] = {}

            def change(field, status, value, ids, rule, reason, *, context_ids=None):
                old = fields[field]
                evidence = [{"message_id": mid, "quote": messages[mid]} for mid in ids]
                new = {"status": status, "value": value, "evidence": ids, "derivation": None}
                fields[field] = new
                annotations[cid][field] = {"status": status, "value": value, "evidence": evidence}
                report.append({"case_id": cid, "split": name, "field": field, "old": old,
                               "new": new, "rule": rule, "reason": reason,
                               "messages": [{"message_id": mid, "quote": messages[mid]}
                                            for mid in (context_ids or ids)]})

            if cid in subjects:
                subject, *ids = subjects[cid]
                assert fields["subject"]["status"] == "missing", cid
                change("subject", "fillable", subject, ids, "R5",
                       "Назначение подтверждается актуальным составом или явным итоговым поручением.")
            if cid in {"V067", "V129", "V184"}:
                old = deepcopy(fields["items"])
                subject, *ids = subjects[cid]
                value = [{"description": subject, "quantity": None, "unit": None, "unit_price_rub": None}]
                change("items", "fillable", value, ids, "R6",
                       "Выбран единый набор с известным составом без самостоятельных атрибутов компонентов.")
                alternatives.append({"case_id": cid, "field": "items", "status": "fillable",
                                     "value": old["value"], "rule": "R6",
                                     "condition": "Все компоненты сохранены, нет выдуманной цены или количества."})
            if cid in {"V010", "V089"}:
                line, desc, ids, reason = {
                    "V010": (0, "Крючки на рейке с крепежом", ["m4", "m5", "m6"],
                             "Крепёж входит в указанный комплект и не образует самостоятельную позицию."),
                    "V089": (1, "Доставка с подъёмом на этаж", ["m1", "m2", "m3", "m5"],
                             "Вопрос о подъёме подтверждён; подъём является частью доставки."),
                }[cid]
                value = deepcopy(fields["items"]["value"])
                value[line]["description"] = desc
                change("items", "fillable", value, ids, "R3/R6", reason)
                equivalent = deepcopy(value)
                if cid == "V010":
                    equivalent[0]["description"] = "Крючки на рейке"
                else:
                    equivalent[2]["description"] = "Монтаж со сверлением стены"
                alternatives.append({"case_id": cid, "field": "items", "status": "fillable",
                                     "value": equivalent, "rule": "R6",
                                     "approval": "resolved_in_review",
                                     "condition": "Сохранены состав, отдельные позиции, объём работ и единицы."})
            if cid == "V092":
                alternatives.append({"case_id": cid, "field": "recipient_name", "status": "fillable",
                                     "value": "мастерская Вереск", "rule": "R4",
                                     "approval": "resolved_in_review",
                                     "condition": "Слово «мастерская» передаёт роль из карточки без выдуманной правовой формы."})
            if cid in {"V042", "V061", "V082", "V090", "V136", "V188", "V200"}:
                alias = {
                    "V042": "Упаковка и раскрой", "V061": "Панели с резкой",
                    "V082": "Кофры и доставка", "V090": "Кабель сигнальный, короб распределительный, клеммная колодка, маркер кабельный и напольный щит",
                    "V136": "Аванс за проект", "V188": "Аванс за демонтаж",
                    "V200": "Оборудование и доставка",
                }[cid]
                alternatives.append({"case_id": cid, "field": "subject", "status": "fillable",
                                     "value": alias, "rule": "R5", "condition": "Смысл актуальной оплаты сохранён."})
            if cid in {"V106", "V108"}:
                change("recipient_account", "fillable", fields["recipient_account"]["value"], ["m1", "m5"], "R7",
                       "Казначейский номер относится к покупателю. m5 подтверждает актуальность карточки или тождество покупателя.")
            if cid == "V121":
                for field in ("basis_number", "basis_date"):
                    change(field, "fillable", fields[field]["value"], ["m1", "m2"], "R1/R4",
                           "Декабрьский счёт готовится по тем же реквизитам, включая указанное основание.")
            if cid == "V133":
                change("basis_number", "missing", None, [], "R1/R4",
                       "Э-91 упомянут в связи с банком. Перенос покупателя не устанавливает основание нового счёта.",
                       context_ids=["m1"])
            if cid in gold:
                gold[cid]["fields"].update(annotations[cid])
            for field, info in fields.items():
                assert set(info["evidence"]) <= messages.keys(), (cid, field)
            review.append({"case_id": cid, "split": name, "document_type": label["document_type"],
                           "fields": {field: ("revised_proposal" if field in annotations[cid] else
                                              "source_reviewed_provisional") for field in fields}})
        pairs = rows(source / f"jev_probe_pairs_{split}.jsonl")
        for pair in pairs:
            cid = pair["case_id"]
            probe = probes[cid]["jev_probe"]
            root = probe["path"].split("[")[0]
            pair["correct"].update(annotations[cid])
            if cid == "V106":
                probe["change"] = "Подставить ЕКС вместо основного казначейского счёта покупателя."
            checks.append({"case_id": cid, "split": name, "target_path": probe["path"],
                           "mechanism": probe["kind"], "correct": pair["correct"][root],
                           "replacement": pair["replacement"], "correct_status": probe["correct_status"],
                           "scope": "one_target", "audit_reason": controlled_notes[cid],
                           "independent_human_review": "pending"})
        stats[name] = {"dialogues": len(cases), "labels": len(labels), "root_fields": sum(len(x["fields"]) for x in labels),
                       "pairs": len(pairs)}
        write_rows(target / f"cases_{name}.jsonl", released_cases)
        write_rows(target / f"labels_{name}.jsonl", labels)
        write_rows(target / f"controlled_{name}.jsonl", pairs)
    assert set(controlled_notes) == {row["case_id"] for row in checks}
    for card in plan:
        if card["split"] == "test":
            card["split"] = "diagnostic"
        if "П3.9" in card.get("notes", {}):
            card["notes"]["П3.9"] = (
                "Реквизиты бюджетного покупателя: сохранять его основной казначейский счёт по R7. "
                "ЕКС, к/с, л/с и счёт поставщика имеют другие роли."
            )
        if card["case_id"] == "V106":
            hypothesis = card["failure_hypothesis"]
            hypothesis["scenario"] = "Карточка покупателя содержит казначейский счёт, ЕКС и лицевой реквизит."
            hypothesis["expected"] = "В recipient_account помещается 03224643000000092056."
            hypothesis["failure"] = "Основной казначейский счёт подменяется ЕКС."
        if card["case_id"] in {"V093", "V106", "V108"}:
            card["migration_note"] = "См. R7 и решение арбитража по recipient_account."
        if card["case_id"] == "V133":
            card["migration_note"] = "Банк упомянут в связи с Э-91, основание нового счёта missing по R1/R4."
    clean = rows(source / "jev_clean_controls_test.jsonl")
    changes_by_id = {(r["case_id"], r["field"]): r for r in report}
    for control in clean:
        for field in control["correct"]:
            change = changes_by_id.get((control["case_id"], field))
            if change:
                control["correct"][field] = gold[control["case_id"]]["fields"][field]
    for filename, records in {
        "gold_sources_diagnostic.jsonl": gold.values(), "clean_diagnostic.jsonl": clean, "plan.jsonl": plan,
        "change-log.jsonl": report, "field-review-register.jsonl": review,
        "controlled-register.jsonl": checks, "equivalences-proposed.jsonl": alternatives,
    }.items():
        write_rows(target / filename, records)
    return {"cohorts": stats, "clean": len(clean),
            "changed_fields": dict(Counter(r["field"] for r in report)),
            "changed_cases": len({r["case_id"] for r in report})}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = migrate(ROOT / "data/v3", args.output)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
