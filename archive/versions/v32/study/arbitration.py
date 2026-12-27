"""Generate the arbitration record and a compact label-delta register."""
import json
from pathlib import Path

from versions.v32.data_migration import by_id, rows

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent


def compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def snapshot(fields, path):
    root, _, suffix = path.partition("[")
    field = fields[root]
    if suffix:
        index, attr = suffix.split("].", 1)
        return {"parent_status": field["status"], "value": field["value"][int(index)][attr],
                "evidence": field["evidence"]}
    return {k: v for k, v in field.items() if k != "derivation"}


def generate():
    data = ROOT / "data/v3.2"
    cases = by_id(rows(data / "cases_diagnostic.jsonl"))
    legacy = by_id(rows(ROOT / "data/v3/labels_v3_test.jsonl"))
    migrated = by_id(rows(data / "labels_diagnostic.jsonl"))
    notes = json.loads((OUT / "arbitration_notes.json").read_text())
    review = ["# Пакет для человеческого арбитража v3.2", "",
              "Девять решений заключительного ревью с источниками. Ниже сохранены также альтернативы, "
              "которые рассматривались до принятия решения. Модельных предсказаний в пакете нет."]
    packet = []
    for row in rows(data / "arbitration.jsonl"):
        cid = row["case_id"]
        messages = cases[cid]["messages"]
        targets = {p: {label: snapshot(index[cid]["fields"], p)
                       for label, index in (("3.1", legacy), ("3.2", migrated))}
                   for p in row["field"].split(",")}
        rule, left, right = notes[cid]
        review += ["", f"## {cid} · {row['field']}", "", row["question"], "", "~~~text"]
        review += [f"{msg['id']} ({msg['role']}) {msg['text']}" for msg in messages]
        review += ["~~~", ""]
        for path, target in targets.items():
            review += [f"- `{path}` · v3.1 `{compact(target['3.1'])}` · v3.2 `{compact(target['3.2'])}`"]
        review += ["", f"Решение ревью — {row['decision']}", "",
                   f"Применимые правила — {row['rule']}.", "",
                   "Рассмотренные аргументы до решения", "", f"- {left}", f"- {right}"]
        packet.append({"case_id": cid, "messages": messages, "paths": list(targets), "rule": rule,
                       "decision": None})
    (OUT / "arbitration.md").write_text("\n".join(review) + "\n")
    (OUT / "arbitration-blind.jsonl").write_text("".join(compact(p) + "\n" for p in packet))
    changes = rows(data / "change-log.jsonl")
    assert len(packet) == 9
    table = [f"# Сводка {len(changes)} изменений v3.2", "",
             "Номер реплики отсылает к полному источнику в журнале изменений.", "",
             "| Кейс | Поле | v3.1 | Проект v3.2 | Правило и реплики |",
             "| --- | --- | --- | --- | --- |"]
    for row in sorted(changes, key=lambda x: (x["case_id"], x["field"])):
        def cell(obj):
            return f"`{obj['status']}` " + compact(obj["value"]).replace("|", r"\|")
        table.append(f"| {row['case_id']} | {row['field']} | {cell(row['old'])} | "
                     f"{cell(row['new'])} | {row['rule']} · {', '.join(row['new']['evidence'])} |")
    (OUT / "label-deltas.md").write_text("\n".join(table) + "\n")


if __name__ == "__main__":
    generate()
