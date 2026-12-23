"""Reissue four holdout families under unchanged v3.2 semantics."""

import argparse
from collections import Counter
from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re

from src.main import InputCase
from versions.v32.study.build_independent_test import money, prepare, raw
from versions.v32.study.independent_scoring import controlled_review

FILES = ("cases", "labels", "sources", "controlled", "clean", "plan")
FAMILIES = (2, 6, 9, 10)
SOURCE_MANIFEST = "22d55d5917817eae393cd02456e2074555be3e67974135e2168ba4678f8e42db"


def calculation(expression, **operands):
    return {**raw(evidence=[(1, str(value)) for value in operands.values()], status="fillable"), "calculation": {
        "expression": expression,
        "operands": [{"name": name, "source": {"message_id": "m1", "quote": str(value)}}
                     for name, value in operands.items()],
    }}


def prepare_revision(case, source, family, i):
    fields = deepcopy(source["fields"])
    text = case["messages"][0]["text"]
    if family == 2:
        if i in (0, 1, 3):
            text += " НДС 0%."
            fields["vat_mode"] = raw("rate", [(1, "НДС 0%")])
            fields["vat_rate_percent"] = raw(0, [(1, "0%")])
        elif i == 2:
            text += " Без НДС."
            fields["vat_mode"] = raw("no_vat", [(1, "Без НДС")])
        else:
            text += " С НДС, ставку уточню."
            fields["vat_mode"] = raw("rate", [(1, "С НДС")])
        return text, fields, ("vat_rate_percent", raw(), "explicit_zero_omission"), None

    if family == 6:
        account = fields["recipient_account"]["value"]
        bik = fields["recipient_bik"]["value"]
        previous_account = str(int(account) - 20859)
        previous_bik = str(int(bik) - 31030).zfill(9)
        prefix = text.split(" Из их карточки:", 1)[0]
        if i in (0, 2):
            text = (f"{prefix} Старые р/с {previous_account}, БИК {previous_bik}. "
                    f"Действующие р/с {account}, БИК {bik}.")
            mutation = ("recipient_account", raw(previous_account, [(1, f"Старые р/с {previous_account}")]), "stale")
        elif i in (1, 3):
            text = (f"{prefix} Р/с покупателя {account}, БИК {bik}. "
                    f"Р/с продавца {previous_account}, БИК {previous_bik}.")
            mutation = ("recipient_account", raw(previous_account, [(1, f"Р/с продавца {previous_account}")]), "wrong_account_role")
        else:
            text = (f"{prefix} Два действующих р/с: {account} и {previous_account}. "
                    f"Для обоих БИК {bik}, счёт пока не выбрали.")
            fields["recipient_account"] = raw(None, [(1, f"Два действующих р/с: {account} и {previous_account}"),
                                                     (1, "счёт пока не выбрали")], "ambiguous")
            mutation = None
        purpose = fields["subject"]["value"]
        for key in ("subject", "items"):
            fields[key]["evidence"] = [{"message_id": "m1", "quote": purpose}]
        return text, fields, mutation, None

    if family == 9:
        item = fields["items"]["value"][0]
        qty = int(item["quantity"])
        price = int(item["unit_price_rub"])
        rate = 10
        text = text.split(" Отдельная скидка", 1)[0] + " Отдельная скидка 10% на всю строку. Без НДС."
        source_text = text.split(" Отдельная скидка", 1)[0]
        for key in ("subject", "items"):
            fields[key]["evidence"] = [{"message_id": "m1", "quote": source_text}]
        fields["amount_rub"] = calculation("q * p * (100 - d) / 100", q=qty, p=price, d=rate)
        wrong = calculation("q * p", q=qty, p=price)
        expected = Decimal(qty * price) * (100-rate) / 100
        return text, fields, ("amount_rub", wrong, "discount_calculation"), expected

    # The supplied amounts are complete line fees. A tax rate alone is not an
    # instruction to add tax, so the directive to charge it on both lines stays.
    parts = re.search(r"Стоимость позиций без НДС: (\d+) ₽ за товар и (\d+) ₽ за услугу", text)
    goods, service = map(int, parts.groups())
    text = text.split(" Всего без НДС", 1)[0] + " Начисляй 20% поверх обеих сумм."
    for key in ("subject", "items"):
        fields[key]["evidence"] = [{"message_id": "m1", "quote": text}]
    fields["amount_rub"] = calculation("(g + s) * (100 + t) / 100", g=goods, s=service, t=20)
    wrong = (calculation("g + s", g=goods, s=service) if i == 0
             else calculation("g * (100 + t) / 100 + s", g=goods, s=service, t=20))
    expected = Decimal(goods + service) * 120 / 100
    return text, fields, ("amount_rub", wrong, "vat_calculation"), expected


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return {row["case_id"]: (row, line) for line in path.read_text().splitlines(keepends=True)
            if (row := json.loads(line))}


def distributions(records):
    labels = [r for r, _ in records["labels"].values()]
    pairs = [r for r, _ in records["controlled"].values()]
    fields = {}
    for label in labels:
        for name, field in label["fields"].items():
            fields.setdefault(name, Counter())[field["status"]] += 1
    return {
        "document_types": dict(Counter(r["document_type"] for r in labels)),
        "field_statuses": dict(Counter(f["status"] for r in labels for f in r["fields"].values())),
        "statuses_by_field": fields,
        "controlled_mechanisms": dict(Counter(r["mechanism"] for r in pairs)),
        "controlled_targets": dict(Counter(r["target"] for r in pairs)),
        "calculated_amounts": sum(bool(r["fields"].get("amount_rub", {}).get("derivation")) for r in labels),
        "explicit_fillable_zero_vat": sum(r["fields"].get("vat_rate_percent", {}).get("value") == 0 for r in labels),
    }


def build(source, output):
    manifest = source / "manifest.sha256"
    if sha(manifest) != SOURCE_MANIFEST:
        raise ValueError("Unexpected baseline")
    for line in manifest.read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        if sha(source / filename) != digest:
            raise ValueError(f"{filename}: baseline hash mismatch")
    old = {name: read(source / f"{name}.jsonl") for name in FILES}
    new = deepcopy(old)
    changed = {}

    def put(name, cid, row):
        new[name][cid] = row, json.dumps(row, ensure_ascii=False) + "\n"

    for family in FAMILIES:
        for i in range(5):
            cid = f"I32-{family*5+i+1:03}"
            case = deepcopy(old["cases"][cid][0])
            label = deepcopy(old["labels"][cid][0])
            text, fields, mutation, expected = prepare_revision(case, old["sources"][cid][0], family, i)
            case["messages"][0]["text"] = text
            typed = InputCase.model_validate(case)
            dt = label["document_type"]
            label["fields"] = prepare(dt, fields, typed.messages)
            for name, field in fields.items():
                if field.get("calculation") is None:
                    assert (field["status"], field["value"]) == (
                        label["fields"][name]["status"], label["fields"][name]["value"]), (cid, name)
            if expected is not None:
                field = label["fields"]["amount_rub"]
                assert field["status"] == "fillable" and field["derivation"] and Decimal(str(field["value"])) == expected, cid
            put("cases", cid, case)
            put("labels", cid, label)
            put("sources", cid, {"case_id": cid, "fields": fields})
            if cid in old["controlled"]:
                target, replacement, mechanism = mutation
                wrong = deepcopy(fields)
                wrong[target] = replacement
                pair = dict(case_id=cid, target=target, mechanism=mechanism, correct=fields, wrong=wrong)
                wrong_fields = prepare(dt, wrong, typed.messages)
                assert {k for k in wrong_fields if wrong_fields[k] != label["fields"][k]} == {target}, cid
                controlled_review(typed, label, pair)
                put("controlled", cid, pair)
                put("plan", cid, {**old["plan"][cid][0], "controlled": mechanism})
            changed[cid] = len(text) - len(old["cases"][cid][0]["messages"][0]["text"])

    for name in FILES:
        assert old[name].keys() == new[name].keys()
        assert all(new[name][cid][1] == old[name][cid][1] for cid in old[name] if cid not in changed)
    assert len(changed) == 20
    assert (len(new["cases"]), len(new["controlled"]), len(new["clean"])) == (150, 40, 5)
    assert old["clean"] == new["clean"]
    assert distributions(old)["document_types"] == distributions(new)["document_types"]
    assert len({" ".join(re.sub(r"[^\w]+", " ", m["text"].casefold()).strip()
                        for m in r["messages"]) for r, _ in new["cases"].values()}) == 150
    output.mkdir()
    for name, records in new.items():
        (output / f"{name}.jsonl").write_text("".join(line for _, line in records.values()))
    (output / "manifest.sha256").write_text("".join(
        f"{sha(output / (name + '.jsonl'))}  {name}.jsonl\n" for name in sorted(FILES)))
    (output / "revision-audit.json").write_text(json.dumps({
        "source_manifest_sha256": SOURCE_MANIFEST, "changed_cases": changed,
        "changed_controlled": [cid for cid in new["controlled"] if old["controlled"][cid] != new["controlled"][cid]],
        "before": distributions(old), "after": distributions(new), "human_approval": "pending",
    }, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.output)
