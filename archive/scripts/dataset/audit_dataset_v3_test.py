"""Воспроизводимый офлайн-аудит написанного test v3.1 и второго чтения его разметки."""

import re
from collections import Counter
from copy import deepcopy
from itertools import combinations

from archive.scripts.dataset.check_dataset_v3 import DATA, PLAN, check, read_jsonl
from archive.scripts.dataset.jev_probe_pairs import prepare_probe_variants
from archive.scripts.dataset.plan_dataset_v3 import planned_classes
from archive.scripts.history.run_controlled_probes import index, preflight
from src.cases.document_type import DocumentMessage
from src.extraction.fields import ExtractionProposal, apply_python_review, prepare_fields, typed_proposal
from src.main import load_cases


def require(condition, message):
    if not condition:
        raise ValueError(message)


def projection(document_type, fields, path):
    if path == "document_type":
        return {"status": "fillable", "value": document_type}
    root, bracket, suffix = path.partition("[")
    field = fields[root]
    value = field["value"]
    if bracket:
        row, attribute = suffix.split("].")
        value = value[int(row)][attribute]
    return {"status": field["status"], "value": value}


def check_contrasts(plan, cases, labels):
    # Compare field values/statuses separately from changed quotes and reviewer flags.
    changed_fields = {
        "КП1": {"recipient_account", "recipient_bik"},
        "КП2": set(), "КП3": {"recipient_account"}, "КП4": {"vat_rate_percent"},
        "КП7": {"recipient_name"}, "КП8": {"amount_rub", "items"},
        "КП9": {"basis_date"}, "КП10": {"amount_rub"},
    }
    pairs = {}
    for cid, card in plan.items():
        contrast = card.get("contrast")
        if contrast:
            pairs.setdefault(contrast["pair"], {})[contrast["variant"]] = cid
    require(set(pairs) == {f"КП{i}" for i in range(1, 11)}, "Неполный набор контрастов")
    for pair, variants in pairs.items():
        a, b = variants["a"], variants["b"]
        require(plan[b]["contrast"]["copy_of"] == a, pair)
        ma, mb = ([(m["role"], m["text"]) for m in cases[c]["messages"]] for c in (a, b))
        if pair == "КП5":
            require(mb == ma[:1], pair)
        elif pair == "КП6":
            require(ma[:2] == mb[:2] and ma[2] != mb[2], pair)
        elif pair == "КП2":
            require(ma[:2] == mb[:2] and ma[3:] == mb[4:], pair)
            normalize = lambda s: re.sub(r"[\W_]+", "", s.casefold())
            require(normalize(ma[2][1]) == normalize(mb[2][1] + mb[3][1]), pair)
        else:
            require(len(ma) == len(mb) and sum(x != y for x, y in zip(ma, mb)) == 1, pair)
        if pair in ("КП5", "КП6"):
            require((labels[a]["document_type"], labels[b]["document_type"]) ==
                    ("invoice_draft", "none"), pair)
            continue
        dt = labels[a]["document_type"]
        fields_a, fields_b = labels[a]["fields"], labels[b]["fields"]
        changed = {k for k in fields_a
                   if projection(dt, fields_a, k) != projection(dt, fields_b, k)}
        require(changed == changed_fields[pair], f"{pair}: {changed}")


def check_overlap(cases, dev, plan):
    # Number/name substitutions alone should not produce a high overlap of word triples.
    shingles = {}
    for row in [*dev, *cases.values()]:
        text = " ".join(m["text"].lower() for m in row["messages"])
        words = re.sub(r"\d+", "0", text).split()
        shingles[row["case_id"]] = set(zip(words, words[1:], words[2:]))
    highest = (0, "", "")
    for a, b in combinations(shingles, 2):
        if a not in cases and b not in cases:
            continue
        pair_a = (plan.get(a, {}).get("contrast") or {}).get("pair")
        pair_b = (plan.get(b, {}).get("contrast") or {}).get("pair")
        if pair_a and pair_a == pair_b:
            continue
        left, right = shingles[a], shingles[b]
        similarity = len(left & right) / max(1, len(left | right))
        highest = max(highest, (similarity, a, b))
    return highest


def main():
    plan = index([x for x in read_jsonl(PLAN) if x["split"] == "test"])
    cases = index(read_jsonl(DATA / "cases_v3_test.jsonl"))
    load_cases(DATA / "cases_v3_test.jsonl", split="test")
    labels = index(read_jsonl(DATA / "labels_v3_test.jsonl"))
    sources = index(read_jsonl(DATA / "gold_sources_test.jsonl"))
    review = index(read_jsonl(DATA / "test-review.jsonl"))
    dev = read_jsonl(DATA / "cases_v3.jsonl")
    dev_labels = read_jsonl(DATA / "labels_v3.jsonl")
    require(len(plan) == 150 and plan.keys() == cases.keys() == labels.keys() ==
            sources.keys() == review.keys(), "Идентификаторы test не совпали")
    require(not cases.keys() & index(dev).keys(), "Пересечение dev и test")
    independent = Counter(
        cls["id"] for card in plan.values() if (card.get("contrast") or {}).get("variant") != "b"
        for cls in card["classes"]
    )
    require(set(independent) == set(planned_classes()) and min(independent.values()) >= 3,
            "Покрытие классов без вторых вариантов контрастов")
    findings = check([*dev, *cases.values()], [*dev_labels, *labels.values()], read_jsonl(PLAN))
    require(not findings, str(findings))

    controls = index(read_jsonl(DATA / "jev_clean_controls_test.jsonl"))
    expected_controls = {cid for cid, card in plan.items()
                         if card["failure_hypothesis"]["stage"] == "jev_false_positive"
                         and "jev_probe" not in card}
    require(controls.keys() == expected_controls and len(controls) == 5, "Контроли FP")
    for cid, case in cases.items():
        card, label, gold, second = plan[cid], labels[cid], sources[cid], review[cid]
        doc_type = label["document_type"]
        require(set(case) == {"case_id", "split", "messages"}, cid)
        require(all(set(m) == {"id", "role", "text"} for m in case["messages"]), cid)
        messages = [DocumentMessage(**m) for m in case["messages"]]
        user_text = {m.id: m.text for m in messages if m.role == "user"}
        require(gold["document_type_evidence"] and all(
            q["quote"] and q["quote"] in user_text[q["message_id"]]
            for q in gold["document_type_evidence"]), cid)
        path = card["failure_hypothesis"]["path"]
        require(path == second["path"] and second["expected"] ==
                projection(doc_type, label["fields"], path), f"{cid}: повторное чтение {path}")
        if doc_type == "none":
            require(not gold["fields"] and second["amount"] is None, cid)
            continue
        require(second["amount"] == projection(doc_type, label["fields"], "amount_rub"),
                f"{cid}: независимый расчёт суммы")
        item_check = second.get("item_calculation")
        if label["fields"].get("items", {}).get("derivation") or item_check:
            require(item_check and projection(doc_type, label["fields"], item_check["path"]) ==
                    {"status": "fillable", "value": item_check["expected"]},
                    f"{cid}: независимый расчёт атрибута позиции")
        proposal = typed_proposal(ExtractionProposal.model_validate({"fields": gold["fields"]}), doc_type)
        prepared = prepare_fields(proposal, messages, doc_type)
        issues = apply_python_review(proposal, prepared)
        require(prepared.model_dump(mode="json") == label["fields"], f"{cid}: поля/источники")
        require(sorted(x.code for x in issues) == sorted(card["python_flags"]), f"{cid}: флаги")
        validation = label.get("validation", {})
        require(validation.get("status", "passed") == ("needs_review" if issues else "passed")
                and validation.get("issues", []) == [i.model_dump() for i in issues], cid)
        if cid in controls:
            require(controls[cid]["correct"] == gold["fields"], f"{cid}: контроль FP")

    pairs = read_jsonl(DATA / "jev_probe_pairs_test.jsonl")
    variants = prepare_probe_variants(pairs, cases.values(), labels.values(), plan.values(), split="test")
    require(len(variants) == 80, "Количество кандидатов")
    for pair in pairs:
        cid = pair["case_id"]
        require(pair["correct"] == sources[cid]["fields"], f"{cid}: чистый кандидат")
        if cid == "V049":
            omission = deepcopy(pair["correct"]["items"])
            require(omission["value"][0]["quantity"] == 7, "V049: актуальное количество")
            omission["value"][0]["quantity"] = None
            require(pair["replacement"] == omission, "V049: подмена меняет только количество")
    prepared_pairs = preflight(cases.values(), labels.values(), plan.values(), pairs)
    for candidate in prepared_pairs:
        if candidate["variant"] == "wrong":
            cid = candidate["case_id"]
            result = projection(candidate["document_type"],
                                candidate["prepared"].model_dump(), candidate["path"])
            require(result == review[cid]["expected_mutation"], f"{cid}: смысл подмены")
    mechanisms = Counter(plan[p["case_id"]]["jev_probe"]["kind"] for p in pairs)
    require(len(mechanisms) == 5 and set(mechanisms.values()) == {8}, "Баланс механизмов")
    check_contrasts(plan, cases, labels)
    near, a, b = check_overlap(cases, dev, plan)
    print("150 карточек и эталонов, 40 пар, 10 контрастов, 5 дополнительных контролей — OK")
    print(f"Максимальный Jaccard по тройкам слов вне пар: {near:.3f} ({a}, {b})")


if __name__ == "__main__":
    main()

