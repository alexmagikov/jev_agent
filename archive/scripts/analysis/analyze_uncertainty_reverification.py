"""Replay uncertainty-gated C-split aggregation on independently saved dev calls."""
import argparse
import json
from collections import defaultdict
from decimal import Decimal
from itertools import permutations
from math import ceil
from pathlib import Path
from statistics import mean, median

from archive.scripts.analysis.analyze_threshold_study import write_tsv
from archive.scripts.history.run_decision_architectures import ROOT, RATE, datasets, run_key, units
from src.evaluation.audit import round_error_scores
from src.research.journal import load_jsonl, read_json, write_json
from src.research.scoring import binary_metrics, matching_reviews
from src.run_artifacts import input_fingerprint
from src.schemas.document_schemas import field_root
from src.evaluation.semantic import compare_field

NATURAL = ROOT / "experiments/v3-verifier-stability-20261202T154942Z"
CONTROLLED = ROOT / "experiments/jev-decision-architectures-20261205-r1"
THRESHOLD = .8
ZONES = (.02, .05, .10, .15)
POLICIES = ("R1", "R2", "R3", "R4")
MODEL = "typesafe/jev-1.14"
NATURAL_REVISION = "typesafe/jev-1.14-20261014"


def normalize(raw, prepared, envelope, elapsed, response_model=MODEL):
    answers = round_error_scores(raw, prepared)
    if answers.keys() != prepared.keys() or envelope.get("model") != response_model:
        raise ValueError("Archived answer did not cover the expected candidate/model")
    check_scores = {key: p for group in answers.values() for key, p in group.items()}
    for key, score in check_scores.items():
        if envelope["answers"][key]["noul"] != raw["answers"][key]["noul"]:
            raise ValueError("Stored Noul differs from the original response")
    usage = envelope["usage"]
    return {"state": raw["state"], "questions": raw["questions"], "check_scores": check_scores,
            "elapsed_seconds": elapsed, "input_tokens": usage["input_tokens"],
            "output_tokens": usage["output_tokens"]}


def identical_request(a, b):
    return a["state"] == b["state"] and list(a["questions"].items()) == list(b["questions"].items())


def natural_calls():
    config_path = NATURAL / "config.json"
    frozen_path = NATURAL / "requests.jsonl"
    config = read_json(config_path)
    if (config["architecture"], config["contract_version"], config["noul_semantics"], config["threshold"],
            config["replicates_per_model"], config["verifiers"]["jev"]["model"]) != (
            "c-split", "3.1", "correctness", THRESHOLD, 3, MODEL):
        raise ValueError("Replay registration differs")
    archived = [config_path, frozen_path]
    previous = config["source_sha256"]
    if input_fingerprint(frozen_path)["sha256"] != previous[str(frozen_path)]:
        raise ValueError("Frozen request archive changed")
    for path in ("data/v3/cases_v3.jsonl", "data/v3/labels_v3.jsonl"):
        if input_fingerprint(ROOT / "data/archive" / path.removeprefix("data/"))["sha256"] != previous[path]:
            raise ValueError(f"Frozen input changed: {path}")
    references = {r["case_id"]: r for r in load_jsonl(frozen_path)}
    runs = []
    for rep in range(1, 4):
        path = NATURAL / f"jev-{rep}.jsonl"
        rows = {r["case_id"]: r for r in load_jsonl(path)}
        archived.append(path)
        recovery = NATURAL / "transport-recovery" / path.name
        if recovery.is_file():
            archived.append(recovery)
            for record in load_jsonl(recovery):
                cid = record["case_id"]
                if rows[cid].get("answers"):
                    raise ValueError("Recovery would replace a successful replay")
                rows[cid] = record
        if rows.keys() != references.keys():
            raise ValueError("Natural repetitions have differing candidate sets")
        mapped = {}
        for cid, row in rows.items():
            ref = references[cid]
            if (row["replicate"], row["model"], row["architecture"], row["noul_semantics"]) != (
                    rep, MODEL, "c-split", "correctness") or not identical_request(ref, row):
                raise ValueError(f"Replay differs from frozen state/questions: {cid}")
            mapped[cid, "natural"] = normalize(
                row, ref["prepared"], row["raw_response"], row["elapsed_seconds"], NATURAL_REVISION,
            )
        runs.append(mapped)
    return runs, {(cid, "natural"): r["prepared"] for cid, r in references.items()}, archived


def controlled_calls(candidates):
    config_path = CONTROLLED / "config.json"
    config = read_json(config_path)
    if (config["decision"]["model"], config["decision"]["max_retries"], config["threshold"]) != (
            MODEL, 0, THRESHOLD):
        raise ValueError("Controlled replay registration differs")
    files = [config_path]
    expected = {run_key("controlled", repeat, job, "A1")
                for repeat in (1, 2) for job, _, _, _ in candidates}
    records = defaultdict(list)
    for path in sorted((CONTROLLED / "requests").glob("*.json")):
        row = read_json(path)
        if row["trial"] in expected:
            records[row["trial"]].append((path, row))
    runs, prepared_by_case = [], {}
    for rep in (1, 2):
        mapped = {}
        for job, dt, _, fields in candidates:
            uid = job.case.case_id, job.variant
            name = run_key("controlled", rep, job, "A1")
            path = CONTROLLED / "trials" / (name + ".json")
            trial = read_json(path)
            if trial["status"] != "complete" or len(trial["verdicts"]) != 1 or len(records[name]) != 1:
                raise ValueError(f"No single independent response for {name}")
            raw = trial["verdicts"][0]["raw"]["verification"]
            prepared = fields.model_dump(mode="json")
            prepared_by_case[uid] = prepared
            wire_path, record = records[name][0]
            files.extend((path, wire_path))
            if (trial["initial"] != {"document_type": dt, "fields": prepared}
                    or not identical_request(raw, json.loads(record["request_body"]))
                    or raw["state"]["messages"] != [m.model_dump(mode="json") for m in job.case.messages]
                    or raw["noul_semantics"] != "correctness" or record["response"]["status_code"] != 200):
                raise ValueError(f"Archived control input mismatch: {name}")
            if rep == 2 and not identical_request(runs[0][uid], raw):
                raise ValueError(f"Controlled repetition changed questions or state: {name}")
            mapped[uid] = normalize(raw, prepared, json.loads(record["response"]["body"]),
                                    record["response"]["elapsed_seconds"])
        runs.append(mapped)
    return runs, prepared_by_case, files


def root_of_check(key):
    return field_root(key.split("::", 1)[0])


def group_root(scores):
    by_root = defaultdict(dict)
    for key, score in scores.items():
        by_root[root_of_check(key)][key] = score
    return by_root


def aggregate(values, policy):
    if policy == "R1":
        return float(sum(Decimal(str(x)) for x in values) / len(values))
    if policy == "R2":
        return min(values)
    if policy == "R3":
        return max(values)
    if policy == "R4" and len(values) == 3:
        return float(sum(p >= THRESHOLD for p in values) >= 2)
    raise ValueError(f"Invalid policy or unavailable repetition: {policy}")


def near(score, radius):
    return abs(Decimal(str(score)) - Decimal(str(THRESHOLD))) <= Decimal(str(radius))


def replay(first, repeats, level, radius, policy):
    """Return root scores and the exact keys which would be resent in each extra batch."""
    if policy == "R0":
        return {root: max(values.values()) for root, values in group_root(first).items()}, set()
    grouped = group_root(first)
    if level == "question":
        asked = {key for key, p in first.items() if near(p, radius)}
        result = {key: aggregate([p, *(r[key] for r in repeats)], policy) if key in asked else p
                  for key, p in first.items()}
        return {root: max(values.values()) for root, values in group_root(result).items()}, asked
    asked, scores = set(), {}
    for root, checks in grouped.items():
        p = max(checks.values())
        if near(p, radius):
            asked.update(checks)
            p = aggregate([p, *(max(r[key] for key in checks) for r in repeats)], policy)
        scores[root] = p
    return scores, asked


def ground_truth(sample, candidates, labels, catalogue, saved):
    roots, targets = {}, {}
    for job, dt, _, prepared in candidates:
        cid, variant = job.case.case_id, job.variant
        key = cid, variant
        candidate = prepared.model_dump(mode="json")
        if candidate != saved[key]:
            raise ValueError(f"Current prepared dev candidate differs: {key}")
        label = labels[cid]
        if dt != label["document_type"]:
            raise ValueError(f"Different comparable document type: {key}")
        if sample == "controlled":
            root = field_root(job.target)
            if root != job.target:
                raise ValueError("This controlled root-only cohort has a nested target")
            targets[cid, variant, root] = variant == "wrong"
            roots.update({(cid, variant, f): f == root and variant == "wrong" for f in candidate})
        else:
            reviews = {r["field"]: r["equivalent"] for r in matching_reviews(
                {cid: label}, {cid: {"fields": candidate}}, [r for r in catalogue if r["case_id"] == cid],
            )}
            for field, value in candidate.items():
                verdict = reviews.get(field, compare_field(dt, field, label["fields"][field], value)[2])
                if verdict is None:
                    raise ValueError(f"Missing semantic dev review: {cid}/{field}")
                roots[cid, variant, field] = not verdict
    return roots, targets


def project(row, asked):
    if not asked:
        return (0., 0., 0, 0.)
    subset = {key: value for key, value in row["questions"].items() if key in asked}
    ratio = units(row["state"], subset) / units(row["state"], row["questions"])
    return (row["input_tokens"] * ratio, row["output_tokens"] * len(subset) / len(row["questions"]),
            row["input_tokens"], row["elapsed_seconds"])


def metrics(pred, truth):
    return binary_metrics([(pred[k], wrong) for k, wrong in truth.items()], THRESHOLD)


def change_details(pred, initial, truth):
    return [{"case": k[0], "variant": k[1], "field": k[2], "ground_error": truth[k],
             "before": initial[k], "after": after,
             "improved": (after >= THRESHOLD) == truth[k]}
            for k, after in pred.items() if (initial[k] >= THRESHOLD) != (after >= THRESHOLD)]


def simulate(runs, truth, targets, level, radius, method, order):
    initial, pred, documents, questioned_roots, question_count = {}, {}, 0, 0, 0
    extra_input = extra_output = all_input = 0.
    extra_question_flips = 0
    lag = []
    primary, *followers = order
    first_batch = runs[primary]
    for uid, first in first_batch.items():
        follow = [runs[i][uid] for i in followers]
        inputs = first["check_scores"]
        baseline, _ = replay(inputs, [], level, 0, "R0")
        scores, asked = replay(inputs, [x["check_scores"] for x in follow], level, radius, method)
        if asked:
            documents += 1
            question_count += len(asked)
            questioned_roots += len({root_of_check(k) for k in asked})
        initial.update({(*uid, f): score for f, score in baseline.items()})
        pred.update({(*uid, f): score for f, score in scores.items()})
        wall = 0.
        for r in follow:
            tin, tout, total, full_latency = project(r, asked)
            extra_input += tin
            extra_output += tout
            all_input += total
            wall += full_latency
        lag.append(wall)
        if level == "question":
            for k in asked:
                final = aggregate([inputs[k], *(r["check_scores"][k] for r in follow)], method)
                extra_question_flips += (inputs[k] >= THRESHOLD) != (final >= THRESHOLD)
    changes = change_details(pred, initial, truth)
    base_roots = metrics(initial, truth)
    target_scores = metrics(pred, targets) if targets else None
    target_base = metrics(initial, targets) if targets else None
    input_base = sum(r["input_tokens"] for r in first_batch.values())
    elapsed_base = sum(r["elapsed_seconds"] for r in first_batch.values())
    return {
        "order": [x + 1 for x in order], "scores": metrics(pred, truth), "baseline": base_roots,
        "controlled_targets": target_scores, "controlled_targets_baseline": target_base,
        "changes": changes, "question_flag_changes": extra_question_flips if level == "question" else None,
        "roots_triggered": questioned_roots, "roots_fraction": questioned_roots / len(truth),
        "questions_shipped": question_count * len(followers),
        "questions_fraction_per_round": question_count / sum(len(x["questions"]) for x in first_batch.values()),
        "documents_triggered": documents, "extra_http": documents * len(followers),
        "projected_input_tokens": extra_input, "projected_output_tokens": extra_output,
        "projected_usd": float(Decimal(str(extra_input)) * RATE), "projected_input_fraction": extra_input / input_base,
        "full_batch_input_tokens": all_input, "full_batch_usd": float(Decimal(str(all_input)) * RATE),
        "baseline_all_documents_seconds": elapsed_base,
        "extra_full_batch_seconds_per_document_mean": mean(lag),
        "extra_full_batch_seconds_per_document_p95": sorted(lag)[ceil(.95 * len(lag)) - 1],
        "extra_full_batch_seconds_per_touched_document_median": median(x for x in lag if x > 0) if documents else 0.,
        "settled_flags": {"/".join(key): score >= THRESHOLD for key, score in pred.items()},
    }


def summarize(outcomes):
    metric_names = ("tp", "fp", "fn", "tn", "f1", "fpr")
    fields = ("roots_triggered", "roots_fraction", "questions_shipped", "questions_fraction_per_round",
              "documents_triggered", "extra_http", "projected_input_tokens", "projected_output_tokens",
              "projected_usd", "projected_input_fraction", "full_batch_input_tokens", "full_batch_usd",
              "extra_full_batch_seconds_per_document_mean", "extra_full_batch_seconds_per_document_p95",
              "extra_full_batch_seconds_per_touched_document_median")
    info = {"mean": {k: mean(r["scores"][k] for r in outcomes) for k in metric_names},
            "mean_baseline": {k: mean(r["baseline"][k] for r in outcomes) for k in metric_names},
            "mean_resource": {k: mean(r[k] for r in outcomes) for k in fields},
            "mean_fixes": mean(sum(c["improved"] for c in r["changes"]) for r in outcomes),
            "mean_regressions": mean(sum(not c["improved"] for c in r["changes"]) for r in outcomes),
            "unstable_roots_across_orders": sum(
                len({r["settled_flags"][key] for r in outcomes}) > 1 for key in outcomes[0]["settled_flags"]),
            "order_count": len(outcomes)}
    if outcomes[0]["controlled_targets"]:
        info["controlled_targets_mean"] = {k: mean(r["controlled_targets"][k] for r in outcomes) for k in metric_names}
    return info


def original_stability(runs, truth):
    root_draws, question_draws = defaultdict(list), defaultdict(list)
    for batch in runs:
        for uid, response in batch.items():
            checks = response["check_scores"]
            for root, values in group_root(checks).items():
                root_draws[*uid, root].append(max(values.values()))
            for path, score in checks.items():
                question_draws[*uid, path].append(score)

    def measures(draws):
        ranges = [max(values) - min(values) for values in draws.values()]
        return {"units": len(ranges), "changed_numeric_score": sum(x > 0 for x in ranges),
                "crossed_threshold": sum(min(values) < THRESHOLD <= max(values) for values in draws.values()),
                "largest_score_range": max(ranges)}

    return {"roots": measures(root_draws), "questions": measures(question_draws),
            "missed_roots": [{"case": k[0], "variant": k[1], "field": k[2], "scores": v,
                              "entered_root_gate": {str(radius): sum(near(p, radius) for p in v) for radius in ZONES}}
                             for k, v in root_draws.items() if truth[k] and max(v) < THRESHOLD]}


def study(output):
    bundles, paths = datasets()
    result = {"threshold": THRESHOLD, "zones": ZONES, "sources": [input_fingerprint(p) for p in paths], "slices": {}}
    tsv = []
    for sample, (candidates, labels, reviews) in bundles.items():
        runs, prepared, files = natural_calls() if sample == "natural" else controlled_calls(candidates)
        truth, targets = ground_truth(sample, candidates, labels, reviews, prepared)
        sample_results = result["slices"][sample] = {
            "independent_runs": len(runs), "candidate_count": len(runs[0]), "roots": len(truth),
            "positive_roots": sum(truth.values()), "questions": sum(len(r["questions"]) for r in runs[0].values()),
            "provider_model": NATURAL_REVISION if sample == "natural" else MODEL,
            "original_stability": original_stability(runs, truth),
            "sources": [input_fingerprint(p) for p in files], "policies": {},
        }
        baseline = [simulate(runs, truth, targets, "root", 0, "R0", (i,)) for i in range(len(runs))]
        policies = sample_results["policies"]
        policies["R0"] = {"summary": summarize(baseline), "orders": baseline}
        tsv.append({"sample": sample, "level": "root", "radius": 0, "method": "R0", **tsv_summary(policies["R0"]["summary"])})
        for level in ("question", "root"):
            for radius in ZONES:
                for method in POLICIES:
                    if method == "R4" and len(runs) < 3:
                        continue
                    length = 3 if method == "R4" else 2
                    orders = list(permutations(range(len(runs)), length))
                    if method == "R4":
                        orders = [order for order in orders if order[1] < order[2]]  # swapping followups is redundant
                    values = [simulate(runs, truth, targets, level, radius, method, order) for order in orders]
                    combined = summarize(values)
                    for row in values:
                        row.pop("settled_flags")
                    policies[f"{level}/{radius:.2f}/{method}"] = {"summary": combined, "orders": values}
                    tsv.append({"sample": sample, "level": level, "radius": radius, "method": method,
                                **tsv_summary(combined)})
        for row in baseline:
            row.pop("settled_flags")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "comparison.json", result)
    write_tsv(output / "summary.tsv", tuple(tsv[0]), tsv)


def tsv_summary(report):
    return {**report["mean"], **report["mean_resource"],
            **{k: report[k] for k in ("mean_fixes", "mean_regressions", "unstable_roots_across_orders", "order_count")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    study(parser.parse_args().output_dir)
