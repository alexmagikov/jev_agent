"""Replay root-gated A1→A0 and A1→A3 using matched first-pass dev archives."""
import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from math import ceil
from pathlib import Path
from statistics import correlation, mean, median

from archive.scripts.history.analyze_live_semantic_alternatives import ALL, ARCHIVE, THRESHOLD, identity, points_for
from archive.scripts.analysis.analyze_threshold_study import write_tsv
from archive.scripts.analysis.analyze_uncertainty_reverification import ZONES, aggregate, change_details, metrics, near, project, root_of_check
from archive.scripts.history.run_decision_architectures import ARCHITECTURES, RATE, ROOT, datasets, planned
from archive.scripts.history.run_live_semantic_alternatives import archive_inputs
from src.research.journal import read_json, write_json
from src.run_artifacts import input_fingerprint
from src.schemas.document_schemas import field_root

B_ARCHIVE = ROOT / "experiments/jev-b1-b2-dev-20261206-r1"
POLICIES = {"mean": "R1", "min": "R2", "max": "R3"}


def load_cohorts(bundles, paths):
    a_config, frozen = archive_inputs(bundles, paths)
    b_path = B_ARCHIVE / "config.json"
    b_config = read_json(b_path)
    if (b_config["archive"] != frozen or b_config["inputs"] != a_config["inputs"][:len(paths)]
            or a_config["threshold"] != THRESHOLD or b_config["threshold"] != THRESHOLD
            or b_config["decision"] != a_config["decision"] or b_config["base_url"] != a_config["base_url"]
            or b_config["workers"] != a_config["workers"]):
        raise ValueError("Archived candidate inputs or inference settings differ")

    sources = {
        "dev_inputs": a_config["inputs"][:len(paths)],
        "a_archive": frozen,
        "b_config": input_fingerprint(b_path),
        "other_archived_files": [],
    }
    work = list(planned(bundles, tuple(bundles), ALL, 1))
    expected = {key for key, *_ in work}
    wires = defaultdict(list)
    for folder in (ARCHIVE.parent, B_ARCHIVE):
        for path in sorted((folder / "requests").glob("*.json")):
            row = read_json(path)
            if row["trial"] in expected:
                wires[row["trial"]].append(row)
                sources["other_archived_files"].append(input_fingerprint(path))

    cohorts = defaultdict(lambda: defaultdict(dict))
    model = a_config["decision"]["model"]
    for key, sample, repeat, (job, dt, _, fields), method in work:
        from_a = method in ARCHITECTURES
        path = (ARCHIVE.parent if from_a else B_ARCHIVE) / "trials" / (key + ".json")
        row = read_json(path)
        if not from_a:
            sources["other_archived_files"].append(input_fingerprint(path))
        if ((row["key"], row["sample"], row["repeat"], row["method"], identity(row), row["status"])
                != (key, sample, repeat, method, (job.case.case_id, job.variant), "complete")
                or row["initial"] != {"document_type": dt, "fields": fields.model_dump(mode="json")}
                or row["target"] != job.target or len(row["verdicts"]) != 1):
            raise ValueError(f"{key}: incomplete or mismatched trial")
        dialogue = [message.model_dump(mode="json") for message in job.case.messages]
        stages = list(row["verdicts"][0]["raw"].values())
        batches = []
        for wire in wires[key]:
            payload = json.loads(wire["request_body"])
            response = wire["response"]
            answer = json.loads(response["body"])
            if (response["status_code"] != 200 or answer["model"] != model or payload["model"] != model
                    or payload["state"]["messages"] != dialogue or payload["state"]["document_type"] != dt):
                raise ValueError(f"{key}: mismatched archived request or response")
            stage, = [s for s in stages if s["state"] == payload["state"]
                      and list(s["questions"].items()) == list(payload["questions"].items())]
            stages.remove(stage)
            answers = answer["answers"]
            if stage["answers"].keys() != payload["questions"].keys() or any(
                name not in answers or any(answers[name].get(k) != v for k, v in expected_answer.items())
                for name, expected_answer in stage["answers"].items()
            ):
                raise ValueError(f"{key}: answers differ between trace and response")
            batches.append({**payload, **answer["usage"], "elapsed_seconds": response["elapsed_seconds"]})
        if stages or not batches or (method != "A2" and len(batches) != 1):
            raise ValueError(f"{key}: mismatched batch count")
        cohorts[sample][method][identity(row)] = (row, batches)
    return cohorts, sources, model


def compare_points(points):
    by_method = {}
    truth = {key: error for key, (_, error) in points["A1"].items()}
    for method, mapping in points.items():
        if {key: error for key, (_, error) in mapping.items()} != truth:
            raise ValueError(f"{method}: all candidates and evaluation units must match A1")
        by_method[method] = {key: p for key, (p, _) in mapping.items()}
    return truth, by_method


def agreement(scores, truth):
    flags = {m: {key for key in truth if p[key] >= THRESHOLD} for m, p in scores.items()}
    actual = {key for key, error in truth.items() if error}
    misclassified = {m: detected ^ actual for m, detected in flags.items()}
    pairs = []
    for a, b in combinations(scores, 2):
        pairs.append({
            "left": a, "right": b,
            "score_pearson": correlate([scores[a][k] for k in truth], [scores[b][k] for k in truth]),
            "flag_phi": correlate([k in flags[a] for k in truth], [k in flags[b] for k in truth]),
            "error_phi": correlate([k in misclassified[a] for k in truth], [k in misclassified[b] for k in truth]),
            "joint_tp": len(flags[a] & flags[b] & actual),
            "left_only_tp": len((flags[a] - flags[b]) & actual),
            "right_only_tp": len((flags[b] - flags[a]) & actual),
            "joint_fp": len((flags[a] & flags[b]) - actual),
            "left_only_fp": len((flags[a] - flags[b]) - actual),
            "right_only_fp": len((flags[b] - flags[a]) - actual),
            "joint_fn": len(actual - (flags[a] | flags[b])),
            "joint_misclassified": len(misclassified[a] & misclassified[b]),
        })
    details = []
    for case, variant, field in sorted(actual | set.union(*flags.values())):
        key = case, variant, field
        details.append({"case": case, "variant": variant, "field": field, "ground_error": truth[key],
                        "flagged_by": [m for m in scores if key in flags[m]],
                        "scores": {m: p[key] for m, p in scores.items()}})
    return {"pairs": pairs, "details": details,
            "true_errors_found_by_at_least_one": len(actual & set.union(*flags.values())),
            "true_errors_found_by_all": len(actual & set.intersection(*flags.values())),
            "unique_tp": {m: sum(r["ground_error"] and r["flagged_by"] == [m] for r in details) for m in scores}}


def correlate(x, y):
    return correlation(x, y) if len(set(x)) > 1 and len(set(y)) > 1 else None


def evaluate_cascade(baseline, secondary, gated, rule):
    return {key: aggregate([p, secondary[key]], POLICIES[rule]) if key in gated else p
            for key, p in baseline.items()}


def resources(gated, secondary_batches, baseline_usage):
    roots_by_doc = defaultdict(set)
    for cid, variant, field in gated:
        roots_by_doc[cid, variant].add(field)
    totals = Counter(dict.fromkeys(("subset_questions", "subset_input_tokens", "subset_output_tokens",
                                    "full_questions", "full_input_tokens", "full_output_tokens"), 0))
    latency = []
    for uid, (batch,) in secondary_batches.items():
        if uid not in roots_by_doc:
            continue
        questions = {q for q in batch["questions"] if root_of_check(q) in roots_by_doc[uid]}
        if {root_of_check(q) for q in questions} != roots_by_doc[uid]:
            raise ValueError(f"Selective batch lacks a question for an activated field: {uid}")
        tin, tout, full_input, elapsed = project(batch, questions)
        totals.update(subset_questions=len(questions), subset_input_tokens=tin, subset_output_tokens=tout,
                      full_questions=len(batch["questions"]), full_input_tokens=full_input,
                      full_output_tokens=batch["output_tokens"])
        latency.append(elapsed)
    candidate_lag = sorted(latency + [0.] * (len(secondary_batches) - len(latency)))
    return {**totals, "extra_http": len(latency),
            "subset_usd_proxy": float(totals["subset_input_tokens"]) * float(RATE),
            "full_usd": float(totals["full_input_tokens"] * RATE),
            "full_extra_input_fraction": totals["full_input_tokens"] / baseline_usage["input_tokens"],
            "extra_seconds_mean_per_candidate": mean(candidate_lag),
            "extra_seconds_p95_per_candidate": candidate_lag[ceil(.95 * len(candidate_lag)) - 1],
            "extra_seconds_median_when_touched": median(latency) if latency else None}


def study(output):
    bundles, paths = datasets()
    cohorts, sources, model = load_cohorts(bundles, paths)
    result = {"threshold": THRESHOLD, "zones": ZONES, "model": model, "sources": sources, "slices": {}}
    cascade_rows, pair_rows = [], []
    for sample, (_, labels, reviews) in bundles.items():
        cohort = cohorts[sample]
        points = {m: points_for(sample, [row for row, _ in cohort[m].values()], labels, reviews) for m in ALL}
        usage = {m: usage_summary(cohort[m]) for m in ALL}
        levels = {level: compare_points({m: points[m][level] for m in ALL}) for level in points["A1"]}
        comparisons = {level: agreement(scores, truth) for level, (truth, scores) in levels.items()}
        truth, scores = levels["roots"]
        targets, target_scores = levels.get("targets", ({}, {}))
        if any(field_root(key[2]) != key[2] or truth[key] != targets[key] for key in targets):
            raise ValueError("Unexpected controlled target outside its evaluated root")
        primary = scores["A1"]
        section = result["slices"][sample] = {
            "candidates": len(cohort["A1"]), "root_count": len(truth), "true_error_count": sum(truth.values()),
            "usage": usage, "standalone": {level: {m: metrics(p, t) for m, p in ps.items()}
                                           for level, (t, ps) in levels.items()},
            "agreement": comparisons, "cascades": [],
        }
        for level, comparison in comparisons.items():
            pair_rows.extend({"sample": sample, "level": level, **row} for row in comparison["pairs"])

        for radius in ZONES:
            gated = {key for key, p in primary.items() if near(p, radius)}
            for method in ("A0", "A3"):
                cost = resources(gated, {uid: batches for uid, (_, batches) in cohort[method].items()}, usage["A1"])
                reach = {"roots_rechecked": len(gated), "roots_fraction": len(gated) / len(truth),
                         "true_errors_rechecked": sum(truth[k] for k in gated),
                         "baseline_fn_rechecked": sum(truth[k] and primary[k] < THRESHOLD for k in gated)}
                for rule in POLICIES:
                    prediction = evaluate_cascade(primary, scores[method], gated, rule)
                    changes = change_details(prediction, primary, truth)
                    for change in changes:
                        key = change["case"], change["variant"], change["field"]
                        change["secondary"] = scores[method][key]
                    row = {"sample": sample, "secondary": method, "radius": radius, "rule": rule, **reach,
                           **metrics(prediction, truth), "fixes": sum(c["improved"] for c in changes),
                           "regressions": sum(not c["improved"] for c in changes), **cost}
                    cascade_rows.append(row)
                    section["cascades"].append({**row, "changes": changes,
                                                "controlled_targets": metrics(prediction, targets) if targets else None,
                                                "controlled_pairs_success": pair_success(prediction, targets),
                                                "changed_root_scores": [{"case": k[0], "variant": k[1], "field": k[2],
                                                                         "initial": primary[k], "secondary": scores[method][k],
                                                                         "final": prediction[k], "ground_error": truth[k]}
                                                                        for k in sorted(gated)]})
        section["baseline_controlled_pairs_success"] = pair_success(target_scores.get("A1", {}), targets)

    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "comparison.json", result)
    write_tsv(output / "cascades.tsv", tuple(cascade_rows[0]), cascade_rows)
    write_tsv(output / "agreement.tsv", tuple(pair_rows[0]), pair_rows)


def pair_success(scores, targets):
    if not targets:
        return None
    return sum(scores[cid, "wrong", field] >= THRESHOLD > scores[cid, "correct", field]
               for cid, variant, field in targets if variant == "wrong")


def usage_summary(cohort):
    batches = [batch for _, batch_list in cohort.values() for batch in batch_list]
    return {"requests": len(batches), "questions": sum(len(b["questions"]) for b in batches),
            "input_tokens": sum(b["input_tokens"] for b in batches),
            "output_tokens": sum(b["output_tokens"] for b in batches),
            "usd": float(sum(b["input_tokens"] for b in batches) * RATE),
            "median_candidate_seconds": median(row["elapsed_seconds"] for row, _ in cohort.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    study(parser.parse_args().output_dir)
