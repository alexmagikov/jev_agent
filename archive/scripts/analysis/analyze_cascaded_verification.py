"""Dev-only replay of matched Jev/Luna C-split verdicts and archived usage."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median

from archive.scripts.analysis.analyze_adaptive_architecture_cascade import agreement, compare_points
from archive.scripts.analysis.analyze_threshold_study import CAPS, Distribution, choose, macro, moments, table_for, write_tsv
from archive.scripts.analysis.analyze_uncertainty_reverification import THRESHOLD, ZONES, aggregate, near, root_of_check
from archive.scripts.history.resume_live_verifier_comparison import decode_luna_answers, openai_content, saved_payload
from archive.scripts.history.run_decision_architectures import encoded_size
from archive.scripts.analysis.threshold_study_sources import (
    ARCHIVE, DECOMPOSITION, E2E, JEV, LIVE, LUNA, STABILITY, Archive, collapse, digest, wire,
)
from src.verification.llm import VERIFIER_PROMPT
from src.research.journal import load_jsonl, read_json, write_json
from src.research.scoring import path_scores
from src.verification.checks import VerificationError

OLDER = ("c-split-controlled-rerun-r1", "c-split-natural-rerun-r1", "v3-natural-c-split",
         "v3-controlled-comparison-20261202T140943Z/c-split", "v3-controlled-luna-20261202T150204Z",
         "v3-natural-luna-20261202T152108Z")
PROMPT_HASH = hashlib.sha256(VERIFIER_PROMPT.encode()).hexdigest()
RULES = ("replace", "mean", "min", "max", "and", "or")
PRICES = {JEV: (.052, 0), LUNA: (.1, .5)}


def cohorts():
    archive = Archive()
    archive.v3_traces(allowed=set(OLDER))
    archive.stability()
    archive.checkpoints()
    groups = defaultdict(lambda: defaultdict(list))
    for run in archive.runs:
        if run.architecture == "c-split" and run.polarity == "correctness" and run.model in PRICES:
            groups[run.sample, run.family, run.fingerprint][run.model].append(run)
    if len(groups) != 6:
        raise ValueError("Unexpected C-split request cohorts")
    for sample, family, fingerprint in sorted(groups):
        models = groups[sample, family, fingerprint]
        for model in PRICES:
            runs = models[model]
            if not runs or len({digest(sorted(r.points["roots"].items())) for r in runs}) != len(runs):
                raise ValueError("Missing or potentially duplicated independent run")
        pairs = list(product(models[JEV], models[LUNA]))
        yield sample, family, fingerprint, pairs
        if sample == "natural" and family == "standalone":
            formal = [(j, l) for j, l in pairs if j.name.startswith(STABILITY) and l.name.startswith(STABILITY)
                      and j.name.rsplit("-", 1)[1] == l.name.rsplit("-", 1)[1]]
            if len(formal) != 3:
                raise ValueError("Expected three registered matching natural repetitions")
            yield sample, "stability-matched", fingerprint, formal


def input_size(state, questions):
    return encoded_size({"state": state, "questions": questions}) + len(VERIFIER_PROMPT.encode())


def wire_calls(run, directory, arm, repeat):
    if directory.parts[0] == LIVE:
        parent = ARCHIVE / LIVE
        roots = [parent / run.sample, *(parent / d / run.sample for d in ("recovery", "recovery-2", "recovery-3"))]
    else:
        roots = [ARCHIVE / directory]
    by_id = {}
    for uid in run.payloads:
        cid, variant = uid
        stem = f"r{repeat:03d}-{cid}-{variant}-{arm}"
        prefix = f"r{repeat:03d}-{run.sample}-{cid}-{variant}-{arm}"
        by_id[stem] = by_id[prefix] = uid
    result = {}
    for root in roots:
        for file in sorted((root / "requests").glob("*.json")):
            record = read_json(file)
            uid = by_id.get(record["trial"])
            reply = record["response"]
            if uid is None or uid in result or not reply or reply["status_code"] != 200:
                continue
            prepared, expected_state, expected_questions, _ = run.payloads[uid]
            state, questions = saved_payload(record)
            if state != expected_state or wire(questions) != expected_questions:
                continue
            body = json.loads(reply["body"])
            usage = body.get("usage")
            if usage is None:
                continue
            if run.model == LUNA:
                try:
                    answers = decode_luna_answers(openai_content(record), questions)
                except (KeyError, ValueError, TypeError, VerificationError):
                    continue
                sent = json.loads(record["request_body"])
                if (hashlib.sha256(sent["messages"][0]["content"].encode()).hexdigest() != PROMPT_HASH
                        or sent["model"] != LUNA or sent.get("temperature") is not None
                        or sent["max_completion_tokens"] != 20480 or sent["response_format"]["type"] != "json_object"):
                    raise ValueError(f"Different Luna inference request in {file}")
                tin, tout = usage["prompt_tokens"], usage["completion_tokens"]
            else:
                answers = body["answers"]
                tin, tout = usage["input_tokens"], usage["output_tokens"]
            scores = collapse({"questions": questions, "answers": answers}, prepared, "correctness")
            if any(path_scores(scores, name, include_descendants=True) != score
                   for (*candidate, name), (score, _) in run.points["roots"].items() if tuple(candidate) == uid):
                continue
            result[uid] = (tin, tout, reply["elapsed_seconds"])
    if len(result) != len(run.payloads):
        raise ValueError(f"{run.name}: cannot recover all archived first-call usage ({len(result)})")
    return result


def costs(run):
    source = ARCHIVE / run.name
    if run.name.startswith((LIVE, E2E, DECOMPOSITION)):
        directory, _, arm, repeat, _, _ = run.name.rsplit("/", 5)
        return "wire", wire_calls(run, Path(directory), arm, int(repeat[1:]))
    per_case = {}
    if run.name.startswith(STABILITY):
        report = read_json(source.with_name(source.stem + "-usage.json"))
        raw = {r["case_id"]: r for r in load_jsonl(source)}
        recovery = source.parent / "transport-recovery" / source.name
        if recovery.is_file():
            raw.update({r["case_id"]: r for r in load_jsonl(recovery)})
        if run.model == JEV:
            return "wire", {uid: (*[raw[uid[0]]["raw_response"]["usage"][k]
                                   for k in ("input_tokens", "output_tokens")], raw[uid[0]]["elapsed_seconds"])
                            for uid in run.payloads}
        per_case = {uid: raw[uid[0]]["elapsed_seconds"] for uid in run.payloads}
        mode = "replay_aggregate_tokens"
    else:
        report = read_json(source / "report.json")
        mode = "aggregate_first_call" if "usage" in report else "aggregate_includes_rechecks"
    usage = report.get("usage") or report["verifier_usage"]
    count = usage.get("requests") or usage.get("sdk_calls") or report["verifier_api_calls"]
    if type(count) is not int or count < len(run.payloads):
        raise ValueError(f"{run.name}: unknown number of usage calls")
    weights = {uid: (input_size(state, dict(q)), len(q)) for uid, (_, state, q, _) in run.payloads.items()}
    sum_input, sum_output = map(sum, zip(*weights.values(), strict=True))
    # Older audit totals can include reruns after repair. Scale back to one call per initial candidate.
    initial_share = len(run.payloads) / count
    delay = usage.get("elapsed_seconds", report["elapsed_seconds"]) / count
    return mode, {uid: (usage["input_tokens"] * initial_share * inp / sum_input,
                        usage["output_tokens"] * initial_share * out / sum_output,
                        per_case.get(uid, delay)) for uid, (inp, out) in weights.items()}


def gate(primary, policy, radius):
    return {key for key, p in primary.items() if (
        policy in ("K1", "K5") or policy == "K2" and near(p, radius)
        or policy == "K3" and p >= THRESHOLD
        or policy == "K4" and p < THRESHOLD and near(p, radius))}


def combine(primary, secondary, touched, rule, luna_threshold):
    if rule == "baseline":
        return primary
    if rule in ("and", "or"):
        joined = all if rule == "and" else any
        return {key: float(joined((p >= THRESHOLD, secondary[key] >= luna_threshold))
                          if key in touched else p >= THRESHOLD) for key, p in primary.items()}
    if rule == "replace":
        return {key: secondary[key] if key in touched else p for key, p in primary.items()}
    policy = {"mean": "R1", "min": "R2", "max": "R3"}[rule]
    return {key: aggregate([p, secondary[key]], policy) if key in touched else p for key, p in primary.items()}


def project(run, usage, touched=None):
    roots_by_doc = defaultdict(set)
    if touched is not None:
        for cid, variant, field in touched:
            roots_by_doc[cid, variant].add(field)
    sums = Counter(dict.fromkeys(("full_questions", "full_input", "full_output", "subset_questions",
                                   "subset_input", "subset_output"), 0))
    elapsed = {}
    for uid, (_, state, q, _) in run.payloads.items():
        if touched is not None and uid not in roots_by_doc:
            continue
        full = dict(q)
        subset = full if touched is None else {k: v for k, v in q if root_of_check(k) in roots_by_doc[uid]}
        if not subset:
            raise ValueError(f"{run.name}: no archived question for activated root")
        tin, tout, seconds = usage[uid]
        sums.update(full_questions=len(full), full_input=tin, full_output=tout, subset_questions=len(subset),
                    subset_input=tin * input_size(state, subset) / input_size(state, full),
                    subset_output=tout * len(subset) / len(full))
        elapsed[uid] = seconds
    p, c = PRICES[run.model]
    return {**sums, "full_usd": (p * sums["full_input"] + c * sums["full_output"]) / 1e6,
            "subset_usd": (p * sums["subset_input"] + c * sums["subset_output"]) / 1e6,
            "requests": len(elapsed), "request_fraction": len(elapsed) / len(usage),
            "seconds_per_candidate": sum(elapsed.values()) / len(usage),
            "p50_seconds_if_called": median(elapsed.values()) if elapsed else None}


def oracle(primary, secondary, truth, touched):
    return {key: float(truth[key] if key in touched and (p >= THRESHOLD) != (secondary[key] >= THRESHOLD)
                       else p >= THRESHOLD) for key, p in primary.items()}


def metrics_distribution(name, predictions, truth):
    return Distribution(name, {k: (p, truth[k]) for k, p in predictions.items()}, len(truth))


def policy_grid():
    yield "K0", 0., "baseline", THRESHOLD
    for lt in (THRESHOLD, .93):
        yield "K1", 0., "replace", lt
    for policy in ("K2", "K3", "K4", "K5"):
        for radius in (ZONES if policy in ("K2", "K4") else (0.,)):
            for rule in RULES:
                yield policy, radius, rule, THRESHOLD
                if rule in ("and", "or"):
                    yield policy, radius, rule, .93


def pair_study(j, l, usage_j, usage_l):
    if j.payloads != l.payloads:
        raise ValueError("Matched candidates/questions differ")
    truth, scores = compare_points({"A1": j.points["roots"], "Luna": l.points["roots"]})
    a, b = scores["A1"], scores["Luna"]
    comp = agreement({"Jev": a, "Luna": b}, truth)
    baseline = metrics_distribution("Jev", a, truth).at(THRESHOLD)
    upper = metrics_distribution("oracle", oracle(a, b, truth, set(truth)), truth).at(THRESHOLD)
    primary_cost = project(j, usage_j)
    by_gate = {}
    for policy, radius, rule, lt in policy_grid():
        key = policy, radius
        if key not in by_gate:
            touched = gate(a, policy, radius)
            upper_gate = metrics_distribution("gate oracle", oracle(a, b, truth, touched), truth).at(THRESHOLD)
            by_gate[key] = touched, project(l, usage_l, touched), upper_gate["f1"]
        touched, secondary_cost, upper_f1 = by_gate[key]
        threshold = lt if policy == "K1" else THRESHOLD
        d = metrics_distribution(f"{j.name}→{l.name}", combine(a, b, touched, rule, lt), truth)
        base = primary_cost if policy != "K1" else dict.fromkeys(primary_cost, 0)
        measured = d.at(threshold)
        yield (policy, radius, rule, lt), d, {
            **measured, "delta_f1_vs_jev": measured["f1"] - baseline["f1"],
            **{f"luna_{k}": v for k, v in secondary_cost.items()},
            **{f"total_{k}": base[k] + secondary_cost[k]
               for k in ("full_input", "full_output", "full_usd", "seconds_per_candidate", "requests")},
            "gated_roots": len(touched), "gated_root_fraction": len(touched) / len(truth),
            "oracle_gate_f1": upper_f1,
            **{f"roc_recall_at_{cap:g}": d.roc_recall(cap) for cap in CAPS},
        }, comp, upper


def study(output):
    result = {"threshold": THRESHOLD, "luna_binary_thresholds": [THRESHOLD, .93], "zones": ZONES,
              "pricing": PRICES, "luna_verifier_prompt_sha256": PROMPT_HASH, "groups": {}, "sources": {}}
    pairs_tsv, config_tsv, summaries_tsv = [], [], []
    cost_cache = {}
    for sample, family, fingerprint, pairs in cohorts():
        group = f"{sample}/{family}"
        runs = {run.name: run for pair in pairs for run in pair}
        for name, run in runs.items():
            if name not in cost_cache:
                cost_cache[name] = costs(run)
                dist = Distribution(name, run.points["roots"], len(run.points["roots"]))
                result["sources"][name] = {"payload_sha256": run.fingerprint, "usage_mode": cost_cache[name][0],
                                           "ranking_calibration": dist.ranking, "bins": dist.bins,
                                           "fraction_scores_at_most_.05_or_at_least_.95": sum(
                                               p <= .05 or p >= .95 for p, _ in run.points["roots"].values()
                                           ) / len(run.points["roots"])}
        stats = defaultdict(list)
        group_data = result["groups"][group] = {"fingerprint": fingerprint, "independent_jev_runs": len({j.name for j, _ in pairs}),
                                               "independent_luna_runs": len({l.name for _, l in pairs}),
                                               "pairings": [], "policies": []}
        for j, l in pairs:
            ids = {"group": group, "jev": j.name, "luna": l.name}
            pair_rows = pair_study(j, l, cost_cache[j.name][1], cost_cache[l.name][1])
            for i, (key, dist, row, comp, upper) in enumerate(pair_rows):
                if i == 0:
                    pair_summary = {**ids, **comp["pairs"][0],
                                    **{f"oracle_{k}": upper[k] for k in ("tp", "fp", "fn", "f1", "fpr", "recall")}}
                    pairs_tsv.append(pair_summary)
                    group_data["pairings"].append({**pair_summary, "details": comp["details"]})
                stats[key].append((dist, row))
                config_tsv.append({**ids, **dict(zip(("policy", "radius", "rule", "luna_threshold"), key)), **row})
        for key, points in stats.items():
            dists, rows = map(list, zip(*points, strict=True))
            names = ("tp", "fp", "fn", "f1", "fpr", "recall", "luna_requests", "luna_request_fraction",
                     "luna_full_input", "luna_full_output", "luna_full_usd", "luna_subset_usd",
                     "luna_seconds_per_candidate", "total_full_usd", "total_seconds_per_candidate",
                     "gated_root_fraction", "oracle_gate_f1", "delta_f1_vs_jev",
                     *(f"roc_recall_at_{cap:g}" for cap in CAPS))
            summarized = {name: moments([r[name] for r in rows]) for name in names}
            grid = sorted({1.000001, *(p for d in dists for p, _ in d.points.values())})
            table = table_for(dists, grid)
            constrained = {str(cap): macro(choose(table, "recall", cap)) for cap in CAPS}
            settings = dict(zip(("policy", "radius", "rule", "luna_threshold"), key))
            change = {"f1_increases": sum(r["delta_f1_vs_jev"] > 0 for r in rows),
                      "f1_decreases": sum(r["delta_f1_vs_jev"] < 0 for r in rows)}
            group_data["policies"].append({**settings, "observed": summarized, **change,
                                          "common_threshold_at_fpr_cap": constrained})
            summaries_tsv.append({"group": group, **settings, **{k: v["mean"] for k, v in summarized.items()},
                                  "f1_min": summarized["f1"]["min"], "f1_max": summarized["f1"]["max"],
                                  "worst_fpr": summarized["fpr"]["max"], **change,
                                  **{f"hard_cap_recall_{cap:g}": constrained[str(cap)]["recall"]["mean"] for cap in CAPS}})
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "comparison.json", result)
    for name, rows in (("overlap", pairs_tsv), ("by-pair", config_tsv), ("summary", summaries_tsv)):
        write_tsv(output / (name + ".tsv"), tuple(rows[0]), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    study(parser.parse_args().output_dir)
