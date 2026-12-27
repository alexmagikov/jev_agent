"""Offline v3.1 evaluation. Trial outputs and independent references meet only here."""
import json
from collections import Counter, defaultdict
from math import ceil, comb
from random import Random
from statistics import mean, median, stdev

from src.evaluation.audit import ranking_metrics
from src.evaluation.metrics import calculate_metrics, exact_document, target_path_matches
from src.research.methods import PROBABILISTIC
from src.evaluation.semantic import _metrics, compare_field, score_fields, snapshot


def ratio(a, b):
    return a / b if b else None


def matching_reviews(labels, predictions, catalogue):
    """Reuse an independent review only for identical status/value snapshots."""
    applicable = []
    for r in catalogue:
        cid, name = r["case_id"], r["field"]
        expected = labels.get(cid, {}).get("fields", {}).get(name)
        predicted = predictions.get(cid, {}).get("fields", {}).get(name)
        if expected is not None and predicted is not None and (snapshot(expected), snapshot(predicted)) == (
                snapshot(r["expected"]), snapshot(r["predicted"])):
            applicable.append(r)
    return applicable


def merge_review_catalogue(*catalogues):
    unique = {}
    for catalogue in catalogues:
        for r in catalogue:
            if type(r["equivalent"]) is not bool or not r["reason"].strip():
                raise ValueError("An independent review needs a verdict and a reason")
            key = (r["case_id"], r["field"],
                   *(json.dumps(snapshot(r[k]), ensure_ascii=False, sort_keys=True) for k in ("expected", "predicted")))
            if key in unique and r["equivalent"] != unique[key]["equivalent"]:
                raise ValueError(f"Conflicting independent reviews for {key[:2]}")
            unique[key] = r
    return list(unique.values())


def calibration(points):
    """Micro over adjudicated root fields; bins [0,.1), …, [.9,1]."""
    bins = [[] for _ in range(10)]
    for p, actual in points:
        bins[min(int(p * 10), 9)].append((p, actual))
    details = []
    for index, values in enumerate(bins):
        if values:
            confidence, frequency = map(mean, zip(*values))
            details.append({"lower": index / 10, "upper": (index + 1) / 10,
                            "count": len(values), "confidence": confidence, "frequency": frequency})
    return {"brier": ratio(sum((p - y) ** 2 for p, y in points), len(points)),
            "ece": ratio(sum(x["count"] * abs(x["confidence"] - x["frequency"]) for x in details), len(points)),
            "n": len(points), "bins": details, "scheme": "10 equal-width bins, last inclusive; micro over scored fields"}


def binary_metrics(points, threshold):
    """Посчитать TP, FP, FN и TN по парам (оценка ошибки, эталонная ошибка)."""
    tp = sum(p >= threshold and error for p, error in points)
    fp = sum(p >= threshold and not error for p, error in points)
    positives = sum(error for _, error in points)
    return _metrics({"tp": tp, "fp": fp, "fn": positives - tp, "tn": len(points) - positives - fp}, len(points))


def probability_metrics(points, threshold, probabilistic, *, sweep=True):
    """Дополнить пороговые метрики оценками ранжирования и dev-подбором порога."""
    result = binary_metrics(points, threshold)
    if probabilistic:
        result.update(ranking_metrics(points), calibration=calibration(points))
        if sweep:
            result["dev_threshold_sweep"] = [
                {"threshold": t / 100, **binary_metrics(points, t / 100)} for t in range(1, 100)]
            result["dev_selected_threshold"] = select_threshold(result["dev_threshold_sweep"])
    return result


def select_threshold(sweep):
    """Max F1, then min FPR, then highest threshold; requires both classes."""
    eligible = [r for r in sweep if r["f1"] is not None and r["fpr"] is not None and r["recall"] is not None]
    selected = max(eligible, key=lambda x: (x["f1"], -x["fpr"], x["threshold"]), default=None)
    return selected["threshold"] if selected else None


def first_scores(row):
    return row["verdicts"][0]["scores"] if row["verdicts"] else {}


def path_scores(scores, root, *, include_descendants):
    matching = [p for key, p in scores.items()
                if key == root or include_descendants and (key.startswith(root + "[") or key.startswith(root + "."))]
    return max(matching, default=None)


def natural_detection(rows, labels, catalogue, threshold, probabilistic, *, sweep=True):
    before = {r["case_id"]: r["initial"] for r in rows if r["initial"] is not None}
    reviews = matching_reviews(labels, before, catalogue)
    examples = []
    for r in rows:
        cid = r["case_id"]
        gold, candidate = labels[cid], r["initial"]
        if not candidate or gold["document_type"] != candidate["document_type"]:
            continue
        scores = first_scores(r)
        for name, gold_field in gold["fields"].items():
            score = path_scores(scores, name, include_descendants=True)
            if score is not None:
                examples.append({"case_id": cid, "document_type": gold["document_type"], "field": name,
                                 "expected": gold_field, "predicted": candidate["fields"].get(name),
                                 "max_error_probability": score})
    evaluated = {(r["case_id"], r["field"]) for r in examples}
    reviews = [r for r in reviews if (r["case_id"], r["field"]) in evaluated]
    overrides = {(r["case_id"], r["field"]): r["equivalent"] for r in reviews}
    result = score_fields(examples, reviews, threshold=threshold)
    result["scored_field_fraction"] = ratio(len(examples), sum(len(x["fields"]) for x in labels.values()))
    result["scores"] = []
    points = {"normalized": [], "semantic_reviewed": []}
    for r in examples:
        _, normalized, semantic = compare_field(r["document_type"], r["field"], r["expected"], r["predicted"])
        semantic = overrides.get((r["case_id"], r["field"]), semantic)
        score = r["max_error_probability"]
        points["normalized"].append((score, not normalized))
        if semantic is not None:
            points["semantic_reviewed"].append((score, not semantic))
        result["scores"].append({"case_id": r["case_id"], "field": r["field"], "score": score,
                                 "normalized_error": not normalized,
                                 "semantic_error": None if semantic is None else not semantic})
    for name, data in points.items():
        if probabilistic:
            ranking = probability_metrics(data, threshold, True, sweep=sweep)
            # Ranking is conditional on adjudicated fields. Keep score_fields'
            # coverage and unreviewed count for the complete scored slice.
            result[name].update({k: ranking[k] for k in (
                "roc_auc", "average_precision", "calibration", "dev_threshold_sweep", "dev_selected_threshold",
            ) if k in ranking})
    if probabilistic and sweep:
        # Acceptance uses the verifier's own scores, including a candidate on a wrong route.
        scores_by_case = {r["case_id"]: max(first_scores(r).values()) for r in rows if first_scores(r)}
        correctness = quality_report(labels, before, catalogue)["correctness"]["semantic"]
        result["selective_curve"] = [
            {"threshold": t / 100, **decisions(
                labels,
                {cid: {"validation": {"status": "passed" if pred["validation"]["status"] == "passed"
                                     and (scores_by_case.get(cid, -1) < t / 100)
                                     and (cid in scores_by_case or pred["document_type"] == "none")
                                     else "needs_review"}} for cid, pred in before.items()},
                correctness)}
            for t in range(1, 100)
        ]
    return result


def decisions(labels, outcomes, correctness):
    """Content stays in quality even if it is withheld; abstention also scored here."""
    accepted = {cid for cid, row in outcomes.items() if (row.get("validation") or {}).get("status") == "passed"}
    expected_review = {cid for cid, row in labels.items() if (row.get("validation") or {}).get("status") == "needs_review"}
    adverse = sum(correctness[cid] is False for cid in accepted)
    unknown = sum(correctness[cid] is None for cid in accepted)
    completed = set(outcomes)
    return {"accepted": len(accepted), "coverage": ratio(len(accepted), len(labels)),
            "selective_risk": ratio(adverse, len(accepted)) if not unknown else None,
            "selective_risk_bounds": [ratio(adverse, len(accepted)), ratio(adverse + unknown, len(accepted))],
            "incorrectly_accepted": adverse if not unknown else None,
            "incorrectly_accepted_bounds": [adverse, adverse + unknown],
            "accepted_despite_expected_review": len(accepted & expected_review),
            "unwarranted_abstentions": len(completed - accepted - expected_review),
            "unwarranted_abstentions_on_correct_content": sum(
                correctness[cid] is True for cid in completed - accepted - expected_review),
            "unwarranted_missing_or_failed": len(labels.keys() - completed - expected_review),
            "missing_or_failed_predictions": len(labels) - len(completed)}


def quality_report(labels, outputs, catalogue):
    reviews = matching_reviews(labels, outputs, catalogue)
    report = calculate_metrics(list(labels.values()), list(outputs.values()), reviews=reviews)
    correctness = {
        "strict": {cid: exact_document(row, outputs.get(cid)) for cid, row in labels.items()},
        "normalized": {cid: exact_document(row, outputs.get(cid), allow_aliases=True) for cid, row in labels.items()},
        "semantic": report.semantic["document_correctness"],
    }
    return {"metrics": report.model_dump(mode="json"), "correctness": correctness,
            "acceptance": {k: decisions(labels, outputs, rows) for k, rows in correctness.items()}}


def transitions(labels, before, after, catalogue):
    counts = {mode: defaultdict(int) for mode in ("strict", "normalized", "semantic")}
    a_overrides = {(r["case_id"], r["field"]): r["equivalent"]
                   for r in matching_reviews(labels, before, catalogue)}
    b_overrides = {(r["case_id"], r["field"]): r["equivalent"]
                   for r in matching_reviews(labels, after, catalogue)}
    for cid, label in labels.items():
        dt = label["document_type"]
        a, b = before.get(cid), after.get(cid)
        for name, expected in label["fields"].items():
            if a is None:
                continue  # No baseline field; included in final quality, no measurable transition.
            a_field = a.get("fields", {}).get(name) if a["document_type"] == dt else None
            b_field = b.get("fields", {}).get(name) if b and b["document_type"] == dt else None
            x, y = list(compare_field(dt, name, expected, a_field)), list(compare_field(dt, name, expected, b_field))
            x[2] = a_overrides.get((cid, name), x[2])
            y[2] = b_overrides.get((cid, name), y[2])
            for mode, old, new in zip(counts, x, y, strict=True):
                outcome = ("unresolved" if None in (old, new) else "missing_final" if b_field is None
                           else "corrected" if not old and new else "spoiled" if old and not new
                           else "unchanged_correct" if old else "unchanged_incorrect")
                counts[mode][outcome] += 1
    return {mode: {name: counts[mode][name] for name in
                   ("corrected", "spoiled", "unchanged_correct", "unchanged_incorrect", "unresolved", "missing_final")}
            for mode in counts}


def controlled_report(rows, labels, threshold, probabilistic, *, sweep=True):
    targets, roots, pairs = [], [], defaultdict(dict)
    clean_scored = clean_no_remarks = 0
    for row in rows:
        root = row["target"].split("[", 1)[0].split(".", 1)[0]
        scores = first_scores(row)
        wrong = row["variant"] == "wrong"
        if not wrong and scores:
            clean_scored += 1
            clean_no_remarks += max(scores.values()) < threshold
        target_score = path_scores(scores, row["target"], include_descendants=root == row["target"])
        output = row["prediction"]
        gold = labels[row["case_id"]]
        final_correct = bool(output and output["document_type"] == gold["document_type"]
                             and target_path_matches(gold["document_type"], row["target"],
                                                     gold["fields"], output["fields"]))
        if target_score is not None:
            targets.append((target_score, wrong))
        for name in labels[row["case_id"]]["fields"]:
            p = path_scores(scores, name, include_descendants=True)
            if p is not None:
                roots.append((p, wrong and name == root))
        pairs[row["case_id"]][row["variant"]] = {"score": target_score, "final_target_correct": final_correct,
                                                "mechanism": row["mechanism"]}
    mechanisms = defaultdict(list)
    for cid, pair in pairs.items():
        clean, wrong = pair.get("correct"), pair.get("wrong")
        if clean and wrong and clean["score"] is not None and wrong["score"] is not None:
            mechanisms[wrong["mechanism"]].append({
                "case_id": cid, "pair_success": clean["score"] < threshold <= wrong["score"],
                "clean_score": clean["score"], "wrong_score": wrong["score"],
                "final_pair_correct": clean["final_target_correct"] and wrong["final_target_correct"],
            })
    details = [row for group in mechanisms.values() for row in group]
    successes = sum(r["pair_success"] for r in details)
    final_successes = sum(set(pair) == {"correct", "wrong"} and
                          all(version["final_target_correct"] for version in pair.values()) for pair in pairs.values())
    return {"targets": probability_metrics(targets, threshold, probabilistic, sweep=sweep),
            "roots": probability_metrics(roots, threshold, probabilistic, sweep=sweep),
            "scored_candidates": len(targets), "complete_pairs": len(details), "planned_pairs": len(labels),
            "clean_document_pass_rate": ratio(clean_no_remarks, clean_scored),
            "scored_clean_documents": clean_scored,
            "pair_success": ratio(successes, len(details)),
            "pair_success_all_planned": ratio(successes, len(labels)),
            "final_pair_correct_all_planned": ratio(final_successes, len(labels)),
            "mechanisms": {m: {"pairs": len(g), "successes": sum(r["pair_success"] for r in g), "details": g}
                           for m, g in mechanisms.items()}}


def paired_statistics(a, b, *, bootstrap=10000, seed=31):
    """a/b: repeat → case_id → correctness. A dialogue is the bootstrap cluster."""
    if bootstrap < 1:
        raise ValueError("Bootstrap must have at least one resample")
    by_repeat = {}
    deltas = defaultdict(list)
    for repeat in sorted(a.keys() & b.keys()):
        x, y = a[repeat], b[repeat]
        pairs = [(cid, x[cid], y[cid]) for cid in sorted(x.keys() & y.keys())
                 if x[cid] is not None and y[cid] is not None]
        gained = sum(not left and right for _, left, right in pairs)
        lost = sum(left and not right for _, left, right in pairs)
        n = gained + lost
        p = min(1., (2 * sum(comb(n, k) for k in range(min(gained, lost) + 1))) / 2**n)
        by_repeat[str(repeat)] = {"paired": len(pairs), "unknown_or_unpaired": len(x.keys() | y.keys()) - len(pairs),
                                  "b_only_correct": gained, "a_only_correct": lost,
                                  "mcnemar_exact_two_sided": p if pairs else None}
        for cid, left, right in pairs:
            deltas[cid].append(int(right) - int(left))
    values = [mean(values) for _, values in sorted(deltas.items())]
    interval = None
    if values:
        rng = Random(seed)
        draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(bootstrap))
        interval = [draws[int((bootstrap - 1) * q)] for q in (.025, .975)]
    return {"cluster_count": len(values), "difference_b_minus_a": mean(values) if values else None,
            "bootstrap_95_percentile": interval, "resamples": bootstrap, "seed": seed, "by_repeat": by_repeat}


def response_usage(request, config):
    response = request["response"]
    phase = request["phase"]
    method = request["trial"].rsplit("-", 1)[1]
    decision = method in ("P5", "HJ") and phase == "verification"
    settings = config["decision"] if decision else config["llm"]
    if response is None or response["status_code"] >= 400:
        return None, None, None
    try:
        usage = json.loads(response["body"])["usage"]
        anthropic = not decision and settings["api_protocol"] == "anthropic"
        is_prompt = not decision and not anthropic
        a, b = (usage["prompt_tokens"], usage["completion_tokens"]) if is_prompt else (
            usage["input_tokens"], usage["output_tokens"])
        cached = sum(usage.get(k, 0) for k in ("cache_creation_input_tokens", "cache_read_input_tokens")) if anthropic else 0
        if not all(type(v) is int and v >= 0 for v in (a, b, cached)):
            return None, None, None
    except (ValueError, KeyError, TypeError):
        return None, None, None
    prices = (settings["input_price_per_million"], settings["output_price_per_million"])
    cost = sum(x*y for x, y in zip((a, b), prices, strict=True)) / 1e6 if None not in prices and not cached else None
    return a + cached, b, cost


def usage_report(requests, config):
    groups = defaultdict(list)
    for request in requests:
        groups[request["phase"]].append(request)
    result = {}
    for phase, entries in groups.items():
        values = [response_usage(r, config) for r in entries]
        successes = sum(r["response"] is not None and r["response"]["status_code"] < 400 for r in entries)
        unanswered = sum(r["response"] is None for r in entries)
        prices = [v[2] for v in values if v[2] is not None]
        result[phase] = {"calls": len(entries), "successful_http": successes, "unanswered": unanswered,
                         "usage_reports": sum(a is not None for a, _, _ in values),
                         "known_input_tokens": sum(a for a, _, _ in values if a is not None),
                         "known_output_tokens": sum(b for _, b, _ in values if b is not None),
                         "usd_from_reported_usage": sum(prices) if successes == len(prices) else None,
                         "cost_is_lower_bound": bool(unanswered),
                         "response_seconds": sum(r["response"]["elapsed_seconds"] for r in entries if r["response"])}
    phases = list(result.values())
    costs = [r["usd_from_reported_usage"] for r in phases]
    return {"calls": len(requests), "known_input_tokens": sum(r["known_input_tokens"] for r in phases),
            "known_output_tokens": sum(r["known_output_tokens"] for r in phases),
            "usd_from_reported_usage": None if None in costs else sum(costs),
            "cost_is_lower_bound": any(r["cost_is_lower_bound"] for r in phases), "by_phase": result}


def select_controlled_threshold(runs, repeats, candidates):
    """Lock a single dev threshold per method across complete controlled repeats."""
    groups = [report["detection"]["targets"].get("dev_threshold_sweep", []) for report in runs.values()
              if report["complete_checkpoints"] and report["detection"]["scored_candidates"] == candidates]
    if len(groups) != repeats or any(not group for group in groups):
        return None
    averaged = [{"threshold": points[0]["threshold"], **{
        k: mean(r[k] for r in points) if all(r[k] is not None for r in points) else None
        for k in ("f1", "fpr", "recall")}} for points in zip(*groups, strict=True)]
    return select_threshold(averaged)


def primary_mcnemar(methods, planned_methods):
    """Holm over the predeclared P0 comparisons in natural repeat 1."""
    competitors = [name for name in planned_methods if name != "P0"]
    if "P0" not in planned_methods or not competitors:
        return {}
    pvalues = {}
    baseline = methods.get("P0", {}).get(1)
    if baseline is None:
        return {name: None for name in competitors}
    for name in competitors:
        other = methods.get(name, {}).get(1)
        if other is None or any(v is None for v in [*baseline.values(), *other.values()]):
            continue
        x = paired_statistics({1: baseline}, {1: other}, bootstrap=1)["by_repeat"]["1"]
        if x["paired"]:
            pvalues[name] = x["mcnemar_exact_two_sided"]
    adjusted = dict.fromkeys(competitors)
    previous = 0.
    for rank, (name, p) in enumerate(sorted(pvalues.items(), key=lambda item: item[1])):
        previous = min(1., max(previous, p * (len(competitors) - rank)))
        adjusted[name] = {"raw_p": p, "holm_p": previous}
    return adjusted


def build_reports(rows, labels, requests, config, catalogue):
    """Объединить результаты испытаний, разметку и расходы по методам и раундам."""
    grouped, by_run, stats = defaultdict(list), defaultdict(list), defaultdict(lambda: defaultdict(dict))
    labels = {row["case_id"]: row for row in labels}
    sweep = config.get("split", "dev") == "dev"
    inferential_exclude = set(config.get("inferential_exclude", ()))
    for r in rows:
        grouped[r["method"], r["repeat"]].append(r)
    for request in requests:
        key = request["trial"]
        by_run[key.rsplit("-", 1)[1], int(key.split("-", 1)[0][1:])].append(request)
    reports = {}
    for method in config["methods"]:
        reports[method] = {}
        for repeat in range(1, config["repeats"] + 1):
            trials = grouped[method, repeat]
            latencies = sorted(r["elapsed_seconds"] for r in trials)
            summary = {"checkpointed_trials": len(trials), "outcomes": dict(Counter(r["status"] for r in trials)),
                       "usage": usage_report(by_run[method, repeat], config),
                       "trial_seconds": {"total": sum(latencies), "mean": mean(latencies) if latencies else None,
                                         "median": median(latencies) if latencies else None,
                                         "p95_nearest_rank": latencies[ceil(.95 * len(latencies)) - 1] if latencies else None}}
            probabilistic = method in PROBABILISTIC
            threshold = config["threshold"]
            if config["sample"] == "controlled":
                summary["detection"] = controlled_report(trials, labels, threshold, probabilistic, sweep=sweep)
                slices = {variant: [r for r in trials if r["variant"] == variant] for variant in ("correct", "wrong")}
                complete = len(trials) == 2 * len(labels)
            else:
                summary["detection"] = natural_detection(trials, labels, catalogue, threshold, probabilistic, sweep=sweep)
                slices = {"all": trials}
                complete = len(trials) == len(labels)
            summary["quality"] = {}
            for variant, selected in slices.items():
                a = {r["case_id"]: r["initial"] for r in selected if r["initial"] is not None}
                b = {r["case_id"]: r["prediction"] for r in selected if r["prediction"] is not None}
                quality = quality_report(labels, b, catalogue)
                summary["quality"][variant] = {**quality, "transitions": transitions(labels, a, b, catalogue)}
                if complete:
                    for mode, correctness in quality["correctness"].items():
                        stats[variant, mode][method][repeat] = {
                            cid: value for cid, value in correctness.items() if cid not in inferential_exclude}
            summary["complete_checkpoints"] = complete
            reports[method][str(repeat)] = summary
    averages = {}
    for method, runs in reports.items():
        measures = defaultdict(list)
        for report in runs.values():
            if not report["complete_checkpoints"]:
                continue
            for variant, quality in report["quality"].items():
                metrics = quality["metrics"]
                for key, value in {
                    "strict_document": metrics["exact_document_accuracy"],
                    "normalized_document": metrics["normalized_document_accuracy"],
                    "semantic_document": metrics["semantic"]["document_accuracy"],
                    "strict_field": metrics["fields"]["field_accuracy"],
                    "normalized_field": metrics["fields"]["normalized_field_accuracy"],
                    "semantic_field": metrics["semantic"]["field_accuracy"],
                }.items():
                    if value is not None:
                        measures[f"{variant}.{key}"].append(value)
            for key, value in {
                "calls": report["usage"]["calls"],
                "reported_cost_usd": report["usage"]["usd_from_reported_usage"],
                "mean_trial_seconds": report["trial_seconds"]["mean"],
            }.items():
                if value is not None:
                    measures[key].append(value)
        averages[method] = {k: {"mean": mean(values), "sample_sd": stdev(values) if len(values) > 1 else None,
                                "defined_runs": len(values)} for k, values in measures.items()}
    pairwise = {".".join((variant, mode)): {
        f"{left}:{right}": paired_statistics(methods[left], methods[right])
        for i, left in enumerate(config["methods"]) for right in config["methods"][i+1:]
        if left in methods and right in methods and methods[left].keys() & methods[right].keys()
    } for (variant, mode), methods in stats.items()}
    locked_thresholds = ({method: select_controlled_threshold(reports[method], config["repeats"], 2 * len(labels))
                          for method in PROBABILISTIC if method in reports}
                         if config["sample"] == "controlled" and config.get("split", "dev") == "dev" else {})
    primary = primary_mcnemar(stats["all", "semantic"], config["methods"]) if config["sample"] == "natural" else {}
    return {"config": config, "runs": reports, "mean_and_sample_sd": averages, "primary_mcnemar_repeat_1": primary,
            "controlled_dev_thresholds": locked_thresholds, "paired_document_accuracy": pairwise}
