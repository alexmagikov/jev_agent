"""Offline forecast, scoring, and aggregation for the parallel final study."""
import json
from collections import Counter, defaultdict
from itertools import combinations, groupby
from pathlib import Path
from random import Random
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import httpx2

from archive.scripts.history.analyze_live_e2e_dev import field_truth
from archive.experiments.final_study_transport import receipts
from archive.experiments.run_final_verifier import FILES, clean_report, contrast_report, load_job_inputs
from archive.scripts.history.run_research import ROOT
from src.research.journal import load_jsonl, read_json, write_json
from src.research.scoring import build_reports, controlled_report, merge_review_catalogue, natural_detection, path_scores
from src.run_artifacts import input_fingerprint, write_text_atomic
from src.schemas.document_schemas import field_root

E2E = ROOT / "experiments/jev-live-e2e-dev-20261205-r1/comparison.json"
FV = ROOT / "experiments/jev-live-verifier-20261205-r1/comparison.json"
A = ROOT / "experiments/jev-decision-architectures-20261205-r1/summary.json"
FREEZE = ROOT / "experiments/v3-prompt-language-20261204-retry/ru.runs/20261204T124429.963037Z-72be216f/run.json"
SIZE = {"natural": 150, "controlled": 80, "clean": 5}


def estimate(design, config, args, *, sizes=None, natural_yield=46 / 50):
    sizes = SIZE if sizes is None else sizes
    e2e, fv, arch = read_json(E2E)["methods"], read_json(FV)["slices"], read_json(A)["1"]
    freeze = read_json(FREEZE)["usage"]["llm"]
    result = []

    def add(sample, mode, method, phase, backend, count, stress, observed, fallback_n=None):
        latency = observed.get("latency_seconds", {})
        n = fallback_n or latency["n"]
        seconds = observed.get("http_seconds_sum", latency.get("sum"))
        model = config["llm" if backend == "luna" else "decision"]
        i, o = (observed[k] / n for k in ("input_tokens", "output_tokens"))
        price = (i * model["input_price_per_million"] + o * model["output_price_per_million"]) / 1e6
        result.append({"slice": sample, "mode": mode, "method": method, "phase": phase, "provider": backend,
                       "expected_calls": count, "max_logical_calls": stress, "expected_usd": price * count,
                       "all_repairs_stress_usd": price * stress, "expected_seconds": seconds * count / n,
                       "mean_input": i, "mean_output": o, "mean_http_seconds": seconds / n})

    if "natural" in design["slices"]:
        n = sizes["natural"]
        add("natural", "freeze", "P0", "classification_and_initial_extraction", "luna", freeze["requests"] * n / 50,
            4 * n, {**freeze, "http_seconds_sum": freeze["elapsed_seconds"]}, freeze["responses"])
    a1_extra = p5_extra = 0.
    job_count = sizes.get("natural", 0) if "natural" in design["slices"] else 0
    for sample in design["slices"]:
        anchor = "natural" if sample == "natural" else "controlled"
        n = sizes[sample]
        docs = n * natural_yield if sample == "natural" else n
        job_count += n * (2 * len(design["methods"]) + len(design["architectures"]))
        for method in design["methods"]:
            if method == "P0":
                continue
            first_phase = {"P1": "self_refinement", "P2": "independent_extraction"}.get(method, "verification")
            phases = e2e[method]["phases"]
            backend = "jev" if method == "P5" else "luna"
            first_usage = fv[anchor]["methods"][method]["aggregate"] if method in ("P4", "P5") else phases[first_phase]
            add(sample, "end-to-end", method, first_phase, backend, docs, n, first_usage)
            if method in ("P2", "P3", "P4", "P5"):
                repair_phase = "disagreement_resolution" if method == "P2" else "targeted_repair"
                repair = phases[repair_phase]
                # Controlled: keep the valid half at the natural rate, assume all injected errors can trigger repair.
                freq = repair["latency_seconds"]["n"] / 46
                if sample == "controlled":
                    freq = (1 + freq) / 2
                repairs = docs * freq
                add(sample, "end-to-end", method, repair_phase, "luna", repairs, n, repair)
                if method != "P2":
                    add(sample, "end-to-end", method, "recheck", backend, repairs, n, first_usage)
            if method == "P5" or design["luna_first_verdict"] == "independent":
                add(sample, "first-verdict", method, first_phase, backend, docs, n, first_usage)
                if method == "P5":
                    p5_extra += result[-1]["expected_usd"]
        for method in design["architectures"]:
            usage = arch[anchor][method]["usage"]
            add(sample, "architectures", method, "verification", "jev", docs, n, usage, usage["requests"])
            if method == "A1":
                a1_extra += result[-1]["expected_usd"]
    total = sum(r["expected_usd"] for r in result)
    stress = sum(r["all_repairs_stress_usd"] for r in result)
    counts = {name: {k: sum(r[k] for r in result if r["provider"] == name)
                     for k in ("expected_calls", "max_logical_calls", "expected_usd", "expected_seconds")}
              for name in ("luna", "jev")}
    seconds = sum(r["expected_seconds"] for r in result)
    durations = {str(c): max(seconds / c, counts["luna"]["expected_seconds"] / args.luna_concurrency,
                            counts["jev"]["expected_seconds"] / args.jev_concurrency,
                            counts["luna"]["expected_calls"] * config["llm"]["min_request_interval_seconds"])
                 for c in sorted({1, 4, 8, 16, args.concurrency})}
    return {"per_round": {"jobs": job_count, "expected_usd": total, "all_repairs_stress_usd": stress,
                          "retry_call_ceiling": 2 * sum(r["max_logical_calls"] for r in result),
                          "by_provider": counts, "by_stage": result,
                          "additional_A1_vs_v3_usd": a1_extra,
                          "additional_independent_P5_vs_using_e2e_usd": p5_extra,
                          "idealized_seconds_by_concurrency": durations},
            "rounds_2_and_3_each": {"expected_usd": total, "all_repairs_stress_usd": stress},
            "three_rounds": {"expected_usd": 3 * total, "all_repairs_stress_usd": 3 * stress},
            "assumptions": ["Dev tokens and HTTP durations scaled to test counts; no test model outputs used.",
                            "Natural draft share 46/50. Controlled wrong variants all eligible for repair in expected scenario.",
                            "Stress budgets every applicable repair at historical mean tokens; it is not a monetary ceiling.",
                            "Timing is idealized service work, ignoring tails, transport retries and barriers.",
                            "Configured local prices, registered reference prices if unset."],
            "requested_concurrency": {"global": args.concurrency, "luna": args.luna_concurrency, "jev": args.jev_concurrency},
            "sources": [input_fingerprint(p) for p in (E2E, FV, A, FREEZE)]}


def group_delta(left, right, contrasts, draws=10000):
    lookup = {cid: group for group, pair in contrasts.items() for cid in pair.values()}
    grouped = defaultdict(list)
    for cid in sorted(set(left) & set(right)):
        if left[cid] is not None and right[cid] is not None:
            grouped[lookup.get(cid, cid)].append(right[cid] - left[cid])
    blocks = [(sum(vals), len(vals)) for vals in grouped.values()]
    if not blocks:
        return None
    rng = Random(31)
    samples = sorted(s / n for s, n in
                     (tuple(map(sum, zip(*rng.choices(blocks, k=len(blocks))))) for _ in range(draws)))
    return {"clusters": len(blocks), "paired_dialogues": sum(n for _, n in blocks),
            "delta": sum(s for s, _ in blocks) / sum(n for _, n in blocks),
            "interval_95": [samples[int((draws-1)*.025)], samples[int((draws-1)*.975)]]}


def score_agreement(directory, sample, first, e2e, labels, reviews):
    a, b = ({(r["case_id"], r["variant"]): r for r in rows if r["method"] == "P5" and r["verdicts"]}
            for rows in (first, e2e))
    comparable = []
    differences = []
    for key in sorted(a.keys() & b.keys()):
        x, y = a[key], b[key]
        payloads = [next((r for r in receipts(directory / "traces" / sample / mode / row["key"])
                          if r["backend"] == "jev" and r["response"] and r["response"]["status_code"] == 200), None)
                    for mode, row in (("first-verdict", x), ("end-to-end", y))]
        if any(r is None for r in payloads):
            continue
        p, q = payloads
        if (x["initial"] != y["initial"] or x["seed_proposal"] != y["seed_proposal"]
                or (p["body_sha256"], p["url"]) != (q["body_sha256"], q["url"])
                or json.loads(p["response"]["body"])["model"] != json.loads(q["response"]["body"])["model"]):
            continue
        comparable.append((x, y))
        for field in labels[key[0]]["fields"]:
            u, v = (path_scores(r["verdicts"][0]["scores"], field, include_descendants=True) for r in (x, y))
            if u is not None and v is not None:
                differences.append((u, v))
    def diagnostics(rows):
        if sample == "controlled":
            return controlled_report(rows, labels, .8, True, sweep=False)["roots"]
        return natural_detection(rows, labels, reviews, .8, True, sweep=False)["semantic_reviewed"]
    left, right = (diagnostics([r[i] for r in comparable]) for i in (0, 1))
    crosses = sum((x >= .8) != (y >= .8) for x, y in differences)
    return {"compatible_candidates": len(comparable), "overlap_candidates": len(a.keys() & b.keys()),
            "roots": len(differences), "threshold_crossings": crosses,
            "binary_agreement": 1 - crosses / len(differences) if differences else None,
            "changed_scores": sum(x != y for x, y in differences),
            "mean_absolute_change": mean(abs(x-y) for x, y in differences) if differences else None,
            "first_verdict": left, "end_to_end_first": right,
            "delta_e2e_minus_independent": {k: right[k] - left[k] for k in ("tp", "fp", "fn")}}


def pr_auc(points):
    """Trapezoidal area between attainable PR points, with tied scores grouped."""
    data = sorted(points, reverse=True)
    positives = sum(y for _, y in data)
    if not positives:
        return None
    tp = total = 0
    previous_recall, previous_precision, area = 0., 1., 0.
    for _, tied in groupby(data, key=lambda x: x[0]):
        group = list(tied)
        total += len(group)
        tp += sum(y for _, y in group)
        recall, precision = tp / positives, tp / total
        area += (recall - previous_recall) * (precision + previous_precision) / 2
        previous_recall, previous_precision = recall, precision
    return area


def add_pr_auc(sample, metrics, rows, labels):
    if sample != "controlled":
        metrics["semantic_reviewed"]["pr_auc_trapezoid"] = pr_auc(
            (r["score"], r["semantic_error"]) for r in metrics["scores"] if r["semantic_error"] is not None)
        return
    roots, targets = [], []
    for row in rows:
        if not row["verdicts"]:
            continue
        scores = row["verdicts"][0]["scores"]
        target = row["target"]
        root = field_root(target)
        wrong = row["variant"] == "wrong"
        p = path_scores(scores, target, include_descendants=target == root)
        if p is not None:
            targets.append((p, wrong))
        for field in labels[row["case_id"]]["fields"]:
            p = path_scores(scores, field, include_descendants=True)
            if p is not None:
                roots.append((p, wrong and field == root))
    for level, points in (("roots", roots), ("targets", targets)):
        metrics[level]["pr_auc_trapezoid"] = pr_auc(points)


def sum_phase_usage(directory, study):
    from archive.experiments.final_study_transport import receipt_cost
    from decimal import Decimal
    prices = {name: tuple(Decimal(str(study[key][p])) for p in ("input_price_per_million", "output_price_per_million"))
              for name, key in (("luna", "llm"), ("jev", "decision"))}
    result = defaultdict(Counter)
    models = defaultdict(set)
    providers = defaultdict(set)
    for r in receipts(directory):
        c = result[r["backend"], r["phase"]]
        c["attempts"] += 1
        val = receipt_cost(r, prices)
        if val is None:
            c["unknown_upper_estimate_usd"] += float(r["reserve_usd"])
        else:
            c["usage_priced_usd"] += float(val)
        reply = r["response"]
        if reply and reply["status_code"] == 200:
            c["successful_http"] += 1
            try:
                blob = json.loads(reply["body"])
                if not isinstance(blob, dict):
                    continue
            except (KeyError, ValueError):
                continue
            if blob.get("model"):
                models[r["backend"], r["phase"]].add(blob["model"])
            if isinstance(blob.get("provider"), str):
                providers[r["backend"], r["phase"]].add(blob["provider"])
            usage = blob.get("usage") or {}
            if isinstance(usage, dict):
                for key, alias in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
                    value = usage.get(key, usage.get(alias))
                    if type(value) is int and value >= 0:
                        c[key] += value
    return {f"{backend}/{phase}": {**totals, "response_models": sorted(models[backend, phase]),
                                   "response_providers": sorted(providers[backend, phase])}
            for (backend, phase), totals in result.items()}


def controlled_denominators(metrics, registered, labels, *, detection_only):
    """Keep availability separate from binary outcomes and repair quality."""
    roots = metrics["roots"]
    targets = metrics["targets"]
    planned = Counter(r["mechanism"] for r in registered if r["variant"] == "wrong")
    metrics["target_coverage"] = {"scored": sum(targets[k] for k in ("tp", "fp", "fn", "tn")),
                                  "planned": len(registered)}
    metrics["root_coverage"] = {"scored": sum(roots[k] for k in ("tp", "fp", "fn", "tn")),
                                "planned": sum(len(labels[r["case_id"]]["fields"]) for r in registered)}
    for mechanism, n in planned.items():
        group = metrics["mechanisms"].setdefault(mechanism, {"pairs": 0, "successes": 0, "details": []})
        group["planned_pairs"] = n
        group["success_rate_all_planned"] = group["successes"] / n
        if detection_only:
            for detail in group["details"]:
                detail.pop("final_pair_correct", None)
    if detection_only:
        metrics.pop("final_pair_correct_all_planned", None)


def verify_matrix(rows, methods, identities):
    expected = {(m, cid, variant) for m in methods for cid, variant in identities}
    observed = [(r["method"], r["case_id"], r["variant"]) for r in rows]
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError("Incomplete or inconsistent checkpoint matrix")


def score_round(root, study, review_path, *, dev_labels=None):
    from archive.experiments.run_final_study import contrasts
    execution = read_json(root / "execution.json")
    if execution["status"] != "complete" or read_json(root / "config.json")["study"] != study:
        raise ValueError("Only a completed, compatible round can be scored")
    reviews = merge_review_catalogue(load_jsonl(review_path) if review_path else [])
    sets = {}
    is_smoke = dev_labels is not None
    labels_input = dev_labels if is_smoke else load_jsonl(FILES["labels"])
    all_labels = {row["case_id"]: row for row in labels_input}
    result = {"round": read_json(root / "config.json")["round"], "study": study,
              "reviews": input_fingerprint(review_path) if review_path else None,
              "execution": execution, "budget": read_json(root / "usage.json"), "slices": sets,
              "split": "dev-smoke" if is_smoke else "test"}
    complete_usage = sum_phase_usage(root / "traces", study)
    declared = {backend: study[key]["model"] for backend, key in (("luna", "llm"), ("jev", "decision"))}
    result["observed_response_models"] = {
        backend: sorted({model for phase, info in complete_usage.items() if phase.startswith(backend + "/")
                         for model in info["response_models"]}) for backend in declared}
    for backend, aliases in result["observed_response_models"].items():
        if any(m != declared[backend] and not m.startswith(declared[backend] + "-") for m in aliases):
            raise ValueError(f"{backend}: provider returned an unexpected model")
    shared = sum_phase_usage(root / "traces/natural/freeze", study)
    result["shared_initial_extraction"] = shared
    pending = {}
    membership = {}
    for sample in study["slices"]:
        by_mode = sets[sample] = {}
        def rows(mode):
            output = [read_json(p) for p in sorted((root / "checkpoints" / sample / mode).glob("*.json"))]
            if any((r["round"], r["sample"], r["mode"]) != (result["round"], sample, mode) for r in output):
                raise ValueError("Checkpoint belongs to another round, slice or mode")
            return output
        e2e, first, derived = rows("end-to-end"), rows("first-verdict"), rows("first-verdict-derived")
        cfg = {"split": "dev-smoke" if is_smoke else "test", "sample": sample, "threshold": .8, "repeats": 1,
               "methods": study["methods"], "llm": study["llm"], "decision": study["decision"]}
        if sample == "natural":
            ids = all_labels.keys()
        else:
            ids = {j.case.case_id for j in load_job_inputs(sample, None)[0]}
        labels = {cid: all_labels[cid] for cid in ids}
        membership[sample] = set(labels)
        families = contrasts() if sample == "natural" and not is_smoke else {}
        cfg["inferential_exclude"] = sorted(pair["b"] for pair in families.values())
        identities = {(cid, v) for cid in labels for v in (
            ("correct", "wrong") if sample == "controlled" else ("natural",))}
        for mode, selected in (("end-to-end", e2e), ("first-verdict", first + derived)):
            verify_matrix(selected, study["methods"], identities)
            # Legacy scorer expects local repeat=1 and r001 prefix in usage.
            log = receipts(root / "traces" / sample / mode)
            log = [{**r, "trial": "r001-" + r["trial"].split("-", 1)[1]} for r in log]
            block = build_reports(selected, list(labels.values()), log, cfg, reviews)
            if is_smoke:
                # This sample checks execution paths and availability only.
                block.pop("paired_document_accuracy", None)
                block.pop("primary_mcnemar_repeat_1", None)
            if sample == "controlled":
                for method, runs in block["runs"].items():
                    controlled_denominators(runs["1"]["detection"],
                                            [r for r in selected if r["method"] == method], labels,
                                            detection_only=mode == "first-verdict")
            for method in set(cfg["methods"]) & {"P4", "P5"}:
                add_pr_auc(sample, block["runs"][method]["1"]["detection"],
                           [r for r in selected if r["method"] == method], labels)
            block["observed_usage"] = sum_phase_usage(root / "traces" / sample / mode, study)
            block["contrasts"] = contrast_report(block, families)
            block["verdict_sources"] = {m: ("end-to-end-replay" if any(r["method"] == m for r in derived)
                                           and mode == "first-verdict" else "independent" if m != "P0" else "local")
                                         for m in cfg["methods"]}
            block["queue_seconds"] = {m: mean(r["queue_seconds"] for r in selected if r["method"] == m)
                                      for m in cfg["methods"]}
            block["provider_wait_seconds"] = {m: mean(r["provider_wait_seconds"] for r in selected if r["method"] == m)
                                              for m in cfg["methods"]}
            if sample == "clean":
                block["clean_controls"] = clean_report(selected, cfg, SIZE[sample])
            if mode == "end-to-end":
                block["field_errors"] = field_errors(selected, labels, reviews, pending)
                if sample == "natural" and not is_smoke:
                    flags = {m: reports["1"]["quality"]["all"]["correctness"]["semantic"]
                             for m, reports in block["runs"].items()}
                    comparisons = [("P0", m) for m in cfg["methods"] if m != "P0"] + [("P3", "P4"), ("P4", "P5")]
                    block["clustered_semantic_differences"] = {
                        f"{a}:{b}": group_delta(flags[a], flags[b], families) for a, b in comparisons
                        if a in flags and b in flags}
                block["estimated_full_pipeline_usd"] = {
                    m: None if (cost := v["1"]["usage"]["usd_from_reported_usage"]) is None else
                    cost + (sum(x.get("usage_priced_usd", 0) for x in shared.values()) if sample == "natural" else 0)
                    for m, v in block["runs"].items()}
            by_mode[mode] = block
        for name, selected in (("independent_or_derived", first + derived), ("within_end_to_end", e2e)):
            methods = [m for m in ("P4", "P5") if m in cfg["methods"]]
            by_mode.setdefault("secondary_first_verdict", {})[name] = {
                m: (controlled_report(rows_m, labels, .78, True, sweep=False) if sample == "controlled" else
                    natural_detection(rows_m, labels, reviews, .78, True, sweep=False))
                for m in methods if (rows_m := [r for r in selected if r["method"] == m])}
            if sample == "controlled":
                for m, detection in by_mode["secondary_first_verdict"][name].items():
                    controlled_denominators(detection, [r for r in selected if r["method"] == m], labels,
                                            detection_only=True)
        if "P5" in cfg["methods"]:
            by_mode["jev_stability"] = score_agreement(root, sample, first, e2e, labels, reviews)
        if {"P4", "P5"} <= set(cfg["methods"]):
            valid = {m: {(r["case_id"], r["variant"]) for r in e2e if r["method"] == m and r["verdicts"]}
                     for m in ("P4", "P5")}
            common = valid["P4"] & valid["P5"]
            comparison = by_mode["end_to_end_first_verdict_matched_P4_P5"] = {
                "paired_candidates": len(common), "valid_candidates": {m: len(ids) for m, ids in valid.items()},
            }
            for m in valid:
                selected = [r for r in e2e if r["method"] == m and (r["case_id"], r["variant"]) in common]
                comparison[m] = (controlled_report(selected, labels, .8, True, sweep=False) if sample == "controlled"
                                 else natural_detection(selected, labels, reviews, .8, True, sweep=False))
                add_pr_auc(sample, comparison[m], selected, labels)
                if sample == "controlled":
                    controlled_denominators(comparison[m], [r for r in e2e if r["method"] == m], labels,
                                            detection_only=True)
        arch = rows("architectures")
        if study["architectures"]:
            verify_matrix(arch, study["architectures"], identities)
            valid = {m: {(r["case_id"], r["variant"]) for r in arch if r["method"] == m and r["verdicts"]}
                     for m in study["architectures"]}
            common = set.intersection(*valid.values())
            by_mode["architectures"] = {}
            for m, ids in valid.items():
                selected = [r for r in arch if r["method"] == m and (r["case_id"], r["variant"]) in common]
                score = controlled_report(selected, labels, .8, True, sweep=False) if sample == "controlled" else (
                    natural_detection(selected, labels, reviews, .8, True, sweep=False))
                add_pr_auc(sample, score, selected, labels)
                if sample == "controlled":
                    controlled_denominators(score, [r for r in arch if r["method"] == m], labels,
                                            detection_only=True)
                by_mode["architectures"][m] = {"planned": len(identities), "valid": len(ids), "paired": len(common),
                                               "detection": score, "observed_usage": {
                                                   r["key"]: sum_phase_usage(root / "traces" / sample /
                                                                             "architectures" / r["key"], study)
                                                   for r in arch if r["method"] == m},
                                               "queue_seconds_mean": mean(r["queue_seconds"] for r in arch if r["method"] == m),
                                               "seconds_mean": mean(r["elapsed_seconds"] for r in arch if r["method"] == m)}
                if sample == "clean":
                    by_mode["architectures"][m]["clean_without_flags"] = sum(
                        max(r["verdicts"][0]["scores"].values(), default=0) < .8 for r in selected)
    if "natural" in sets:
        sets["natural"]["first-verdict"].pop("primary_mcnemar_repeat_1", None)
        if result["round"] != 1:
            sets["natural"]["end-to-end"].pop("primary_mcnemar_repeat_1", None)
    result["pending_semantic_reviews"] = len(pending)
    result["overlap_dialogue_counts"] = {
        f"{a}/{b}": len(membership[a] & membership[b]) for a, b in combinations(membership, 2)}
    write_text_atomic("".join(json.dumps(pending[k], ensure_ascii=False) + "\n" for k in sorted(pending)),
                      root / "pending-reviews.jsonl")
    write_json(root / "report.json", result)
    lines = [f"# Раунд {result['round']}", "",
             "| Срез | Вариант | Метод | Семантика документов | Семантика полей | Coverage |",
             "|---|---|---|---:|---:|---:|"]
    for sample, modes in sets.items():
        for m, entry in modes["end-to-end"]["runs"].items():
            for variant, q in entry["1"]["quality"].items():
                s = q["metrics"]["semantic"]
                lines.append(f"| {sample} | {variant} | {m} | {s['document_accuracy']} | {s['field_accuracy']} | "
                             f"{q['acceptance']['semantic']['coverage']} |")
    lines += ["", "Неоднозначные смысловые расхождения требуют независимой разметки перед итоговым выводом.",
              "", "Диагностика, статистика, расход и задержка сохранены в report.json."]
    write_text_atomic("\n".join(lines) + "\n", root / "report.md")
    return 0


def field_errors(rows, labels, reviews, pending):
    results = {}
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], row["variant"]].append(row)
    for (method, variant), selected in groups.items():
        stages = []
        for attr in ("initial", "prediction"):
            outputs = {r["case_id"]: r[attr] for r in selected if r[attr] is not None}
            truth, unknown = field_truth(labels, outputs, reviews)
            for item in unknown:
                pending[json.dumps(item, sort_keys=True, ensure_ascii=False)] = item
            stages.append((truth, outputs))
        (a, before), (b, after) = stages
        results[f"{method}/{variant}"] = [
            {"case_id": cid, "field": name, "initial_correct": a[cid, name], "final_correct": b[cid, name],
             "initial_value": before.get(cid, {}).get("fields", {}).get(name),
             "final_value": after.get(cid, {}).get("fields", {}).get(name)}
            for cid, name in a if (cid in before or cid in after)
            and (a[cid, name] is not True or b[cid, name] is not True)]
    return results


def aggregate(output):
    study = read_json(output / "protocol.json")
    reports = []
    for execution in sorted(output.glob("round_*/execution.json")):
        if read_json(execution)["status"] != "complete":
            continue
        path = execution.with_name("report.json")
        if not path.is_file():
            raise ValueError(f"{execution.parent.name}: completed round still needs offline scoring")
        report = read_json(path)
        if report["study"] != study or read_json(path.parent / "execution.json")["status"] != "complete":
            raise ValueError("Incompatible round")
        reports.append(report)
    if not reports or [r["round"] for r in reports] != list(range(1, len(reports)+1)):
        raise ValueError("Missing or repeated round numbers")
    reviews = {json.dumps(r["reviews"], sort_keys=True) for r in reports}
    if len(reviews) != 1:
        raise ValueError("Score all rounds with the same independent review catalogue before aggregation")
    for backend in ("luna", "jev"):
        observed = {tuple(r["observed_response_models"][backend]) for r in reports
                    if r["observed_response_models"][backend]}
        if len(observed) > 1:
            raise ValueError(f"{backend}: observed model revisions differ between rounds")
    from archive.experiments.run_final_study import contrasts
    summaries, pairs, errors = {}, {}, {}
    for sample in study["slices"]:
        method_quality = defaultdict(list)
        for report in reports:
            block = report["slices"][sample]["end-to-end"]["runs"]
            for method, result in block.items():
                for variant, quality in result["1"]["quality"].items():
                    method_quality[method, variant].append(quality)
        for (method, variant), values in method_quality.items():
            for metric in ("document_accuracy", "field_accuracy"):
                series = [q["metrics"]["semantic"][metric] for q in values]
                defined = [x for x in series if x is not None]
                summaries[f"{sample}/{variant}/{method}/{metric}"] = {
                    "by_round": series, "mean": mean(defined) if defined else None,
                    "sample_sd": stdev(defined) if len(defined) > 1 else None}
        families = contrasts() if sample == "natural" else {}
        for (method, variant), values in method_quality.items():
            if method == "P0":
                continue
            for comparator in ("P0", "P3", "P4"):
                if comparator == method or (comparator != "P0" and (comparator, method) not in (
                        ("P3", "P4"), ("P4", "P5"))):
                    continue
                other = method_quality.get((comparator, variant))
                if not other:
                    continue
                a, b = {}, {}
                # Each dialogue contributes its average paired difference across rounds.
                for cid in values[0]["correctness"]["semantic"]:
                    pair = [(q["correctness"]["semantic"][cid], x["correctness"]["semantic"][cid])
                            for q, x in zip(other, values, strict=True)]
                    complete = [(u, v) for u, v in pair if u is not None and v is not None]
                    if complete:
                        a[cid] = mean(u for u, _ in complete)
                        b[cid] = mean(v for _, v in complete)
                pairs[f"{sample}/{variant}/{comparator}:{method}"] = group_delta(a, b, families)
        if ("P0", "all") in method_quality:
            by_round = [{cid for cid, v in q["correctness"]["semantic"].items() if v is False}
                        for q in method_quality["P0", "all"]]
            errors[sample] = {"by_round": [sorted(x) for x in by_round], "common": sorted(set.intersection(*by_round))}
    target = output / "aggregate"
    target.mkdir(exist_ok=True)
    closure = output / "closure.json"
    write_json(target / "report.json", {"rounds": [r["round"] for r in reports], "summary": summaries,
                                       "paired": pairs, "baseline_errors": errors,
                                       "closure": read_json(closure) if closure.exists() else None})
    lines = ["# Сводка завершённых раундов", "", "| Метрика | По раундам | Среднее | Выборочное SD |",
             "|---|---|---:|---:|"]
    lines += [f"| {key} | {v['by_round']} | {v['mean']} | {v['sample_sd']} |" for key, v in summaries.items()]
    write_text_atomic("\n".join(lines) + "\n", target / "report.md")
    return 0


async def smoke_test():
    from archive.experiments.run_final_study import execute_round, model_settings
    # Reject every mock-request after journaling. No socket or external model is involved.
    def reject(request):
        return httpx2.Response(400, json={"error": {"message": "offline smoke"}})
    jobs = load_job_inputs("freeze", None)[0][:2]
    design = {"methods": ["P0"], "architectures": [], "luna_first_verdict": "reuse"}
    args = SimpleNamespace(round=1, concurrency=2, luna_concurrency=1, jev_concurrency=1, budget_usd=1.)
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        delegates = {m: httpx2.MockTransport(reject) for m in ("luna", "jev")}
        assert await execute_round(root, args, model_settings(), design, {"natural": jobs}, delegates) == "complete"
        assert len(receipts(root / "traces")) == 2
        assert len(list((root / "checkpoints").rglob("*.json"))) == 6
    print("Mock smoke: freeze, journal, failure propagation and paired checkpoint matrix OK")
    return 0
