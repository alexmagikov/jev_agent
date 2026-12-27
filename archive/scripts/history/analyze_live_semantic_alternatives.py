"""Offline comparison of live B1/B2 and the first archived A0–A3 pass."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from archive.scripts.analysis.analyze_threshold_study import CAPS, Distribution, choose, macro, table_for, thresholds, write_tsv
from archive.scripts.history.run_decision_architectures import ARCHITECTURES, accounting, datasets, planned
from archive.scripts.history.run_live_semantic_alternatives import archive_inputs
from archive.scripts.history.semantic_verification_alternatives import ARCHIVE, METHODS
from src.research.journal import read_json, write_json
from src.research.scoring import controlled_report, first_scores, natural_detection, path_scores
from src.schemas.document_schemas import field_root
from src.verification.scores import error_probability

THRESHOLD = .8
ALL = (*ARCHITECTURES, *METHODS)


def identity(row):
    return row["case_id"], row["variant"]


def points_for(sample, rows, labels, reviews):
    if sample == "natural":
        det = natural_detection(rows, labels, reviews, THRESHOLD, True, sweep=False)
        return {"roots": {(r["case_id"], "natural", r["field"]): (r["score"], r["semantic_error"])
                          for r in det["scores"] if r["semantic_error"] is not None}}
    points = {"roots": {}, "targets": {}}
    for row in rows:
        key, target = identity(row), row["target"]
        root = field_root(target)
        scores = first_scores(row)
        wrong = row["variant"] == "wrong"
        target_score = path_scores(scores, target, include_descendants=target == root)
        if target_score is not None:
            points["targets"][*key, target] = target_score, wrong
        for field in labels[row["case_id"]]["fields"]:
            p = path_scores(scores, field, include_descendants=True)
            if p is not None:
                points["roots"][*key, field] = p, wrong and field == root
    return points


def matching_path(key, path, level):
    return key == path or (level == "roots" or field_root(path) == path) and field_root(key) == path


def b1_diagnostics(rows, point_map, level):
    categories = defaultdict(Counter)
    details = []
    for row in rows:
        answers = row["verdicts"][0]["raw"]["B1"]["answers"]
        scores = first_scores(row)
        for (cid, variant, path), (score, wrong) in point_map.items():
            if identity(row) != (cid, variant):
                continue
            winner = max((candidate for candidate in scores if matching_path(candidate, path, level)), key=scores.get)
            assert scores[winner] == score
            values = answers[winner]["probabilities"]
            label = max(("contradiction", "insufficient_evidence"), key=values.get)
            top = max(values, key=values.get)
            status = ("tp" if wrong else "fp") if score >= THRESHOLD else ("fn" if wrong else "tn")
            categories[status][label if status in ("tp", "fp") else top] += 1
            if wrong or status == "fp":
                details.append({"case": cid, "variant": variant, "path": path, "driver": winner, "score": score,
                                "outcome": status, "top_class": top, "dominant_error_class": label,
                                "probabilities": values, "mechanism": row["mechanism"]})
    return {"counts": categories, "details": details}


def b2_contributions(rows, point_map, level, planned_count):
    channels = {kind: {} for kind in ("soundness", "completeness")}
    overlap = defaultdict(Counter)
    outcomes = []
    for row in rows:
        raw = row["verdicts"][0]["raw"]["B2"]["answers"]
        for key, (full_score, wrong) in point_map.items():
            cid, variant, path = key
            if identity(row) != (cid, variant):
                continue
            partial = {}
            for direction, values in channels.items():
                eligible = [error_probability(answer["noul"]) for k, answer in raw.items()
                            if k.endswith("::" + direction) and matching_path(k.split("::")[0], path, level)]
                partial[direction] = max(eligible)
                values[key] = partial[direction], wrong
            assert max(partial.values()) == full_score
            fired = [kind for kind, score in partial.items() if score >= THRESHOLD]
            name = "both" if len(fired) == 2 else fired[0] if fired else "neither"
            overlap["true_error" if wrong else "correct"][name] += 1
            if wrong or fired:
                outcomes.append({"case": cid, "variant": variant, "path": path, "wrong": wrong,
                                 "flagged_by": name, "mechanism": row["mechanism"], **partial})

    def metrics(p, name):
        dist = Distribution(name, p, planned_count)
        return {**dist.at(THRESHOLD), **dist.ranking}
    return {"channels": {name: metrics(values, name) for name, values in channels.items()},
            "overlap": overlap, "details": outcomes}


def request_usage(source, out, sample, method):
    directory = (ARCHIVE.parent if source == "archive" else out) / "requests"
    rows = [r for p in (directory).glob("*.json")
            if (r := read_json(p))["trial"].startswith("r001-" + sample + "-") and r["trial"].endswith("-" + method)]
    return accounting(rows)


def analyze(output):
    bundles, paths = datasets()
    original, sources = archive_inputs(bundles, paths)
    cfg = read_json(output / "config.json")
    if cfg["archive"] != sources or cfg["threshold"] != original["threshold"] or cfg["threshold"] != THRESHOLD:
        raise ValueError("Archived contexts changed or thresholds differ")
    terminal = read_json(output / "run.json")
    if set(terminal["models"]) - {original["decision"]["model"]}:
        raise ValueError("Live responses came from a different model")
    raw = defaultdict(lambda: defaultdict(list))
    for key, sample, _, (_, dt, _, fields), method in planned(bundles, tuple(bundles), ALL, 1):
        p = (ARCHIVE.parent if method in ARCHITECTURES else output) / "trials" / (key + ".json")
        if not p.is_file():
            continue
        r = read_json(p)
        if r["initial"] != {"document_type": dt, "fields": fields.model_dump(mode="json")}:
            raise ValueError(f"{key}: different candidate")
        raw[sample][method].append(r)
    results, sweep_rows = {}, []
    for sample, (candidates, labels, reviews) in bundles.items():
        valid = {m: {identity(r) for r in raw[sample][m] if r["verdicts"]} for m in ALL}
        common = set.intersection(*valid.values())
        paired = {m: [r for r in raw[sample][m] if identity(r) in common] for m in ALL}
        points = {m: points_for(sample, rows, labels, reviews) for m, rows in paired.items()}
        s = results[sample] = {"planned_candidates": len(candidates), "paired_candidates": len(common),
                               "valid_candidates": dict(zip(ALL, map(len, valid.values()), strict=True)),
                               "methods": {}, "B1_diagnostics": {}, "B2_contributions": {}}
        if not common:
            continue
        planned_counts = {"roots": sum(len(f.model_dump()) for _, _, _, f in candidates),
                          "targets": len(candidates)}
        for m in ALL:
            source = "archive" if m in ARCHITECTURES else "live"
            s["methods"][m] = {"source": source, "usage": request_usage(source, output, sample, m),
                               "paired_candidate_seconds_median": median(r["elapsed_seconds"] for r in paired[m]),
                               "levels": {}}
            if sample == "controlled":
                pairs = controlled_report(paired[m], labels, THRESHOLD, True, sweep=False)
                s["methods"][m]["pair_success_all_planned"] = pairs["pair_success_all_planned"]
                s["methods"][m]["complete_pairs"] = pairs["complete_pairs"]
        for level in points["A1"]:
            shared = set.intersection(*(set(points[m][level]) for m in ALL))
            for m in ALL:
                points[m][level] = {k: v for k, v in points[m][level].items() if k in shared}
            runs = {m: Distribution(m, points[m][level], planned_counts[level]) for m in ALL}
            grid = thresholds(list(runs.values()))
            for method, d in runs.items():
                table = table_for([d], grid)
                s["methods"][method]["levels"][level] = {
                    "fixed": d.at(THRESHOLD), "ranking": d.ranking,
                    "max_f1": macro(choose(table, "f1")),
                    "recall_at_caps": {str(cap): macro(choose(table, "recall", cap)) for cap in CAPS},
                    "recall_at_equal_fpr": {str(cap): d.roc_recall(cap) for cap in CAPS},
                    "n": len(d.points),
                }
                sweep_rows.extend({"sample": sample, "level": level, "method": method,
                                   "threshold": row["threshold"], **row["runs"][0]} for row in table)
            s["B1_diagnostics"][level] = b1_diagnostics(paired["B1"], points["B1"][level], level)
            s["B2_contributions"][level] = b2_contributions(paired["B2"], points["B2"][level], level,
                                                           planned_counts[level])
    write_json(output / "comparison.json", {"threshold": THRESHOLD, "run": terminal, "slices": results})
    write_tsv(output / "thresholds.tsv", ("sample", "level", "method", "threshold", "tp", "fp", "fn", "tn",
                                         "precision", "recall", "f1", "fpr", "coverage"), sweep_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    analyze(parser.parse_args().run_directory)
