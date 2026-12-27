"""Load only locally registered dev score sources, preserving candidate and wire identity."""
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field

from archive.scripts.history.resume_live_verifier_comparison import decode_luna_answers, openai_content, saved_payload
from archive.scripts.history.run_decision_architectures import datasets
from archive.scripts.history.run_research import ROOT
from src.evaluation.audit import round_error_scores
from src.verification.architectures import prepared_plan
from src.research.journal import load_jsonl, read_json
from src.research.scoring import matching_reviews, path_scores
from src.schemas.document_schemas import field_root
from src.evaluation.semantic import compare_field
from src.verification.checks import VerificationError

ARCHIVE = ROOT / "experiments"
JEV, LUNA = "typesafe/jev-1.14", "gpt-6-luna"
OLD_COMPATIBLE = {
    "v3-natural-c-split", "v3-controlled-comparison-20261202T140943Z/c-split",
}
STABILITY = "v3-verifier-stability-20261202T154942Z"
LIVE = "jev-live-verifier-20261205-r1"
E2E = "jev-live-e2e-dev-20261205-r1"
DECOMPOSITION = "jev-decision-architectures-20261205-r1"


def digest(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def wire(questions):
    return list(questions.items())


def source_name(path):
    return str(path.relative_to(ARCHIVE))


def first_raw(record):
    return next((r for r in record.get("jev_rounds", []) if r.get("candidate_index") == 0 and r.get("answers")), None)


def latest(path):
    return {entry["case_id"]: entry for entry in load_jsonl(path)}


def archived_polarity(config, directory):
    """Bind undocumented historical polarity to the verifier source pinned by the run."""
    expected = config.get("source_sha256", {}).get("src/verification.py")
    if not expected:
        return None
    candidates = [directory / "snapshot/src/verification.py", *directory.glob("group-*/snapshot/src/verification.py"),
                  ARCHIVE / "v3-dev-pilot-20261128T202421850Z/snapshot/src/verification.py"]
    for path in candidates:
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            continue
        if "if answer.noul >= wrong_threshold" in path.read_text():
            return "error"
    return None


def collapse(raw, prepared, polarity):
    metadata = {**raw, "noul_semantics": raw.get("noul_semantics", polarity)}
    if metadata["noul_semantics"] != polarity:
        raise ValueError("Mixed Noul semantics")
    scores = {}
    for checks in round_error_scores(metadata, prepared).values():
        for key, score in checks.items():
            path = key.split("::", 1)[0]
            scores[path] = max(score, scores.get(path, 0.))
    return scores


@dataclass
class StudyRun:
    name: str
    sample: str
    architecture: str
    model: str
    polarity: str
    truth: str
    family: str = "standalone"
    points: dict = field(default_factory=lambda: defaultdict(dict))
    payloads: dict = field(default_factory=dict)
    planned: dict = field(default_factory=dict)
    input_identity: str | None = None

    def add(self, unit, cid, variant, path, score, wrong):
        if score is not None and wrong is not None:
            self.points[unit][cid, variant, path] = score, bool(wrong)

    @property
    def fingerprint(self):
        return digest(sorted(self.payloads.items())) if self.payloads else self.input_identity


class Archive:
    def __init__(self):
        bundles, _ = datasets()
        self.cases, self.labels, self.reviews = {}, {}, {}
        self.runs, self.inventory = [], []
        for sample, (candidates, labels, reviews) in bundles.items():
            self.labels[sample], self.reviews[sample] = labels, reviews
            for job, dt, proposal, fields in candidates:
                state, questions = prepared_plan("A1", job.case.messages, dt, proposal, fields)["baseline"]
                self.cases[sample, job.case.case_id, job.variant] = (
                    fields.model_dump(mode="json"), state, questions, job.target)
        self.natural_planned = sum(len(r["fields"]) for r in self.labels["natural"].values())
        self.controlled_planned = sum(len(c[0]) for k, c in self.cases.items() if k[0] == "controlled")

    def include(self, run):
        if any(run.points.values()):
            self.runs.append(run)
            disposition = "scored"
        else:
            disposition = "no comparable first verdict"
        self.inventory.append({"source": run.name, "status": disposition, "sample": run.sample,
                               "architecture": run.architecture, "model": run.model})

    def add_record(self, run, cid, variant, prepared, state, questions, scores, target=None, version=None):
        label = self.labels[run.sample][cid]
        # Retain version provenance when full state was not journaled.
        run.payloads[cid, variant] = (prepared, state, wire(questions), version)
        if run.sample == "controlled":
            root = field_root(target)
            run.add("targets", cid, variant, target, path_scores(scores, target, include_descendants=target == root),
                    variant == "wrong")
            for name in label["fields"]:
                run.add("roots", cid, variant, name, path_scores(scores, name, include_descendants=True),
                        variant == "wrong" and name == root)
        else:
            if state.get("document_type", label["document_type"]) != label["document_type"]:
                return
            candidate = {cid: {"document_type": label["document_type"], "fields": prepared}}
            overrides = {r["field"]: r["equivalent"] for r in matching_reviews({cid: label}, candidate,
                         [r for r in self.reviews["natural"] if r["case_id"] == cid])}
            for name, gold in label["fields"].items():
                if name not in prepared:
                    continue
                semantic = compare_field(label["document_type"], name, gold, prepared[name])[2]
                correct = overrides.get(name, semantic) if run.truth == "semantic-v3.1" else (
                    compare_field(label["document_type"], name, gold, prepared[name])[1])
                run.add("roots", cid, variant, name, path_scores(scores, name, include_descendants=True),
                        None if correct is None else not correct)

    def plan(self, run):
        run.planned = ({"roots": self.natural_planned} if run.sample == "natural" else
                       {"roots": self.controlled_planned, "targets": 30})
        return run

    def v3_traces(self, allowed=None):
        paths = [*ARCHIVE.glob("*/trace.jsonl"), *ARCHIVE.glob("v3-controlled-comparison-*/*/trace.jsonl"),
                 *ARCHIVE.glob("*/paired-trace.jsonl")]
        for path in sorted(paths):
            name = source_name(path.parent)
            if allowed is not None and name not in allowed:
                continue
            config = read_json(path.parent / "config.json")
            if config.get("split") not in (None, "dev"):
                self.inventory.append({"source": name, "status": "excluded: non-dev archive by config"})
                continue
            data = load_jsonl(path)
            is_control = bool(data and "variant" in data[0] and "prepared_fields" in data[0])
            sample = "controlled" if is_control else "natural"
            # Every top-level candidate-bearing path is an explicitly marked dev trace, or an approved dev-pair trace.
            if not is_control and any(row.get("split") != "dev" for row in data):
                self.inventory.append({"source": name, "status": "excluded: trace has no unambiguous dev split"})
                continue
            arch = config.get("architecture") or config.get("verifier_architecture")
            if not arch:
                arch = "historical-v3"
            settings = config.get("settings", {})
            model = config.get("verifier_model") or config.get("model")
            if not model:
                pipeline = settings.get("pipeline") or {}
                which = pipeline.get("verifier")
                model = (settings.get("llm") or {}).get("model") if which == "llm" else (
                    (settings.get("decision") or {}).get("model"))
            if not model:
                model = "historical-backend-unverified"
            last = data if is_control else list({r["case_id"]: r for r in data}.values())
            declared = config.get("noul_semantics") or archived_polarity(config, path.parent)
            polarities = {v.get("noul_semantics", declared) for row in last
                          if (v := row.get("verdict") if is_control else first_raw(row))}
            if not polarities or not polarities <= {"error", "correctness"} or len(polarities) != 1:
                self.inventory.append({"source": name, "status": "excluded: no first verdict or no unique explicit polarity"})
                continue
            polarity = next(iter(polarities))
            run = self.plan(StudyRun(name, sample, arch, model, polarity,
                                    "controlled-mutation" if is_control else "semantic-v3.1"))
            for row in last:
                raw = row.get("verdict") if is_control else first_raw(row)
                if raw is None:
                    continue
                cid, variant = row["case_id"], row.get("variant", "natural")
                if cid not in self.labels[sample]:
                    raise ValueError(f"{name}: case outside registered v3 dev: {cid}")
                dt = row.get("document_type") or (row.get("decision") or row.get("before") or {}).get("document_type")
                prepared = row["prepared_fields"] if is_control else row["candidates"][0]["checked_fields"]
                qs = raw["questions"]
                state = raw.get("state")
                historical = None
                if state is None:
                    expected = self.cases.get((sample, cid, variant))
                    if (name in OLD_COMPATIBLE and expected and prepared == expected[0]
                            and wire(qs) == wire(expected[2])
                            and (is_control or row["messages"] == expected[1]["messages"])):
                        state = expected[1]  # archives and matched partner attest this state
                    else:
                        state = {"document_type": dt, "messages": row.get("messages")}
                        # Unknown state cannot merge even if displayed fields/questions coincide.
                        historical = name
                self.add_record(run, cid, variant, prepared, state, qs, collapse(raw, prepared, polarity),
                                row.get("path"), version=historical)
            self.include(run)

    def stability(self):
        directory = ARCHIVE / STABILITY
        frozen = latest(directory / "requests.jsonl")
        config = read_json(directory / "config.json")
        for backend, model in (("jev", JEV), ("luna", LUNA)):
            for repeat in range(1, config["replicates_per_model"] + 1):
                file = directory / f"{backend}-{repeat}.jsonl"
                data = latest(file)
                recovered = directory / "transport-recovery" / file.name
                if recovered.exists():
                    for cid, row in latest(recovered).items():
                        if data[cid].get("answers"):
                            raise ValueError("Unexpected second saved stability reply")
                        data[cid] = row
                run = self.plan(StudyRun(source_name(file), "natural", "c-split", model, "correctness", "semantic-v3.1"))
                for cid, ref in frozen.items():
                    row = data.get(cid, {})
                    if not row.get("answers"):
                        continue
                    assert row["state"] == ref["state"] and wire(row["questions"]) == wire(ref["questions"])
                    self.add_record(run, cid, "natural", ref["prepared"], row["state"], row["questions"],
                                    collapse(row, ref["prepared"], "correctness"))
                self.include(run)

    def checkpoints(self):
        sources = [(ARCHIVE / LIVE / "recovery-3" / s, s) for s in ("natural", "controlled")]
        sources += [(ARCHIVE / E2E, "natural"), (ARCHIVE / DECOMPOSITION, None)]
        for directory, sample in sources:
            runs = {}
            embedded = defaultdict(list)
            if directory.name == E2E:
                for path in sorted((directory / "requests").glob("*.json")):
                    request = read_json(path)
                    if (request["trial"].endswith("-HL") and request["phase"] == "verification"
                            and request["response"] and request["response"]["status_code"] == 200):
                        embedded[request["trial"]].append(request)
            for file in sorted((directory / "trials").glob("*.json")):
                row = read_json(file)
                s, arm, repeat = sample or row["sample"], row["method"], row["repeat"]
                if arm not in ("P4", "P5", "HJ", "HL", "A0", "A1", "A2", "A3"):
                    continue
                is_jev = arm not in ("P4", "HL")
                architecture = ("c-split" if arm in ("P4", "P5", "A1") else
                                "contrastive-calc-lines" if arm in ("HJ", "HL") else arm)
                family = "standalone"
                model = JEV if is_jev else LUNA
                if directory.name == E2E:
                    # Analyze only before repair and keep protocol phase as an explicit stratum.
                    family = "pre-repair-e2e"
                roles = [(architecture, family)]
                if arm in ("HJ", "HL"):
                    roles.append(("c-split", family + "-embedded"))
                for role, track in roles:
                    key = s, arm, repeat, role, track
                    if key not in runs:
                        name = f"{source_name(directory)}/{s}/{arm}/r{repeat}/{role}/{track}"
                        polarity = "choice-complement" if arm in ("A2", "A3") else "correctness"
                        runs[key] = self.plan(StudyRun(name, s, role, model, polarity,
                                                      "semantic-v3.1" if s == "natural" else "controlled-mutation", track))
                    run = runs[key]
                    if not row["verdicts"]:
                        if role == "c-split" and arm == "HL" and embedded.get(row["key"]):
                            self.restore_embedded_luna(run, row, embedded[row["key"]])
                        continue
                    first = row["verdicts"][0]
                    cid, variant = row["case_id"], row["variant"]
                    prepared = row["initial"]["fields"]
                    prepared = {name: {k: v for k, v in field.items() if k != "validation_status"}
                                for name, field in prepared.items()}
                    raw = first["raw"]
                    target = row["target"]
                    if arm in ("HJ", "HL"):
                        baseline = raw["baseline"]
                        if role == "c-split":
                            state, qs = baseline["state"], baseline["questions"]
                            scores = collapse(baseline, prepared, "correctness")
                        else:
                            state = baseline["state"]
                            qs = {**baseline["questions"], **{f"stage:{k}": v["request"]
                                  for k, v in raw["specialists"].items()}}
                            scores = first["scores"]
                    elif arm == "A1":
                        state, qs, scores = raw["verification"]["state"], raw["verification"]["questions"], first["scores"]
                    elif arm in ("A0", "A2", "A3"):
                        state, qs, scores = ({}, {stage: {k: entry[k] for k in ("state", "questions")}
                                                   for stage, entry in raw.items()}, first["scores"])
                    else:
                        state, qs, scores = raw["state"], raw["questions"], first["scores"]
                    self.add_record(run, cid, variant, prepared, state, qs, scores, target)
            for run in runs.values():
                self.include(run)

    def restore_embedded_luna(self, run, row, requests):
        """Recover the successful first C-split call even if a later specialist failed."""
        cid, variant = row["case_id"], row["variant"]
        prepared, state, questions, target = self.cases[run.sample, cid, variant]
        for request in reversed(requests):
            try:
                sent_state, sent_questions = saved_payload(request)
                if sent_state != state or wire(sent_questions) != wire(questions):
                    continue
                answers = decode_luna_answers(openai_content(request), sent_questions)
            except (KeyError, ValueError, TypeError, VerificationError):
                continue
            scores = collapse({"questions": questions, "answers": answers}, prepared, "correctness")
            self.add_record(run, cid, variant, prepared, state, questions, scores, target)
            return

    def historical_composites(self):
        for study in ("jev-improvement-study-r1", "jev-improvement-study-contrastive-r1", "jev-contrastive-scope-r1"):
            for path in sorted((ARCHIVE / study).glob("*/report.json")):
                data = read_json(path)
                maps = data.get("scores_by_candidate")
                if not maps:
                    continue
                variant_name = path.parent.name
                for sample in ("natural", "controlled"):
                    # The historic base is reused; do not treat fresh specialist calls as independent full repeats.
                    run = self.plan(StudyRun(source_name(path.parent), sample, f"{study}/{variant_name}", JEV,
                                             "archived-error-score", "semantic-v3.1" if sample == "natural" else
                                             "controlled-mutation", "offline-composite"))
                    for key, scores in maps.items():
                        s, cid, variant = key.split("/")
                        if s != sample:
                            continue
                        if s == "natural":
                            variant = "natural"
                        prepared, state, questions, target = self.cases[s, cid, variant]
                        # Generated compounds report collapsed root scores only. Use exact target if it is a root.
                        self.add_record(run, cid, variant, prepared, state, questions, scores, target, study)
                    self.include(run)

    def historical(self):
        for directory in sorted((ARCHIVE / "old").iterdir()):
            config = read_json(directory / "config.json")
            if config.get("split") != "dev":
                self.inventory.append({"source": source_name(directory), "status": "excluded: non-dev archive by config"})
                continue
            if not any(directory.glob("round-*/paired/trace.jsonl")):
                self.inventory.append({"source": source_name(directory), "status": "excluded: no paired verdict trace"})
                continue
            for filename in sorted(directory.glob("round-*/paired/trace.jsonl")):
                data = latest(filename)
                path = filename.with_name("report.json")
                if path.is_file():
                    report = read_json(path).get("error_detection", {})
                elif any(first_raw(x) for x in data.values()):
                    labels = load_jsonl(directory / "labels.jsonl")
                    report = json.loads(subprocess.run(
                        [sys.executable, "-B", "-c",
                         "import json, sys; from src.detection_metrics import calculate_detection_metrics;"
                         " print(json.dumps(calculate_detection_metrics(*json.load(sys.stdin))))"],
                        cwd=directory / "snapshot", input=json.dumps([list(data.values()), labels]),
                        text=True, capture_output=True, check=True,
                    ).stdout)
                else:
                    report = {}
                settings = config.get("settings", {})
                model = (settings.get("decision") or {}).get("model") or "historical-Jev"
                source = directory / "snapshot/src/verification.py"
                if not source.exists() or "if answer.noul >= wrong_threshold" not in source.read_text():
                    self.inventory.append({"source": source_name(path), "status": "excluded: historical polarity not bound"})
                    continue
                run = StudyRun(source_name(path.parent), "natural", "legacy-" + digest(source.read_text())[:8],
                               model, "error", "archive-normalized", "legacy")
                run.planned["roots"] = report.get("total_fields", 0)
                for row in report.get("details", []):
                    cid = row["case_id"]
                    rec = data[cid]
                    if rec.get("split") != "dev":
                        raise ValueError("Unexpected non-dev record in dev experiment")
                    raw = first_raw(rec)
                    prepared = rec["candidates"][0]["checked_fields"]
                    scores = collapse(raw, prepared, "error")
                    assert path_scores(scores, row["field"], include_descendants=True) == row["max_error_probability"]
                    run.payloads[cid, "natural"] = (prepared, rec["messages"], wire(raw["questions"]))
                    run.add("roots", cid, "natural", row["field"], row["max_error_probability"], row["error_present"])
                self.include(run)

    def injections(self):
        # The 03/04 November injections list only explicit dev base runs.
        for directory in [*sorted(ARCHIVE.glob("jev-injection-*")), *sorted(ARCHIVE.glob("v3-pairs-*-jev"))]:
            report = read_json(directory / "report.json")
            declared = report.get("bases", [])
            valid = declared and all(
                base["source"] == "data/v3/jev_probe_pairs_dev.jsonl" or
                ((p := ARCHIVE / "old" / base["source"] / "config.json").exists() and read_json(p).get("split") == "dev")
                for base in declared)
            if not valid:
                self.inventory.append({"source": source_name(directory), "status": "excluded: injection provenance unverified"})
                continue
            v3 = directory.name.startswith("v3-")
            run = StudyRun(source_name(directory), "controlled", "early-v3-pair" if v3 else "legacy-injection",
                           report["model"], "archived-error-score", "controlled-mutation", source_name(directory))
            variants = {x["variant_id"]: x for x in load_jsonl(directory / "variants.jsonl")}
            run.planned = {"roots": sum(len(r["proposal"]["fields"]) for r in variants.values())}
            if v3:
                run.planned["targets"] = len(variants)
            run.input_identity = digest(list(variants.values()))
            rows = {r["variant_id"]: r for r in load_jsonl(directory / "results.jsonl") if r.get("fields")}
            for vid, row in rows.items():
                variant = variants[vid]
                for name, f in row["fields"].items():
                    run.add("roots", row["case_id"], vid, name, f["score"], f["error"])
                if v3 and row.get("target"):
                    target = row["target"]
                    run.add("targets", row["case_id"], vid, variant["target_path"], target["score"],
                            variant["kind"] != "clean")
            self.include(run)

    def finish_inventory(self):
        mentioned = {r["source"].split("/")[0] for r in self.inventory}
        for path in sorted(ARCHIVE.iterdir()):
            if path.name in mentioned:
                continue
            if path.name.startswith("natural-20261104"):
                reason = "excluded: challenge mixed/test provenance; documented H099 belongs to test"
            elif path.name == "type-recheck-20261129T084103147Z":
                reason = "excluded: document type classification, not field verification"
            else:
                reason = "excluded: no independent probability trace (predictions, aggregates, or copies)"
            self.inventory.append({"source": path.name, "status": reason})

    def load(self):
        self.v3_traces()
        self.stability()
        self.checkpoints()
        self.historical_composites()
        self.historical()
        self.injections()
        self.finish_inventory()
        return self.runs, self.inventory
