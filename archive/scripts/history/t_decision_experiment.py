"""Offline dev replay and reporting for T-Decision-1."""
import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import os
import shutil
import threading
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, quantiles
from tempfile import TemporaryDirectory
from time import monotonic

from scripts.shared.paths import ROOT
from archive.scripts.history.run_controlled_probes import preflight, ranking_metrics, summarize
from archive.scripts.history.t_decision_runtime import (
    LLAMA_REV, build, capture, hardware, model_files, prompt_lengths, request_for_adapter, serve,
    server_probe,
)
from src.evaluation.audit import NOUL_SEMANTICS, round_error_scores
from src.evaluation.semantic import _metrics, compare_field, score_fields, snapshot
from src.verification.checks import VerificationQuestions, VerificationResponse, VerificationState

DATA = "data/v3"
FILES = ["cases_v3.jsonl", "labels_v3.jsonl", "v3.plan.jsonl", "jev_probe_pairs_dev.jsonl",
         "dev-semantic-reviews.jsonl"]
BASELINES = {
    "Jev 1.14": ("v3-controlled-comparison-20261202T140943Z/c-split", "v3-natural-c-split"),
    "Luna": ("v3-controlled-luna-20261202T150204Z", "v3-natural-luna-20261202T152108Z"),
}
FROZEN = "v3-verifier-stability-20261202T154942Z/requests.jsonl"
MODEL_SIZES = ("0.8B", "2B", "4B", "9B")
LEGACY_RUNNERS = {
    "scripts/history/": ("548b7afd65c0553bf4ec5848882b871c8b5961e4d7fd50b2bb2dc1129c50e293",
                         "b3deb3dfb4041bbf9137c2ee601ec417d743eabd230557ca165fb26ff593cce1"),
    "scripts/": ("7b2a2cb70e763636f9731aa0a8637aaa98000f6c7bd304ad2a5a6a94dac6bc65",
                 "cdeab746ea49dfd3b5276fd8f24ca2e422ad02bc68366bc5df7585410531c50c"),
}
PROBABILITY_TOLERANCE = 1e-5


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("w") as stream:
        stream.write(encode(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def input_paths():
    yield from (f"{DATA}/{file}" for file in FILES)
    yield f"experiments/{FROZEN}"
    for directories in BASELINES.values():
        for directory in directories:
            yield f"experiments/{directory}/trace.jsonl"
            yield f"experiments/{directory}/report.json"


def bundle(destination):
    """Copy only dev experiment inputs and executable sources."""
    paths = [name for name in input_paths() if name != f"{DATA}/v3.plan.jsonl"]
    paths += [str(p.relative_to(ROOT)) for base in ("src", "scripts", "archive/scripts")
              for p in (ROOT / base).rglob("*.py")]
    paths += ["data/form_templates.json", "notebooks/t_decision_experiment.ipynb",
              "notebooks/t_decision_experiment.md", "versions/v32/prepare.py"]
    for name in paths:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_bundle_source(name), target)
    plan = destination / DATA / "v3.plan.jsonl"
    plan.write_text("".join(encode(r) + "\n" for r in rows(_bundle_source(f"{DATA}/{plan.name}")) if r["split"] == "dev"))


def _bundle_source(name):
    if name.startswith("versions/"):
        return ROOT / "archive" / name
    if name.startswith("data/v3/") and not (ROOT / DATA).exists():
        return ROOT / "data/archive" / name.removeprefix("data/")
    return ROOT / name


def require(condition, context):
    if not condition:
        raise ValueError(f"Frozen dev inputs disagree: {context}")


def same_order(left, right):
    return encode(left) == encode(right)


def job(kind, state, questions, prepared, **metadata):
    require(all(q["type"] == "noul" and set(q["criteria"]) == {"true", "false"}
                for q in questions.values()), "positive Noul schema")
    return dict(kind=kind, state=state, questions=questions, prepared=prepared, **metadata)


def load_inputs(root):
    data = root / DATA
    if not data.exists():
        data = root / "data/archive/v3"
    cases, labels, plan, pairs, reviews = (rows(data / f) for f in FILES)
    require(len(cases) == len(labels) == 50 and all(c["split"] == "dev" for c in cases), "dev split")
    cases_by_id = {r["case_id"]: r for r in cases}
    gold = {r["case_id"]: r for r in labels}
    probes = preflight(cases, labels, [r for r in plan if r["split"] == "dev"], pairs)
    require(len(probes) == 30, "controlled size")
    frozen = {r["case_id"]: r for r in rows(root / "experiments" / FROZEN)}
    require(len(frozen) == 46 and frozen.keys() <= gold.keys(), "natural size")
    jobs = []
    baseline_data = {}
    for model, (controlled_dir, natural_dir) in BASELINES.items():
        control, natural = [root / "experiments" / p for p in (controlled_dir, natural_dir)]
        control_report, natural_report = read(control / "report.json"), read(natural / "report.json")
        for cfg, arch in ((control_report["config"], "architecture"), (natural_report, "verifier_architecture")):
            require((cfg[arch], cfg["contract_version"], cfg["noul_semantics"]) ==
                    ("c-split", "3.1", NOUL_SEMANTICS), model)
        expected_model = {"Jev 1.14": "typesafe/jev-1.14", "Luna": "gpt-6-luna"}[model]
        require(control_report["config"]["model"] == natural_report["verifier_model"] == expected_model, model)
        control_rows = rows(control / "trace.jsonl")
        natural_rows = {r["case_id"]: r for r in rows(natural / "trace.jsonl")}
        require(len(control_rows) == 30 and natural_rows.keys() == gold.keys(), model)
        baseline_data[model] = (control_rows, natural_rows, control_report, natural_report)
    jev, luna = baseline_data.values()
    for path in ("verification.py", "field_rules.py"):
        def historical_hash(baseline):
            return next(digest for file, digest in baseline[2]["config"]["sha256"].items()
                        if Path(file).name == path)
        require(historical_hash(jev) == historical_hash(luna), f"historical generator {path}")
    for c, j, l in zip(probes, jev[0], luna[0], strict=True):
        metadata = {k: c[k] for k in ("case_id", "variant", "path", "root", "mechanism", "document_type")}
        for record in (j, l):
            require(all(record[k] == v for k, v in metadata.items()) and
                    record["prepared_fields"] == c["prepared"].model_dump(mode="json"), metadata)
        a, b = j["verdict"], l["verdict"]
        require(same_order(a["questions"], b["questions"]), metadata)
        require(b["state"]["messages"] == cases_by_id[c["case_id"]]["messages"], metadata)
        jobs.append(job("controlled", b["state"], a["questions"], j["prepared_fields"], **metadata))
    for cid, source in frozen.items():
        for baseline in (jev, luna):
            r = baseline[1][cid]
            require(r["split"] == "dev" and r["messages"] == source["state"]["messages"]
                    and r["candidates"][0]["checked_fields"] == source["prepared"], cid)
            first = next(t for t in r["jev_rounds"] if t.get("answers"))
            require(first["candidate_index"] == 0 and same_order(first["questions"], source["questions"])
                    and first.get("state", source["state"]) == source["state"], cid)
        require(source["state"]["messages"] == cases_by_id[cid]["messages"], cid)
        jobs.append(job("natural", source["state"], source["questions"], source["prepared"], case_id=cid,
                        document_type=gold[cid]["document_type"]))
    require(sum(len(x["prepared"]) for x in jobs if x["kind"] == "natural") == 454, "natural roots")
    return jobs, gold, reviews, baseline_data


def score_job(candidate, answers):
    verdict = dict(questions=candidate["questions"], answers=answers, noul_semantics=NOUL_SEMANTICS)
    scores = round_error_scores(verdict, candidate["prepared"])
    require(scores.keys() == candidate["prepared"].keys(), candidate["case_id"])
    return scores


def collect(jobs, results, gold, reviews, threshold):
    controlled, natural, roots, targets = [], [], [], []
    manual = {(r["case_id"], r["field"]): r for r in reviews}
    natural_scores = []
    for c, result in zip(jobs, results, strict=True):
        checks = score_job(c, result["answers"])
        scored = {name: max(values.values()) for name, values in checks.items()}
        cid = c["case_id"]
        if c["kind"] == "controlled":
            root, path = c["root"], c["path"]
            target = max(p for key, p in checks[root].items() if path == root or key.split("::")[0] == path)
            wrong = c["variant"] == "wrong"
            targets.append((target, wrong))
            roots.extend((p, wrong and name == root) for name, p in scored.items())
            controlled.append({**c, "architecture": "c-split", "prepared_fields": c["prepared"],
                               "verdict": dict(questions=c["questions"], answers=result["answers"],
                                               noul_semantics=NOUL_SEMANTICS),
                               "target_error_probability": target, "root_error_probability": scored[root],
                               "target_flagged": target >= threshold, "any_flagged": max(scored.values()) >= threshold,
                               "threshold": threshold})
        else:
            for field, probability in scored.items():
                expected, predicted = snapshot(gold[cid]["fields"][field]), snapshot(c["prepared"][field])
                dt = c["document_type"]
                correct = compare_field(dt, field, expected, predicted)[2]
                if (cid, field) in manual:
                    correct = manual[cid, field]["equivalent"]  # score_fields checks both snapshots
                require(correct is not None, (cid, field))
                natural_scores.append((probability, not correct))
                natural.append(dict(case_id=cid, document_type=dt, field=field, expected=expected,
                                    predicted=predicted, max_error_probability=probability))
    require((len(targets), len(roots), len(natural)) == (30, 318, 454), "coverage")
    # score_fields requires an open interval. Preserve classification at 1.
    if threshold == 1:
        natural = [{**r, "max_error_probability": float(r["max_error_probability"] == 1)} for r in natural]
    semantic = score_fields(natural, reviews, threshold=threshold if threshold < 1 else .5)
    require(semantic["semantic_complete"], "review coverage")
    ctrl = summarize(controlled, 15)
    mechanisms = defaultdict(list)
    for pair in ctrl["pairs"]:
        mechanisms[pair["mechanism"]].append(pair)
    clean = defaultdict(list)
    for row, (score, wrong) in zip(natural, natural_scores, strict=True):
        clean[row["case_id"]].append((score, wrong))
    clean_docs = [max(p for p, _ in group) for group in clean.values() if not any(w for _, w in group)]
    natural_metrics = {**semantic["semantic_reviewed"], "clean_documents": len(clean_docs),
                       "clean_document_pass_rate": sum(p < threshold for p in clean_docs) / len(clean_docs)}
    by_scope = {"natural_roots": natural_scores, "controlled_targets": targets, "controlled_roots": roots}
    metrics = {"natural_roots": natural_metrics, "controlled_targets": ctrl, "controlled_roots": ctrl["roots"]}
    return metrics, by_scope, {
        name: dict(pairs=len(group),
                   success=mean(p["pair_success"] for p in group),
                   recall=mean(p["wrong_score"] >= threshold for p in group))
        for name, group in mechanisms.items()
    }


def calibration(points):
    bins = [[] for _ in range(10)]
    for p, y in points:
        bins[min(9, int(p * 10))].append((p, y))
    curve = [dict(bin=i, count=len(group), mean_score=mean(p for p, _ in group),
                  empirical_rate=mean(y for _, y in group)) for i, group in enumerate(bins) if group]
    return dict(brier=mean((p-y)**2 for p, y in points), bins=curve,
                ece=sum(b["count"] * abs(b["mean_score"] - b["empirical_rate"]) for b in curve) / len(points))


def latency_summary(records):
    samples = [r["seconds"] for r in records if r.get("seconds") is not None]
    if not samples:
        return None
    p95 = quantiles(samples, n=100, method="inclusive")[94] if len(samples) > 1 else samples[0]
    return dict(total=sum(samples), mean=mean(samples), median=median(samples), p95=p95)


def describe(jobs, runs, gold, reviews, threshold, output):
    sweep = []
    main = [collect(jobs, results, gold, reviews, threshold) for results in runs]
    for i in range(1, 101):
        t = i / 100
        for repeat, (metrics, points, _) in enumerate(main, 1):
            pairs = metrics["controlled_targets"]["pairs"]
            success = mean(p["correct_score"] < t <= p["wrong_score"] for p in pairs)
            for scope, scores in points.items():
                counts = Counter(("tp" if error else "fp") if p >= t else ("fn" if error else "tn")
                                 for p, error in scores)
                values = _metrics(counts, len(scores))
                sweep.append(dict(threshold=t, repeat=repeat, scope=scope, **{
                    k: values[k] for k in ("tp", "fp", "fn", "tn", "precision", "recall", "fpr", "f1")
                }, pair_success_rate=success if scope == "controlled_targets" else None))
    with (output / "threshold_sweep.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(sweep[0]))
        writer.writeheader()
        writer.writerows(sweep)
    by_threshold = defaultdict(list)
    for row in sweep:
        if row["scope"] == "controlled_targets":
            by_threshold[row["threshold"]].append(row)
    best = max(by_threshold, key=lambda t: (
        mean(r["pair_success_rate"] for r in by_threshold[t]),
        -mean(r["fpr"] for r in by_threshold[t]), t,
    ))
    report = dict(dev_threshold=best, fixed_threshold=threshold, repeats=[])
    for run, (metrics, points, mechanisms) in zip(runs, main, strict=True):
        optimal, _, selected = collect(jobs, run, gold, reviews, best)
        report["repeats"].append(dict(fixed=metrics, selected=optimal, mechanisms=mechanisms,
                                      selected_mechanisms=selected, latency_seconds=latency_summary(run),
                                      latency_by_slice={kind: latency_summary(
                                          r for r, job in zip(run, jobs, strict=True) if job["kind"] == kind)
                                          for kind in ("controlled", "natural")},
                                      scores=points, ranking={k: ranking_metrics(v) for k, v in points.items()},
                                      calibration={k: calibration(v) for k, v in points.items()}))
    return report


def archived_results(jobs, baseline):
    controlled, natural, _, _ = baseline
    indexed = {(r["case_id"], r["variant"]): r["verdict"] for r in controlled}
    return [dict(answers=(indexed[c["case_id"], c["variant"]] if c["kind"] == "controlled" else
                          next(t for t in natural[c["case_id"]]["jev_rounds"] if t.get("answers")))["answers"])
            for c in jobs]


def adapter_inputs(candidate):
    state = VerificationState.model_validate(candidate["state"]).model_dump(mode="json", by_alias=True)
    questions = VerificationQuestions.model_validate(candidate["questions"]).model_dump(mode="json", by_alias=True)
    return state, questions


def inference_sizes(directory, jobs, limit):
    started = monotonic()
    lengths = prompt_lengths(directory, (request_for_adapter(*adapter_inputs(job)) for job in jobs))
    batch = max(max(row.values()) for row in lengths)
    # llama-server marks generation truncated when prompt length + 1 reaches the context limit.
    context = batch + 2
    if limit is not None and context > limit:
        raise ValueError(f"Longest rendered prompt needs a context of {context} for one answer token, limit is {limit}.")
    print(f"Tokenization: {monotonic() - started:.2f}s; context={context}, batch=ubatch={batch}", flush=True)
    return context, batch, lengths


def project_answers(client, candidate, progress=None, *, fast=False, threshold=0.8):
    response = VerificationResponse.model_validate(client.decide(
        *adapter_inputs(candidate), progress=progress, fast=fast, threshold=threshold))
    answers = response.model_dump(mode="json")["answers"]
    require(list(answers) == list(candidate["questions"]), "answer order")
    score_job(candidate, answers)
    return answers


def monitor(pid, peaks, stop, samples=None):
    import psutil
    process = psutil.Process(pid)
    runner = psutil.Process()
    process.cpu_percent()
    runner.cpu_percent()
    while not stop.is_set():
        try:
            ram = process.memory_info().rss + runner.memory_info().rss
            status = Path(f"/proc/{pid}/status").read_text().splitlines()
            high_water = next(int(s.split()[1]) * 1024 for s in status if s.startswith("VmHWM:"))
            peaks["rss_bytes"] = max(peaks.get("rss_bytes", 0), ram, high_water)
            vram, gpu = map(int, capture("nvidia-smi", "-i", "0", "--query-gpu=memory.used,utilization.gpu",
                                        "--format=csv,noheader,nounits").split(","))
            peaks["gpu_used_mib"] = max(peaks.get("gpu_used_mib", 0), vram)
            if samples is not None:
                samples.append(dict(at=monotonic(), vram_mib=vram, gpu_percent=gpu,
                                    server_cpu_percent=process.cpu_percent(),
                                    runner_cpu_percent=runner.cpu_percent()))
        except (OSError, psutil.NoSuchProcess, ValueError):
            return
        stop.wait(.25)


def export_trace(output, records):
    temp = output / "trace.jsonl.tmp"
    with temp.open("w") as stream:
        for record in records:
            stream.write(encode(record) + "\n")
    temp.replace(output / "trace.jsonl")


def model_assets(settings, size, quant, work, cache):
    started = monotonic()
    revision = settings["revisions"].get(size, "main")
    base = Path(settings["output"])
    pin = base / f"model-revision-{size}.json"
    pin_needed = revision == "main" and not pin.is_file()
    if revision == "main":
        if pin.is_file():
            revision = read(pin)["revision"]
        else:
            previous = {read(path)["revision"] for path in base.glob(f"{size}-{quant}-*/config.json")}
            if len(previous) > 1:
                raise RuntimeError(f"Multiple saved {size} {quant} revisions. Select the checkpoint SHA in revisions.")
            if previous:
                revision = previous.pop()
    assets = model_files(work, size, quant, revision, cache)
    if pin_needed:
        write(pin, {"revision": assets[2]})
    print(f"{size} {quant} assets @{assets[2]}: {monotonic() - started:.2f}s", flush=True)
    return assets


def smoke_identity(settings, server, machine, signatures):
    return dict(binary_sha256=sha(server), driver_gpu=machine["gpu"].split(",")[:2],
                sha256=signatures, context_limit=settings.get("context"),
                quantization=settings["quant_overrides"].get("0.8B", settings["quantization"]),
                revision=settings["revisions"].get("0.8B", "main"),
                versions={p: importlib.metadata.version(p) for p in ("jinja2", "transformers", "tokenizers", "httpx")})


def smoke_test(settings, work, cache, server, machine, jobs, signatures, output):
    started = monotonic()
    target = output / "smoke-0.8B.json"
    target.unlink(missing_ok=True)
    identity = smoke_identity(settings, server, machine, signatures)
    directory, weight, revision, weight_hash = model_assets(settings, "0.8B", identity["quantization"], work, cache)
    context, batch, lengths = inference_sizes(directory, jobs, settings.get("context"))
    longest = max((tokens, i, key) for i, row in enumerate(lengths) for key, tokens in row.items())
    _, index, longest_key = longest
    with serve(server, directory, weight, context, batch, output / "smoke-0.8B.log",
               "T-Decision-1-0.8B") as (client, load_seconds, _):
        def verify(i, key):
            state, questions = adapter_inputs(jobs[i])
            result = VerificationResponse.model_validate(client.decide(state, {key: questions[key]}))
            require(list(result.answers) == [key] and 0 <= result.answers[key].noul <= 1, "smoke answer")

        warmup = monotonic()
        for kind in ("controlled", "natural"):
            i = next(i for i, job in enumerate(jobs) if job["kind"] == kind)
            verify(i, next(iter(lengths[i])))
        warmup_seconds = monotonic() - warmup
        measurements, prompt_tokens, prompt_ms = [], 0, 0.0
        for _ in range(3):
            tick = monotonic()
            verify(index, longest_key)
            measurements.append(monotonic() - tick)
            prompt_tokens += sum(t["prompt_n"] for t in client.timings)
            prompt_ms += sum(t["prompt_ms"] for t in client.timings)
    result = dict(identity=identity, resolved_revision=revision, weight_sha256=weight_hash,
                  context=context, batch=batch, microbatch=batch, load_seconds=load_seconds,
                  warmup_seconds=warmup_seconds, question_seconds=measurements,
                  questions_per_second=len(measurements) / sum(measurements),
                  prefill_tokens_per_second=1000 * prompt_tokens / prompt_ms if prompt_ms else None,
                  elapsed_seconds=monotonic() - started)
    write(target, result)
    print(f"0.8B smoke OK in {result['elapsed_seconds']:.2f}s; load {load_seconds:.2f}s; "
          f"warm-up {warmup_seconds:.2f}s; longest question {median(measurements):.2f}s median; "
          f"{result['questions_per_second']:.2f} questions/s", flush=True)


def model_config(settings, size, quant, server, directory, weight, revision, weight_hash,
                 context, batch, signatures, machine):
    import sys

    versions = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}
    return dict(model=f"t-tech/T-Decision-1-{size}-GGUF", revision=revision, quantization=quant,
                  weight=weight, weight_sha256=weight_hash, llama_revision=LLAMA_REV,
                  llama_version=server_probe(server, "--version").split("version:")[-1].strip(),
                  llama_sha256=sha(server),
                  architecture="c-split", contract_version="3.1", noul_semantics=NOUL_SEMANTICS,
                  threshold=settings["threshold"], repeats=settings["repeats"], smoke=settings.get("smoke", True),
                  inference=dict(context=context, batch=batch, microbatch=batch, parallel=1,
                                 flash_attention=True, prompt_cache=False, context_shift=False,
                                 gpu_layers=999, device=machine["gpu"].split(",")[0].strip(),
                                 driver=machine["gpu"].split(",")[1].strip()),
                  python=sys.version, versions=versions, sha256=signatures,
                  adapter_sha256=sha(directory / "src/tdecision_adapter.py"),
                  tokenizer_sha256={str(p.relative_to(directory)): sha(p)
                                    for p in (directory / "tokenizer").rglob("*") if p.is_file()})


def config_identity(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def legacy_signatures(signatures):
    for prefix, (experiment_hash, probes_hash) in LEGACY_RUNNERS.items():
        hashes = {k: v for k, v in signatures.items()
                  if k not in {"archive/scripts/history/" + filename for filename in (
                      "t_decision_experiment.py", "t_decision_runtime.py", "run_controlled_probes.py")}}
        hashes.update({prefix + "t_decision_experiment.py": experiment_hash,
                       prefix + "t_decision_runtime.py": "4246361a40a5e123d9b698d97c30e9f9935b747479e9afc38a2f070e54de16e3",
                       prefix + "run_controlled_probes.py": probes_hash})
        yield hashes


def checkpoint_directory(base, size, quant, config):
    # These exact old runner revisions used the same requests, scores, and
    # CUDA settings. All other checkpoint identity fields must still match.
    for hashes in legacy_signatures(config["sha256"]):
        legacy = dict(config, sha256=hashes)
        identity = config_identity(legacy)
        folder = base / f"{size}-{quant}-{identity[:16]}"
        if (folder / "config.json").is_file() and read(folder / "config.json") == legacy:
            return folder, identity, legacy
    identity = config_identity(config)
    folder = base / f"{size}-{quant}-{identity[:16]}"
    if not (folder / "config.json").is_file():
        prior = next(base.glob(f"{size}-{quant}-*/checkpoint/*.json"), None)
        if prior is not None:
            raise RuntimeError(f"Existing checkpoint has different inputs or runtime: {prior.parent.parent}. "
                               "Restore the original configuration before continuing.")
    return folder, identity, config


def benchmark_model(settings, size, quant, work, cache, server, jobs, signatures, machine):
    base = Path(settings["output"])
    directory, weight, revision, digest = model_assets(settings, size, quant, work, cache)
    context, batch, lengths = inference_sizes(directory, jobs, settings.get("context"))
    current = model_config(settings, size, quant, server, directory, weight, revision, digest,
                           context, batch, signatures, machine)
    folder, identity, _ = checkpoint_directory(base, size, quant, current)
    completed = set()
    for path in (folder / "checkpoint").glob("*.json"):
        row = read(path)
        if row["identity"] != identity:
            raise RuntimeError(f"Incompatible benchmark checkpoint: {path}")
        completed.add(row["index"])
    pending = sorted((length, i, key) for i, row in enumerate(lengths) if i not in completed
                     for key, length in row.items())
    n = min(settings.get("benchmark_questions", 80), len(pending) - 1)
    if n < 50:
        print(f"{size} {quant}: benchmark skipped; {len(pending)} unprocessed questions", flush=True)
        return
    selection = [pending[j * (len(pending) - 1) // n] for j in range(n)]
    warmup = pending[-1]
    samples, results = [], []
    threshold = settings["threshold"]
    modes = ("baseline", "optimized")
    log = work / f"benchmark-{size}-{quant}.log"
    with serve(server, directory, weight, context, batch, log, f"{size} {quant}") as (client, load_seconds, pid):
        state, questions = adapter_inputs(jobs[warmup[1]])
        wire = request_for_adapter(state, {warmup[2]: questions[warmup[2]]})
        for mode in modes:
            client.question(wire, fast=mode == "optimized", threshold=threshold)
        stop = threading.Event()
        telemetry = threading.Thread(target=monitor, args=(pid, {}, stop, samples), daemon=True)
        telemetry.start()
        try:
            for j, (length, i, key) in enumerate(selection):
                state, questions = adapter_inputs(jobs[i])
                wire = request_for_adapter(state, {key: questions[key]})
                record = dict(index=i, case_id=jobs[i]["case_id"], kind=jobs[i]["kind"], key=key)
                for mode in (modes if j % 2 == 0 else modes[::-1]):
                    at = monotonic()
                    answer, profile = client.question(wire, fast=mode == "optimized", threshold=threshold)
                    if profile["prompt_tokens"] != length:
                        raise RuntimeError(f"Benchmark token count mismatch for {key}")
                    record[mode] = dict(profile, noul=answer["noul"], at=at,
                                        flagged=1 - answer["noul"] >= threshold)
                results.append(record)
        finally:
            stop.set()
            telemetry.join()

    summary = {}
    with TemporaryDirectory(dir=base, prefix="benchmark-io-") as scratch:
        for mode in modes:
            measured = [r[mode] for r in results]
            grouped = defaultdict(dict)
            for r in results:
                grouped[r["index"]][r["key"]] = r[mode]
            tick = monotonic()
            for i, group in grouped.items():
                write(Path(scratch) / f"{mode}-{i}.json", group)
            checkpoint_seconds = monotonic() - tick
            seconds = sum(m["seconds"] for m in measured)
            qps = len(measured) / seconds
            durations = {key: mean(m[key] for m in measured) for key in
                         ("tokenize_seconds", "http_seconds", "response_seconds",
                          "server_prompt_seconds", "server_predict_seconds")}
            tick = monotonic()
            print(f"{size} {quant} {mode}: {qps:.2f} questions/s; "
                  f"{sum(m['full_vocab'] for m in measured)}/{n} full-vocabulary replies", flush=True)
            logging_seconds = monotonic() - tick
            total_questions = sum(map(len, lengths))
            active = [sample for sample in samples if any(
                m["at"] <= sample["at"] <= m["at"] + m["seconds"] for m in measured)]
            resources = {name: dict(mean=mean(s[name] for s in active), peak=max(s[name] for s in active))
                         for name in ("vram_mib", "gpu_percent", "server_cpu_percent", "runner_cpu_percent")} if active else {}
            summary[mode] = dict(**durations, mean_seconds=seconds / n,
                                 p95_seconds=quantiles([m["seconds"] for m in measured], n=20)[18],
                                 questions_per_second=qps, estimated_full_seconds=total_questions / qps,
                                 estimated_remaining_seconds=len(pending) / qps,
                                 checkpoint_seconds_per_candidate=checkpoint_seconds / len(grouped),
                                 logging_seconds=logging_seconds,
                                 full_vocab=sum(m["full_vocab"] for m in measured),
                                 fast_fallback=sum(m["fast_fallback"] for m in measured),
                                 resources=resources, resource_samples=len(active),
                                 tcp_connections=sum(m["tcp_connections"] for m in measured))
    max_difference = max(abs(r["baseline"]["noul"] - r["optimized"]["noul"]) for r in results)
    changed = sum(r["baseline"]["flagged"] != r["optimized"]["flagged"] for r in results)
    roots = defaultdict(dict)

    def root_for(key):
        return key.split("::")[0].split("[")[0].split(".")[0]

    for r in results:
        roots[r["index"], root_for(r["key"])][r["key"]] = r
    compared_roots = [group for (i, root), group in roots.items()
                      if group.keys() == {key for key in jobs[i]["questions"] if root_for(key) == root}]
    changed_roots = sum(any(r["baseline"]["flagged"] for r in group.values()) !=
                        any(r["optimized"]["flagged"] for r in group.values()) for group in compared_roots)
    speedup = summary["optimized"]["questions_per_second"] / summary["baseline"]["questions_per_second"]
    accepted = changed == changed_roots == 0 and max_difference <= PROBABILITY_TOLERANCE and speedup > 1.05
    write(base / f"benchmark-{size}-{quant}.json",
          dict(identity=config_identity(current), accepted=accepted, threshold=threshold,
               tolerance=PROBABILITY_TOLERANCE, max_noul_difference=max_difference,
               changed_question_verdicts=changed, speedup=speedup, questions=n, total_questions=total_questions,
               complete_roots=len(compared_roots), changed_root_verdicts=changed_roots,
               load_seconds=load_seconds, hardware=machine, measurements=summary,
               resource_samples=samples, questions_detail=results))
    shutil.copyfile(log, base / log.name)
    print(f"{size} {quant}: speedup {speedup:.2f}x, Δprob max {max_difference:.3g}, "
          f"changed verdicts {changed}; {'accepted' if accepted else 'kept baseline'}", flush=True)


def run_model(settings, size, quant, work, cache, server, jobs, gold, reviews, signatures, machine):
    directory, weight, revision, weight_hash = model_assets(settings, size, quant, work, cache)
    name = f"T-Decision-1-{size} {quant}"
    context, batch, lengths = inference_sizes(directory, jobs, settings.get("context"))
    current = model_config(settings, size, quant, server, directory, weight, revision, weight_hash,
                           context, batch, signatures, machine)
    base = Path(settings["output"])
    output, identity, config = checkpoint_directory(base, size, quant, current)
    benchmark = base / f"benchmark-{size}-{quant}.json"
    evidence = read(benchmark) if benchmark.is_file() else {}
    fast = evidence.get("identity") == config_identity(current) and evidence.get("accepted") is True
    print(f"{name}: transport {'optimized' if fast else 'sequential baseline'}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_file = output / "config.json"
        if config_file.exists():
            if read(config_file) != config:
                raise RuntimeError(f"Incompatible checkpoint: {output}")
        else:
            write(config_file, config)
        checkpoint = output / "checkpoint"
        checkpoint.mkdir(exist_ok=True)
        existing = {}
        for repeat in range(1, settings["repeats"] + 1):
            for i, candidate in enumerate(jobs):
                path = checkpoint / f"{repeat:03}-{i:03}.json"
                if path.exists():
                    row = read(path)
                    require(row["identity"] == identity and row["repeat"] == repeat and row["index"] == i,
                            "checkpoint identity")
                    score_job(candidate, row["answers"])
                    existing[repeat, i] = row
        total = settings["repeats"] * len(jobs)
        total_questions = settings["repeats"] * sum(len(r) for r in lengths)
        finished_questions = sum(len(lengths[i]) for _, i in existing)
        print(f"{name}: restored {len(existing)}/{total} candidates, "
              f"{finished_questions}/{total_questions} questions", flush=True)
        if len(existing) < total:
            log = output / f"llama-{len(existing)}.log"
            local_log = work / "logs" / output.name / log.name
            local_log.parent.mkdir(parents=True, exist_ok=True)
            try:
                with serve(server, directory, weight, context, batch, local_log, name) as (client, load_seconds, pid):
                    print(f"{name}: model load {load_seconds:.2f}s", flush=True)
                    stop, peaks = threading.Event(), {}
                    telemetry = threading.Thread(target=monitor, args=(pid, peaks, stop), daemon=True)
                    telemetry.start()
                    try:
                        if config["smoke"] and not existing:
                            started = monotonic()
                            for kind in ("controlled", "natural"):
                                candidate = next(c for c in jobs if c["kind"] == kind)
                                project_answers(client, candidate)
                            print(f"{name}: warm-up {monotonic() - started:.2f}s", flush=True)
                        for repeat in range(1, settings["repeats"] + 1):
                            for i, candidate in enumerate(jobs):
                                if (repeat, i) in existing:
                                    continue
                                reporting_seconds = 0.0
                                profiles = {}

                                def progress(key, profile):
                                    nonlocal finished_questions, reporting_seconds
                                    tick = monotonic()
                                    if profile["prompt_tokens"] != lengths[i][key]:
                                        raise RuntimeError(f"Rendered token count changed for {key}")
                                    finished_questions += 1
                                    profiles[key] = profile
                                    if finished_questions % 25 == 0:
                                        print(f"{name}: {finished_questions}/{total_questions} questions", flush=True)
                                    reporting_seconds += monotonic() - tick

                                started = monotonic()
                                answers = project_answers(client, candidate, progress,
                                                          fast=fast, threshold=settings["threshold"])
                                row = dict(identity=identity, repeat=repeat, index=i, answers=answers,
                                           case_id=candidate["case_id"], kind=candidate["kind"],
                                           variant=candidate.get("variant"),
                                           seconds=monotonic()-started-reporting_seconds,
                                           transport="optimized" if fast else "baseline",
                                           question_profiles=profiles, progress_seconds=reporting_seconds,
                                           load_seconds=load_seconds, peaks=dict(peaks), session=log.name)
                                tick = monotonic()
                                write(checkpoint / f"{repeat:03}-{i:03}.json", row)
                                checkpoint_seconds = monotonic() - tick
                                existing[repeat, i] = row
                                print(f"{name}: {len(existing)}/{total} candidates; checkpoint {checkpoint_seconds:.3f}s",
                                      flush=True)
                    finally:
                        stop.set()
                        telemetry.join()
            except Exception as error:
                raise RuntimeError(f"{error}; archived log: {log}") from error
            finally:
                export_trace(output, [existing[k] for k in sorted(existing)])
                if local_log.is_file():
                    shutil.copyfile(local_log, log)
        else:
            export_trace(output, [existing[k] for k in sorted(existing)])
        runs = [[existing[repeat, i] for i in range(len(jobs))]
                for repeat in range(1, settings["repeats"] + 1)]
        report = describe(jobs, runs, gold, reviews, settings["threshold"], output)
        report.update(config=config, size_b=float(size.rstrip("B")), hardware=machine,
                      load_seconds_by_session={r["session"]: r["load_seconds"] for r in existing.values()},
                      sampled_peak={k: max(r["peaks"].get(k, 0) for r in existing.values()) or None
                                    for k in ("rss_bytes", "gpu_used_mib")})
        write(output / "report.json", report)
        return report


def comparison(reports, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.metrics import precision_recall_curve, roc_curve

    def metrics(values, keys):
        return {key: values.get(key) for key in keys}

    table = []
    for name, report in reports.items():
        for i, repeat in enumerate(report["repeats"], 1):
            for mode in ("fixed", "selected"):
                threshold = report["fixed_threshold" if mode == "fixed" else "dev_threshold"]
                for scope, values in repeat[mode].items():
                    table.append(dict(model=name, repeat=i, mode=mode, scope=scope, threshold=threshold,
                                      **metrics(values, ("tp", "fp", "fn", "tn", "precision", "recall", "f1",
                                                         "fpr", "pair_success_rate", "clean_document_pass_rate")),
                                      **repeat["ranking"][scope],
                                      **metrics(repeat["calibration"][scope], ("brier", "ece"))))
    frame = pd.DataFrame(table)
    frame.to_csv(output / "comparison.csv", index=False)
    print(frame[frame.scope == "natural_roots"][["model", "repeat", "mode", "threshold", "f1", "fpr"]]
          .to_string(index=False), flush=True)
    fig, axes = plt.subplots(2, 4, figsize=(20, 10), constrained_layout=True)
    pr, roc, thresholds, reliability, sizes, latency, mechanisms, _ = axes.flat
    for name, report in reports.items():
        run = report["repeats"][0]
        scores, truth = zip(*run["scores"]["natural_roots"])
        precision, recall, _ = precision_recall_curve(truth, scores)
        false_positive, true_positive, _ = roc_curve(truth, scores)
        pr.step(recall, precision, where="post", label=name)
        roc.plot(false_positive, true_positive, label=name)
        sweep = pd.read_csv(report["sweep_path"])
        f1 = sweep[sweep.scope == "natural_roots"].groupby("threshold").f1.mean()
        thresholds.plot(f1.index, f1, label=name)
        bins = run["calibration"]["natural_roots"]["bins"]
        reliability.plot([b["mean_score"] for b in bins], [b["empirical_rate"] for b in bins], "o-", label=name)
        quality = mean((r["fixed"]["natural_roots"]["f1"] or 0) for r in report["repeats"])
        if "size_b" in report:
            sizes.scatter(report["size_b"], quality, label=name)
        timed = [r["latency_by_slice"]["natural"]["mean"] for r in report["repeats"]
                 if r["latency_by_slice"]["natural"]]
        if timed:
            latency.scatter(mean(timed), quality, label=name)
        order = sorted(run["mechanisms"])
        mechanisms.plot(order, [mean(r["mechanisms"][key]["recall"] for r in report["repeats"])
                                for key in order], "o-", label=name)
    reliability.plot([0, 1], [0, 1], "k:")
    for ax, title, x, y in (
        (pr, "PR · repeat 1", "Recall", "Precision"), (roc, "ROC · repeat 1", "FPR", "Recall"),
        (thresholds, "Natural threshold sweep", "Threshold", "Mean F1"),
        (reliability, "Calibration · repeat 1", "p(error)", "Observed frequency"),
        (sizes, "Local model sizes", "Parameters (B)", "Natural mean F1"),
        (latency, "Local candidate latency", "Mean seconds/candidate", "Natural mean F1"),
        (mechanisms, "Controlled detection", "Mechanism", "Mean recall"),
    ):
        ax.set(title=title, xlabel=x, ylabel=y)
        ax.grid(alpha=.2)
    mechanisms.tick_params(axis="x", rotation=30)
    axes[1, 3].axis("off")
    axes[1, 3].legend(*pr.get_legend_handles_labels(), loc="center")
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)


def run(settings, stage="experiment", *, allow_build=False):
    started = monotonic()
    output = Path(settings["output"])
    output.mkdir(parents=True, exist_ok=True)
    if stage != "experiment" or settings["models"]:
        # Fail before any compilation or download if this is the wrong Python environment.
        import jinja2  # noqa: F401

        work = Path(settings["work"]).resolve()
        work.mkdir(parents=True, exist_ok=True)
        cache = Path(settings["cache"]) if settings.get("cache") else None
        machine = hardware(work)
        prebuilt = Path(settings["prebuilt_dir"]).resolve() if settings.get("prebuilt_dir") else None
        with (work / "runtime.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            server = build(work, settings["build_jobs"], cache,
                           compile_missing=stage == "runtime" and allow_build, prebuilt=prebuilt)
        print(f"Runtime ready in {monotonic() - started:.2f}s", flush=True)
        if stage == "runtime":
            return 0

    tick = monotonic()
    jobs, gold, reviews, baselines = load_inputs(ROOT)
    signatures = {name: sha(_bundle_source(name)) for name in input_paths()}
    for path in (Path(__file__), ROOT / "archive/scripts/history/t_decision_runtime.py", ROOT / "src/evaluation/audit.py",
                 ROOT / "src/evaluation/semantic.py", ROOT / "src/extraction/rules.py",
                 ROOT / "src/verification/checks.py", ROOT / "archive/scripts/history/run_controlled_probes.py"):
        signatures[str(path.relative_to(ROOT))] = sha(path)
    print(f"Frozen input validation: {monotonic() - tick:.2f}s", flush=True)
    if stage == "smoke":
        saved = output / "smoke-0.8B.json"
        expected = smoke_identity(settings, server, machine, signatures)
        if saved.is_file() and read(saved)["identity"] in [
                expected, *(dict(expected, sha256=hashes) for hashes in legacy_signatures(signatures))]:
            print("Reusing the matching 0.8B smoke result.", flush=True)
            return 0
        smoke_test(settings, work, cache, server, machine, jobs, signatures, output)
        return 0
    if stage == "benchmark":
        if not 50 <= settings.get("benchmark_questions", 80) <= 100:
            raise ValueError("benchmark_questions must be between 50 and 100")
        for size in settings["models"]:
            quant = settings["quant_overrides"].get(size, settings["quantization"])
            benchmark_model(settings, size, quant, work, cache, server, jobs, signatures, machine)
        return 0
    if settings["models"]:
        smoke = output / "smoke-0.8B.json"
        expected = smoke_identity(settings, server, machine, signatures)
        if not smoke.is_file() or read(smoke)["identity"] not in [
                expected, *(dict(expected, sha256=hashes) for hashes in legacy_signatures(signatures))]:
            raise RuntimeError("Run --stage smoke before the experiment with this runtime and configuration.")

    write(output / "dev_requests.json", jobs)
    reports = {}
    tick = monotonic()
    for name, baseline in baselines.items():
        folder = output / name.replace(" ", "-")
        folder.mkdir(exist_ok=True)
        archived = archived_results(jobs, baseline)
        controlled, natural = baseline[2:]
        original, _, _ = collect(jobs, archived, gold, reviews, controlled["config"]["threshold"])
        for field in ("tp", "fp", "fn", "tn", "pair_successes"):
            require(original["controlled_targets"][field] == controlled[field], (name, field))
        result = describe(jobs, [archived], gold, reviews, settings["threshold"], folder)
        result["archived_api"] = dict(
            controlled_elapsed_seconds=controlled.get("elapsed_seconds"),
            controlled_cost=controlled.get("cost_estimate"),
            natural_elapsed_seconds=natural.get("elapsed_seconds"),
            natural_cost=natural.get("cost_comparison"),
            note="Historical run totals may include retries and repair. First-verdict latency unavailable in these traces.",
        )
        write(folder / "report.json", result)
        reports[name] = {**result, "sweep_path": str(folder / "threshold_sweep.csv")}
    print(f"Archived baseline reports: {monotonic() - tick:.2f}s", flush=True)
    incomplete = []
    if settings["models"]:
        failures = {}
        for size in settings["models"]:
            preferred = settings["quant_overrides"].get(size, settings["quantization"])
            choices = list(dict.fromkeys([preferred, *settings["oom_fallback"].get(preferred, [])]))
            for quant in choices:
                name = f"T-Decision-1-{size} {quant}"
                tick = monotonic()
                try:
                    result = run_model(settings, size, quant, work, cache, server, jobs, gold, reviews, signatures, machine)
                except Exception as error:
                    failures[name] = str(error)
                    write(output / "failures.json", failures)
                    logs = sorted(output.glob(f"{size}-{quant}-*/llama-*.log"), key=lambda p: p.stat().st_mtime)
                    # Ignore older logs when an error preceded server startup.
                    detail = str(error)
                    if logs and str(logs[-1]) in detail:
                        detail += logs[-1].read_text()[-12000:]
                    if any(s in detail.lower() for s in ("out of memory", "cudamalloc", "failed to allocate", "allocation failed")):
                        print(f"{name}: OOM; checkpoint retained", flush=True)
                        continue
                    raise
                print(f"{name}: experiment and model report {monotonic() - tick:.2f}s", flush=True)
                folder = next(p.parent for p in output.glob(f"{size}-{quant}-*/config.json")
                              if read(p) == result["config"])
                reports[name] = {**result, "sweep_path": str(folder / "threshold_sweep.csv")}
                break
            else:
                incomplete.append(size)
        write(output / "run_status.json", dict(completed=list(reports), incomplete_sizes=incomplete))
    tick = monotonic()
    comparison(reports, output)
    print(f"Comparison reports: {monotonic() - tick:.2f}s; total {monotonic() - started:.2f}s", flush=True)
    return int(bool(incomplete))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--bundle", type=Path)
    action.add_argument("--config", type=Path)
    action.add_argument("--check", action="store_true")
    parser.add_argument("--stage", choices=("runtime", "smoke", "benchmark", "experiment"), default="experiment")
    parser.add_argument("--model", choices=MODEL_SIZES, help="Run only this size in the experiment stage")
    parser.add_argument("--allow-build", action="store_true", help="Allow compilation when no runtime is compatible")
    args = parser.parse_args()
    if args.allow_build and (not args.config or args.stage != "runtime"):
        parser.error("--allow-build requires --config and --stage runtime")
    if args.bundle:
        bundle(args.bundle)
    elif args.check:
        jobs, gold, reviews, baselines = load_inputs(ROOT)
        for name, baseline in baselines.items():
            totals, _, _ = collect(jobs, archived_results(jobs, baseline), gold, reviews, .8)
            print(name, totals["controlled_targets"]["pair_successes"], totals["natural_roots"])
    else:
        settings = read(args.config)
        if args.model:
            settings["models"] = [args.model]
        raise SystemExit(run(settings, args.stage, allow_build=args.allow_build))
