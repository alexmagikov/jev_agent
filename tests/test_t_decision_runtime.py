import pytest

from archive.scripts.history import t_decision_runtime as runtime
from archive.scripts.history.t_decision_runtime import check_server_log, server_arguments


OFFLOAD = "load_tensors: offloaded 25/25 layers to GPU"
CUDA_BUFFER = "load_tensors:        CUDA0 model buffer size =   820.25 MiB"
CONTEXT = (
    "llama_context: n_batch               = 2244",
    "llama_context: n_ubatch              = 2244",
    "llama_context: causal_attn           = 0",
    "srv  load_model: initializing, n_slots = 1, n_ctx_slot = 2304, kv_unified = 'false'",
)


def test_server_arguments_enable_cuda_offload_logging():
    args = server_arguments("llama-server", "model.gguf", context=2246, batch=2244)
    assert "-lv" in args
    assert args[args.index("-lv") + 1] == "4"


@pytest.mark.parametrize("prefix", ["", "0.30.914.878 I "])
def test_check_server_log_accepts_pinned_offload_format(tmp_path, prefix):
    log = tmp_path / "llama-server.log"
    log.write_text("".join(f"{prefix}{line}\n" for line in (OFFLOAD, CUDA_BUFFER, *CONTEXT)))

    check_server_log(log, context=2246, batch=2244)


@pytest.mark.parametrize(("layers", "buffer"), [
    ("", CUDA_BUFFER),
    ("load_tensors: offloaded 24/25 layers to GPU", CUDA_BUFFER),
    (OFFLOAD, "load_tensors: CPU model buffer size = 820.25 MiB"),
    (OFFLOAD, "load_tensors: CUDA0 model buffer size = 0.00 MiB"),
])
def test_check_server_log_requires_full_cuda_offload(tmp_path, layers, buffer):
    log = tmp_path / "llama-server.log"
    log.write_text("\n".join((layers, buffer, *CONTEXT)))

    with pytest.raises(RuntimeError, match="Full CUDA layer offload was not confirmed"):
        check_server_log(log, context=2246, batch=2244)


def test_runtime_cache_restores_local_build_and_cuda_libraries(tmp_path, monkeypatch):
    work = tmp_path / "session-1"
    new_session = tmp_path / "session-2"
    new_session.mkdir()
    cache = tmp_path / "drive-cache"
    cmake_dir = work / f"llama-{runtime.LLAMA_REV}/build"
    server = cmake_dir / "bin/llama-server"
    server.parent.mkdir(parents=True)
    server.write_bytes(b"server")
    (cmake_dir / "CMakeCache.txt").write_text(
        "CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=75\nGGML_CUDA:BOOL=ON\n"
    )
    (server.parent / "libggml-cuda.so").write_bytes(b"backend")
    cuda = tmp_path / "libcudart.so.12"
    cuda.write_bytes(b"cuda runtime")
    monkeypatch.setattr(runtime, "compatible_server", lambda path: path.is_file())
    monkeypatch.setattr(runtime, "cuda_dependencies", lambda _: {cuda.name: cuda})

    assert runtime.build(work, 2, cache) == server
    cuda.unlink()
    restored = runtime.build(new_session, 2, cache)

    assert restored.read_bytes() == b"server"
    assert (restored.parent / "libggml-cuda.so").read_bytes() == b"backend"
    assert (restored.parent / cuda.name).read_bytes() == b"cuda runtime"


def test_missing_runtime_requires_explicit_build_permission(tmp_path, monkeypatch):
    server = tmp_path / "llama-server"
    calls = []

    def compile_server(repo, jobs):
        calls.append((repo, jobs))
        server.touch()
        return server

    monkeypatch.setattr(runtime, "compile_server", compile_server)
    monkeypatch.setattr(runtime, "compatible_server", lambda path: path.is_file())
    with pytest.raises(RuntimeError, match="--allow-build"):
        runtime.build(tmp_path, 2)
    assert calls == []

    assert runtime.build(tmp_path, 2, compile_missing=True) == server
    assert len(calls) == 1


def test_cuda_backend_missing_library_rejects_runtime(tmp_path, monkeypatch):
    server = tmp_path / "llama-server"
    backend = tmp_path / "libggml-cuda.so"
    for path in (server, backend):
        path.touch()

    def ldd(args, **kwargs):
        assert args[0] == "ldd"
        return "\tlibcublas.so.12 => not found\n" if args[1] == str(backend) else ""

    monkeypatch.setattr(runtime.subprocess, "check_output", ldd)

    assert not runtime.compatible_server(server)


def test_prebuilt_requires_sm75(tmp_path, monkeypatch):
    server = tmp_path / "llama-server"
    monkeypatch.setattr(runtime, "compatible_server", lambda _: True)
    monkeypatch.setattr(runtime.subprocess, "run",
                        lambda *args, **kwargs: runtime.subprocess.CompletedProcess(args, 0, stdout="kernel.sm_80.cubin"))

    with pytest.raises(RuntimeError, match="no SM 75 CUDA image"):
        runtime.verify_prebuilt(server)


def test_model_revision_stays_pinned_across_sessions(tmp_path, monkeypatch):
    from archive.scripts.history import t_decision_experiment as experiment

    calls = []

    def model_files(work, size, quant, revision, cache):
        calls.append(revision)
        return work, "model.gguf", "resolved-sha", "weight-digest"

    monkeypatch.setattr(experiment, "model_files", model_files)
    settings = {"output": str(tmp_path), "revisions": {}}
    for session in ("old", "new"):
        experiment.model_assets(settings, "4B", "Q8_0", tmp_path / session, None)

    assert calls == ["main", "resolved-sha"]


@pytest.mark.parametrize(("fast_probs", "expected_calls"), [
    ([(101, .9), (102, .1)], [2]),
    ([(101, .8), (102, .2)], [2, 256, 1000]),
    ([(101, .9), (103, .1)], [2, 256, 1000]),
])
def test_targeted_transport_preserves_label_order_and_falls_back(fast_probs, expected_calls):
    from math import log
    from types import SimpleNamespace

    calls = []

    class Client:
        def build_request(self, method, path, *, json, extensions):
            return json

        def send(self, body):
            calls.append(body["n_probs"])
            assert body["prompt"] == [10, 11] and body["cache_prompt"] is False
            if body["post_sampling_probs"]:
                assert body["logit_bias"] == [[101, 64.0], [102, 64.0]]
                position = {"top_probs": [{"id": t, "prob": p} for t, p in fast_probs]}
            else:
                scores = [(101, .09)] if body["n_probs"] < 1000 else [(101, .09), (102, .01)]
                position = {"top_logprobs": [{"id": t, "logprob": log(p)} for t, p in scores]}
            value = dict(tokens_evaluated=2, tokens_predicted=1, truncated=False,
                         timings=dict(prompt_n=2, cache_n=0, prompt_ms=200, predicted_ms=0),
                         completion_probabilities=[position])
            return SimpleNamespace(raise_for_status=lambda: SimpleNamespace(json=lambda: value, content=b"..."))

    def answer(payload, plans, rows):
        assert len(rows[0]["meta_info"]["output_token_ids_logprobs"][0]) == 2
        return {"answers": {"q": {"noul": .1}}}

    adapter = SimpleNamespace(
        _sync=Client(), _llama_vocab=1000,
        _plan=lambda _: ({}, [("q", "noul", {"false": "no", "true": "yes"})]),
        _llama_calls=lambda _: [([101, 102], dict(prompt=[10, 11], cache_prompt=False,
                                                   n_probs=256, post_sampling_probs=False))],
        _answer=answer,
    )
    result, profile = runtime.TDecisionModelClient(adapter, "test", 2).question(
        {"questions": {"q": {}}}, fast=True)

    assert result["noul"] == pytest.approx(.1)
    assert calls == expected_calls
    assert profile["server_prompt_seconds"] == pytest.approx(.2 * len(calls))


def test_known_legacy_checkpoint_is_reused_and_mismatches_fail_closed(tmp_path):
    from archive.scripts.history import t_decision_experiment as experiment

    config = {"threshold": .8, "sha256": {"inputs.json": "same",
                                        "archive/scripts/history/t_decision_experiment.py": "new"}}
    old = dict(config, sha256=next(experiment.legacy_signatures(config["sha256"])))
    identity = experiment.config_identity(old)
    existing = tmp_path / f"2B-Q8_0-{identity[:16]}"
    (existing / "checkpoint").mkdir(parents=True)
    experiment.write(existing / "config.json", old)
    experiment.write(existing / "checkpoint/001-000.json", {"identity": identity})

    assert experiment.checkpoint_directory(tmp_path, "2B", "Q8_0", config) == (existing, identity, old)
    with pytest.raises(RuntimeError, match="different inputs or runtime"):
        experiment.checkpoint_directory(tmp_path, "2B", "Q8_0", dict(config, threshold=.81))
