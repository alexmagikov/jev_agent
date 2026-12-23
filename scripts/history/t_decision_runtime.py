"""CUDA llama.cpp lifecycle and bridge to T-Tech's native decision client."""
import asyncio
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tarfile
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock
from time import monotonic, sleep
from types import SimpleNamespace
from urllib.request import urlopen

LLAMA_REV = "4c92c5bfb7cab395af9fc0fe0939e34ae5083345"
CUDA_USER_LIBRARY = re.compile(r"lib(?:cudart|cublas(?:Lt)?|nvrtc(?:-builtins)?|nvJitLink|nccl)\.so(?:\..*)?")


def capture(*args):
    return subprocess.check_output(args, text=True).strip()


def hardware(work):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    gpu = capture("nvidia-smi", "-i", "0",
                  "--query-gpu=name,driver_version,memory.total,memory.free,compute_cap",
                  "--format=csv,noheader,nounits")
    import psutil
    ram = psutil.virtual_memory()
    result = dict(gpu=gpu, ram_bytes=ram.total, ram_available_bytes=ram.available,
                  disk_free_bytes=shutil.disk_usage(work).free)
    print(json.dumps(result, indent=2), flush=True)
    name, _, _, _, capability = [v.strip() for v in gpu.split(",")]
    if "T4" not in name or capability != "7.5":
        raise RuntimeError("Select an NVIDIA T4 as GPU 0.")
    return result


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete_on_close=False) as pending:
        with source.open("rb") as stream:
            shutil.copyfileobj(stream, pending, length=8 * 2**20)
        pending.close()
        Path(pending.name).replace(destination)


def server_env(server):
    return {**os.environ, "LD_LIBRARY_PATH": os.pathsep.join(
        p for p in (str(server.parent), os.environ.get("LD_LIBRARY_PATH")) if p)}


def server_probe(server, *args):
    return subprocess.check_output([str(server), *args], stderr=subprocess.STDOUT,
                                   env={**server_env(server), "LD_BIND_NOW": "1"}, text=True, timeout=30)


def cuda_dependencies(server):
    """Resolve the server and its CUDA backend, including separately loaded plugins."""
    libraries = {}
    backends = sorted({p.resolve() for p in server.parent.glob("libggml-cuda.so*")})
    for binary in (server, *backends):
        output = subprocess.check_output(["ldd", str(binary)], env=server_env(server),
                                         stderr=subprocess.STDOUT, text=True, timeout=30)
        if "not found" in output:
            raise RuntimeError(f"Unresolved libraries for {binary}: {output.strip()}")
        for soname, path in re.findall(r"^\s*(\S+)\s+=>\s+(/\S+)\s+\(", output, re.MULTILINE):
            if CUDA_USER_LIBRARY.fullmatch(soname):
                libraries[soname] = Path(path).resolve()
    return libraries


def compatible_server(server):
    if not server.is_file():
        return False
    try:
        cuda_dependencies(server)
        version = re.search(r"version: .*\(build \d+, commit ([0-9a-f]+)\)", server_probe(server, "--version"))
        return (version is not None and len(version[1]) >= 7 and LLAMA_REV.startswith(version[1])
                and re.search(r"CUDA0:\s*.*T4", server_probe(server, "--list-devices")) is not None)
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Runtime rejected: {server}: {error}", flush=True)
        return False


def cpu_flags():
    flags = re.search(r"^flags\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(), re.MULTILINE)
    return set(flags[1].split()) if flags else set()


def publish_runtime(server, archive, work, native_flags, min_cuda=0):
    paths = {p.name: p for p in (server, *sorted(server.parent.glob("*.so*")))
             if not p.name.startswith(("libcuda.so", "libnvidia-"))}
    # CUDA user-space libraries travel with the runtime. libcuda and the NVIDIA
    # driver stay on the host, along with system ABI libraries checked with ldd.
    for soname, library in cuda_dependencies(server).items():
        paths.setdefault(soname, library)
    with TemporaryDirectory(dir=work) as temporary:
        staging = Path(temporary)
        manifest = staging / "runtime.json"
        manifest.write_text(json.dumps(dict(sm=75, native_cpu_flags=native_flags, min_cuda=min_cuda,
                                            sha256={name: file_hash(p) for name, p in paths.items()})))
        package_path = staging / archive.name
        with tarfile.open(package_path, "w") as package:
            for name, path in paths.items():
                # Materialize symlinks to external toolkit paths, while preserving
                # the regular relative SONAME links shipped in the build directory.
                if path.is_symlink() and (path.readlink().is_absolute() or path.resolve().parent != server.parent):
                    path = path.resolve()
                package.add(path, arcname=name, recursive=False)
            package.add(manifest, arcname=manifest.name)
        atomic_copy(package_path, archive)
    print(f"Runtime: saved {archive}", flush=True)


def check_cuda_driver(min_cuda):
    if not min_cuda:
        return
    version = re.search(r"CUDA Version\s*:\s*(\d+)\.(\d+)", capture("nvidia-smi", "--version"))
    if not version or int(version[1]) * 1000 + int(version[2]) * 10 < min_cuda:
        raise ValueError(f"NVIDIA driver cannot JIT the PTX from CUDA {min_cuda // 1000}.{min_cuda % 1000 // 10}")


def verify_prebuilt(server):
    if not compatible_server(server):
        raise RuntimeError(f"Prebuilt runtime failed revision, CUDA or library checks: {server}")
    tool = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    backend = next(iter(sorted(server.parent.glob("libggml-cuda.so*"))), server)
    try:
        for flag in ("--list-elf", "--list-ptx"):
            result = subprocess.run([tool, flag, str(backend)], capture_output=True, text=True,
                                    timeout=60, check=False)
            if re.search(r"\bsm_75\b", result.stdout):
                if flag == "--list-elf":
                    return 0
                # PTX-only builds need a driver that supports the toolkit used
                # by the binary. Device enumeration alone cannot check JIT.
                cudart = next((p for name, p in cuda_dependencies(server).items()
                               if name.startswith("libcudart.so")), None)
                if cudart is None:
                    raise ValueError("Cannot verify the CUDA toolkit version of the PTX-only prebuilt runtime")
                version = subprocess.check_output(
                    [sys.executable, "-c",
                     "import ctypes, sys; version = ctypes.c_int(); "
                     "assert ctypes.CDLL(sys.argv[1]).cudaRuntimeGetVersion(ctypes.byref(version)) == 0; "
                     "print(version.value)", str(cudart)], env=server_env(server), text=True, timeout=30)
                min_cuda = int(version)
                check_cuda_driver(min_cuda)
                return min_cuda
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"Cannot inspect SM 75 kernels with cuobjdump: {error}") from error
    raise RuntimeError(f"Prebuilt runtime has no SM 75 CUDA image: {backend}")


def build(work, jobs, cache=None, *, compile_missing=False, prebuilt=None):
    repo = work / f"llama-{LLAMA_REV}"
    platform_key = "-".join((sys.platform, platform.machine(), *platform.libc_ver()))
    key = f"llama-{LLAMA_REV}-sm75-{platform_key}"
    installed = work / key
    local = installed / "llama-server"
    archive = cache / f"{key}-portable.tar" if cache else None
    if compatible_server(local):
        try:
            manifest = json.loads((installed / "runtime.json").read_text())
            check_cuda_driver(manifest.get("min_cuda", 0))
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            print(f"Runtime cache rejected: {local}: {error}", flush=True)
        else:
            if archive and not archive.is_file():
                publish_runtime(local, archive, work, manifest["native_cpu_flags"], manifest.get("min_cuda", 0))
            print(f"Runtime: local cache {local}", flush=True)
            return local
    server = None
    native_flags = []
    for build_dir in ("build", "build-sm75"):
        directory = repo / build_dir
        candidate = directory / "bin/llama-server"
        cmake_cache = directory / "CMakeCache.txt"
        if not cmake_cache.is_file():
            continue
        flags = cmake_cache.read_text().splitlines()
        if (any(re.fullmatch(r"CMAKE_CUDA_ARCHITECTURES:\w+=75(?:-real)?", line) for line in flags)
                and "GGML_CUDA:BOOL=ON" in flags and compatible_server(candidate)):
            server = candidate
            if "GGML_NATIVE:BOOL=ON" in flags:
                native_flags = sorted(cpu_flags())
            print(f"Runtime: reusing existing build {server}", flush=True)
            if archive is None or archive.is_file():
                return server
            break
    archives = [] if cache is None else list(dict.fromkeys([
        archive, cache / f"{key}.tar",
        *sorted(cache.glob(f"llama-{LLAMA_REV}-sm75-{sys.platform}-{platform.machine()}-*-portable.tar")),
    ]))
    for saved in archives if server is None else ():
        if not saved.is_file():
            continue
        with TemporaryDirectory(dir=work) as temporary:
            staging = Path(temporary)
            try:
                # Read the Drive archive once, directly into local staging.
                with tarfile.open(saved, "r:") as package:
                    manifest = json.load(package.extractfile("runtime.json"))
                    if manifest.get("sm", 75) != 75:
                        raise ValueError("the archive was not built for SM 75")
                    if not set(manifest["native_cpu_flags"]).issubset(cpu_flags()):
                        raise ValueError("the native build requires CPU flags missing on this host")
                    check_cuda_driver(manifest.get("min_cuda", 0))
                    package.extractall(staging / "bin", filter="data")
                files = {path.name: file_hash(path) for path in (staging / "bin").iterdir()
                         if path.name != "runtime.json"}
                if files != manifest["sha256"] or not compatible_server(staging / "bin/llama-server"):
                    raise ValueError("library checksums or server probe failed")
                if installed.exists():
                    installed.replace(staging / "previous")
                (staging / "bin").replace(installed)
            except (KeyError, OSError, tarfile.TarError, ValueError, subprocess.SubprocessError) as error:
                print(f"Runtime cache rejected: {saved}: {error}", flush=True)
                continue
        if "sm" not in manifest:
            publish_runtime(local, archive, work, manifest["native_cpu_flags"])
        print(f"Runtime: restored {saved}", flush=True)
        return local

    min_cuda = 0
    if server is None and prebuilt is not None:
        server = prebuilt / "llama-server"
        min_cuda = verify_prebuilt(server)
        print(f"Runtime: using prebuilt {server}", flush=True)
    if server is None:
        if not compile_missing:
            raise RuntimeError("Compatible CUDA runtime missing. Supply a prebuilt directory or explicitly "
                               "authorize compilation with --stage runtime --allow-build.")
        server = compile_server(repo, jobs)
        if not compatible_server(server):
            raise RuntimeError("The new llama-server failed revision/CUDA compatibility checks.")
    if archive:
        publish_runtime(server, archive, work, native_flags, min_cuda)
    return server


def compile_server(repo, jobs):
    print("Runtime: building llama-server for CUDA SM 75", flush=True)
    if not repo.exists():
        subprocess.run(["git", "init", str(repo)], check=True)
    if subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "HEAD"],
                      capture_output=True, text=True).stdout.strip() != LLAMA_REV:
        subprocess.run(["git", "-C", str(repo), "fetch", "--depth=1",
                        "https://github.com/ggml-org/llama.cpp.git", LLAMA_REV], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", "--detach", "FETCH_HEAD"], check=True)
    directory = repo / "build-sm75"
    server = directory / "bin/llama-server"
    subprocess.run(["cmake", "-S", str(repo), "-B", str(directory), "-DGGML_CUDA=ON",
                    "-DCMAKE_CUDA_ARCHITECTURES=75", "-DCMAKE_BUILD_TYPE=Release",
                    "-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON", "-DGGML_NATIVE=OFF", "-DGGML_CUDA_NCCL=OFF",
                    "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF"], check=True)
    subprocess.run(["cmake", "--build", str(directory), "--parallel", str(jobs),
                    "--target", "llama-server"], check=True)
    return server


def matches_hub_file(path, metadata):
    if not path.is_file() or path.stat().st_size != metadata.size:
        return False
    if metadata.lfs:
        return file_hash(path) == metadata.lfs.sha256
    with path.open("rb") as stream:
        blob = hashlib.sha1(f"blob {metadata.size}\0".encode())
        return hashlib.file_digest(stream, lambda: blob).hexdigest() == metadata.blob_id


def model_files(work, size, quant, revision, cache=None):
    from huggingface_hub import HfApi, snapshot_download
    repo = f"t-tech/T-Decision-1-{size}-GGUF"
    filename = f"T-Decision-1-{size}-{quant}.gguf"
    info = HfApi().model_info(repo, revision=revision, files_metadata=True, token=False)
    files = {f.rfilename: f for f in info.siblings}
    adapter = "src/tdecision_adapter.py"
    if filename not in files:
        raise ValueError(f"{repo}@{info.sha}: {filename} unavailable. GGUF: "
                         f"{[f for f in files if f.endswith('.gguf')]}")
    tokenizer = [f for f in files if f.startswith("tokenizer/")]
    if not tokenizer or adapter not in files:
        raise ValueError(f"Official adapter/tokenizer missing in {repo}@{info.sha}")
    relative = Path("weights") / size / info.sha
    directory = work / relative
    selected = [filename, adapter, *tokenizer]
    missing = [name for name in selected if not matches_hub_file(directory / name, files[name])]
    needed = sum(files[name].size for name in missing)
    if needed and shutil.disk_usage(work).free < needed + 2**30:
        raise RuntimeError(f"Insufficient disk space for {filename}")
    download = []
    for name in missing:
        saved = cache / relative / name if cache else None
        if saved and saved.is_file() and saved.stat().st_size == files[name].size:
            atomic_copy(saved, directory / name)
            if matches_hub_file(directory / name, files[name]):
                continue
            print(f"Model cache rejected: {saved}", flush=True)
        download.append(name)
    if download:
        snapshot_download(repo, revision=info.sha, local_dir=directory, token=False,
                          allow_patterns=download, force_download=True)
        for name in download:
            if not matches_hub_file(directory / name, files[name]):
                raise RuntimeError(f"Hub checksum mismatch: {repo}@{info.sha}/{name}")
    if cache:
        for name in selected:
            saved = cache / relative / name
            if name in download or not saved.is_file() or saved.stat().st_size != files[name].size:
                atomic_copy(directory / name, saved)
    return directory, filename, info.sha, files[filename].lfs.sha256


def request_for_adapter(state, questions):
    # The published text interface accepts strings for state/instructions.
    # Include the criteria verbatim in instructions as well: the Noul format
    # can use fixed answer tokens, unlike Choice with arbitrary labels.
    return {
        "state": json.dumps(state, ensure_ascii=False),
        "questions": {
            key: {"type": question["type"],
                  "instructions": json.dumps(
                      {"instructions": question["instructions"], "criteria": question["criteria"]},
                      ensure_ascii=False),
                  "criteria": question["criteria"]}
            for key, question in questions.items()
        },
    }


def load_adapter(directory):
    spec = importlib.util.spec_from_file_location("official_tdecision", directory / "src/tdecision_adapter.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.TDecisionClient


def prompt_lengths(directory, requests):
    from transformers import AutoTokenizer

    tokenizer_path = directory / "tokenizer"
    # The official text planner only needs the tokenizer and New256 profile.
    # Use it without a server so allocation uses the IDs it actually sends.
    planner = SimpleNamespace(model="T-Decision-1", processor=None, _vllm=False, _llama=True,
                              _tokenizer_lock=Lock(),
                              token_ids=json.loads((tokenizer_path / "new256-profile.json").read_text())["token_ids"],
                              tokenizer=AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True))
    plan = load_adapter(directory)._plan
    return [{key: len(ids) for key, ids in zip(wire["questions"], plan(planner, wire)[0]["input_ids"], strict=True)}
            for wire in requests]


class TDecisionModelClient:
    """Structural implementation of DecisionModelClient.ainvoke."""
    def __init__(self, adapter, name, batch):
        self.adapter = adapter
        self.name = name
        self.batch = batch
        self.timings = []
    def completion(self, args, metrics):
        prompt = args["prompt"]

        def trace(event, info):
            if event == "connection.connect_tcp.complete":
                metrics["tcp_connections"] += 1

        tick = monotonic()
        request = self.adapter._sync.build_request("POST", "/completion", json=args, extensions={"trace": trace})
        response = self.adapter._sync.send(request).raise_for_status()
        metrics["http_seconds"] += monotonic() - tick
        tick = monotonic()
        result = response.json()
        timings = result["timings"]
        if (not isinstance(prompt, list) or not prompt or len(prompt) > self.batch
                or args["cache_prompt"] is not False or result["truncated"] is not False
                or result["tokens_evaluated"] != len(prompt) or timings["prompt_n"] != len(prompt)
                or timings["cache_n"] != 0 or result["tokens_predicted"] != 1):
            raise RuntimeError("llama-server did not evaluate the complete uncached prompt in one microbatch")
        self.timings.append(timings)
        metrics["response_bytes"] += len(response.content)
        metrics["response_seconds"] += monotonic() - tick
        return result

    def question(self, wire, *, fast=False, threshold=0.8):
        """Score one independent question, with an exact legacy fallback."""
        started = monotonic()
        payload, plans = self.adapter._plan(wire)
        [key] = wire["questions"]
        [(ids, args)] = self.adapter._llama_calls(payload)
        metrics = dict(tokenize_seconds=monotonic() - started, http_seconds=0.0, response_seconds=0.0,
                       response_bytes=0, tcp_connections=0, full_vocab=False, fast_fallback=False)
        self.timings.clear()
        if fast:
            # An equal bias cancels in the conditional softmax over the two
            # chosen IDs. The top-k result must contain precisely those IDs.
            value = self.completion(dict(args, n_probs=2, post_sampling_probs=True, temperature=1.0,
                                         top_k=2, samplers=["top_k", "temperature"],
                                         logit_bias=[[token, 64.0] for token in ids]), metrics)
            tick = monotonic()
            positions = value.get("completion_probabilities", [])
            entries = positions[0].get("top_probs", []) if len(positions) == 1 else []
            probabilities = {x["id"]: x["prob"] for x in entries}
            if len(entries) == 2 and probabilities.keys() == set(ids) and all(
                    0 < p <= 1 for p in probabilities.values()):
                options = dict(zip(plans[0][2], ids, strict=True))
                score = probabilities[options["true"]] / math.fsum(probabilities.values())
                if abs(1 - score - threshold) > 1e-5:
                    metrics["response_seconds"] += monotonic() - tick
                    return self.finish_question(score, started, metrics)
            metrics["response_seconds"] += monotonic() - tick
            metrics["fast_fallback"] = True

        while True:
            value = self.completion(args, metrics)
            tick = monotonic()
            [position] = value["completion_probabilities"]
            scores = [(x["logprob"], x["id"]) for x in position["top_logprobs"] if x["id"] in ids]
            if len(scores) == len(ids):
                row = {"meta_info": {"prompt_tokens": value["tokens_evaluated"], "output_token_ids_logprobs": [scores]}}
                answer = self.adapter._answer(payload, plans, [row])["answers"][key]["noul"]
                metrics["response_seconds"] += monotonic() - tick
                return self.finish_question(answer, started, metrics)
            if args["n_probs"] == self.adapter._llama_vocab:
                raise RuntimeError("llama.cpp did not return all requested New256 IDs")
            args = dict(args, n_probs=self.adapter._llama_vocab)
            metrics["full_vocab"] = True
            metrics["response_seconds"] += monotonic() - tick

    def finish_question(self, score, started, metrics):
        return {"noul": score}, dict(metrics, seconds=monotonic() - started,
                                    prompt_tokens=self.timings[0]["prompt_n"], requests=len(self.timings),
                                    server_prompt_seconds=sum(t["prompt_ms"] for t in self.timings) / 1000,
                                    server_predict_seconds=sum(t["predicted_ms"] for t in self.timings) / 1000)

    def decide(self, state, questions, progress=None, *, fast=False, threshold=0.8):
        wire = request_for_adapter(state, questions)
        answers = {}
        # Submit in order within one candidate, with a single active server slot.
        for key, question in wire["questions"].items():
            answers[key], profile = self.question({"state": wire["state"], "questions": {key: question}},
                                                  fast=fast, threshold=threshold)
            if progress:
                progress(key, profile)
        return {"answers": answers}

    async def ainvoke(self, state, questions, response_model):
        result = await asyncio.to_thread(self.decide, state.model_dump(mode="json", by_alias=True),
                                         questions.model_dump(mode="json", by_alias=True))
        return response_model.model_validate(result)


def server_arguments(server, weights, context, batch):
    # llama.cpp routes model-loader INFO through the trace threshold (issue #23291).
    return [str(server), "--model", str(weights), "--alias", "T-Decision-1",
            "--host", "127.0.0.1", "--ctx-size", str(context), "--batch-size", str(batch),
            "--ubatch-size", str(batch), "--parallel", "1", "--no-cache-prompt", "--cache-ram", "0",
            "--no-context-shift", "--fit", "off", "--device", "CUDA0",
            "--kv-offload", "--n-gpu-layers", "999", "--flash-attn", "on", "-lv", "4"]


def check_server_log(log_path, context, batch):
    log = log_path.read_text(errors="replace")
    layers = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
    buffer = re.search(r"\bCUDA0\s+model buffer size\s*=\s*([\d.]+) MiB", log)
    if not layers or int(layers[1]) == 0 or layers[1] != layers[2] or not buffer or float(buffer[1]) <= 0:
        raise RuntimeError(f"Full CUDA layer offload was not confirmed. Inspect {log_path}")
    for field, minimum in (("n_ctx_slot", context), ("n_batch", batch), ("n_ubatch", batch)):
        match = re.search(rf"\b{field}\s*=\s*(\d+)", log)
        if not match or int(match[1]) < minimum:
            raise RuntimeError(f"Effective {field} is below {minimum}. Inspect {log_path}")
    if not re.search(r"\bcausal_attn\s*=\s*0\b", log):
        raise RuntimeError(f"Bidirectional attention was not confirmed. Inspect {log_path}")
    print(f"CUDA0: offloaded {layers[1]}/{layers[2]} layers, {buffer[1]} MiB of weights; "
          f"context={context}, batch=ubatch={batch}", flush=True)


@contextmanager
def serve(server, directory, filename, context, batch, log_path, name):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    args = server_arguments(server, directory / filename, context, batch) + ["--port", str(port)]
    started = monotonic()
    with log_path.open("w") as log, subprocess.Popen(
            args, stdout=log, stderr=log, env=server_env(server)) as process:
        client = None
        try:
            while True:
                if process.poll() is not None or monotonic() - started > 300:
                    raise RuntimeError(f"llama-server failed to load; inspect {log_path}")
                try:
                    with urlopen(url + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    sleep(0.5)
            load_seconds = monotonic() - started
            check_server_log(log_path, context, batch)
            client = load_adapter(directory)(url=url, model_path=str(directory / "tokenizer"), backend="llama")
            yield TDecisionModelClient(client, name, batch), load_seconds, process.pid
        except Exception as error:
            raise RuntimeError(f"{error}; llama-server log: {log_path}") from error
        finally:
            try:
                if client is not None:
                    client.close()
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
