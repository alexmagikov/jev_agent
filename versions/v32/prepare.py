"""Materialize the isolated v3.2 runtime from a checked v3.1 source tree."""

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "versions/v32/base-source.sha256"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_path(root, name):
    archived = root / "versions/v31" / name
    return archived if archived.is_file() else root / name


def verify(root, manifest, *, use_archive=False):
    relative_paths = []
    for line in manifest.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        path = source_path(root, name) if use_archive else root / name
        if sha256(path) != digest:
            raise ValueError(f"{manifest.name}: source digest mismatch for {name}")
        relative_paths.append(name)
    return relative_paths


def materialize(output, contract="3.2", *, base_root=ROOT):
    base_files = verify(base_root, BASE, use_archive=True)
    release = ROOT / "versions/v32/release.sha256"
    release_files = verify(ROOT, release)
    patch = ROOT / "versions/v32/runtime.patch"
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    files = {name: source_path(base_root, name) for name in base_files}
    files.update({name: ROOT / name for name in [*release_files, str(release.relative_to(ROOT))]})
    for name, source in files.items():
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    command = ["patch", "--batch", "--forward", "--fuzz=0", "-p1"]
    if contract == "3.2":
        subprocess.run([*command, "-i", str(patch)], cwd=output, check=True)
    else:
        # E2 uses the Messages accounting adaptation with the historical prompts and field rules.
        diff = patch.read_text()
        start = diff.index("--- a/scripts/final_study_transport.py\n")
        end = diff.index("\n--- a/", start) + 1
        subprocess.run(command, input=diff[start:end], text=True, cwd=output, check=True)
    usage_patch = ROOT / "versions/v32/usage-only.patch"
    subprocess.run([*command, "-i", str(usage_patch)], cwd=output, check=True)
    subprocess.run([*command, "-i", str(ROOT / "versions/v32/provider-rate.patch")], cwd=output, check=True)
    if contract == "3.2":
        subprocess.run([*command, "-i", str(ROOT / "versions/v32/final-runner.patch")], cwd=output, check=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contract", choices=("3.1", "3.2"), default="3.2")
    parser.add_argument("--base-root", type=Path, default=ROOT,
                        help="Directory holding the exact files in base-source.sha256")
    args = parser.parse_args()
    print(materialize(args.output, args.contract, base_root=args.base_root))
