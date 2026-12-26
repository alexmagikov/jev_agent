"""Paths shared by the experiment and dataset tools."""

from hashlib import file_digest
from pathlib import Path

from versions.v32.prepare import source_path

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "versions/v31"


def registered_path(name):
    """Locate the original bytes for paths sealed before the script reorganization."""
    if name.startswith("configs/"):
        return ROOT / "archive" / name
    if name.startswith("data/v3/"):
        return ROOT / "data/archive" / name.removeprefix("data/")
    return source_path(ROOT, name)


def verify_registered(manifest, message):
    """Check a registration against its frozen files and unchanged project inputs."""
    for line in manifest.read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            with registered_path(name).open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"{message}: {name}")
