"""Paths shared by the experiment and dataset tools."""

from hashlib import file_digest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSIONS = ROOT / "archive/versions"
FROZEN = VERSIONS / "v31"
REGISTERED = VERSIONS / "registered"


def registered_path(name):
    """Locate the original bytes for paths sealed before the script reorganization."""
    for folder in (REGISTERED, FROZEN):
        if (folder / name).is_file():
            return folder / name
    if name.startswith("docs/") and (ROOT / "archive" / name).is_file():
        return ROOT / "archive" / name
    if name.startswith(("configs/", "versions/")):
        return ROOT / "archive" / name
    if name.startswith(("data/v3/", "data/v3.2/")):
        return ROOT / "data/archive" / name.removeprefix("data/")
    return ROOT / name


def verify_registered(manifest, message):
    """Check a registration against its frozen files and unchanged project inputs."""
    for line in manifest.read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            with registered_path(name).open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"{message}: {name}")
