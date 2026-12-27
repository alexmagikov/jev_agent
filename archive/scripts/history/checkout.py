"""Restore the original module paths in a separate directory for registered runs."""

import argparse
import shutil
from pathlib import Path

from scripts.shared.paths import FROZEN, REGISTERED, ROOT, VERSIONS, verify_registered


def checkout(output: Path):
    # Verify both manifests before creating the destination.
    manifests = VERSIONS / "v32"
    for name in ("base-source.sha256", "release.sha256"):
        verify_registered(manifests / name, name)

    output.mkdir(parents=True)
    sources = {"data": "data", "docs": "docs",
               "prompts/versions": "archive/prompts", "configs": "archive/configs",
               "versions/v32": "archive/versions/v32"}
    for name, source in sources.items():
        shutil.copytree(ROOT / source, output / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "archive/docs", output / "docs", dirs_exist_ok=True)
    for folder in (output / "data/archive").iterdir():
        if folder.is_dir():
            folder.rename(output / "data" / folder.name)
    for folder in (FROZEN, REGISTERED):
        shutil.copytree(folder, output, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("pyproject.toml", "uv.lock", "README.md", "LICENSE"):
        shutil.copyfile(ROOT / name, output / name)

    # Archived inputs can be large. Link them individually so new runs stay local.
    (output / "experiments").mkdir()
    if (ROOT / "experiments").is_dir():
        for path in (ROOT / "experiments").iterdir():
            if path.name != "dev-smoke":
                (output / "experiments" / path.name).symlink_to(path, target_is_directory=path.is_dir())
    (output / "experiments/dev-smoke").mkdir()
    return output.resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(checkout(parser.parse_args().output))


if __name__ == "__main__":
    main()
