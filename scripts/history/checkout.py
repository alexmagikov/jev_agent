"""Restore the original module paths in a separate directory for registered runs."""

import argparse
import shutil
from pathlib import Path

from scripts.shared.paths import FROZEN, ROOT
from versions.v32.prepare import verify


def checkout(output: Path):
    # Verify both manifests before creating the destination.
    manifests = ROOT / "versions/v32"
    verify(ROOT, manifests / "base-source.sha256", use_archive=True)
    verify(ROOT, manifests / "release.sha256")

    output.mkdir(parents=True)
    for name in ("src", "data", "prompts", "configs", "docs", "versions/v32"):
        shutil.copytree(ROOT / name, output / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(FROZEN, output, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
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
