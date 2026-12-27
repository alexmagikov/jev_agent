import ast
import json
import shutil
import zipfile
from pathlib import Path

import pytest


def extraction_block():
    notebook = Path(__file__).resolve().parents[1] / "notebooks/t_decision_experiment.ipynb"
    cell = next(cell for cell in json.loads(notebook.read_text())["cells"] if cell["id"] == "td-04")
    tree = ast.parse("".join(cell["source"]))
    block = next(node for node in tree.body if isinstance(node, ast.If)
                 and ast.unparse(node.test) == "root.is_file()")
    return compile(ast.Module(body=[block], type_ignores=[]), str(notebook), "exec")


@pytest.mark.parametrize("prefix", ["", "jev-agent/"])
def test_notebook_extracts_project_root(tmp_path, prefix):
    archive_path = tmp_path / "bundle.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(prefix + "archive/scripts/history/t_decision_experiment.py", "# runner")
        archive.writestr(prefix + "src/verification/checks.py", "# verifier")
        archive.writestr(prefix + "data/form_templates.json", "{}")
    namespace = dict(root=archive_path, work=tmp_path, Path=Path, zipfile=zipfile, shutil=shutil)

    exec(extraction_block(), namespace)

    extracted = namespace["root"]
    assert (extracted / "archive/scripts/history/t_decision_experiment.py").is_file()
    assert (extracted / "src/verification/checks.py").is_file()
    assert (extracted / "data/form_templates.json").is_file()


def test_notebook_reports_old_bundle_clearly(tmp_path):
    archive_path = tmp_path / "old.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("scripts/t_decision_experiment.py", "# old runner")

    with pytest.raises(ValueError, match="Select the updated Colab bundle in REPOSITORY"):
        exec(extraction_block(), dict(root=archive_path, work=tmp_path, Path=Path,
                                      zipfile=zipfile, shutil=shutil))
