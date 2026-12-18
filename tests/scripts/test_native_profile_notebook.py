"""The native profile notebook: its pin, its order, and the calls it makes into the helper."""

# ruff: noqa: PT018
from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

from scripts import native_profile as helper

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = "notebooks/native-profile.ipynb"
PIN = re.compile(r'COMMIT = "([0-9a-f]{40})"')
#: Files the notebook runs from its pinned commit.
PINNED_FILES = (
    "scripts/native_profile.py",
    "scripts/native_module_release.py",
    "scripts/native_module_artifact.py",
    "packages/team-dataset/scripts/mc-generations.ts",
    "packages/team-dataset/src/throughput/generation-launcher.ts",
    ".github/workflows/native-module-release.yml",
)


def _cells() -> list[dict[str, object]]:
    cells: list[dict[str, object]] = json.loads((ROOT / NOTEBOOK_PATH).read_text())["cells"]
    return cells


def _code(index: int) -> str:
    return "".join(str(line) for line in _cells()[index]["source"])  # type: ignore[attr-defined]


def _all_code() -> list[tuple[int, str]]:
    return [(i, _code(i)) for i, c in enumerate(_cells()) if c["cell_type"] == "code"]


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)


def _pin() -> str:
    found = PIN.search(_code(0))
    assert found is not None, "the first cell pins a full commit"
    return found[1]


def test_the_notebook_is_a_notebook_for_a_gpu_runtime() -> None:
    doc = json.loads((ROOT / NOTEBOOK_PATH).read_text())
    assert doc["nbformat"] == 4
    assert doc["metadata"]["accelerator"] == "GPU"
    ids = [c["id"] for c in doc["cells"]]
    assert len(ids) == len(set(ids))
    assert all(c.get("outputs", []) == [] for c in doc["cells"] if c["cell_type"] == "code")


def test_the_notebook_pins_a_full_commit_and_names_its_parameters_in_the_first_cell() -> None:
    assert len(_pin()) == 40
    first = _code(0)
    for name in (
        "REPO",
        "GAMES",
        "WARM",
        "REPEATS",
        "VARIANTS",
        "NATIVE_THREADS",
        "SHOWDOWN_PROCESSES",
        "PROFILE",
    ):
        assert re.search(rf"^{name} = ", first, re.MULTILINE), name
    tree = ast.parse(first)
    values: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            values[node.targets[0].id] = ast.literal_eval(node.value)
    assert values["REPO"] == "piglor/areneon"
    helper.parse_variants(values["VARIANTS"])
    assert values["GAMES"] >= 1280 and values["GAMES"] % 4 == 0


def test_the_doc_names_the_release_of_the_pinned_commit_and_claims_no_other_default() -> None:
    doc = (ROOT / "docs/colab-native-profile.md").read_text()
    assert f"native-module-{_pin()[:12]}" in doc, "the doc names the release the pin installs"
    assert "added the notebook" not in doc, "the doc does not name the default commit by history"


def test_the_notebook_pin_is_in_the_history_of_head() -> None:
    pin = _pin()
    if _git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("shallow or no git history: the pin cannot be checked")
    if _git("cat-file", "-e", f"{pin}^{{commit}}").returncode != 0:
        pytest.skip("the pinned commit is not fetched in this checkout")
    assert _git("merge-base", "--is-ancestor", pin, "HEAD").returncode == 0, (
        "the pin is not an ancestor of HEAD"
    )


def _imports() -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    for index, source in _all_code():
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                out += [(index, node.lineno, a.name) for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                out += [(index, node.lineno, f"{node.module}.{a.name}") for a in node.names]
    return sorted(out)


def test_the_notebook_imports_only_the_standard_library_helper_and_only_after_the_clone() -> None:
    clone = [
        (i, n)
        for i, source in _all_code()
        for n, line in enumerate(source.splitlines(), 1)
        if "git fetch" in line
    ]
    assert len(clone) == 1, "one cell fetches the pinned commit"
    project = [
        (c, n, m) for c, n, m in _imports() if m.startswith(("areneon", "scripts", "tests", "ml"))
    ]
    assert [m for _, _, m in project] == ["scripts.native_profile"], (
        "the helper is the only project module the notebook imports"
    )
    for cell, line, module in project:
        assert (cell, line) > clone[0], f"{module} is imported before the clone"


def test_the_runtime_is_refused_before_anything_is_installed() -> None:
    order = [
        (i, n, line) for i, source in _all_code() for n, line in enumerate(source.splitlines(), 1)
    ]
    first = {
        key: next(((i, n) for i, n, line in order if key in line), None)
        for key in ("np.require_vcpus(", "np.setup_steps(", "np.install_node(", "np.fetch_dataset(")
    }
    assert all(v is not None for v in first.values()), first
    gate = first["np.require_vcpus("]
    assert gate is not None
    for key in ("np.setup_steps(", "np.install_node(", "np.fetch_dataset("):
        later = first[key]
        assert later is not None and gate < later, f"{key} runs before the vCPU check"


def _calls() -> list[tuple[str, list[str]]]:
    found = []
    for _, source in _all_code():
        for node in ast.walk(ast.parse(source)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "np"
            ):
                found.append((node.func.attr, [k.arg for k in node.keywords if k.arg is not None]))
    return found


def _definitions(text: str) -> dict[str, set[str] | None]:
    out: dict[str, set[str] | None] = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef):
            args = node.args
            names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
            out[node.name] = None if args.kwarg is not None else names
        elif isinstance(node, ast.ClassDef):
            out[node.name] = None
    return out


def test_the_notebook_calls_only_what_the_working_tree_helper_defines() -> None:
    defined = _definitions((ROOT / "scripts/native_profile.py").read_text())
    calls = _calls()
    assert calls, "the notebook calls the helper"
    for function, keywords in calls:
        assert function in defined, f"np.{function} is not defined"
        accepted = defined[function]
        assert accepted is None or set(keywords) <= accepted, f"np.{function}({keywords})"


def test_the_pinned_commit_has_every_file_function_and_keyword_the_notebook_needs() -> None:
    pin = _pin()
    if _git("cat-file", "-e", f"{pin}^{{commit}}").returncode != 0:
        pytest.skip("the pinned commit is not fetched in this checkout")
    for path in PINNED_FILES:
        assert _git("cat-file", "-e", f"{pin}:{path}").returncode == 0, (
            f"{path} is not in the pinned commit"
        )
    defined = _definitions(_git("show", f"{pin}:scripts/native_profile.py").stdout)
    for function, keywords in _calls():
        assert function in defined, f"np.{function} is not in the pinned commit"
        accepted = defined[function]
        if accepted is not None:
            assert not sorted(set(keywords) - accepted), (
                f"the pinned np.{function} does not take {keywords}"
            )
    assert (
        "shared-machine"
        in _git("show", f"{pin}:packages/team-dataset/src/throughput/generation-launcher.ts").stdout
    )


def test_the_notebook_prints_one_result_block_and_deletes_what_it_made() -> None:
    text = (ROOT / NOTEBOOK_PATH).read_text()
    assert text.count("=== RESULT JSON BEGIN ===") == 1
    assert text.count("=== RESULT JSON END ===") == 1
    assert "np.compact(" in text
    assert "np.delete_weights(" in text
    last = _code(len(_cells()) - 1)
    assert "np.delete_weights(" in last, "the weights are deleted in the last cell"


def test_the_notebook_text_is_usage_only_and_carries_no_key() -> None:
    text = (ROOT / NOTEBOOK_PATH).read_text()
    assert not re.search(r"ADR-?\d|#\d{3,}|redmine|private-data/|ticket", text, re.IGNORECASE)
    assert not re.search(r"(token|secret|password|api[_-]?key)", text, re.IGNORECASE)
    assert "Synthetic data only" in text
