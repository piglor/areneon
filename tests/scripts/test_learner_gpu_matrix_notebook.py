"""The GPU matrix notebook: its pin, its install order and the calls it makes."""

from __future__ import annotations

import ast
import json
import re
import subprocess
from typing import Any

import pytest

from scripts import learner_benchmark_matrix as matrix
from scripts import learner_production_benchmark as lp

ROOT = matrix.ROOT
NOTEBOOK = ROOT / "notebooks" / "learner-gpu-matrix.ipynb"
PIN = re.compile(r'COMMIT = "([0-9a-f]{40})"')
#: What the notebook calls its imports (module alias to the repo path of the module).
MODULES = {
    "req": "scripts/learner_benchmark_requirements.py",
    "lb": "scripts/learner_benchmark.py",
    "lp": "scripts/learner_production_benchmark.py",
    "matrix": "scripts/learner_benchmark_matrix.py",
}


def _cells() -> list[dict[str, object]]:
    cells: list[dict[str, object]] = json.loads(NOTEBOOK.read_text())["cells"]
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


def _parameters() -> dict[str, Any]:
    values: dict[str, Any] = {}
    for node in ast.parse(_code(0)).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            values[node.targets[0].id] = ast.literal_eval(node.value)
    return values


def test_the_notebook_is_a_gpu_notebook_with_no_stored_output() -> None:
    doc = json.loads(NOTEBOOK.read_text())
    assert doc["nbformat"] == 4
    assert doc["metadata"]["accelerator"] == "GPU"
    ids = [c["id"] for c in doc["cells"]]
    assert len(ids) == len(set(ids))
    assert all(c.get("outputs", []) == [] for c in doc["cells"] if c["cell_type"] == "code")


def test_the_first_cell_pins_a_commit_and_holds_valid_parameters() -> None:
    assert len(_pin()) == 40
    values = _parameters()
    assert values["REPO"] == "https://github.com/piglor/areneon"
    assert values["PROFILE"] in matrix.PROFILES
    matrix.build_cases(values["PROFILE"], values["LOADERS"])
    assert values["PLACEMENT"] in lp.PLACEMENTS
    assert values["MODEL"] in ("public", "tiny")
    assert values["BUDGET_MINUTES"] > 0
    assert values["ITERATIONS"] >= 1
    assert values["WARMUP"] >= 1, "the first case must not pay a cold start in a timed run"


def test_the_notebook_pin_is_in_the_history_of_head() -> None:
    pin = _pin()
    if _git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("shallow or no git history: the pin cannot be checked")
    if _git("cat-file", "-e", f"{pin}^{{commit}}").returncode != 0:
        pytest.skip("the pinned commit is not fetched in this checkout")
    assert _git("merge-base", "--is-ancestor", pin, "HEAD").returncode == 0, (
        "the pinned commit is not an ancestor of HEAD"
    )


DOC = ROOT / "docs" / "colab-learner-gpu-matrix.md"


def test_the_doc_names_the_notebook_pin() -> None:
    assert f"`{_pin()}`" in DOC.read_text(), "the doc's default commit is not the notebook's pin"


def test_the_notebook_pin_is_on_main() -> None:
    pin = _pin()
    if _git("rev-parse", "--verify", "-q", "origin/main").returncode != 0:
        pytest.skip("origin/main is not fetched in this checkout")
    if _git("cat-file", "-e", f"{pin}^{{commit}}").returncode != 0:
        pytest.skip("the pinned commit is not fetched in this checkout")
    assert _git("merge-base", "--is-ancestor", pin, "origin/main").returncode == 0, (
        "the pinned commit is not on main"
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


def _line_of(needle: str) -> tuple[int, int]:
    found = [
        (i, n)
        for i, source in _all_code()
        for n, line in enumerate(source.splitlines(), 1)
        if needle in line
    ]
    assert len(found) == 1, f"{needle!r} is in exactly one place"
    return found[0]


def test_the_project_is_imported_after_the_clone_and_the_heavy_modules_after_the_install() -> None:
    clone = _line_of("git fetch")
    install = _line_of('"uv", "pip", "install"')
    assert _line_of('"pip", "install", "-q", "uv"') < install
    standard_library_only = (
        "scripts.learner_benchmark_requirements",
        "scripts.learner_benchmark_matrix",
    )
    for cell, line, module in _imports():
        if not module.startswith(("areneon", "scripts", "tests", "ml")):
            continue
        assert (cell, line) > clone, f"{module} is imported before the clone"
        if not module.startswith(standard_library_only):
            assert (cell, line) > install, f"{module} is imported before the install"
    assert any(m.startswith("scripts.learner_production_benchmark") for _, _, m in _imports())


def test_the_checkout_is_checked_against_the_pin() -> None:
    assert "== COMMIT" in "\n".join(source for _, source in _all_code())


def _calls() -> list[tuple[str, str, list[str]]]:
    found = []
    for _, source in _all_code():
        for node in ast.walk(ast.parse(source)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in MODULES
            ):
                keywords = [k.arg for k in node.keywords if k.arg is not None]
                found.append((node.func.value.id, node.func.attr, keywords))
    return found


def _definitions(text: str) -> dict[str, set[str] | None]:
    out: dict[str, set[str] | None] = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef):
            args = node.args
            names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
            out[node.name] = None if args.kwarg is not None else names
    return out


def test_the_notebook_calls_functions_the_working_tree_defines() -> None:
    calls = _calls()
    assert {alias for alias, *_ in calls} == set(MODULES)
    for alias, function, keywords in calls:
        defined = _definitions((ROOT / MODULES[alias]).read_text())
        assert function in defined, f"{alias}.{function} is not defined"
        accepted = defined[function]
        assert accepted is None or set(keywords) <= accepted, f"{alias}.{function}({keywords})"


def test_the_pinned_commit_has_every_function_and_keyword_the_notebook_calls() -> None:
    pin = _pin()
    if _git("cat-file", "-e", f"{pin}^{{commit}}").returncode != 0:
        pytest.skip("the pinned commit is not fetched in this checkout")
    for alias, path in MODULES.items():
        shown = _git("show", f"{pin}:{path}")
        assert shown.returncode == 0, f"{path} is not in the pinned commit"
        defined = _definitions(shown.stdout)
        for module, function, keywords in _calls():
            if module != alias:
                continue
            assert function in defined, f"{module}.{function} is not in the pinned commit"
            accepted = defined[function]
            if accepted is not None:
                extra = sorted(set(keywords) - accepted)
                assert not extra, f"the pinned {module}.{function} does not take {extra}"


def test_the_notebook_prints_one_result_block_and_deletes_what_it_made() -> None:
    text = NOTEBOOK.read_text()
    assert text.count("=== RESULT JSON BEGIN ===") == 1
    assert text.count("=== RESULT JSON END ===") == 1
    assert "files.download(" in text
    assert "shutil.rmtree(" in text


def test_the_notebook_text_is_usage_only_and_carries_no_key() -> None:
    text = NOTEBOOK.read_text()
    assert not re.search(r"ADR-?\d|#\d{3,}|redmine|private-data/|ticket", text, re.IGNORECASE)
    assert not re.search(r"(token|secret|password|api[_-]?key)", text, re.IGNORECASE)
    assert "**synthetic**" in text
    assert "nothing is downloaded but the repo commit" in text


def test_the_notebook_does_not_change_a_default() -> None:
    source = "\n".join(source for _, source in _all_code())
    assert "set_float32_matmul_precision" not in source
    assert "allow_tf32" not in source
    assert "autocast" not in source
