"""The production learner benchmark notebook: its pin, its install order and the calls it makes."""

from __future__ import annotations

import ast
import inspect
import json
import re
import subprocess

import pytest

from scripts import learner_benchmark as lb
from scripts import learner_production_benchmark as lp

ROOT = lp.ROOT
NOTEBOOK = ROOT / "notebooks" / "learner-production-benchmark.ipynb"
PIN = re.compile(r'COMMIT = "([0-9a-f]{40})"')
#: What the notebook calls its imports (module alias to the repo path of the module).
MODULES = {
    "req": "scripts/learner_benchmark_requirements.py",
    "lb": "scripts/learner_benchmark.py",
    "lp": "scripts/learner_production_benchmark.py",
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


def _imports() -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    for index, source in _all_code():
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                out += [(index, node.lineno, a.name) for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                out += [(index, node.lineno, f"{node.module}.{a.name}") for a in node.names]
    return sorted(out)


def test_the_notebook_imports_the_project_only_after_the_install() -> None:
    installs = [
        (i, n)
        for i, source in _all_code()
        for n, line in enumerate(source.splitlines(), 1)
        if '"pip", "install"' in line
    ]
    assert len(installs) == 1
    for cell, line, module in _imports():
        project = module.startswith(("areneon", "scripts", "tests", "ml"))
        if project and not module.startswith("scripts.learner_benchmark_requirements"):
            assert (cell, line) > installs[0], f"{module} is imported before the pip install"
    assert any(m.startswith("scripts.learner_production_benchmark") for _, _, m in _imports())


def test_the_notebook_pins_a_full_commit() -> None:
    assert len(_pin()) == 40


def test_the_notebook_pin_is_in_the_history_of_head() -> None:
    pin = _pin()
    if _git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("shallow or no git history: the pin cannot be checked")
    if _git("cat-file", "-e", f"{pin}^{{commit}}").returncode != 0:
        pytest.skip("the pinned commit is not fetched in this checkout")
    assert _git("merge-base", "--is-ancestor", pin, "HEAD").returncode == 0, (
        "the pinned commit is not an ancestor of HEAD"
    )


def _calls() -> list[tuple[str, str, list[str], bool]]:
    """(module alias, function, keywords, has ``**``) of every ``alias.function(...)`` call."""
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
                spread = any(k.arg is None for k in node.keywords)
                found.append((node.func.value.id, node.func.attr, keywords, spread))
    return found


def _definitions(text: str) -> dict[str, set[str] | None]:
    """Every top-level function of a module's source: its parameter names, or ``None`` if it takes
    ``**kwargs`` (anything is accepted)."""
    out: dict[str, set[str] | None] = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef):
            args = node.args
            names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
            out[node.name] = None if args.kwarg is not None else names
    return out


def test_the_notebook_calls_functions_the_working_tree_defines() -> None:
    calls = _calls()
    assert {alias for alias, *_ in calls} == {"req", "lb", "lp"}
    for alias, function, keywords, _ in calls:
        defined = _definitions((ROOT / MODULES[alias]).read_text())
        assert function in defined, f"{alias}.{function} is not defined"
        accepted = defined[function]
        assert accepted is None or set(keywords) <= accepted, f"{alias}.{function}({keywords})"
    # the sweep takes every keyword the notebook sets, by the function's real signature
    sweep = set(inspect.signature(lp.run_sweep).parameters)
    keywords = next(k for alias, f, k, _ in calls if (alias, f) == ("lp", "run_sweep"))
    assert set(keywords) <= sweep
    assert callable(lb.head_commit)


def test_the_pinned_commit_has_every_function_and_keyword_the_notebook_calls() -> None:
    pin = _pin()
    if _git("cat-file", "-e", f"{pin}^{{commit}}").returncode != 0:
        pytest.skip("the pinned commit is not fetched in this checkout")
    for alias, path in MODULES.items():
        shown = _git("show", f"{pin}:{path}")
        assert shown.returncode == 0, f"{path} is not in the pinned commit"
        defined = _definitions(shown.stdout)
        for module, function, keywords, _ in _calls():
            if module != alias:
                continue
            assert function in defined, f"{module}.{function} is not in the pinned commit"
            accepted = defined[function]
            if accepted is not None:
                extra = sorted(set(keywords) - accepted)
                assert not extra, f"the pinned {module}.{function} does not take {extra}"


def test_the_notebook_text_is_usage_only() -> None:
    text = NOTEBOOK.read_text()
    assert not re.search(r"ADR-?\d|#\d{3,}|redmine|private-data/", text, re.IGNORECASE)
    assert "=== RESULT JSON BEGIN ===" in text
    assert "=== RESULT JSON END ===" in text


def test_the_notebook_runs_only_the_fp32_sweep_of_the_asked_configurations() -> None:
    source = "\n".join(source for _, source in _all_code())
    assert 'placements=("host", "resident")' in source
    assert "load_processes=(1, 4)" in source
    assert "bf16" not in source
