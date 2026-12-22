"""The Team Preview practice notebook: its pin, its order, its calls and its pages."""

# ruff: noqa: E501, PT018
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from scripts import preview_practice as pp
from scripts import preview_practice_analysis as pa
from tests.scripts.run_notebook import run_notebook

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/preview-practice.ipynb"
DOC = ROOT / "docs/colab-preview-practice.md"
PLAN = ROOT / "docs/preview-practice-plan.md"
PIN = re.compile(r'COMMIT = "([0-9a-f]{40})"')
MODULES = {"pp": "scripts/preview_practice.py", "pa": "scripts/preview_practice_analysis.py"}


def _code() -> list[str]:
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)


def test_it_is_a_clean_notebook_for_an_l4() -> None:
    doc = json.loads(NOTEBOOK.read_text())
    assert doc["nbformat"] == 4 and doc["metadata"]["colab"]["gpuType"] == "L4"
    ids = [c["id"] for c in doc["cells"]]
    assert len(ids) == len(set(ids))
    assert all(c["outputs"] == [] for c in doc["cells"] if c["cell_type"] == "code")


def test_the_first_cell_only_sets_the_parameters() -> None:
    values: dict[str, Any] = {}
    for node in ast.parse(_code()[0]).body:
        assert isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        values[node.targets[0].id] = ast.literal_eval(node.value)
    assert re.fullmatch(r"[0-9a-f]{40}", values.pop("COMMIT"))
    assert values == {
        "REPO": "piglor/areneon",
        "SMOKE_ONLY": False,
        "MAX_HOURS": 10.0,
        "UNITS_PER_HOUR": 5.0,
        "FOLDER": None,
        "DISCONNECT_AT_END": True,
    }
    assert values["MAX_HOURS"] * values["UNITS_PER_HOUR"] == pp.UNIT_LIMIT


def test_everything_is_checked_before_the_install_and_the_weights_go_last() -> None:
    text = "\n".join(_code())
    order = [
        "git fetch",
        "import preview_practice",
        "pp.check_machine(",
        "results.restore(",
        "pp.minutes_left(",
        "pp.unpack(",
        "pp.fetch_code(",
        "pp.install(",
        "pp.place_driver(",
        "pp.play_session(stage, minutes",
        "result = pa.analyse(",
        "=== RESULT JSON BEGIN ===",
        "output.eval_js(ASK",
        "pp.forget(folder / pp.PACK_NAME)",
        "runtime.unassign(",
    ]
    positions = [text.index(call) for call in order]
    assert positions == sorted(positions)
    assert text.count("pp.forget(folder / pp.PACK_NAME)") == 1


class _Colab:
    """Stands in for Colab: a mounted folder, no answer to the question, and a note of when the runtime was ended."""

    def __init__(self, mounted: Path, unmount_fails: bool = False) -> None:
        self.ended = 0
        self.unmount_fails = unmount_fails
        self.downloads: list[str] = []
        self.modules = {
            name: ModuleType(f"google.colab.{name}")
            for name in ("drive", "files", "output", "runtime")
        }
        self.modules["drive"].__dict__.update(
            mount=lambda _path: mounted, flush_and_unmount=self._unmount
        )
        self.modules["files"].__dict__["download"] = self.downloads.append
        self.modules["output"].__dict__["eval_js"] = lambda _js, timeout_sec: False
        self.modules["runtime"].__dict__["unassign"] = self._end

    def _unmount(self) -> None:
        if self.unmount_fails:
            raise OSError("Drive is gone")

    def _end(self) -> None:
        self.ended += 1


@pytest.mark.parametrize("broken", ["install", "play", "result", "copy", "unmount", None])
def test_whatever_fails_after_the_checks_is_said_and_the_runtime_still_ends(
    broken: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    colab = _Colab(tmp_path, unmount_fails=broken == "unmount")
    waited: list[float] = []
    package = ModuleType("google.colab")
    package.__dict__.update(colab.modules)
    monkeypatch.setitem(sys.modules, "google", ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.colab", package)
    for name, module in colab.modules.items():
        monkeypatch.setitem(sys.modules, f"google.colab.{name}", module)

    def fail(*_args: Any, **_kw: Any) -> Any:
        raise RuntimeError(f"broken {broken}")

    monkeypatch.setattr(pp, "fetch_code", lambda *_a: tmp_path)
    monkeypatch.setattr(pp, "install", fail if broken == "install" else lambda _code: tmp_path)
    monkeypatch.setattr(pp, "place_driver", lambda *_a: None)
    monkeypatch.setattr(pp, "play", fail if broken == "play" else lambda *_a: False)
    monkeypatch.setattr(pa, "missing", fail if broken == "result" else lambda *_a: ["a game"])
    monkeypatch.setattr(time, "sleep", waited.append)
    if broken == "copy":

        def no_copy(*_args: Any) -> None:
            raise OSError("Drive is full")

        monkeypatch.setattr(pp.Results, "keep", no_copy)
    (tmp_path / "files").mkdir()
    lines = tmp_path / "lines.jsonl"
    lines.write_text('{"id":"a"}\n')
    names: dict[str, Any] = {"pp": pp, "pa": pa, "time": time, "to_play": True, "lines": lines}
    names |= {"root": ROOT, "HERE": tmp_path, "STARTED": time.monotonic(), "minutes": 60.0}
    names |= {
        "design": pp.read_json(ROOT / pp.DESIGN),
        "files": tmp_path / "files",
        "drive": colab.modules["drive"],
    }
    names |= {"machine": {"vcpus": 2, "ram_gib": 12, "cpu": "x"}, "session": "s" * 20}
    names |= {"results": pp.Results(tmp_path / "drive"), "folder": tmp_path / "drive"}
    exec(_code()[0], names)
    for source in _code()[2:]:
        exec(source, names)
    said = capsys.readouterr().out
    assert colab.ended == 1
    assert not (tmp_path / "files").exists()  # the weights on this machine
    if broken is None:
        assert "What went wrong" not in said and "Not every game is played yet" in said
    elif broken in {"install", "play", "result"}:
        assert f"broken {broken}" in said and "What went wrong" in said
    # Only when the newest games may not be in Drive does the runtime wait, for a limited time, so that they can be downloaded.
    if broken in {"copy", "unmount"}:
        assert colab.downloads == [str(lines)] and 20 * 60 in waited
        assert "Files panel" in said and str(lines) in said and "waits 20 minutes" in said
    else:
        assert colab.downloads == [] and max(waited) <= 30
    if broken == "copy":
        return
    assert pp.Results(
        tmp_path / "drive"
    ).sessions()  # the hours are counted, after a failed install too
    if broken != "install":
        assert (tmp_path / "drive/lines.jsonl").read_text() == lines.read_text()


def _uses(source: str) -> set[tuple[str, str]]:
    return {
        (node.value.id, node.attr)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in MODULES
    }


def test_every_name_it_uses_exists_here_and_in_the_pinned_commit() -> None:
    uses = set().union(*map(_uses, _code()))
    modules = {"pp": pp, "pa": pa}
    assert uses and all(hasattr(modules[alias], name) for alias, name in uses)
    found = PIN.search(_code()[0])
    assert found is not None
    if _git("cat-file", "-e", f"{found[1]}^{{commit}}").returncode != 0:
        pytest.skip("the pinned commit is not fetched in this checkout")
    for path in (pp.DESIGN, pp.SCRIPT, pp.SOURCES):
        assert _git("cat-file", "-e", f"{found[1]}:{path}").returncode == 0, path
    for alias, name in uses:
        source = _git("show", f"{found[1]}:{MODULES[alias]}").stdout
        assert re.search(rf"^(def |class )?{name}\b", source, re.MULTILINE), f"{alias}.{name}"


def test_the_pages_are_usage_only_and_say_what_the_code_enforces() -> None:
    for text in (NOTEBOOK.read_text(), DOC.read_text(), PLAN.read_text()):
        assert not re.search(r"ADR-?\d|#\d{3,}|redmine|private-data/|ticket", text, re.IGNORECASE)
        assert "Synthetic data only" in text
    page = DOC.read_text()
    assert pp.PACK_COMMAND in page and pp.PACK_COMMAND in NOTEBOOK.read_text()
    assert f"{pp.MOST_FAILED_COPIES} copies in a row" in page
    assert "stop a cell by hand" in NOTEBOOK.read_text() and "you stop a cell yourself" in page
    assert not re.search(
        r"\bmain (branch|checkout)|blob/main|`main`", page
    )  # opened by a link with a commit
    for fact in (
        pp.DRIVE_FOLDER,
        pp.PACK_NAME,
        f"{pp.FULL_LIMITS.vcpus} vCPUs",
        f"{pp.FULL_LIMITS.ram_gib} GiB of memory",
        f"{pp.FULL_LIMITS.disk_gib} GiB of free disk",
        f"{pp.UNIT_LIMIT:.0f} units",
    ):
        assert fact in page, fact
    plan = PLAN.read_text()
    for fact in (
        "41,600 games",
        "+2 points",
        "under 1%",
        "above 5%",
        "above 0.5%",
        "60 seconds",
        "whole scoring\n  round",
    ):
        assert fact in plan, fact


def test_the_runner_replaces_parameters_and_refuses_an_unknown_one(tmp_path: Path) -> None:
    cells = [
        {"cell_type": "code", "source": ["A = 1\n"]},
        {"cell_type": "markdown", "source": ["text"]},
        {"cell_type": "code", "source": ["B = A + 1\n"]},
    ]
    path = tmp_path / "n.ipynb"
    path.write_text(json.dumps({"cells": cells}))
    assert run_notebook(path, {"A": 4})["B"] == 5
    with pytest.raises(SystemExit, match="sets no C"):
        run_notebook(path, {"C": 1})
