"""The Team Preview practice notebook: its pin, its order, its calls and its pages."""

# ruff: noqa: E501, PT018
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar

import pytest

from scripts import preview_practice as pp
from scripts import preview_practice_analysis as pa
from tests.scripts.run_notebook import run_notebook

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/preview-practice.ipynb"
DOC = ROOT / "docs/colab-preview-practice.md"
PLAN = ROOT / "docs/preview-practice-plan.md"
SCHEDULE_PLAN = ROOT / "docs/preview-practice-schedule-plan.md"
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
        "DESIGN": "preview-practice",
        "SMOKE_ONLY": False,
        "MAX_HOURS": 10.0,
        "UNITS_PER_HOUR": 5.0,
        "FOLDER": None,
        "DISCONNECT_AT_END": True,
    }
    assert values["MAX_HOURS"] * values["UNITS_PER_HOUR"] == pp.UNIT_LIMIT
    assert f"config/experiments/{values['DESIGN']}.json" == pp.DESIGN
    assert "config/experiments/{DESIGN}.json" in _code()[1]
    # Another design in the same runtime has another results folder, and never goes on from this one's games.
    assert 'HERE / "preview-practice" / results.folder.name / "lines.jsonl"' in _code()[1]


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
        "pp.print_result(result)",
        "output.eval_js(ASK",
        "pp.forget(folder / pp.PACK_NAME)",
        "ending.cancel()\n        if not copied",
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

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        package = ModuleType("google.colab")
        package.__dict__.update(self.modules)
        monkeypatch.setitem(sys.modules, "google", ModuleType("google"))
        monkeypatch.setitem(sys.modules, "google.colab", package)

    def _unmount(self, timeout_ms: int = 24 * 60 * 60 * 1000) -> None:
        assert timeout_ms <= 10 * 60 * 1000  # Colab's own default is a day
        if self.unmount_fails:
            raise OSError("Drive is gone")

    def _end(self) -> None:
        self.ended += 1


class _Timer:
    """Stands in for `threading.Timer`: nothing runs until the test says that the time is over."""

    made: ClassVar[list[_Timer]] = []

    def __init__(self, seconds: float, call: Callable[[], None]) -> None:
        self.seconds, self.call = seconds, call
        self.started = self.cancelled = False
        self.made.append(self)

    def start(self) -> None:
        self.started = True

    def cancel(self) -> None:
        self.cancelled = True


#: Stands in for Node: the driver fails as the real one does, with its error above the stack and the version.
FAILING_NODE = f"""#!{sys.executable}
import sys
print("100 of 900 done")
sys.stdout.flush()
sys.exit("PracticeError: a game process ended (null)\\n    at x (file:///x.ts:1:1)\\n\\nNode.js v24.11.0")
"""


def _failing_node(folder: Path) -> Path:
    folder.mkdir()
    (folder / "node").write_text(FAILING_NODE)
    (folder / "node").chmod(0o755)
    return folder


def _block(said: str) -> dict[str, Any]:
    [text] = re.findall(r"=== RESULT JSON BEGIN ===\n(.*)\n=== RESULT JSON END ===", said)
    block: dict[str, Any] = json.loads(text)
    return block


def test_a_commit_that_cannot_be_fetched_is_told_with_gits_own_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    git = tmp_path / "bin/git"
    git.parent.mkdir()
    git.write_text(f"#!/bin/sh\necho 'fatal: no such commit in {tmp_path}/x' >&2\nexit 128\n")
    git.chmod(0o755)
    monkeypatch.setenv("PATH", f"{git.parent}:/usr/bin:/bin")
    monkeypatch.chdir(tmp_path)
    names: dict[str, Any] = {"HERE": tmp_path}
    exec(_code()[0], names)
    with pytest.raises(RuntimeError, match="the reason is above"):
        exec(_code()[1], names)
    said = capfd.readouterr().out
    failure = _block(said)["failure"]
    assert list(failure) == ["last_output", "exit_status", "minutes", "step"]
    assert (
        failure["last_output"] == "fatal: no such commit in ./x" and failure["exit_status"] == 128
    )
    assert str(tmp_path) not in said


def _check_what_is_said(broken: str | None, said: str) -> None:
    if broken in {None, "unmount"}:
        assert "STOPPED" not in said and "RESULT JSON" not in said
        assert "Not every game is played yet" in said
    elif broken == "driver":
        block = _block(said)
        assert list(block) == ["failure", "finished_units_kept"]
        assert block["failure"].pop("log").endswith("/session.log")
        assert block["failure"] == {
            "last_output": "100 of 900 done\nPracticeError: a game process ended (null)",
            "exit_status": 1,
            "minutes": 0.0,
            "step": "games: practice",
        }
        assert block["finished_units_kept"] == {"lines.jsonl": 1}
    elif broken != "copy":
        assert f"broken {broken}" in _block(said)["failure"]["error"] and "STOPPED" in said


@pytest.mark.parametrize("broken", ["install", "play", "driver", "result", "copy", "unmount", None])
def test_whatever_fails_after_the_checks_is_said_and_the_runtime_still_ends(  # noqa: PLR0915  (one story from the first cell to the last)
    broken: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    colab = _Colab(tmp_path, unmount_fails=broken == "unmount")
    waited: list[float] = []
    colab.install(monkeypatch)

    def fail(*_args: Any, **_kw: Any) -> Any:
        raise RuntimeError(f"broken {broken}")

    node_bin = _failing_node(tmp_path / "bin")
    forget = pp.forget

    def forget_after_the_log(path: Path) -> None:
        if broken == "driver":
            [log] = (tmp_path / "drive").glob("failed-*/session.log")
            assert "Node.js v24.11.0" in log.read_text()
        forget(path)

    monkeypatch.setattr(pp, "forget", forget_after_the_log)
    monkeypatch.setattr(pp, "fetch_code", lambda *_a: tmp_path / "areneon-frozen")
    (tmp_path / "areneon-frozen").mkdir()
    monkeypatch.setattr(pp, "install", fail if broken == "install" else lambda *_a: node_bin)
    monkeypatch.setattr(pp, "place_driver", lambda *_a: None)
    if broken != "driver":
        monkeypatch.setattr(pp, "play", fail if broken == "play" else lambda *_a: False)
    monkeypatch.setattr(pa, "missing", fail if broken == "result" else lambda *_a: ["a game"])
    monkeypatch.setattr(time, "sleep", waited.append)
    monkeypatch.setattr(threading, "Timer", _Timer)
    monkeypatch.setattr(_Timer, "made", [])
    if broken == "copy":

        def no_copy(*_args: Any) -> None:
            raise OSError("Drive is full")

        monkeypatch.setattr(pp.Results, "keep", no_copy)
    (tmp_path / "files").mkdir()
    lines = tmp_path / "lines.jsonl"
    lines.write_text('{"id":"design"}\n{"id":"a"}\n')
    names: dict[str, Any] = {"pp": pp, "pa": pa, "time": time, "to_play": True, "lines": lines}
    names |= {"root": ROOT, "HERE": tmp_path, "STARTED": time.monotonic(), "minutes": 60.0}
    names |= {
        "design": pp.read_json(ROOT / pp.DESIGN),
        "files": tmp_path / "files",
        "drive": colab.modules["drive"],
    }
    names |= {"machine": {"vcpus": 2, "ram_gib": 12, "cpu": "x"}, "session": "s" * 20}
    results = pp.Results(tmp_path / "drive")
    names |= {"results": results, "folder": tmp_path / "drive"}
    names["steps"] = pp.Steps(tmp_path / "log/session.log", {".": tmp_path}, results)
    exec(_code()[0], names)
    for source in _code()[2:]:
        exec(source, names)
    said = capsys.readouterr().out
    assert not (tmp_path / "files").exists()  # the weights on this machine
    _check_what_is_said(broken, said)
    # The cell never sleeps for long, and whatever hangs in it, a timer ends the runtime after 45 minutes.
    assert (
        max(waited, default=0) <= 30
        and _Timer.made[0].seconds == 45 * 60
        and _Timer.made[0].started
    )
    assert _Timer.made[0].cancelled
    if broken in {"copy", "unmount"}:
        # The newest games may not be in Drive. The browser gets the download only once the cell has ended, so the cell ends
        # now with the runtime alive, and a timer ends the runtime.
        assert colab.ended == 0 and colab.downloads == [str(lines)]
        assert "Files panel" in said and str(lines) in said and "in 20 minutes" in said
        [_, timer] = _Timer.made
        assert timer.seconds == 20 * 60 and timer.started and not timer.cancelled
        timer.call()
    else:
        assert colab.downloads == [] and len(_Timer.made) == 1
    assert colab.ended == 1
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
    for path in (pp.DESIGN, *pp.driver_files(ROOT).own):
        assert _git("cat-file", "-e", f"{found[1]}:{path}").returncode == 0, path
    for alias, name in uses:
        source = _git("show", f"{found[1]}:{MODULES[alias]}").stdout
        assert re.search(rf"^(def |class )?{name}\b", source, re.MULTILINE), f"{alias}.{name}"


def test_the_pages_are_usage_only_and_say_what_the_code_enforces() -> None:
    for text in (
        NOTEBOOK.read_text(),
        DOC.read_text(),
        PLAN.read_text(),
        SCHEDULE_PLAN.read_text(),
    ):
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


def test_ending_the_runtime_is_tried_again_when_colab_does_not_answer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tree = ast.parse(_code()[-1])
    [end] = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "end"]
    asked: list[int] = []

    def unassign() -> None:
        asked.append(1)
        if len(asked) < 3:
            raise RuntimeError("no answer")

    waited: list[float] = []
    monkeypatch.setattr(time, "sleep", waited.append)
    names: dict[str, Any] = {"time": time, "runtime": SimpleNamespace(unassign=unassign)}
    exec(compile(ast.Module([end], []), "end", "exec"), names)
    names["end"]()
    assert len(asked) == 3 and waited == [60, 60] and "no answer" in capsys.readouterr().out


def test_a_rerun_stops_the_timer_that_would_end_the_runtime_under_it() -> None:
    timer = _Timer(1, lambda: None)
    source = _code()[1]
    exec(source[: source.index("STARTED =")], {"ending": timer})
    assert timer.cancelled
    exec(source[: source.index("STARTED =")], {})  # the first run has none
