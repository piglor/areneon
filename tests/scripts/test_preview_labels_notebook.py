"""The label notebook: its pin, its order, its calls, its pages, and that a failure still ends the runtime."""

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
from types import ModuleType
from typing import Any, ClassVar

import pytest

from scripts import native_profile as base
from scripts import preview_labels as pl
from scripts import preview_labels_gates as gates
from scripts import preview_practice as pp

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/preview-labels.ipynb"
DOC = ROOT / "docs/colab-preview-labels.md"
PLAN = ROOT / "docs/preview-labels-plan.md"
PIN = re.compile(r'COMMIT = "([0-9a-f]{40})"')
MODULES = {"pp": "scripts/preview_practice.py", "pl": "scripts/preview_labels.py"}


def _code() -> list[str]:
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)


def test_the_first_cell_only_sets_the_parameters_and_waits_for_the_practice_result() -> None:
    values: dict[str, Any] = {}
    for node in ast.parse(_code()[0]).body:
        assert isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        values[node.targets[0].id] = ast.literal_eval(node.value)
    assert re.fullmatch(r"[0-9a-f]{40}", values.pop("COMMIT"))
    assert values == {
        "REPO": "piglor/areneon",
        "SMOKE_ONLY": False,
        "PRACTICE_RESULT_IS_POSTED": False,
        "MAX_HOURS": 12.0,
        "UNITS_PER_HOUR": 5.0,
        "FOLDER": None,
        "DISCONNECT_AT_END": True,
    }


def test_it_is_a_clean_notebook_that_checks_everything_before_the_install() -> None:
    doc = json.loads(NOTEBOOK.read_text())
    assert doc["metadata"]["colab"]["gpuType"] == "L4"
    assert all(c["outputs"] == [] for c in doc["cells"] if c["cell_type"] == "code")
    text = "\n".join(_code())
    order = [
        "git fetch",
        "import preview_labels",
        "pp.check_machine(",
        "if not PRACTICE_RESULT_IS_POSTED",
        "pp.minutes_left(",
        "pp.unpack(",
        "pl.unpack(",
        "pp.fetch_code(",
        "pp.install(",
        "pp.place_driver(",
        "pl.install_trainer(",
        "experiment.judge()",
        "pp.print_result(result)",
        "experiment.forget()",
        "output.eval_js(ASK",
        "ending.cancel()\n        if unsaved",
    ]
    positions = [text.index(call) for call in order]
    assert positions == sorted(positions)


def test_every_name_it_uses_exists_here_and_in_the_pinned_commit() -> None:
    uses = {
        (node.value.id, node.attr)
        for source in _code()
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in MODULES
    }
    modules = {"pp": pp, "pl": pl}
    assert uses and all(hasattr(modules[alias], name) for alias, name in uses)
    found = PIN.search(_code()[0])
    assert found is not None
    if _git("cat-file", "-e", f"{found[1]}^{{commit}}").returncode != 0:
        pytest.skip("the pinned commit is not fetched in this checkout")
    for path in (pl.DESIGN, pp.DESIGN, pl.TRAINER, *pp.driver_files(ROOT).own):
        assert _git("cat-file", "-e", f"{found[1]}:{path}").returncode == 0, path
    for alias, name in uses:
        source = _git("show", f"{found[1]}:{MODULES[alias]}").stdout
        assert re.search(rf"^(def |class )?{name}\b", source, re.MULTILINE), f"{alias}.{name}"


def test_the_pages_are_usage_only_and_say_what_the_code_enforces() -> None:
    notebook, page, plan = NOTEBOOK.read_text(), DOC.read_text(), PLAN.read_text()
    for text in (notebook, page, plan):
        assert not re.search(r"ADR-?\d|#\d{3,}|redmine|private-data/|ticket", text, re.IGNORECASE)
        assert "Synthetic data only" in text
    assert pl.PACK_COMMAND in page and pl.PACK_COMMAND in notebook
    assert "stop a cell by hand" in notebook and "you stop a cell yourself" in page
    limits = pl.FULL_LIMITS
    for fact in (
        pl.DRIVE_FOLDER,
        pl.INPUTS_NAME,
        pp.PACK_NAME,
        f"{limits.vcpus} vCPUs",
        f"{limits.ram_gib} GiB of memory",
        f"{limits.disk_gib} GiB of free disk",
        f"{pl.UNIT_LIMIT:.0f} units",
        f"{pp.MOST_FAILED_COPIES} copies in a row",
    ):
        assert fact in page, fact
    design = pp.read_json(ROOT / pl.DESIGN)
    settings = design["training"]["settings"]
    for fact in (
        f"at least {settings['least_passes']}, at most {settings['most_passes']}",
        f"stop when {settings['patience']} in a row",
        f"learning rate {settings['learning_rate']:.5f}",
        f"less than {gates.MOVED_BY} below",
        f"at or below {gates.G1_FLOOR}",
        f"{design['matches']['g3']:,} pairs",
        f"{design['matches']['blind']:,} pairs",
    ):
        assert fact in plan, fact


class _Colab:
    """Stands in for Colab: agrees to the deletion, and notes downloads and when the runtime was ended."""

    def __init__(self, unmount_fails: bool) -> None:
        self.ended = 0
        self.downloads: list[str] = []
        self.unmount_fails = unmount_fails
        self.modules = {
            name: ModuleType(f"google.colab.{name}")
            for name in ("drive", "files", "output", "runtime")
        }
        self.modules["drive"].__dict__["flush_and_unmount"] = self._unmount
        self.modules["files"].__dict__["download"] = self.downloads.append
        self.modules["output"].__dict__["eval_js"] = lambda _js, timeout_sec: True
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


def _check_the_reason(broken: str | None, said: str, folder: Path) -> None:
    has_result = broken in {None, "unmount"}
    if broken == "time":
        assert "the time is up" in said and "RESULT JSON" not in said
    elif broken == "trainer":
        failure = _block(said)["failure"]
        assert failure["step"] == "the trainer's interpreter" and failure["exit_status"] == 1
        assert failure["last_output"].endswith("PracticeError: a game process ended (null)")
        assert "Node.js v24.11.0" in (folder / failure["log"]).read_text()
    elif not has_result:
        assert _block(said)["failure"] == {
            "error": f"RuntimeError: broken {broken}",
            "step": "the install" if broken == "install" else "the experiment",
            "log": None,
        }


@pytest.mark.parametrize("broken", ["install", "trainer", "judge", "time", "copy", "unmount", None])
def test_whatever_fails_after_the_checks_is_said_and_the_runtime_still_ends(  # noqa: PLR0915  (one story from the first cell to the last)
    broken: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    colab = _Colab(unmount_fails=broken == "unmount")
    colab.install(monkeypatch)
    waited: list[float] = []
    lines = tmp_path / "work/labels.jsonl"
    lines.parent.mkdir()
    lines.write_text("{}\n")

    def fail(*_args: Any, **_kw: Any) -> Any:
        raise RuntimeError(f"broken {broken}")

    def judge(experiment: pl.Experiment) -> dict[str, Any]:
        if broken == "time":
            raise pl.NotFinished("the time is up")
        if broken == "copy":
            experiment.run.unsaved = lines
        return (
            fail() if broken in {"judge", "copy"} else {"verdict": "stop at G1", "meaning": "No."}
        )

    monkeypatch.setattr(pp, "fetch_code", lambda *_a: tmp_path)
    monkeypatch.setattr(pp, "install", fail if broken == "install" else lambda *_a: tmp_path)
    monkeypatch.setattr(pp, "place_driver", lambda *_a: None)
    node = str(_failing_node(tmp_path / "bin") / "node")

    def install_trainer(_code: Path, steps: pp.Steps) -> tuple[Path, str]:
        if broken == "trainer":
            steps.run(base.Step("the trainer's interpreter", (node,)))
        return tmp_path / "python", "cuda"

    monkeypatch.setattr(pl, "install_trainer", install_trainer)
    monkeypatch.setattr(pl.Experiment, "judge", judge)
    monkeypatch.setattr(time, "sleep", waited.append)
    monkeypatch.setattr(threading, "Timer", _Timer)
    monkeypatch.setattr(_Timer, "made", [])
    folder = tmp_path / "drive"
    (folder / "run/trained").mkdir(parents=True)
    (tmp_path / "files").mkdir()
    for name in (pp.PACK_NAME, pl.INPUTS_NAME):
        (folder / name).touch()
    names: dict[str, Any] = {
        "pp": pp,
        "pl": pl,
        "time": time,
        "json": json,
        "root": ROOT,
        "HERE": tmp_path,
    }
    names |= {
        "design": pp.read_json(ROOT / pl.DESIGN),
        "work": tmp_path / "work",
        "files": tmp_path / "files",
    }
    names |= {
        "inputs": tmp_path / "inputs",
        "results": pp.Results(folder / "run"),
        "folder": folder,
    }
    names |= {
        "machine": {"vcpus": 2, "ram_gib": 12},
        "session": "s",
        "STARTED": time.monotonic(),
        "drive": colab.modules["drive"],
        "steps": pp.Steps(tmp_path / "work/session.log", {".": tmp_path}),
    }
    for source in (_code()[0], *_code()[2:]):
        exec(source, names)
    said = capsys.readouterr().out
    assert not (tmp_path / "files").exists()  # the weights on this machine
    has_result = broken in {None, "unmount"}
    assert ("STOP AT G1: No." in said and "=== RESULT JSON BEGIN ===" in said) is has_result
    # The trained networks and the uploads go only when there is a verdict.
    assert (folder / "run/trained").exists() is (folder / pp.PACK_NAME).exists() is not has_result
    _check_the_reason(broken, said, folder)
    if broken == "install":
        assert pp.Results(folder / "run").sessions()  # the hours of a failed install are counted
    # The cell never sleeps for long, and whatever hangs in it, a timer ends the runtime after 45 minutes.
    assert (
        max(waited, default=0) <= 30
        and _Timer.made[0].seconds == 45 * 60
        and _Timer.made[0].cancelled
    )
    if broken in {
        "copy",
        "unmount",
    }:  # the cell ends so that the download can start, and a timer ends the runtime
        assert colab.ended == 0 and colab.downloads == [str(lines)] and "Files panel" in said
        [_, timer] = _Timer.made
        assert timer.seconds == 20 * 60 and timer.started and not timer.cancelled
        timer.call()
    else:
        assert colab.downloads == [] and len(_Timer.made) == 1
    assert colab.ended == 1
