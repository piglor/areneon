"""The learning-rate pilot's notebook: its pin, its calls, how it goes on and how it stops."""

# ruff: noqa: PT018
from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from scripts import learning_rate_pilot as lp
from scripts import native_profile as np
from scripts import speed_test as st

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/learning-rate-pilot.ipynb"
DOC = ROOT / "docs/colab-learning-rate-pilot.md"
WORKFLOW = ROOT / ".github/workflows/learning-rate-pilot-smoke.yml"
#: What the notebook calls its imports (module alias to the repo path of the module).
MODULES = {
    "lp": "scripts/learning_rate_pilot.py",
    "np": "scripts/native_profile.py",
    "st": "scripts/speed_test.py",
}
DECLARATION = json.loads((ROOT / lp.DECLARATION).read_text())
STILL_RUNNING = "the runtime is still running: Runtime > Disconnect and delete runtime"
#: The time limit and the hour after it, in minutes.
LAST_RESORT = 11 * 60


def _cells() -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = json.loads(NOTEBOOK.read_text())["cells"]
    return cells


def _code() -> list[str]:
    return ["".join(c["source"]) for c in _cells() if c["cell_type"] == "code"]


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)


def _parameter(name: str) -> Any:
    [value] = [
        node.value
        for node in ast.parse(_code()[0]).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == name
    ]
    return ast.literal_eval(value)


def test_the_notebook_is_a_clean_notebook_for_an_l4_with_high_ram() -> None:
    doc = json.loads(NOTEBOOK.read_text())
    assert doc["nbformat"] == 4 and doc["metadata"]["accelerator"] == "GPU"
    assert doc["metadata"]["colab"]["gpuType"] == "L4"
    assert doc["metadata"]["colab"]["machine_shape"] == "hm"
    ids = [c["id"] for c in doc["cells"]]
    assert len(ids) == len(set(ids))
    assert all(c["outputs"] == [] for c in doc["cells"] if c["cell_type"] == "code")


def test_the_defaults_are_the_pilot_with_one_seed() -> None:
    assert _parameter("SMOKE_ONLY") is _parameter("SECOND_SEED") is False
    assert _parameter("USE_DRIVE") is _parameter("DISCONNECT_AT_END") is True
    assert _parameter("REPO") == "piglor/areneon"
    assert (_parameter("MAX_HOURS") + 1) * 60 == LAST_RESORT
    assert f"areneon/{lp.FILES}" in _code()[1], "the folder that is deleted at the end"


def _definitions(text: str) -> dict[str, set[str]]:
    """Functions with their parameters, classes with their fields, and constants."""
    out: dict[str, set[str]] = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef):
            a = node.args
            out[node.name] = {arg.arg for arg in (*a.posonlyargs, *a.args, *a.kwonlyargs)}
        elif isinstance(node, ast.ClassDef):
            fields = [n.target for n in node.body if isinstance(n, ast.AnnAssign)]
            out[node.name] = {t.id for t in fields if isinstance(t, ast.Name)}
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = set()
    return out


def _check_names(read: Any) -> None:
    used: dict[str, set[str]] = {alias: set() for alias in MODULES}
    defined = {alias: _definitions(read(path)) for alias, path in MODULES.items()}
    nodes = [n for source in _code() for n in ast.walk(ast.parse(source))]
    for node in nodes:
        named = node.func if isinstance(node, ast.Call) else node
        if not (isinstance(named, ast.Attribute) and isinstance(named.value, ast.Name)):
            continue
        if (alias := named.value.id) in MODULES:
            used[alias].add(named.attr)
            keywords = (
                {k.arg for k in node.keywords if k.arg} if isinstance(node, ast.Call) else set()
            )
            assert keywords <= defined[alias].get(named.attr, set()), f"{named.attr}({keywords})"
    for alias, names in used.items():
        assert names and names <= set(defined[alias]), f"{alias}: {names - set(defined[alias])}"


def test_the_working_tree_defines_everything_the_notebook_uses() -> None:
    _check_names(lambda path: (ROOT / path).read_text())


def test_the_pin_defines_everything_and_its_module_was_built_from_the_same_crates() -> None:
    pin, module = _parameter("COMMIT"), _parameter("MODULE")
    if _git("cat-file", "-e", f"{pin}^{{commit}}").returncode != 0:
        pytest.skip("the pinned commit is not fetched in this checkout")
    _check_names(lambda path: _git("show", f"{pin}:{path}").stdout)
    if _git("cat-file", "-e", f"{module}^{{commit}}").returncode != 0:
        pytest.skip("the module's commit is not fetched in this checkout")
    for path in st.MODULE_SOURCES:
        built, pinned = (_git("rev-parse", f"{c}:{path}").stdout for c in (module, pin))
        assert built and built == pinned, f"{path} differs between the module and the pin"


def test_the_notebook_and_its_page_are_usage_only_and_state_the_limits() -> None:
    limits = st.FULL_LIMITS
    for text in ("".join(_cells()[1]["source"]), DOC.read_text()):
        words = " ".join(text.split())
        for needed in (
            f"{limits.vcpus} vCPUs",
            f"{limits.ram_gib} GiB of memory",
            f"{limits.ram_available_gib} GiB of it free",
            f"{limits.disk_gib} GiB of free disk",
            "5 GiB free",
            "Synthetic data only",
            "MyDrive/areneon-learning-rate-pilot",
            f"{DECLARATION['generations']} generations of {DECLARATION['games']} games",
        ):
            assert needed in words, needed
    for text in (NOTEBOOK.read_text(), DOC.read_text()):
        assert not re.search(r"ADR-?\d|#\d{3,}|redmine|private-data/|ticket", text, re.IGNORECASE)
        assert not re.search(r"(token|secret|password|api[_-]?key)", text, re.IGNORECASE)


# ---- the whole notebook, with stand-ins for Colab, the timers, the shell and the playing ----


class Colab:
    """Stands in for `google.colab`, the timers, the shell and the runs; `did` is what happened."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.did: list[str] = []
        self.timers: dict[int, tuple[float, Any]] = {}
        self.gpu = "NVIDIA L4, 23034"
        self.ram = 50.0
        self.drive_free = 12.0
        self.drive_confirms = self.drive_mounts = True
        self.fetch_fails = self.install_fails = self.end_fails = False
        self.stop_in_smoke: BaseException | None = None
        #: How many runs a session finishes before `stop` is raised.
        self.stop: BaseException | None = None
        self.plays = 9

    def timer(self, seconds: float, call: Any) -> Any:
        colab, key = self, len(self.timers) + 1000 * len(self.did)

        class Timer:
            def start(self) -> None:
                colab.timers[key] = (seconds / 60, call)

            def cancel(self) -> None:
                colab.timers.pop(key, None)

        return Timer()

    def waiting(self) -> list[float]:
        return sorted(minutes for minutes, _ in self.timers.values())

    def fire(self) -> None:
        [(_, call)] = self.timers.values()
        self.timers.clear()
        call()

    def mount(self, _path: str) -> None:
        if not self.drive_mounts:
            raise ValueError("mount failed")
        (self.tmp / "drive/MyDrive").mkdir(parents=True, exist_ok=True)

    def flush_and_unmount(self, timeout_ms: int) -> None:
        self.did.append(f"flush {timeout_ms // 60000}")
        if not self.drive_confirms:
            raise TimeoutError("slow")

    def download(self, _path: str) -> None:
        self.did.append("download")

    def unassign(self) -> None:
        if self.end_fails:
            raise OSError("no answer")
        self.did.append("end")

    def run(self, command: Any, **_: Any) -> Any:
        if self.fetch_fails:
            raise subprocess.CalledProcessError(128, command)
        return subprocess.CompletedProcess(command, 0, "", "")

    def install(self, _root: Path, **_: Any) -> Any:
        if self.install_fails:
            raise subprocess.CalledProcessError(2, "apt-get")
        self.did.append("install")
        return types.SimpleNamespace(node_bin=Path("/node"), ledger=Path("/ledger"))

    def play_all(self, session: lp.Session, *, second_seed: bool) -> None:
        """Finishes the runs one after the other as the driver would, until `stop`."""
        smoke = session.stage.smoke
        self.did.append("smoke" if smoke else f"play {'both seeds' if second_seed else 'one seed'}")
        first = session.stage.declaration["seeds"][0]
        stop, plays = (self.stop_in_smoke, 0) if smoke else (self.stop, self.plays)
        for run in session.runs():
            if session.finished(run) or not (second_seed or run.seed == first):
                continue
            if stop is not None and plays == 0:
                raise stop
            plays -= 1
            self.finish(session, run)

    @staticmethod
    def finish(session: lp.Session, run: lp.Run) -> None:
        zeros = dict.fromkeys(lp.COLUMNS, 0)
        weights = {"battle": run.key}
        rows = [
            {**zeros, "generation": g, "alarms": [], "checkpoints": weights}
            for g in range(1, session.stage.declaration["generations"] + 1)
        ]
        session.store.save(run.key, {"generations": rows})
        for generation, games in session.games.items():
            pairs = [(k + generation) % 5 for k in range(games // 2)]
            match = {"checkpoints": weights, "pairs": pairs}
            session.store.save(f"match-{run.key}-g{generation}", match)


def _method(call: Any) -> Any:
    """A plain function, so that the class binds it as a method."""

    def method(self: Any, **options: Any) -> Any:
        return call(self, **options)

    return method


@pytest.fixture
def colab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Colab:
    stand_in = Colab(tmp_path)
    module = types.ModuleType("google.colab")
    for name in ("drive", "files", "runtime"):
        setattr(module, name, stand_in)
    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.colab", module)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setattr(threading, "Timer", stand_in.timer)
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    facts = {"vcpus": 12, "ram_available_gib": 45.0, "disk_free_gib": 150.0}
    monkeypatch.setattr(st, "read_machine", lambda _where: {**facts, "ram_gib": stand_in.ram})
    monkeypatch.setattr(st, "gpu_index", lambda *_a, **_k: "cu130" if stand_in.gpu else "cpu")
    monkeypatch.setattr(np, "shell", lambda _argv: stand_in.gpu + "\n")
    monkeypatch.setattr(st, "fetch_commit", lambda *_a: None)
    monkeypatch.setattr(st, "check_pins", lambda *_a: {"module": _parameter("MODULE")})
    monkeypatch.setattr(st, "install", stand_in.install)
    monkeypatch.setattr(lp, "make_teams", lambda _stage: None)
    monkeypatch.setattr(lp.Session, "play_all", _method(stand_in.play_all))
    space = types.SimpleNamespace
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: space(free=stand_in.drive_free * 2**30))
    monkeypatch.chdir(tmp_path)
    return stand_in


def _run_all(colab: Colab, space: dict[str, Any] | None = None, **changed: Any) -> dict[str, Any]:
    """Every code cell in order, as Run all does; no cell may raise. The same `space` is the same
    runtime once more. Drive's folder is `tmp/drive`."""
    space = {"HERE": colab.tmp} if space is None else space
    for path in (st.NATIVE_PROFILE, lp.DECLARATION):
        copy = colab.tmp / "areneon" / path
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text((ROOT / path).read_text())
    colab.did.clear()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(subprocess, "run", colab.run)
        for index, source in enumerate(_code()):
            here = source.replace('"/content/drive', f'"{colab.tmp}/drive')
            exec(compile(here, f"cell {index}", "exec"), space)
            if index == 0:
                space |= changed
    return space


def _said(capsys: pytest.CaptureFixture[str]) -> tuple[str, dict[str, Any]]:
    text = capsys.readouterr().out
    [block] = re.findall("=== RESULT JSON BEGIN ===\n(.+)\n=== RESULT JSON END ===", text)
    return text, json.loads(block)


def _saved(tmp: Path) -> list[str]:
    return sorted(p.stem for p in tmp.rglob("rate-pilot-*.json"))


FIRST, SECOND = (f"rate-pilot-{name}-{DECLARATION['seeds'][0]}" for name in DECLARATION["variants"])


def test_the_whole_pilot_is_kept_in_drive_and_ends_the_runtime(
    colab: Colab, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    networks = tmp_path / "areneon" / lp.FILES / "weights"
    networks.mkdir(parents=True)
    _run_all(colab)
    assert colab.did == ["install", "smoke", "play one seed", "flush 10", "download"]
    text, block = _said(capsys)
    assert "THE PILOT IS FINISHED." in text and "stopped_by" not in block
    assert block["verdict"]["winner"] and block["machines"][0]["vcpus"] == 12
    assert block["commit"] == _parameter("COMMIT") and block["pins"]
    assert _saved(tmp_path / "drive") == sorted([FIRST, SECOND])
    assert not networks.exists(), "no network is left on the runtime"
    [saved] = (tmp_path / "drive").rglob("result.json")
    assert json.loads(saved.read_text()) == block
    assert colab.waiting() == [3] and STILL_RUNNING not in text
    colab.fire()
    assert colab.did[-1] == "end"


def test_a_pilot_that_reached_its_time_limit_goes_on_in_a_new_session(
    colab: Colab, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    colab.stop, colab.plays = lp.Refused("the time limit was reached"), 1
    _run_all(colab)
    text, block = _said(capsys)
    assert "THE PILOT IS NOT FINISHED. Open the notebook again" in text
    assert block["stopped_by"] == "the time limit was reached" and block["stop_details"] == []
    assert [run["finished"] for run in block["runs"]] == [True]
    assert colab.waiting() == [3], "its Drive has everything, so the runtime ends"
    colab.stop = None
    shutil.rmtree(tmp_path / "areneon")
    colab.timers.clear()
    _run_all(colab)
    assert colab.did[:2] == ["install", "play one seed"], "no second smoke: the pilot has begun"
    text, block = _said(capsys)
    assert "THE PILOT IS FINISHED." in text and len(block["runs"]) == 2


def test_a_finished_pilot_prints_its_block_again_and_installs_nothing(
    colab: Colab, capsys: pytest.CaptureFixture[str]
) -> None:
    space = _run_all(colab)
    _, first = _said(capsys)
    _run_all(colab, space)
    assert colab.did == ["flush 10", "download"]
    assert _said(capsys)[1] == first
    _run_all(colab, space, SECOND_SEED=True)
    assert "play both seeds" in colab.did
    assert len(_said(capsys)[1]["runs"]) == 4


def test_a_second_seed_is_not_installed_for_when_a_setting_is_out(
    colab: Colab, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    space = _run_all(colab)
    capsys.readouterr()
    monkeypatch.setattr(lp, "ruled_out", lambda *_a: "collapse at generation 3")
    _run_all(colab, space, SECOND_SEED=True)
    assert "install" not in colab.did
    assert _said(capsys)[1]["verdict"]["winner"] is None


@pytest.mark.parametrize(
    ("changed", "says"),
    [
        ({"fetch_fails": True}, "the pinned commit could not be fetched: CalledProcessError"),
        ({"gpu": "Tesla T4, 15360"}, "made for an L4"),
        ({"ram": 12.7}, "main memory (GiB): this runtime has 12.7"),
        ({"drive_mounts": False}, "Drive could not be connected (ValueError)"),
        ({"drive_free": 1.0}, "Drive has 1.0 GiB free, and the pilot needs 5"),
        ({"install_fails": True}, "the install failed: CalledProcessError"),
        ({"stop_in_smoke": lp.Refused("the loop refused its config")}, "refused its config"),
    ],
)
def test_a_stop_before_the_pilot_says_why_and_ends_the_runtime(
    colab: Colab,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    changed: dict[str, Any],
    says: str,
) -> None:
    vars(colab).update(changed)
    _run_all(colab)
    text, block = _said(capsys)
    assert says in block["stopped_by"] and f"THE PILOT STOPS: {block['stopped_by']}" in text
    assert "NOT FINISHED" in text and _saved(tmp_path / "drive") == []
    assert not any(step.startswith("play") for step in colab.did)
    assert colab.waiting() == [3] and STILL_RUNNING not in text


def test_an_error_that_is_no_sentence_comes_with_its_traceback(
    colab: Colab, capsys: pytest.CaptureFixture[str]
) -> None:
    colab.stop, colab.plays = ValueError("odd\nand long"), 0
    _run_all(colab)
    _, block = _said(capsys)
    assert block["stopped_by"] == "the pilot failed: ValueError: odd"
    assert "Traceback" in block["stop_details"][0]


def test_a_pilot_that_lies_on_the_runtime_only_is_never_lost(
    colab: Colab, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    colab.stop, colab.plays = lp.Refused("the time limit was reached"), 1
    networks = tmp_path / "areneon" / lp.FILES / "weights"
    networks.mkdir(parents=True)
    space = _run_all(colab, USE_DRIVE=False)
    assert colab.waiting() == [] and STILL_RUNNING in _said(capsys)[0]
    assert networks.exists(), "an unfinished pilot goes on from them"
    colab.stop = None
    _run_all(colab, space, USE_DRIVE=False)
    assert colab.waiting() == [] and STILL_RUNNING in _said(capsys)[0]
    assert not networks.exists()


def test_a_drive_that_does_not_confirm_keeps_the_runtime(
    colab: Colab, capsys: pytest.CaptureFixture[str]
) -> None:
    colab.drive_confirms = False
    _run_all(colab)
    assert colab.waiting() == [] and STILL_RUNNING in _said(capsys)[0]


def test_a_result_that_cannot_be_saved_keeps_the_runtime(
    colab: Colab, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    save = st.Store.save

    def full(self: st.Store, name: str, value: Any) -> None:
        if name == "result":
            raise OSError("no space")
        save(self, name, value)

    monkeypatch.setattr(st.Store, "save", full)
    _run_all(colab)
    assert colab.waiting() == [] and STILL_RUNNING in _said(capsys)[0]


@pytest.mark.parametrize("confirms", [True, False])
def test_a_hanging_pilot_is_ended_from_outside_with_what_was_finished(
    colab: Colab, capsys: pytest.CaptureFixture[str], confirms: bool
) -> None:
    colab.stop, colab.plays, colab.drive_confirms = KeyboardInterrupt(), 1, confirms
    with pytest.raises(KeyboardInterrupt):  # the stand-in of a cell that never comes back
        _run_all(colab)
    assert colab.waiting() == [LAST_RESORT]
    capsys.readouterr()
    colab.fire()
    text, block = _said(capsys)
    assert block["stopped_by"] == "11 hours have passed since the start"
    assert [run["finished"] for run in block["runs"]] == [True]
    assert ("end" in colab.did) is confirms and STILL_RUNNING in text, "the stand-in never ends"


def test_the_smoke_uses_no_drive_and_keeps_its_runtime(
    colab: Colab, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    colab.gpu = ""
    _run_all(colab, SMOKE_ONLY=True)
    assert colab.did == ["install", "smoke", "download"]
    text, block = _said(capsys)
    assert "THE SMOKE IS FINISHED." in text and block["smoke_only"] is True
    assert len(block["runs"]) == 2 and colab.waiting() == [] and STILL_RUNNING in text
    assert not (tmp_path / "drive").exists()


def test_the_runtime_stays_on_when_that_is_asked_or_it_cannot_be_ended(
    colab: Colab, capsys: pytest.CaptureFixture[str]
) -> None:
    space = _run_all(colab, DISCONNECT_AT_END=False)
    assert colab.waiting() == [] and STILL_RUNNING in _said(capsys)[0]
    colab.end_fails = True
    _run_all(colab, space)
    capsys.readouterr()
    colab.fire()
    assert STILL_RUNNING in capsys.readouterr().out


def test_outside_colab_a_stop_is_a_failure_of_the_program(
    colab: Colab, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "google.colab", None)
    colab.install_fails = True
    with pytest.raises(SystemExit) as stop:
        _run_all(colab, SMOKE_ONLY=True)
    assert stop.value.code == 1 and colab.did == [] and colab.waiting() == []


def test_ending_the_runtime_is_the_speed_tests_own_code() -> None:
    def functions(path: Path) -> dict[str, str]:
        cells = json.loads(path.read_text())["cells"]
        sources = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        nodes = [n for text in sources for n in ast.parse(text).body]
        return {n.name: ast.unparse(n) for n in nodes if isinstance(n, ast.FunctionDef)}

    here, there = functions(NOTEBOOK), functions(NOTEBOOK.with_name("speed-test.ipynb"))
    for name in ("end", "drive_is_done"):
        assert here[name] == there[name], f"{name}: change it in both notebooks"


def test_ci_runs_the_whole_notebook_in_smoke_mode_and_starts_for_every_file_it_reads() -> None:
    doc: dict[Any, Any] = yaml.safe_load(WORKFLOW.read_text())
    assert doc["permissions"] == {"contents": "read"}
    trigger: dict[str, Any] = doc["on"] if "on" in doc else doc[True]
    paths = trigger["pull_request"]["paths"]
    evaluation = DECLARATION["evaluation"]["teams"]
    needed = {*MODULES.values(), lp.DECLARATION, evaluation, DECLARATION["template"]}
    assert needed | {"notebooks/learning-rate-pilot.ipynb"} <= set(paths)
    assert all((ROOT / path).is_file() for path in paths)
    text = WORKFLOW.read_text()
    assert "tests/scripts/run_notebook.py" in text and "SMOKE_ONLY=true" in text
    assert "secrets." not in text
