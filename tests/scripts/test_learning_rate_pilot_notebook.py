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


def test_the_defaults_train_one_setting_and_send_nothing_to_drive() -> None:
    assert _parameter("SETTING") in DECLARATION["variants"]
    for name in ("SECOND_SEED", "SMOKE_ONLY", "KEEP_PROGRESS_IN_DRIVE", "KEEP_RUNTIME"):
        assert _parameter(name) is False, name
    assert _parameter("WITHOUT_BROWSER") is False
    assert _parameter("GPU") == "L4" and lp.PROFILES["L4"] == st.NATIVE_PROFILE
    for gpu in lp.PROFILES:
        assert f'"{gpu}"' in _code()[0].splitlines()[3] and f'`"{gpu}"`' in DOC.read_text()
    assert f"| `MICRO_BATCH` | `{_parameter('MICRO_BATCH')}` |" in DOC.read_text()
    assert _parameter("REPO") == "piglor/areneon"
    assert (_parameter("MAX_HOURS") + 1) * 60 == LAST_RESORT
    assert f"areneon/{lp.FILES}" in _code()[1], "where the logs are"
    for marker in (lp.BEGIN, lp.END):
        assert f'print("{marker}")' in _code()[1], "what the comparison looks for"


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
    for path in ("scripts/learning_rate_pilot.py", lp.DECLARATION):
        pinned = _git("show", f"{pin}:{path}").stdout
        assert pinned == (ROOT / path).read_text(), (
            f"the notebook's pin is stale: {path} at COMMIT {pin[:12]} is not this checkout's; "
            "set COMMIT to a commit that has it"
        )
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
            "Synthetic data only",
            "ENDS BY ITSELF 60 MINUTES AFTER THE BLOCK",
            "File > Save a copy in Drive",
            "off by default",
            "are deleted with the runtime",
            f"{DECLARATION['generations']} generations of {DECLARATION['games']} games",
        ):
            assert needed in words, needed
    for text in (_code()[0], DOC.read_text()):
        for told in ("MyDrive/areneon-learning-rate-pilot", "in its bin", "from the", "private"):
            assert told in text, f"what the switch does: {told}"
    for text in (NOTEBOOK.read_text(), DOC.read_text()):
        assert not re.search(r"ADR-?\d|#\d{3,}|redmine|private-data/|ticket", text, re.IGNORECASE)
        assert not re.search(r"(token|secret|password|api[_-]?key)", text, re.IGNORECASE)


# ---- the whole notebook, with stand-ins for Colab, the timers, the shell and the playing ----


class Colab:
    """Stands in for `google.colab`, the timers, the shell and the runs; `did` is what happened."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.did: list[str] = []
        self.copies: bool | None = None
        self.profiles: set[str] = set()
        self.timers: dict[int, tuple[float, Any]] = {}
        self.gpu = "NVIDIA L4, 23034"
        self.ram = 50.0
        self.drive_free = 12.0
        self.drive_confirms = self.drive_mounts = True
        self.fetch_fails = self.install_fails = self.end_fails = False
        #: Raised in place of the end of the smoke, or of the training after `trained` generations.
        self.stop_in_smoke: BaseException | None = None
        self.stop: BaseException | None = None
        self.smoke_start_fails = False
        self.trained = 3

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

    def play(self, session: lp.Session, run: lp.Run) -> None:
        """Trains the run as the driver would, until `stop`."""
        smoke, generations = session.stage.smoke, session.stage.declaration["generations"]
        self.did.append("smoke" if smoke else f"play {run.key}")
        self.copies = session.copies
        self.profiles.add(session.stage.profile)
        if smoke:
            sizes = [{"micro_batch": n, "fits": True, "enough": True} for n in (64, 128, 256)]
            known = {"left_mib": None}  # as on a machine without a GPU
            session.store.save(f"memory-{run.key}", {"sizes": [one | known for one in sizes]})
        if smoke and self.smoke_start_fails:
            session.store.save(f"failed-{run.key}", {"starts": [{"reason": "odd"}]})
        if (stop := self.stop_in_smoke if smoke else self.stop) is not None:
            log = session.stage.folder(run) / "loop.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("\n".join(f"line {n}" for n in range(100)))
            self.save(session, run, self.trained)
            raise stop
        self.save(session, run, generations)

    @staticmethod
    def save(session: lp.Session, run: lp.Run, generations: int) -> None:
        zeros = dict.fromkeys(lp.COLUMNS, 0)
        weights = {"battle": run.key}
        rows = [
            {**zeros, "generation": g, "alarms": [], "checkpoints": weights}
            for g in range(1, generations + 1)
        ]
        session.store.save(run.key, {"generations": rows})
        for generation, games in session.games.items():
            if generation <= generations:
                ends = dict.fromkeys(lp.ENDS, 0) | {"wins": games // 2, "losses": games // 2}
                pairs = [k % 5 for k in range(games // 2)]
                match = {"checkpoints": weights, "pairs": pairs, "ends": ends, "mean_turns": 9.5}
                session.store.save(f"match-{run.key}-g{generation}", match)


def _method(call: Any) -> Any:
    """A plain function, so that the class binds it as a method."""

    def method(self: Any, *given: Any) -> Any:
        return call(self, *given)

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
    monkeypatch.setattr(st, "check_pins", lambda *_a: {"module": "m", "ledger": "l"})
    monkeypatch.setattr(st, "install", stand_in.install)
    monkeypatch.setattr(lp, "make_teams", lambda _stage: None)
    monkeypatch.setattr(lp.Session, "play", _method(stand_in.play))
    space = types.SimpleNamespace
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: space(free=stand_in.drive_free * 2**30))
    monkeypatch.chdir(tmp_path)
    return stand_in


def _run_all(colab: Colab, space: dict[str, Any] | None = None, **changed: Any) -> dict[str, Any]:
    """Every code cell in order, as Run all does; no cell may raise. The same `space` is the same
    runtime once more. Drive's folder is `tmp/drive`."""
    space = {"HERE": colab.tmp} if space is None else space
    read = (lp.DECLARATION, DECLARATION["evaluation"]["teams"], DECLARATION["template"])
    for path in (*lp.PROFILES.values(), *read):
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


RUN = "rate-pilot-steady-6101"
A100 = "NVIDIA A100-SXM4-40GB, 40960"
IN_AN_HOUR = "THIS RUNTIME ENDS BY ITSELF IN 60 MINUTES, AT "
COPY_IT = "COPY THE BLOCK ABOVE BEFORE YOU CLOSE THIS TAB."


def _ends_in_an_hour(colab: Colab, text: str) -> None:
    after = text[text.index("=== RESULT JSON END ===") :]
    assert re.search(IN_AN_HOUR + r"\d\d:\d\d UTC\.", after) and COPY_IT in after
    assert colab.waiting() == [60]


def test_one_session_trains_one_setting_without_drive_and_ends_an_hour_later(
    colab: Colab, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run_all(colab)
    assert colab.did == ["install", "smoke", f"play {RUN}", "download"], "Drive is not touched"
    assert not (tmp_path / "drive").exists() and colab.copies is False
    text, block = _said(capsys)
    assert "THE SETTING 'steady' IS FINISHED." in text and "stopped_by" not in block
    assert block["setting"] == "steady" and block["finished"] is True
    assert block["machine"]["vcpus"] == 12
    assert block["pins"] == {"commit": _parameter("COMMIT"), "module": "m", "ledger": "l"}
    assert "verdict" not in block, "one setting decides nothing"
    for match in block["scores"].values():
        assert match["ends"].keys() == set(lp.ENDS) and match["mean_turns"] == 9.5
    _ends_in_an_hour(colab, text)
    colab.fire()
    assert colab.did[-1] == "end"


def test_the_blocks_of_two_sessions_can_be_compared(
    colab: Colab, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = []
    for name in DECLARATION["variants"]:
        _run_all(colab, SETTING=name)
        text, block = _said(capsys)
        assert block["setting"] == name
        paths.append(tmp_path / f"{name}.txt")
        paths[-1].write_text(text)
    assert lp.main(["compare", *map(str, paths)]) == 0
    assert "steady" in capsys.readouterr().out


def test_an_a100_plays_with_its_own_settings_and_is_not_compared_with_an_l4(
    colab: Colab, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = []
    for name, gpu, printed in (("steady", "L4", colab.gpu), ("rising", "A100", A100)):
        colab.gpu, colab.profiles = printed, set()
        _run_all(colab, SETTING=name, GPU=gpu)
        text, block = _said(capsys)
        assert block["finished"] is True and "stopped_by" not in block
        assert colab.profiles == {lp.PROFILES[gpu]}, "the smoke and the training"
        assert block["native_profile"] == Path(lp.PROFILES[gpu]).stem
        assert [found["micro_batch"] for found in block["memory_check"]] == [64, 128, 256]
        paths.append(tmp_path / f"{name}.txt")
        paths[-1].write_text(text)
    assert lp.main(["compare", *map(str, paths)]) != 0
    assert "not made with the same native_profile" in capsys.readouterr().err


def test_results_of_one_gpu_are_not_gone_on_with_on_another(
    colab: Colab, capsys: pytest.CaptureFixture[str]
) -> None:
    _run_all(colab)
    colab.gpu = A100
    _run_all(colab, GPU="A100")
    assert colab.did == ["install", "smoke", f"play {RUN}", "download"]


def test_the_second_seed_is_another_run(colab: Colab, capsys: pytest.CaptureFixture[str]) -> None:
    _run_all(colab, SECOND_SEED=True)
    assert f"play rate-pilot-steady-{DECLARATION['seeds'][1]}" in colab.did
    assert _said(capsys)[1]["seed"] == DECLARATION["seeds"][1]


def test_run_all_goes_on_while_the_runtime_lasts_and_moves_its_end(
    colab: Colab, capsys: pytest.CaptureFixture[str]
) -> None:
    colab.stop = lp.Refused("the time limit was reached")
    space = _run_all(colab)
    text, block = _said(capsys)
    assert "THIS SETTING IS NOT FINISHED." in text and "while this runtime lasts" in text
    assert block["stopped_by"] == "the time limit was reached" and block["finished"] is False
    assert block["log"] == [f"line {n}" for n in range(60, 100)] and block["stop_details"] == []
    _ends_in_an_hour(colab, text)
    colab.stop = None
    _run_all(colab, space)
    assert colab.did == ["install", f"play {RUN}", "download"], "no second smoke: it has begun"
    text, block = _said(capsys)
    assert block["finished"] is True
    _ends_in_an_hour(colab, text)
    _run_all(colab, space)
    assert colab.did == ["download"], "a finished setting is only printed again"
    assert _said(capsys)[1] == block


def test_with_the_switch_a_new_session_goes_on_from_drive(
    colab: Colab, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    colab.stop = lp.Refused("the time limit was reached")
    _run_all(colab, KEEP_PROGRESS_IN_DRIVE=True)
    assert "Open the notebook again and choose Run all" in _said(capsys)[0]
    assert colab.copies is True and list((tmp_path / "drive").rglob(f"{RUN}.json"))
    colab.fire()
    assert colab.did[-2:] == ["flush 10", "end"], "Drive gets the last files first"
    colab.stop = None
    shutil.rmtree(tmp_path / "areneon")
    _run_all(colab, KEEP_PROGRESS_IN_DRIVE=True)
    assert colab.did[:2] == ["install", f"play {RUN}"]
    assert _said(capsys)[1]["finished"] is True


@pytest.mark.parametrize(
    ("changed", "parameters", "says"),
    [
        ({"fetch_fails": True}, {}, "the pinned commit could not be fetched: CalledProcessError"),
        ({"gpu": "Tesla T4, 15360"}, {}, "made for an L4"),
        ({"gpu": A100}, {}, "made for an L4"),
        ({}, {"GPU": "A100"}, "made for an A100"),
        ({}, {"GPU": "T4"}, "GPU is one of L4, A100"),
        ({"ram": 12.7}, {}, "main memory (GiB): this runtime has 12.7"),
        ({}, {"SETTING": "fast"}, "SETTING is one of steady, rising"),
        (
            {"drive_mounts": False},
            {"KEEP_PROGRESS_IN_DRIVE": True},
            "Drive could not be connected (ValueError)",
        ),
        (
            {"drive_free": 1.0},
            {"KEEP_PROGRESS_IN_DRIVE": True},
            "Drive has 1.0 GiB free, and the copies need 5",
        ),
        ({"install_fails": True}, {}, "the install failed: CalledProcessError"),
        ({"stop_in_smoke": lp.Refused("the loop refused its config")}, {}, "refused its config"),
    ],
)
def test_a_stop_before_the_training_says_why_in_the_block(
    colab: Colab,
    capsys: pytest.CaptureFixture[str],
    changed: dict[str, Any],
    parameters: dict[str, Any],
    says: str,
) -> None:
    vars(colab).update(changed)
    _run_all(colab, **parameters)
    text, block = _said(capsys)
    assert says in block["stopped_by"] and "THIS SETTING IS NOT FINISHED." in text
    assert not any(step.startswith("play") for step in colab.did)
    assert bool(block["log"]) is ("stop_in_smoke" in changed)
    _ends_in_an_hour(colab, text)


def test_an_error_that_is_no_sentence_comes_with_its_traceback(
    colab: Colab, capsys: pytest.CaptureFixture[str]
) -> None:
    colab.stop = ValueError("odd\nand long")
    _run_all(colab)
    _, block = _said(capsys)
    assert block["stopped_by"] == "the training failed: ValueError: odd"
    assert "Traceback" in block["stop_details"][0]


def test_results_that_cannot_be_read_still_give_a_block_and_an_end(
    colab: Colab, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(*_: Any) -> None:
        raise KeyError("x")

    monkeypatch.setattr(lp, "block", broken)
    _run_all(colab)
    text, block = _said(capsys)
    assert block["stopped_by"].startswith("the results could not be read: KeyError")
    _ends_in_an_hour(colab, text)


def test_a_hanging_training_is_ended_from_outside_with_its_block(
    colab: Colab, capsys: pytest.CaptureFixture[str]
) -> None:
    colab.stop = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):  # the stand-in of a cell that never comes back
        _run_all(colab)
    assert colab.waiting() == [LAST_RESORT]
    capsys.readouterr()
    colab.fire()
    text, block = _said(capsys)
    assert block["stopped_by"] == "11 hours have passed since the start"
    assert block["finished"] is False and block["log"]
    _ends_in_an_hour(colab, text)


def test_the_smoke_uses_no_drive_and_no_gpu(
    colab: Colab, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    colab.gpu = ""
    _run_all(colab, SMOKE_ONLY=True, KEEP_PROGRESS_IN_DRIVE=True, SECOND_SEED=True)
    assert colab.did == ["install", "smoke", "download"] and colab.copies is True
    text, block = _said(capsys)
    assert "THE SMOKE IS FINISHED." in text and block["smoke"] is True
    assert not (tmp_path / "drive").exists()


def test_the_runtime_stays_on_only_when_that_is_asked(
    colab: Colab, capsys: pytest.CaptureFixture[str]
) -> None:
    space = _run_all(colab, KEEP_RUNTIME=True)
    text = _said(capsys)[0]
    assert colab.waiting() == [] and STILL_RUNNING in text and IN_AN_HOUR not in text
    colab.end_fails = True
    _run_all(colab, space)
    assert STILL_RUNNING not in capsys.readouterr().out
    colab.fire()
    assert STILL_RUNNING in capsys.readouterr().out, "Colab did not end it"


def test_outside_colab_a_stop_is_a_failure_of_the_program(
    colab: Colab, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "google.colab", None)
    colab.install_fails = True
    with pytest.raises(SystemExit) as stop:
        _run_all(colab, SMOKE_ONLY=True)
    assert stop.value.code == 1 and colab.did == [] and colab.waiting() == []


@pytest.mark.parametrize("in_colab", [True, False])
def test_a_program_gets_files_and_an_exit_status_and_ends_the_machine_itself(
    colab: Colab,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    in_colab: bool,
) -> None:
    if not in_colab:
        monkeypatch.setitem(sys.modules, "google.colab", None)
    colab.stop = lp.Refused("3 starts brought no generation")
    with pytest.raises(SystemExit) as stop:
        _run_all(colab, WITHOUT_BROWSER=True, MICRO_BATCH=256)
    assert stop.value.code == 1
    text, block = _said(capsys)
    assert json.loads((tmp_path / "learning-rate-pilot.json").read_text()) == block
    [kept] = block["files_kept"]
    assert re.fullmatch(rf"pilot/{RUN}-[0-9a-f]{{8}}/loop\.log", kept)
    assert block["micro_batch"] == 256 and (tmp_path / "pilot-results/evidence" / kept).is_file()
    assert "download" not in colab.did and "end" not in colab.did and colab.waiting() == []
    assert IN_AN_HOUR not in text
    colab.stop = None
    _run_all(colab, WITHOUT_BROWSER=True)  # another number does not go on with those results
    assert colab.did == ["install", "smoke", f"play {RUN}"] and colab.waiting() == []
    assert _said(capsys)[1]["finished"] is True


def test_without_a_browser_a_hanging_training_still_gives_its_block(
    colab: Colab, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    colab.stop = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        _run_all(colab, WITHOUT_BROWSER=True)
    assert colab.waiting() == [LAST_RESORT]
    colab.fire()
    assert "hours have passed" in _said(capsys)[1]["stopped_by"]
    assert (tmp_path / "learning-rate-pilot.json").is_file() and colab.waiting() == []


@pytest.mark.parametrize("only", [True, False])
def test_a_smoke_start_that_was_made_good_still_stops_the_pilot(
    colab: Colab, capsys: pytest.CaptureFixture[str], only: bool
) -> None:
    colab.smoke_start_fails = True
    with pytest.raises(SystemExit) as stop:  # what a runner without a browser sees
        _run_all(colab, WITHOUT_BROWSER=True, SMOKE_ONLY=only)
    assert stop.value.code == 1 and colab.did == ["install", "smoke"], "nothing is trained"
    block = _said(capsys)[1]
    assert "1 of the smoke's starts failed" in block["stopped_by"] and "odd" in block["stopped_by"]
    named = block["failed_starts" if only else "failed_smoke_starts"]
    assert named == [{"reason": "odd"}]


def test_drive_is_refused_without_a_browser(
    colab: Colab, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        _run_all(colab, WITHOUT_BROWSER=True, KEEP_PROGRESS_IN_DRIVE=True)
    assert "Drive asks a person" in _said(capsys)[1]["stopped_by"]
    assert colab.did == [] and not (tmp_path / "drive").exists()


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
