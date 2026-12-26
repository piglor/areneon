"""The speed test notebook: its pin, its order, its calls, and the runner CI proves it with."""

# ruff: noqa: PT018
from __future__ import annotations

import ast
import contextlib
import json
import re
import subprocess
import sys
import time
import traceback
import types
import urllib.error
import urllib.request
from email.message import Message
from http import HTTPStatus
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]
from areneon_ml.loop import memory_guard
from areneon_ml.loop.native_run import DEFAULT_WRITERS

from scripts import native_profile as np
from scripts import speed_test as st
from tests.scripts.run_notebook import run_notebook

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/speed-test.ipynb"
DOC = ROOT / "docs/colab-speed-test.md"
WORKFLOW = ROOT / ".github/workflows/speed-test-smoke.yml"
PIN = re.compile(r'COMMIT = "([0-9a-f]{40})"')
#: What the notebook calls its imports (module alias to the repo path of the module).
MODULES = {"np": "scripts/native_profile.py", "st": "scripts/speed_test.py"}
#: Files the notebook runs from its pinned commit.
PINNED_FILES = (
    *MODULES.values(),
    "packages/team-dataset/scripts/opponent-sheet-source.ts",
    "packages/team-dataset/scripts/native-sheet-config.ts",
    "scripts/native_module_release.py",
    "scripts/native_module_artifact.py",
    "packages/team-dataset/scripts/mc-generations.ts",
    "packages/team-dataset/scripts/native-campaign-ledger-asset.ts",
    "packages/team-dataset/scripts/differential-native-seat.ts",
)


def _cells() -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = json.loads(NOTEBOOK.read_text())["cells"]
    return cells


def _code() -> list[str]:
    return ["".join(c["source"]) for c in _cells() if c["cell_type"] == "code"]


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)


def _pin() -> str:
    found = PIN.search(_code()[0])
    assert found is not None, "the first cell pins a full commit"
    return found[1]


def _pinned() -> str:
    pin = _pin()
    if _git("cat-file", "-e", f"{pin}^{{commit}}").returncode != 0:
        pytest.skip("the pinned commit is not fetched in this checkout")
    return pin


def test_the_notebook_is_a_clean_notebook_for_an_l4_with_high_ram() -> None:
    doc = json.loads(NOTEBOOK.read_text())
    assert doc["nbformat"] == 4 and doc["metadata"]["accelerator"] == "GPU"
    assert doc["metadata"]["colab"]["gpuType"] == "L4"
    assert doc["metadata"]["colab"]["machine_shape"] == "hm"
    ids = [c["id"] for c in doc["cells"]]
    assert len(ids) == len(set(ids))
    assert all(c["outputs"] == [] for c in doc["cells"] if c["cell_type"] == "code")
    for source in _code():
        ast.parse(source)


def test_the_first_cell_only_sets_the_parameters() -> None:
    values: dict[str, Any] = {}
    for node in ast.parse(_code()[0]).body:
        assert isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        values[node.targets[0].id] = ast.literal_eval(node.value)
    assert values.keys() == {
        "COMMIT",
        "MODULE",
        "REPO",
        "SMOKE_ONLY",
        "USE_DRIVE",
        "MAX_HOURS",
        "PARALLEL_CHECKS",
        "CHECK_PROCESSES",
        "DISCONNECT_AT_END",
    }
    assert values["REPO"] == "piglor/areneon" and values["SMOKE_ONLY"] is False
    assert values["PARALLEL_CHECKS"] is False and values["CHECK_PROCESSES"] == 1


def test_both_switches_of_the_checks_reach_the_smoke_and_the_training_loop() -> None:
    calls = [
        {word.arg: ast.unparse(word.value) for word in node.keywords}
        for source in _code()
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "st.make_stage"
    ]
    assert len(calls) == 2
    for call in calls:
        assert call["parallel_checks"] == "PARALLEL_CHECKS"
        assert call["check_processes"] == "CHECK_PROCESSES"


def test_the_helpers_are_the_only_project_imports_and_come_after_the_fetch() -> None:
    lines = [
        (cell, number, line)
        for cell, source in enumerate(_code())
        for number, line in enumerate(source.splitlines(), 1)
    ]
    [fetch] = [(c, n) for c, n, line in lines if "git fetch" in line]
    found: dict[str | None, str] = {}
    for cell, source in enumerate(_code()):
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom) and node.module == "scripts":
                assert (cell, node.lineno) > fetch
                found |= {a.asname: f"scripts/{a.name}.py" for a in node.names}
            else:
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
                assert not [n for n in names if n.startswith(("areneon", "scripts", "ml"))]
    assert found == MODULES


def test_the_machine_and_the_pins_are_checked_before_anything_is_installed_or_played() -> None:
    text = "\n".join(_code())
    order = [
        "st.check_machine(",
        "st.gpu_index(",
        "st.require_gpu(",
        "st.check_pins(",
        "downloads())",
        "watchdog.start(",
        "st.install(",
        "np.machine_facts(",
        "st.smoke_config(",
        "st.require_time(DEADLINE",
        "st.train(full",
        "st.play_pairs(full",
        "st.summarise(played, plan",
        "np.delete_weights(",
    ]
    positions = [text.index(call) for call in order]
    assert positions == sorted(positions)


def _calls() -> list[tuple[str, str, list[str]]]:
    return [
        (node.func.value.id, node.func.attr, [k.arg for k in node.keywords if k.arg])
        for source in _code()
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in MODULES
    ]


def _definitions(text: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef):
            a = node.args
            out[node.name] = {arg.arg for arg in (*a.posonlyargs, *a.args, *a.kwonlyargs)}
        elif isinstance(node, ast.ClassDef):
            out[node.name] = set()
    return out


def _check_calls(read: Any) -> None:
    calls = _calls()
    assert {alias for alias, _, _ in calls} == set(MODULES)
    for alias, function, keywords in calls:
        defined = _definitions(read(MODULES[alias]))
        assert function in defined, f"{alias}.{function} is not defined"
        assert set(keywords) <= defined[function], f"{alias}.{function}({keywords})"


def test_the_working_tree_defines_every_function_and_keyword_the_notebook_uses() -> None:
    _check_calls(lambda path: (ROOT / path).read_text())


def test_the_pinned_commit_has_every_file_function_and_keyword_the_notebook_uses() -> None:
    pin = _pinned()
    helper = _git("show", f"{pin}:{MODULES['st']}").stdout
    names = ("CONFIG", "PLAN", "NATIVE_PROFILE", "MORE_THREADS_PROFILE")  # the pin's own files
    own = [re.search(rf'^{name} = "(.+)"$', helper, re.MULTILINE) for name in names]
    assert all(own)
    for path in (*PINNED_FILES, *(found[1] for found in own if found is not None)):
        assert _git("cat-file", "-e", f"{pin}:{path}").returncode == 0, f"{path} is not in the pin"
    _check_calls(lambda path: _git("show", f"{pin}:{path}").stdout)


def test_the_pin_is_in_the_history_and_its_module_was_built_from_the_same_crates() -> None:
    pin = _pinned()
    if _git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("shallow history: the pin cannot be checked")
    assert _git("merge-base", "--is-ancestor", pin, "HEAD").returncode == 0
    module = re.search(r'^MODULE = "([0-9a-f]{40})"', _code()[0], re.MULTILINE)
    assert module is not None
    for path in st.MODULE_SOURCES:
        built, pinned = (_git("rev-parse", f"{c}:{path}").stdout for c in (module[1], pin))
        assert built and built == pinned, f"{path} differs between the module and the pin"


def test_the_pinned_service_takes_the_setting_the_test_plays_with() -> None:
    pin = _pinned()
    helper = _git("show", f"{pin}:{MODULES['st']}").stdout
    service = _git("show", f"{pin}:ml/areneon_ml/native_play/service.py").stdout
    for text in (helper, service):
        assert re.search(rf'^REGIMES_ENV = "{st.REGIMES_ENV}"$', text, re.MULTILINE)
    assert 'REGIMES = ("apart", "together")' in service


def test_the_result_so_far_is_shown_between_its_own_marks(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    plan = json.loads((ROOT / st.PLAN).read_text())
    store = st.Store(tmp_path)
    _own("show_so_far", st=st, np=np, store=store, plan=plan, COMMIT="c")(1)
    begin, block, end = capsys.readouterr().out.splitlines()
    assert (begin, end) == ("=== RESULT SO FAR BEGIN ===", "=== RESULT SO FAR END ===")
    assert json.loads(block)["commit"] == "c"
    assert "after=show_so_far" in "\n".join(_code())


def test_the_result_is_printed_once_and_the_weights_are_deleted_in_the_last_cell() -> None:
    text = "\n".join(_code())
    assert text.count("=== RESULT JSON BEGIN ===") == text.count("=== RESULT JSON END ===") == 1
    assert "np.delete_weights(" in _code()[-1]
    assert _code()[-1].index("np.delete_weights(") < _code()[-1].index("files.download(")


def test_the_notebook_and_its_page_are_usage_only_and_carry_no_key() -> None:
    for text in (NOTEBOOK.read_text(), DOC.read_text()):
        assert not re.search(r"ADR-?\d|#\d{3,}|redmine|private-data/|ticket", text, re.IGNORECASE)
        assert not re.search(r"(token|secret|password|api[_-]?key)", text, re.IGNORECASE)
        assert "Synthetic data only" in text
    assert "notebooks/speed-test.ipynb" in DOC.read_text()
    assert "result.json" in DOC.read_text()


def test_the_page_states_the_limits_the_helper_enforces() -> None:
    page = DOC.read_text()
    limits = st.FULL_LIMITS
    for needed in (
        f"{limits.vcpus} vCPUs",
        f"{limits.ram_gib} GiB of memory",
        f"{limits.ram_available_gib} GiB of it free",
        f"{limits.disk_gib} GiB of free disk",
    ):
        assert needed in page and needed in NOTEBOOK.read_text(), needed


# ---- what the notebook says beside the ratio ----


def _own(name: str, **names: Any) -> Any:
    """A function the notebook defines itself, with the names it reads."""
    [node] = [
        n
        for source in _code()
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    namespace: dict[str, Any] = dict(names)
    exec(compile(ast.Module([node], []), name, "exec"), namespace)
    return namespace[name]


def test_the_gpu_use_is_read_from_nvidia_smis_lines() -> None:
    use = _own("gpu_use")
    assert use("10, 900\n[N/A], 5\n50, 1200\n") == {
        "mean_percent": 30,
        "max_percent": 50,
        "max_memory_mib": 1200,
    }
    assert use("") == use("no devices were found") == {}


def _guard(tmp: Path, **changed: Any) -> dict[str, Any]:
    """The notebook's own guard of a step and what it writes to."""
    names: dict[str, Any] = {
        "contextlib": contextlib,
        "traceback": traceback,
        "time": types.SimpleNamespace(strftime=time.strftime, sleep=lambda _s: None),
        "st": st,
        "HERE": tmp,
        "root": tmp,
        "host": "h",
        "store": st.Store(tmp / "drive/s"),
        "failures": [],
        "failure": {},
        **changed,
    }
    names["note_failure"] = _own("note_failure", **names)
    names["keep_logs"] = _own("keep_logs", **names)
    return names | {"step": _own("step", **names)}


def test_a_failing_step_is_written_down_and_does_not_stop_the_notebook(tmp_path: Path) -> None:
    names = _guard(tmp_path)
    failures, guard = names["failures"], names["step"]
    with guard("the runs"):
        pass
    assert failures == [] and names["failure"] == {}
    with guard("the runs"):
        raise ValueError("no luck")
    assert failures == ["the runs: ValueError: no luck"]
    assert names["failure"]["reason"] == "no luck"
    with pytest.raises(KeyboardInterrupt), guard("the runs"):
        raise KeyboardInterrupt


def test_logs_drive_does_not_take_are_tried_again_and_never_cost_the_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    tries: list[int] = []

    def busy(*_: Any) -> list[str]:
        tries.append(1)
        if len(tries) in (1, 3, 4, 5, 6):
            raise OSError("Drive is busy")
        return ["a.log"]

    monkeypatch.setattr(st, "keep_evidence", busy)
    names = _guard(tmp_path)
    with names["step"]("the runs"):
        raise ValueError("no luck")
    assert names["failure"]["files_kept"] == ["a.log"] and len(tries) == 2
    never = _guard(tmp_path)
    with never["step"]("the runs"):
        raise ValueError("no luck")
    assert len(tries) == 6, "four times, then the test goes on"
    assert never["failures"] == ["the runs: ValueError: no luck"]
    assert never["failure"]["reason"] == "no luck" and "files_kept" not in never["failure"]
    assert "could not all be saved: Drive is busy" in capsys.readouterr().out

    def unreadable(*_: Any) -> None:
        raise OSError("no such disk")

    monkeypatch.setattr(st, "failure_facts", unreadable)
    with never["step"]("the last run"):
        raise ValueError("again")
    assert never["failures"][1:] == ["the last run: ValueError: again"]


def test_the_block_says_why_the_training_loop_failed_and_the_logs_outlive_the_clean_up(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cells from the training loop to the last one, with a loop that fails on purpose."""
    said = "areneon_ml.loop: the learner ran out of GPU memory"
    program = f"import sys; print('generation 1'); print({said!r}, file=sys.stderr); sys.exit(5)"
    folder = tmp_path / ".tmp/speed-test-full"
    folder.mkdir(parents=True)
    ctx = np.Context(
        tmp_path, folder / "out", folder / "c", folder / "p", folder / "run",
        tmp_path, tmp_path, {}, 1, 2,
    )  # fmt: skip
    step = np.Step("2 generations", (sys.executable, "-u", "-c", program), str(tmp_path))
    monkeypatch.setattr(st, "checkpoint_step", lambda _stage: step)
    monkeypatch.setattr(st, "make_stage", lambda *_a, **_k: st.Stage(ctx, {}))
    monkeypatch.setattr(st, "input_facts", lambda _c: {"encoder_options": [], "notes": []})
    monkeypatch.setattr(st, "size_note", lambda _c: "size")
    checked = {"micro_batch": 64, "fits": True, "left_mib": 6650, "enough": True}
    smoke_store = st.Store(tmp_path / "smoke")
    smoke_store.save("learner-h", {"memory_check": [checked]})
    colab = Colab()
    names = _guard(tmp_path) | {
        "np": np,
        "to_play": True,
        "SMOKE_ONLY": False,
        "PARALLEL_CHECKS": False,
        "CHECK_PROCESSES": 1,
        "DISCONNECT_AT_END": True,
        "COMMIT": "c",
        "DEADLINE": float("inf"),
        "machine": {"vcpus": 12},
        "plan": json.loads((ROOT / st.PLAN).read_text()),
        "config": {},
        "installed": None,
        "pins": {},
        "smoke_store": smoke_store,
        "with_gpu_use": lambda work: (work(), {}),
        "notes_on": lambda *_: [],
        "in_drive": True,
        "drive": colab,
        "files": colab,
        "runtime": colab,
        "end": colab.unassign,
        "threading": types.SimpleNamespace(Timer=colab.timer),
        "watchdog": None,
    }
    for number, source in enumerate(_code()[4:], 5):
        exec(compile(source, f"cell {number}", "exec"), names)
    printed = capsys.readouterr().out.splitlines()
    block = json.loads(printed[printed.index("=== RESULT JSON BEGIN ===") + 1])
    assert block["stopped_by"].startswith(
        f"the training loop: CommandFailed: {said} (exit status 5"
    )
    facts = block["failure"]
    assert facts["exit_status"] == 5 and facts["last_output"] == f"generation 1\n{said}"
    assert facts["disk_free_gib"] > 0 and "gpu_memory" in facts
    assert block["memory_check"]["sizes"] == [checked]
    assert "chosen limit, not a measured one" in block["memory_check"]["note"]
    assert block["learner_micro_batch"] == 64 and list(block["machines"]) == ["h"]
    assert not folder.exists(), "the weights are deleted"
    [kept] = (tmp_path / "drive/s").glob("failed-h-*")
    assert said in (kept / "speed-test-full/training.log").read_text()
    assert "speed-test-full/training.log" in facts["files_kept"]
    assert said in "\n".join(printed[: printed.index("=== RESULT JSON BEGIN ===")])


def test_the_memory_is_checked_before_the_real_size_is_trained() -> None:
    smoke, full = _code()[3], _code()[4]
    trained = smoke.index("st.train(smoke, check_memory=True)")
    assert trained < smoke.index("st.require_memory(") < smoke.index("st.play_pairs(smoke")
    assert "check_memory" not in full, "the weights the arms play with are not the check's"


def test_every_step_after_a_failure_is_left_out_and_the_result_is_printed_anyway() -> None:
    sources = _code()
    for source in sources[3:6]:
        [block] = [n for n in ast.parse(source).body if isinstance(n, ast.If)]
        assert "not failures" in ast.unparse(block.test)
        assert isinstance(block.body[0], ast.With), "the whole step is under the guard"
    for source in sources[6:]:
        assert not any(isinstance(n, ast.If) for n in ast.parse(source).body[:1]) or (
            "SMOKE_ONLY" in source.splitlines()[1]
        )
    last = sources[-1]
    assert last.index('store.save("result", result)') < last.index("drive.flush_and_unmount(")


class Colab:
    """Stands in for `google.colab` and the timers: writes down what the last cell does."""

    def __init__(self, *, flush: Exception | None = None) -> None:
        self.did: list[str] = []
        self.flush = flush
        self.pending: dict[int, Any] = {}

    def timer(self, seconds: float, call: Any) -> Any:
        colab, key = self, len(self.pending)

        class Timer:
            def start(self) -> None:
                colab.did.append(f"timer {seconds / 60:g}")
                colab.pending[key] = call

            def cancel(self) -> None:
                colab.pending.pop(key)

        return Timer()

    def flush_and_unmount(self, timeout_ms: int) -> None:
        self.did.append(f"flush {timeout_ms // 60000}")
        if self.flush is not None:
            raise self.flush

    def download(self, _path: str) -> None:
        self.did.append("download")

    def unassign(self) -> None:
        self.did.append("end")


def _run_last_cell(tmp: Path, colab: Colab, **changed: Any) -> None:

    def no_sleep(_seconds: float) -> None:
        raise AssertionError("the cell waits, so the browser never gets the download")

    names = {
        "HERE": tmp,
        "text": "{}",
        "result": {},
        "SMOKE_ONLY": False,
        "PARALLEL_CHECKS": False,
        "CHECK_PROCESSES": 1,
        "DISCONNECT_AT_END": True,
        "failures": [],
        "plan": json.loads((ROOT / st.PLAN).read_text()),
        "in_drive": True,
        "drive": colab,
        "files": colab,
        "runtime": colab,
        "end": colab.unassign,
        "threading": types.SimpleNamespace(Timer=colab.timer),
        "watchdog": types.SimpleNamespace(cancel=lambda: colab.did.append("watchdog off")),
        "store": st.Store(tmp / "drive/s"),
        "root": tmp,
        "st": st,
        "np": np,
        "time": types.SimpleNamespace(sleep=no_sleep),
        **changed,
    }
    exec(compile(_code()[-1], "the last cell", "exec"), names)


def test_the_runtime_ends_after_drive_and_the_download_from_a_timer(
    tmp_path: Path,
) -> None:
    colab = Colab()
    _run_last_cell(tmp_path, colab)
    assert colab.did == ["timer 30", "flush 10", "download", "timer 3", "watchdog off"]
    assert (tmp_path / "drive/s/result.json").is_file(), "saved before Drive is let go"
    [end] = colab.pending.values()
    end()
    assert colab.did[-1] == "end"


def test_a_drive_that_does_not_confirm_leaves_time_for_the_download(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    colab = Colab(flush=TimeoutError("slow"))
    _run_last_cell(tmp_path, colab, failures=["the runs: it broke"])
    assert colab.did == ["timer 30", "flush 10", "download", "timer 20", "watchdog off"]
    assert "Drive did not confirm" in capsys.readouterr().out


def test_a_runtime_that_holds_the_only_copy_is_not_ended(
    tmp_path: Path,
) -> None:
    colab = Colab()
    local = {"in_drive": False}
    _run_last_cell(tmp_path, colab, **local)
    assert colab.did == ["download", "watchdog off"] and colab.pending == {}
    not_colab = Colab()
    _run_last_cell(tmp_path, not_colab, runtime=None, watchdog=None, **local)
    assert not_colab.did == []
    with pytest.raises(RuntimeError, match="it broke"):
        _run_last_cell(tmp_path, Colab(), failures=["it broke"], **local)


def test_the_gpu_is_watched_only_while_the_work_runs(tmp_path: Path) -> None:
    calls: list[str] = []

    class Watch:
        def __init__(self, argv: list[str], stdout: Any) -> None:
            assert argv[0] == "nvidia-smi"
            stdout.write("7, 100\n")
            calls.append("start")

        def terminate(self) -> None:
            calls.append("stop")

        def wait(self) -> None:
            calls.append("ended")

    class Process:
        Popen = Watch

    names = {"HERE": tmp_path, "subprocess": Process, "gpu_use": _own("gpu_use")}
    watch = _own("with_gpu_use", no_gpu=False, **names)

    def work() -> int:
        calls.append("work")
        return 5

    done, gpu = watch(work)
    assert (done, gpu["max_percent"], calls) == (5, 7, ["start", "work", "stop", "ended"])
    calls.clear()
    with pytest.raises(ZeroDivisionError):
        watch(lambda: 1 // 0)
    assert calls == ["start", "stop", "ended"]
    assert _own("with_gpu_use", no_gpu=True, **names)(lambda: 5) == (5, {})


def test_the_notes_say_what_the_interval_covers_and_warn_of_stolen_time() -> None:
    notes = _own("notes_on", HIGH_STEAL_PERMILLE=20)
    pairs = [{"host": "a"}, {"host": "a"}, {"host": "a"}]
    result: dict[str, Any] = {
        "ratio": {"warm": {"pairs": 3, "low": 9.0, "high": 11.0}},
        "pairs": pairs,
    }
    quiet = {"pair": 1, "arm": "showdown", "steal_permille": 19}
    [interval] = notes(result, [quiet])
    assert "3 pairs" in interval and "choice of games" in interval
    result["pairs"][2]["host"] = "b"
    noisy = {"pair": 3, "arm": "native-wave", "steal_permille": 45}
    [_, hosts, steal] = notes(result, [quiet, noisy])
    assert "2 different machines" in hosts
    assert "4.5%" in steal and "pair 3, native-wave" in steal
    assert notes({"ratio": {"warm": {"pairs": 1}}, "pairs": pairs[:1]}, []) == []


def _time_is_up(tmp: Path, colab: Colab, **changed: Any) -> dict[str, Any]:
    failure: dict[str, Any] = {}
    names = {
        "MAX_HOURS": 3.0,
        "SMOKE_ONLY": False,
        "COMMIT": "c",
        "in_drive": True,
        "store": st.Store(tmp),
        "plan": json.loads((ROOT / st.PLAN).read_text()),
        "st": st,
        "np": np,
        "drive": colab,
        "end": colab.unassign,
        "threading": types.SimpleNamespace(Timer=colab.timer),
        "failures": [],
        "failure": failure,
        "note_failure": lambda stage, exc: failure.update(stage=stage, reason=str(exc)),
        "keep_logs": lambda: colab.did.append("logs"),
        **changed,
    }
    _own("time_is_up", **names)()
    return names


def test_the_last_resort_ends_the_runtime_only_after_drive_has_the_results(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = Colab()
    _time_is_up(tmp_path, good)
    assert good.did == ["timer 20", "logs", "flush 10", "end"]
    saved = json.loads((tmp_path / "result.json").read_text())
    assert saved["stopped_by"] == "the time limit"
    assert saved["failure"] == {"stage": "full", "reason": "the time limit"}
    out = capsys.readouterr().out
    assert "RESULT SO FAR BEGIN" in out and "COSTS UNITS" not in out
    for colab, in_drive in ((Colab(flush=TimeoutError("slow")), True), (Colab(), False)):
        _time_is_up(tmp_path, colab, in_drive=in_drive)
        assert "end" not in colab.did and not colab.pending, "it stays for the owner to copy from"
        out = capsys.readouterr().out
        assert (
            "RESULT SO FAR BEGIN" in out and "THE RUNTIME IS STILL RUNNING AND COSTS UNITS" in out
        )
    smoke = Colab()
    _time_is_up(tmp_path, smoke, in_drive=False, SMOKE_ONLY=True)
    assert smoke.did == ["end"], "a smoke measured nothing that could be lost"


def test_a_drive_that_never_answers_cannot_keep_the_runtime_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    colab = Colab()

    class StillHanging(BaseException):
        """Stands in for a call that does not return."""

    def hang() -> None:
        assert "RESULT SO FAR END" in capsys.readouterr().out, "the block comes before Drive"
        raise StillHanging

    with pytest.raises(StillHanging):
        _time_is_up(tmp_path, colab, keep_logs=hang)
    assert colab.did == ["timer 20"]
    [ends] = colab.pending.values()
    ends()
    assert colab.did == ["timer 20", "end"]


def test_the_time_limit_does_not_replace_an_earlier_failure(tmp_path: Path) -> None:
    colab = Colab()
    first = {"reason": "the learner ran out of memory"}
    _time_is_up(tmp_path, colab, failures=["the training loop: x"], failure=first)
    saved = json.loads((tmp_path / "result.json").read_text())
    assert saved["stopped_by"] == "the time limit; before it: the training loop: x"
    assert saved["failure"] == first and "logs" not in colab.did


def _checks(tmp: Path, colab: Colab | None, **changed: Any) -> None:
    """Runs the checks of the second cell (machine, pins, downloads) in the names it gives them."""
    names: dict[str, Any] = {
        "st": st,
        "np": np,
        "machine": {"vcpus": 12, "ram_gib": 50, "ram_available_gib": 48, "disk_free_gib": 90},
        "SMOKE_ONLY": False,
        "PARALLEL_CHECKS": False,
        "CHECK_PROCESSES": 1,
        "DISCONNECT_AT_END": True,
        "HERE": tmp,
        "runtime": colab,
        "end": None if colab is None else colab.unassign,
        "threading": None if colab is None else types.SimpleNamespace(Timer=colab.timer),
        **changed,
    }
    names["drive_is_done"] = _own("drive_is_done", **names)
    names.setdefault("refuse", _own("refuse", **names))
    [checks] = [
        n
        for n in ast.parse(_code()[1]).body
        if isinstance(n, ast.Try) and "check_machine" in ast.unparse(n)
    ]
    exec(compile(ast.Module([checks], []), "the checks", "exec"), names)


SMALL = {"vcpus": 2, "ram_gib": 12, "ram_available_gib": 9, "disk_free_gib": 90}


def test_a_refused_machine_ends_itself_unless_it_holds_results(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fresh, kept = Colab(), Colab()
    (tmp_path / "speed-test-results/empty").mkdir(parents=True)
    with pytest.raises(st.Refused, match="vCPUs"):
        _checks(tmp_path, fresh, machine=SMALL)
    assert fresh.did == ["timer 1"]
    assert "ends by itself in a minute" in capsys.readouterr().out
    with pytest.raises(st.Refused):
        _checks(tmp_path, kept, machine=SMALL, DISCONNECT_AT_END=False)
    with pytest.raises(st.Refused):
        _checks(tmp_path, None, machine=SMALL)
    (tmp_path / "speed-test-results/empty/pair1-native.json").write_text("{}")
    with pytest.raises(st.Refused):
        _checks(tmp_path, kept, machine=SMALL)
    assert kept.did == [] and "THE TEST CANNOT RUN" in capsys.readouterr().out


def test_a_refusal_lets_drive_finish_before_the_runtime_ends(tmp_path: Path) -> None:
    (tmp_path / "drive/MyDrive").mkdir(parents=True)
    good, slow = Colab(), Colab(flush=TimeoutError("slow"))
    for colab in (good, slow):
        with pytest.raises(st.Refused):
            _checks(tmp_path, colab, machine=SMALL, drive=colab)
    assert good.did == ["flush 10", "timer 1"]
    assert slow.did == ["flush 10"], "a run saved a moment ago may not be in Drive yet"


def test_a_missing_download_stops_before_the_install(tmp_path: Path) -> None:
    helper = types.SimpleNamespace(
        **{name: getattr(st, name) for name in ("check_machine", "FULL_LIMITS", "Refused")},
        read_json=st.read_json,
        NATIVE_PROFILE=st.NATIVE_PROFILE,
        require_gpu=st.require_gpu,
        gpu_index=lambda *_a, **_k: "cu130",
        fetch_commit=lambda *_a: None,
        check_pins=lambda *_a: {},
    )
    shell = types.SimpleNamespace(shell=lambda _argv: "NVIDIA L4, 23034\n", Refused=st.Refused)
    given: dict[str, Any] = {
        "st": helper,
        "np": shell,
        "root": ROOT,
        "COMMIT": "c",
        "MODULE": "m",
        "downloads": lambda: ["a/one", "a/two"],
    }
    colab = Colab()
    _checks(tmp_path, colab, **given, problem_of=lambda _url: None)
    assert colab.did == []
    with pytest.raises(st.Refused, match="a download is missing: two is not there"):
        _checks(
            tmp_path,
            colab,
            **given,
            problem_of=lambda url: "two is not there" if url == "a/two" else None,
        )
    assert colab.did == ["timer 1"]


def test_a_download_is_asked_for_and_not_taken(capsys: pytest.CaptureFixture[str]) -> None:
    answers: list[Any] = []
    asked: list[tuple[str, str]] = []
    slept: list[float] = []

    def urlopen(request: Any, timeout: int) -> Any:
        assert timeout
        asked.append((request.get_method(), request.full_url))
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return types.SimpleNamespace(close=lambda: None)

    def http(code: int) -> Exception:
        return urllib.error.HTTPError("https://x/f.gz", code, "no", Message(), None)

    network = types.SimpleNamespace(
        error=urllib.error,
        request=types.SimpleNamespace(Request=urllib.request.Request, urlopen=urlopen),
    )
    problem_of = _own(
        "problem_of",
        urllib=network,
        HTTPStatus=HTTPStatus,
        time=types.SimpleNamespace(sleep=slept.append),
    )
    answers[:] = [None]
    assert problem_of("https://x/f.gz") is None and asked == [("HEAD", "https://x/f.gz")]
    answers[:] = [http(404)]
    assert problem_of("https://x/f.gz") == "f.gz is not there (HTTP 404)"
    answers[:] = [http(503), TimeoutError("slow"), None]
    assert problem_of("https://x/f.gz") is None, "a passing trouble is asked again"
    assert capsys.readouterr().out == ""
    for trouble in (TimeoutError("slow"), http(403), http(429), http(500)):
        answers[:] = [trouble] * 3
        assert problem_of("https://x/f.gz") is None and answers == []
        assert "WARNING: f.gz could not be checked" in capsys.readouterr().out
    answers[:] = [http(403)]
    wheel = "https://download.pytorch.org/whl/cu128/t.whl"
    assert problem_of(wheel) == "t.whl is not there (HTTP 403)", "how that server says 404"


def test_every_download_of_the_install_is_checked() -> None:
    config = json.loads((ROOT / st.CONFIG).read_text())
    ledger = config["generation"]["backends"][0]["admission_hash"]
    urls = _own(
        "downloads",
        REPO="o/r",
        MODULE="7" * 40,
        pins={"ledger": ledger},
        index="cu130",
        root=ROOT,
        np=np,
        st=st,
    )()
    form = np.ledger_form(ROOT, ledger[:12])
    assert form.is_file()
    names = [url.rsplit("/", 1)[1] for url in urls]
    assert names == [
        f"native-module-{'7' * 12}.tar.gz",
        f"native-module-{'7' * 12}.manifest.json",
        f"{config['format_id']}.native-battle.admission-{ledger[:12]}.jsonl.gz",
        np.DATASET_ASSET,
        "seat-record.json",
        "torch-2.14.1%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl",
    ]
    assert all(url.startswith("https://github.com/o/r/releases/download/") for url in urls[:5])


@pytest.mark.parametrize("commit", ["abc", "main; echo x", "d" * 40])
def test_a_wrong_commit_is_a_plain_sentence_and_nothing_runs_from_it(
    commit: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _code()[1]
    start, stop = source.index("fetch = ("), source.index('os.chdir("areneon")')
    ran: list[str] = []

    def run(command: str, **_how: Any) -> Any:
        ran.append(command)
        return types.SimpleNamespace(returncode=128)

    colab = Colab()
    names: dict[str, Any] = {
        "COMMIT": commit,
        "MODULE": "7" * 40,
        "REPO": "o/r",
        "HERE": tmp_path,
        "runtime": colab,
        "PARALLEL_CHECKS": False,
        "CHECK_PROCESSES": 1,
        "DISCONNECT_AT_END": True,
        "end": colab.unassign,
        "threading": types.SimpleNamespace(Timer=colab.timer),
        "re": re,
        "subprocess": types.SimpleNamespace(run=run),
    }
    names["drive_is_done"] = _own("drive_is_done", **names)
    names["refuse"] = _own("refuse", **names)
    with pytest.raises(RuntimeError, match="the pinned commit could not be fetched"):
        exec(compile(source[start:stop], "the fetch", "exec"), names)
    out = capsys.readouterr().out
    assert "are not to be changed" in out and "open the notebook again by the link" in out
    assert colab.did == ["timer 1"] and len(ran) == (1 if len(commit) == 40 else 0)


def test_the_last_resort_is_an_hour_after_the_time_limit() -> None:
    assert "threading.Timer((MAX_HOURS + 1) * 3600, time_is_up)" in _code()[1]


def test_showdowns_best_setting_is_timed_right_after_the_first_pair() -> None:
    runs = _code()[5]
    first, more = runs.index("pairs=[1]"), runs.index("st.PROCESSES_RUN")
    assert first < more < runs.index("st.play_pairs(full", more) < runs.index("st.THREADS_RUN")


# ---- the runner and the workflow that proves the notebook ----


def write_notebook(path: Path, *sources: str) -> Path:
    cells = [{"cell_type": "code", "source": s.splitlines(keepends=True)} for s in sources]
    cells.insert(1, {"cell_type": "markdown", "source": ["not code ("]})
    path.write_text(json.dumps({"cells": cells}))
    return path


def test_the_runner_runs_the_cells_in_order_with_the_given_parameters(tmp_path: Path) -> None:
    notebook = write_notebook(tmp_path / "n.ipynb", "A = 1\nB = 2", "C = A + B", "D = C * 2")
    assert run_notebook(notebook, {"A": 10})["D"] == 24
    with pytest.raises(SystemExit, match="sets no Z"):
        run_notebook(notebook, {"Z": 1})
    with pytest.raises(ZeroDivisionError):
        run_notebook(write_notebook(tmp_path / "bad.ipynb", "A = 1", "A / 0"), {})


def test_the_runner_can_replace_a_setting_of_a_module_the_notebook_imports(tmp_path: Path) -> None:
    (tmp_path / "a_module.py").write_text("SETTING = 1\n")
    load = f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\nimport a_module as m"
    notebook = write_notebook(tmp_path / "n.ipynb", "A = 1", load, "B = m.SETTING + A")
    try:
        assert run_notebook(notebook, {"m.SETTING": 5, "A": 2})["B"] == 7
        with pytest.raises(SystemExit, match="m has no OTHER"):
            run_notebook(notebook, {"m.OTHER": 5})
        with pytest.raises(SystemExit, match=r"no cell makes x\.SETTING"):
            run_notebook(notebook, {"x.SETTING": 5})
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("a_module", None)


def test_the_smokes_smaller_profile_is_one_worker_with_a_thread_that_the_stage_accepts() -> None:
    text = WORKFLOW.read_text()
    changes = "jq '.native_workers = 1 | .native_threads = 1'"
    assert f'{changes} "$GITHUB_WORKSPACE/config/native-play/colab-l4-v4.json"' in text
    smaller = json.loads((ROOT / st.NATIVE_PROFILE).read_text())
    smaller |= {"native_workers": 1, "native_threads": 1}
    st.check_threads(smaller, json.loads((ROOT / st.MORE_THREADS_PROFILE).read_text()))
    assert text.count('st.NATIVE_PROFILE="\\"$RUNNER_TEMP/runner-profile.json\\""') == 3
    assert st.NATIVE_PROFILE == "config/native-play/colab-l4-v4.json"
    assert "no-memory-guard" not in text + NOTEBOOK.read_text()


@pytest.mark.parametrize(
    ("workflow", "sheets"),
    [("speed-test-smoke", True), ("two-units-smoke", True), ("learning-rate-pilot-smoke", False)],
)
def test_the_loop_of_every_smoke_fits_the_runner_by_the_loops_own_guard(
    workflow: str, sheets: bool, tmp_path: Path
) -> None:
    """13,197 MB is the least a loop has found on the smaller
    of the two kinds of runner. The pilot reads no sheet."""
    text = (WORKFLOW.parent / f"{workflow}.yml").read_text()
    made = re.search(
        r"jq '\.native_workers = (\d+) \| \.native_threads = 1' .*runner-profile", text
    )
    workers = int(made[1]) if made else 3  # the settings files' own
    parts = max([1, *map(int, re.findall(r"CHECK_PROCESSES=(\d+)", text))])
    play = memory_guard.NativePlay(
        service_workers=workers,
        sheet_threads=DEFAULT_WRITERS if sheets else 0,
        audit_processes=DEFAULT_WRITERS,
        check_processes=parts,
    )
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemAvailable: {(13197 - 300) * 1024} kB\n")
    memory_guard.check(
        game_processes=1,
        policy_workers=1,
        members=1,
        metrics_dir=tmp_path,
        meminfo=meminfo,
        native=play,
    )


def test_the_workflow_runs_the_notebook_three_times_and_starts_for_every_file_it_reads() -> None:
    doc: dict[Any, Any] = yaml.safe_load(WORKFLOW.read_text())
    assert doc["permissions"] == {"contents": "read"}
    trigger: dict[str, Any] = doc["on"] if "on" in doc else doc[True]
    paths = trigger["pull_request"]["paths"]
    assert {st.CONFIG, st.PLAN, *MODULES.values(), "notebooks/speed-test.ipynb"} <= set(paths)
    assert all((ROOT / path).is_file() for path in paths)
    runs = [step.get("run", "") for step in doc["jobs"]["smoke"]["steps"]]
    smokes = [r for r in runs if "SMOKE_ONLY=true USE_DRIVE=false" in r]
    assert len(smokes) == 3, "whole, once more, and with a loop that fails"
    assert "secrets." not in WORKFLOW.read_text()
