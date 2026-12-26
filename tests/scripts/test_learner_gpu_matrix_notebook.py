"""The GPU matrix notebook: its pin, its install order, the calls it makes and how it stops."""

# ruff: noqa: PT018
from __future__ import annotations

import ast
import inspect
import json
import re
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.regulation import ACTIVE_FORMAT, engine_data_path

from scripts import learner_benchmark as lb
from scripts import learner_benchmark_matrix as matrix
from scripts import learner_production_benchmark as lp
from scripts import speed_test as st

ROOT = matrix.ROOT
NOTEBOOK = ROOT / "notebooks" / "learner-gpu-matrix.ipynb"
PIN = re.compile(r'COMMIT = "([0-9a-f]{40})"')
#: What the notebook calls its imports (module alias to the repo path of the module).
MODULES = {
    "req": "scripts/learner_benchmark_requirements.py",
    "lb": "scripts/learner_benchmark.py",
    "lp": "scripts/learner_production_benchmark.py",
    "matrix": "scripts/learner_benchmark_matrix.py",
    "st": "scripts/speed_test.py",
}
WORKFLOW = ROOT / ".github/workflows/learner-matrix-smoke.yml"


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
    assert doc["metadata"]["colab"]["gpuType"] == "L4"
    ids = [c["id"] for c in doc["cells"]]
    assert len(ids) == len(set(ids))
    assert all(c.get("outputs", []) == [] for c in doc["cells"] if c["cell_type"] == "code")


def test_the_first_cell_pins_a_commit_and_holds_valid_parameters() -> None:
    assert len(_pin()) == 40
    values = _parameters()
    assert values["REPO"] == "https://github.com/piglor/areneon"
    assert values["PROFILE"] == "production", "the default measures the run we mean to train"
    assert values["SMOKE_ONLY"] is False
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
        "scripts.speed_test",
    )
    for cell, line, module in _imports():
        if not module.startswith(("areneon", "scripts", "tests", "ml")):
            continue
        assert (cell, line) > clone, f"{module} is imported before the clone"
        if not module.startswith(standard_library_only):
            assert (cell, line) > install, f"{module} is imported before the install"
    assert any(m.startswith("scripts.learner_production_benchmark") for _, _, m in _imports())


def test_the_checkout_is_checked_against_the_pin() -> None:
    assert "!= COMMIT" in "\n".join(source for _, source in _all_code())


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
        elif isinstance(node, ast.ClassDef):
            out[node.name] = set()
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = set()  # a class under a second name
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
    assert "=== RESULT JSON BEGIN ===" in text and "print_block(summary)" in text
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


# ---- the whole notebook, with stand-ins for Colab, the timers, the shell and the benchmark ----


class Colab:
    """Stands in for `google.colab`, the timers and the shell; `did` is what happened, in order."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.did: list[str] = []
        self.timers: dict[int, tuple[float, Any, Any]] = {}
        self.calls: list[dict[str, Any]] = []
        self.gpu = "NVIDIA L4, 23034 MiB, 580.1"
        self.ram = 50.0
        self.drive_confirms = self.drive_mounts = True
        self.install_fails = self.end_fails = False
        self.status: dict[str, str] = {}
        self.hang_at: str | None = None

    def timer(self, seconds: float, call: Any, args: Any = ()) -> Any:
        colab, key = self, len(self.did) + 1000 * len(self.timers)

        class Timer:
            def start(self) -> None:
                colab.timers[key] = (seconds / 60, call, args)

            def cancel(self) -> None:
                colab.timers.pop(key, None)

        return Timer()

    def fire(self, minutes: float) -> None:
        [(key, (_, call, args))] = [t for t in self.timers.items() if t[1][0] == minutes]
        del self.timers[key]
        call(*args)

    def waiting(self) -> list[float]:
        return sorted(minutes for minutes, _, _ in self.timers.values())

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

    def shell(self, command: Any, **_: Any) -> Any:
        text = command if isinstance(command, str) else " ".join(command)
        if self.install_fails and text.startswith("uv pip install"):
            raise subprocess.CalledProcessError(2, command)
        if text.startswith("nvidia-smi") and not self.gpu:
            raise FileNotFoundError("nvidia-smi")
        out = self.gpu if text.startswith("nvidia-smi") else _pin()
        return subprocess.CompletedProcess(command, 0, out, "")

    def run_matrix(self, **arguments: Any) -> dict[str, Any]:
        self.calls.append(arguments)
        done = arguments.get("done") or {}
        results: list[dict[str, Any]] = []
        pairs: list[dict[str, Any]] = []
        names = [("case", c.name, results) for c in arguments["cases"]]
        names += [("pair", ",".join(p), pairs) for p in arguments["equivalences"]]
        for kind, name, into in names:
            if name == self.hang_at:
                raise KeyboardInterrupt
            entry = done.get(name)
            if entry is None:
                entry = {kind: name, "status": self.status.get(name, "ok")}
                if entry["status"] == "error":
                    entry["error_type"] = "RuntimeError"
                elif kind == "case" and entry["status"] == "ok":
                    entry["samples_per_second"] = 100.0
                arguments["progress"](entry)
            into.append(entry)
        return {"results": results, "equivalence": pairs, "environment": {}}


CASES = [c.name for c in matrix.build_cases("production", (1, 2, 4))]
PAIRS = [",".join(p) for p in matrix.equivalence_pairs("production")]
TINY = [name.replace("production-md", "tiny-sheet") for name in CASES]
STILL_RUNNING = "the runtime is still running: Runtime > Disconnect and delete runtime"


@pytest.fixture
def colab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Colab:
    stand_in = Colab(tmp_path)
    module = types.ModuleType("google.colab")
    for name in ("drive", "files", "runtime"):
        setattr(module, name, stand_in)
    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.colab", module)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(threading, "Timer", stand_in.timer)
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: bool(stand_in.gpu))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(lp, "run_matrix", stand_in.run_matrix)
    monkeypatch.setattr(lb, "head_commit", lambda: "c" * 40)
    facts = {"vcpus": 12, "ram_available_gib": 45.0, "disk_free_gib": 150.0}
    monkeypatch.setattr(st, "read_machine", lambda _where: {**facts, "ram_gib": stand_in.ram})
    monkeypatch.chdir(tmp_path)
    return stand_in


def _run_all(colab: Colab, space: dict[str, Any] | None = None, **changed: Any) -> dict[str, Any]:
    """Every code cell in order, as Run all does; no cell may raise. The same `space` is the same
    runtime once more. Drive's folder is `tmp/drive`."""
    space = {"HERE": colab.tmp} if space is None else space
    profile = colab.tmp / "areneon" / st.NATIVE_PROFILE
    profile.parent.mkdir(parents=True)
    profile.write_text((ROOT / st.NATIVE_PROFILE).read_text())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(subprocess, "run", colab.shell)
        for index, source in _all_code():
            here = source.replace('"/content/drive', f'"{colab.tmp}/drive')
            exec(compile(here, f"cell {index}", "exec"), space)
            if index == 0:
                space |= changed
    return space


def _saved(tmp: Path) -> list[str]:
    return sorted(p.stem for p in (tmp / "drive").rglob("*.json"))


def _block(text: str) -> dict[str, Any]:
    [block] = re.findall("=== RESULT JSON BEGIN ===\n(.+)\n=== RESULT JSON END ===", text)
    found: dict[str, Any] = json.loads(block)
    return found


def _said(capsys: pytest.CaptureFixture[str]) -> str:
    text = capsys.readouterr().out
    assert "Traceback" not in re.sub("=== RESULT JSON BEGIN.+?END ===", "", text, flags=re.DOTALL)
    return text


def test_a_complete_run_saves_flushes_and_ends_the_runtime(
    colab: Colab, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run_all(colab)
    assert colab.did == ["flush 10", "download"]
    assert colab.waiting() == [3], "only the end is still to come"
    assert len(_saved(tmp_path)) == len(CASES) + len(PAIRS) + 1
    assert not any("tiny" in name or "," in name for name in _saved(tmp_path))
    said = _said(capsys)
    assert STILL_RUNNING not in said and "stopped_by" not in _block(said)
    environment = _block(said)["environment"]
    assert environment["engine_table"]["file"] and environment["machine"]["gpu_name"] == "NVIDIA L4"
    assert not (tmp_path / "areneon").exists()
    colab.fire(3)
    assert colab.did[-1] == "end"


def test_a_rerun_prints_the_block_again_from_the_saved_cases(
    colab: Colab, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    space = _run_all(colab)
    first = _block(_said(capsys))
    _run_all(colab, space)
    assert colab.waiting() == [3], "the first run's timer no longer ends the second one"
    assert set(colab.calls[-1]["done"]) == {*CASES, *PAIRS}
    assert _block(_said(capsys)) == first
    assert "result" in _saved(tmp_path)


@pytest.mark.parametrize(
    ("changed", "says"),
    [
        ({"gpu": "Tesla T4, 15360 MiB, 580.1"}, "made for an L4"),
        ({"gpu": ""}, "no usable GPU"),
        ({"ram": 12.7}, "main memory (GiB): this runtime has 12.7"),
        ({"install_fails": True}, "the install failed: CalledProcessError"),
    ],
)
def test_a_stop_before_any_result_says_why_and_ends_the_runtime_in_a_minute(
    colab: Colab, capsys: pytest.CaptureFixture[str], changed: dict[str, Any], says: str
) -> None:
    vars(colab).update(changed)
    _run_all(colab)
    said = _said(capsys)
    assert says in said.splitlines()[-1] and said.splitlines()[-1].startswith("THE TEST STOPPED:")
    assert says in _block(said)["stopped_by"]
    assert colab.calls == [] and colab.waiting() == [1] and STILL_RUNNING not in said
    colab.fire(1)
    assert colab.did[-1] == "end"


def test_another_gpu_is_measured_only_on_purpose(colab: Colab) -> None:
    colab.gpu = "NVIDIA A100-SXM4-40GB, 40960 MiB, 580.1"
    _run_all(colab, ALLOW_OTHER_GPU=True)
    assert len(colab.calls) == 2 and colab.waiting() == [3]


def test_a_broken_smoke_stops_before_anything_is_measured(
    colab: Colab, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    colab.status = {TINY[0]: "error"}
    _run_all(colab)
    last = _said(capsys).splitlines()[-1]
    assert "the smoke failed" in last and f"{TINY[0]} (RuntimeError)" in last and "{" not in last
    assert len(colab.calls) == 1 and _saved(tmp_path) == [] and colab.waiting() == [1]


@pytest.mark.parametrize(
    ("status", "says"), [("error", "(RuntimeError)"), ("skipped_time_budget", "60 minutes")]
)
def test_a_failed_or_skipped_case_ends_the_runtime_with_the_others_saved(
    colab: Colab, tmp_path: Path, capsys: pytest.CaptureFixture[str], status: str, says: str
) -> None:
    colab.status = {CASES[-1]: status}
    space = _run_all(colab)
    said = _said(capsys)
    assert says in said.splitlines()[-1] and CASES[-1] in said.splitlines()[-1]
    assert len(_block(said)["cases"]) == len(CASES)
    assert colab.did == ["flush 10", "download"] and colab.waiting() == [1]
    assert CASES[-1] not in _saved(tmp_path)
    colab.status = {}
    _run_all(colab, space)
    assert CASES[-1] not in colab.calls[-1]["done"], "the next session measures it"
    assert "stopped_by" not in _block(_said(capsys))


@pytest.mark.parametrize("status", ["ok", "error"])
def test_a_drive_that_does_not_confirm_keeps_the_runtime_and_says_so(
    colab: Colab, capsys: pytest.CaptureFixture[str], status: str
) -> None:
    colab.drive_confirms, colab.status = False, {CASES[0]: status}
    _run_all(colab)
    assert colab.waiting() == [] and STILL_RUNNING in _said(capsys)


def test_a_refused_machine_whose_drive_does_not_confirm_says_that_it_stays_on(
    colab: Colab, capsys: pytest.CaptureFixture[str]
) -> None:
    (colab.tmp / "drive/MyDrive").mkdir(parents=True)
    colab.drive_confirms, colab.gpu = False, ""
    _run_all(colab)
    assert colab.waiting() == [] and STILL_RUNNING in _said(capsys)


def test_results_that_lie_on_the_runtime_only_are_never_lost(
    colab: Colab, capsys: pytest.CaptureFixture[str]
) -> None:
    colab.drive_mounts = False
    space = _run_all(colab)
    assert colab.waiting() == [] and STILL_RUNNING in _said(capsys)
    colab.gpu = ""
    _run_all(colab, space)
    assert colab.waiting() == [] and STILL_RUNNING in _said(capsys), "an earlier Run all's results"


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
    assert colab.waiting() == [] and STILL_RUNNING in _said(capsys)


@pytest.mark.parametrize("minutes", [30, 150])
@pytest.mark.parametrize(
    ("over", "ends"),
    [({}, True), ({"drive_confirms": False}, False), ({"drive_mounts": False}, False)],
)
def test_a_hanging_case_is_ended_from_outside_with_the_finished_ones_saved(
    colab: Colab, capsys: pytest.CaptureFixture[str], over: Any, ends: bool, minutes: int
) -> None:
    vars(colab).update(over)
    colab.hang_at = CASES[1]
    space = {"HERE": colab.tmp}
    with pytest.raises(KeyboardInterrupt):  # the stand-in of a cell that never comes back
        _run_all(colab, space)
    assert colab.waiting() == [30, 150]
    capsys.readouterr()
    colab.fire(minutes)
    said = _said(capsys)
    assert "THE TEST STOPS:" in said and str(minutes) in said
    assert ("end" in colab.did) is ends
    if colab.drive_mounts:
        assert _saved(colab.tmp) == [CASES[0], "result"]
        assert colab.did[0] == "flush 10"
    if not ends:
        assert STILL_RUNNING in said
        assert [e["case"] for e in _block(said)["finished"]] == [CASES[0]]


def test_every_finished_case_starts_the_time_of_the_next_one(colab: Colab) -> None:
    colab.hang_at = CASES[2]
    with pytest.raises(KeyboardInterrupt):
        _run_all(colab)
    assert colab.waiting().count(30) == 1


def test_a_runtime_that_cannot_be_ended_says_so(
    colab: Colab, capsys: pytest.CaptureFixture[str]
) -> None:
    colab.end_fails = True
    _run_all(colab)
    assert STILL_RUNNING not in _said(capsys)
    colab.fire(3)
    assert STILL_RUNNING in _said(capsys)


def test_the_runtime_stays_on_when_that_is_asked(
    colab: Colab, capsys: pytest.CaptureFixture[str]
) -> None:
    _run_all(colab, DISCONNECT_AT_END=False)
    assert colab.waiting() == [] and STILL_RUNNING in _said(capsys)


def test_without_a_gpu_only_the_graph_cases_may_fail_in_the_smoke(
    colab: Colab, capsys: pytest.CaptureFixture[str]
) -> None:
    graphs = [name for name in TINY if name.endswith("-graphs")]
    assert 0 < len(graphs) < len(TINY)
    colab.gpu, colab.status = "", dict.fromkeys(graphs, "error")
    space = _run_all(colab, SMOKE_ONLY=True)
    assert "THE TEST STOPPED" not in _said(capsys)
    colab.status = dict.fromkeys(TINY, "error")
    _run_all(colab, space, SMOKE_ONLY=True)
    assert "the smoke failed" in _said(capsys)


def test_outside_colab_a_stop_is_a_failure_of_the_program(
    colab: Colab, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "google.colab", None)
    colab.gpu = ""
    with pytest.raises(SystemExit) as stop:
        _run_all(colab)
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


def test_the_notebook_and_its_page_state_the_limits_it_enforces() -> None:
    limits = st.FULL_LIMITS
    for text in (_code(1), DOC.read_text()):
        for needed in (
            f"{limits.vcpus} vCPUs",
            f"{limits.ram_gib} GiB of memory",
            f"{limits.ram_available_gib} GiB of it free",
            f"{limits.disk_gib} GiB of free disk",
        ):
            assert needed in " ".join(text.split()), needed


def test_the_result_names_the_engine_table_the_benchmark_really_opens() -> None:
    [cell] = [source for _, source in _all_code() if "engine_table = {" in source]
    pattern = re.search(r"re\.findall\(r'(.+?)', ", cell)
    assert pattern is not None
    source = inspect.getsource(lp.build_inputs)
    # The pinned commit names its table as a file of the format directory; the working tree asks
    # for the table of its active format. The notebook reads both and refuses a source that says
    # neither.
    assert len(re.findall(pattern[1], 'x = FORMAT_DIR / "engine-data.json"')) == 1
    assert "engine_data_path(ACTIVE_FORMAT)" in cell
    named = "engine_data_path(ACTIVE_FORMAT)" in source
    assert named, "the notebook would stop: it cannot tell which table is read"
    table = engine_data_path(ACTIVE_FORMAT)
    assert "schema_version" in json.loads(table.read_text())


def test_ci_runs_the_whole_notebook_in_smoke_mode() -> None:
    text = WORKFLOW.read_text()
    assert "tests/scripts/run_notebook.py" in text
    assert "notebooks/learner-gpu-matrix.ipynb" in text
    assert "SMOKE_ONLY=true" in text
    for path in MODULES.values():
        assert f"- {path}" in text
