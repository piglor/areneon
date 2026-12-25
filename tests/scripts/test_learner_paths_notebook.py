"""The notebook of the learner's two questions: its pin, its order, and the block it prints whatever happens."""

# ruff: noqa: E501, PT018
from __future__ import annotations

import ast
import json
import re
import subprocess
import types
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from scripts import learner_paths as lp
from scripts import native_profile as np
from scripts import speed_test as st

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/learner-paths.ipynb"
SPEED_TEST = ROOT / "notebooks/speed-test.ipynb"
DOC = ROOT / "docs/colab-learner-paths.md"
WORKFLOW = ROOT / ".github/workflows/learner-paths-smoke.yml"
MODULES = {
    "np": "scripts/native_profile.py",
    "st": "scripts/speed_test.py",
    "lp": "scripts/learner_paths.py",
}


def _code(notebook: Path = NOTEBOOK) -> list[str]:
    cells = json.loads(notebook.read_text())["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def _functions(notebook: Path) -> dict[str, ast.FunctionDef]:
    return {
        node.name: node
        for source in _code(notebook)
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
    }


def _own(name: str, **names: Any) -> Any:
    namespace: dict[str, Any] = dict(names)
    exec(compile(ast.Module([_functions(NOTEBOOK)[name]], []), name, "exec"), namespace)
    return namespace[name]


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)


def _parameters() -> dict[str, Any]:
    values: dict[str, Any] = {}
    for node in ast.parse(_code()[0]).body:
        assert isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        values[node.targets[0].id] = ast.literal_eval(node.value)
    return values


def _pinned() -> str:
    pin = str(_parameters()["COMMIT"])
    if _git("cat-file", "-e", f"{pin}^{{commit}}").returncode != 0:
        pytest.skip("the pinned commit is not fetched in this checkout")
    return pin


def test_the_notebook_is_a_clean_notebook_for_an_l4_with_high_ram() -> None:
    doc = json.loads(NOTEBOOK.read_text())
    assert doc["metadata"]["colab"]["gpuType"] == "L4"
    assert doc["metadata"]["colab"]["machine_shape"] == "hm"
    assert all(c["outputs"] == [] for c in doc["cells"] if c["cell_type"] == "code")
    values = _parameters()
    assert re.fullmatch("[0-9a-f]{40}", values["COMMIT"])
    assert re.fullmatch("[0-9a-f]{40}", values["MODULE"])
    assert values["REPO"] == "piglor/areneon" and values["SMOKE_ONLY"] is False


def test_the_time_limit_has_room_for_every_step_after_the_slowest_install_and_check(
    tmp_path: Path,
) -> None:
    """The later loops are said to need as much longer as the check took: it runs to a limit of its own."""
    declared = lp.declaration(ROOT)
    now = 25 * 60.0  # the longest install the page names
    deadline = _parameters()["MAX_HOURS"] * 3600
    store = st.Store(tmp_path)
    session = lp.Session(ROOT, declared, store, deadline=deadline, clock=lambda: now)
    for name in declared["order"]:
        assert session._refusal(name) is None, name
        step = declared["steps"][name]
        seconds = 60.0 * step.get("most_minutes", step["expected_minutes"])
        store.save(name, {"step_seconds": seconds})
        now += seconds
    assert now < deadline


def test_what_the_speed_tests_notebook_does_too_is_done_in_the_same_way() -> None:
    """Its tests hold for these functions here as well."""
    own, other = _functions(NOTEBOOK), _functions(SPEED_TEST)
    for name in (
        "end",
        "drive_is_done",
        "problem_of",
        "downloads",
        "mount",
        "note_failure",
        "keep_logs",
        "step",
    ):
        assert ast.unparse(own[name]) == ast.unparse(other[name]), name


def test_everything_is_checked_before_the_install_and_the_rules_are_printed_before_the_steps() -> (
    None
):
    text = "\n".join(_code())
    order = [
        "git fetch",
        "from scripts import learner_paths",
        "st.check_machine(",
        "st.require_gpu(",
        "st.check_pins(",
        "downloads())",
        "watchdog.start(",
        "st.install(",
        'declared[topic]["rule"]',
        "session.run_all(",
        "=== RESULT JSON BEGIN ===",
        "lp.clean(",
        "files.download(",
    ]
    positions = [text.index(call) for call in order]
    assert positions == sorted(positions)
    assert "threading.Timer((MAX_HOURS + 0.5) * 3600, time_is_up)" in text
    assert "deadline=DEADLINE" in text


def _check_calls(read: Any) -> None:
    defined = {}
    for alias, path in MODULES.items():
        body = ast.parse(read(path)).body
        kinds = (ast.FunctionDef, ast.ClassDef)
        names = {node.name for node in body if isinstance(node, kinds)}
        for node in body:
            targets = node.targets if isinstance(node, ast.Assign) else []
            if isinstance(node, ast.AnnAssign):
                targets = [node.target]
            for target in targets:
                names |= {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
        defined[alias] = names
    used = {
        (node.value.id, node.attr)
        for source in _code()
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in MODULES
    }
    assert {alias for alias, _ in used} == set(MODULES)
    assert not [f"{alias}.{name}" for alias, name in used if name not in defined[alias]]


def test_the_working_tree_and_the_pin_define_every_name_the_notebook_uses() -> None:
    _check_calls(lambda path: (ROOT / path).read_text())
    pin = _pinned()
    _check_calls(lambda path: _git("show", f"{pin}:{path}").stdout)
    assert _git("cat-file", "-e", f"{pin}:{lp.DECLARATION}").returncode == 0


def test_the_pin_is_in_the_history_and_its_module_was_built_from_the_same_crates() -> None:
    pin = _pinned()
    if _git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("shallow history: the pin cannot be checked")
    assert _git("merge-base", "--is-ancestor", pin, "HEAD").returncode == 0
    for path in st.MODULE_SOURCES:
        built, pinned = (
            _git("rev-parse", f"{c}:{path}").stdout for c in (_parameters()["MODULE"], pin)
        )
        assert built and built == pinned, f"{path} differs between the module and the pin"


# ---- the block ----


@pytest.fixture
def names(tmp_path: Path) -> dict[str, Any]:
    """What the cells before the result leave, for a session in which nothing was played."""
    session = lp.Session(ROOT, lp.declaration(ROOT), st.Store(tmp_path / "s"))
    out: dict[str, Any] = {
        "lp": lp,
        "np": np,
        "session": session,
        "store": session.store,
        "COMMIT": "c",
        "SMOKE_ONLY": False,
        "MAX_HOURS": 2.0,
        "pins": {"module": "m"},
        "machine": {"vcpus": 12},
        "failures": [],
        "failure": {},
    }
    return out | {"block": _own("block", **out)}


def _printed(out: str, begin: str = "=== RESULT JSON BEGIN ===") -> dict[str, Any]:
    lines = out.splitlines()
    found: dict[str, Any] = json.loads(lines[lines.index(begin) + 1])
    return found


def test_the_block_is_printed_when_an_earlier_step_failed(
    names: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    names["failures"].append("the install: CommandFailed: no space left")
    names["failure"]["disk_free_gib"] = 0
    names["store"].save("void-paths", {"void": "cut off"})
    [cell] = [source for source in _code() if source.startswith("# 6.")]
    exec(compile(cell, "the result", "exec"), dict(names))
    out = capsys.readouterr().out
    found = _printed(out)
    assert found["stopped_by"].endswith("no space left") and found["failure"] == {
        "disk_free_gib": 0
    }
    assert found["pins"] == {"module": "m"} and found["machine"] == {"vcpus": 12}
    assert "The measurement stopped early. the install" in out
    assert "No result for paths: cut off" in out


@pytest.mark.parametrize("drive_works", [True, False])
def test_at_the_time_limit_the_block_comes_before_drive_is_touched(
    names: dict[str, Any], capsys: pytest.CaptureFixture[str], drive_works: bool
) -> None:
    did: list[str] = []

    class Timer:
        def __init__(self, seconds: float, _call: Any) -> None:
            did.append(f"timer {seconds / 60:g}")

        def start(self) -> None: ...

        def cancel(self) -> None:
            did.append("cancel")

    def flush(timeout_ms: int) -> None:
        did.append(f"flush {timeout_ms // 60000}")
        if not drive_works:
            raise TimeoutError("slow")

    def keep_logs() -> None:
        found = _printed(capsys.readouterr().out, "=== RESULT SO FAR BEGIN ===")
        assert found["stopped_by"] == "the time limit"
        did.append("logs")

    _own(
        "time_is_up",
        **names,
        in_drive=True,
        threading=types.SimpleNamespace(Timer=Timer),
        note_failure=lambda *_: None,
        keep_logs=keep_logs,
        drive=types.SimpleNamespace(flush_and_unmount=flush),
        end=lambda: did.append("end"),
    )()
    assert did == ["timer 20", "logs", "flush 10", "end" if drive_works else "cancel"]
    assert ("COSTS UNITS" in capsys.readouterr().out) is not drive_works


def test_without_drive_the_result_is_a_file_in_the_folder_of_the_results(
    names: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = names["block"]()
    [cell] = [source for source in _code() if source.startswith("# 7.")]
    names |= {"HERE": tmp_path, "root": tmp_path, "in_drive": False, "DISCONNECT_AT_END": False}
    names |= {"runtime": None, "watchdog": None, "result": result, "text": np.compact(result)}
    exec(compile(cell, "the last cell", "exec"), names)
    assert json.loads((names["store"].directory / "result.json").read_text()) == result
    assert "saved" in capsys.readouterr().out


def test_a_program_can_switch_off_what_needs_a_person() -> None:
    first, whole = _code()[0], "\n".join(_code())
    for name in ("USE_DRIVE", "DISCONNECT_AT_END"):
        assert first.count(f"\n{name} = True ") == 1
        assert f"`{name} = False`" in DOC.read_text()
    assert 'mount if USE_DRIVE else None, HERE / "speed-test-results"' in whole


# ---- its page and the workflow that rehearses it ----


def test_the_page_is_usage_only_and_states_the_limits() -> None:
    page = DOC.read_text()
    for text in (NOTEBOOK.read_text(), page):
        assert not re.search(r"ADR-?\d|#\d{3,}|redmine|private-data/|ticket", text, re.IGNORECASE)
        assert not re.search(r"(token|secret|password|api[_-]?key)", text, re.IGNORECASE)
        assert "Synthetic data only" in text
        assert f"{st.FULL_LIMITS.vcpus} vCPUs" in text and "L4" in text
    for topic in ("shared_parts", "early_load"):
        assert lp.declaration(ROOT)[topic]["question"] in page


def test_the_rehearsal_covers_a_failing_step_and_the_time_limit() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text())
    runs = "\n".join(step.get("run", "") for step in workflow["jobs"]["smoke"]["steps"])
    for needed in ("SMOKE_ONLY=true", "generations/unknown", "session.deadline", "run_notebook.py"):
        assert needed in runs, needed
    assert workflow["permissions"] == {"contents": "read"}
