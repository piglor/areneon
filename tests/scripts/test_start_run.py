"""scripts/start_run.py: the watchdog's command line and environment from a config and the host."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import native_service, watchdog
from areneon_ml.regulation import ACTIVE_FORMAT

from scripts import run_host
from scripts import start_run as sr

ROOT = Path(__file__).resolve().parents[2]
FORMAT = ACTIVE_FORMAT
NATIVE: dict[str, Any] = {
    "format_id": FORMAT,
    "generation": {
        "backends": [{"kind": "battle-native"}],
        "baseline_games": [{"actor": "random-legal"}],
    },
}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    write(
        tmp_path / ".tmp/run-host/installed.json",
        {"node_bin": "/n", "native": {}, "gpu_torch": "x"},
    )
    write(tmp_path / "config/native-play/a-card.json", {})
    return tmp_path


def write(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def made(root: Path, config: object, play: str | None, *rest: str) -> sr.Command:
    return sr.command(root, write(root / "run.json", config), play, rest)


def value(argv: Sequence[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_a_native_run_gets_the_gpu_python_the_ledger_and_the_service(root: Path) -> None:
    found = made(root, NATIVE, "a-card", "--limits", "l.json", "--profile")
    gpu = str(root / "ml/gpu-env/.venv/bin/python")
    assert found.argv[:3] == [gpu, "-m", watchdog.__name__]
    assert found.argv[-3:] == ["--limits", "l.json", "--profile"]
    assert value(found.argv, "--native-profile") == "config/native-play/a-card.json"
    assert value(found.argv, "--backend-ledger") == str(root / ".tmp/native-ledger.jsonl")
    assert value(found.argv, "--worker-python") == str(root / ".venv/bin/python")
    assert value(found.argv, "--node") == "/n/node"
    assert found.env["PATH"].startswith("/n:")
    assert found.env["ARENEON_NINJASK_DATA"] == str(root / run_host.MODULE / "data")
    # The loop takes this command beside a settings file, and finds what it adds to it.
    service = native_service.service_command(found.env, 512)
    flags = native_service.profiled_flags(service)
    assert set(flags) == {"--worker-bin", "--dex", "--root", "--engine-data", "--slots"}
    assert flags["--dex"] == str(root / run_host.MODULE / f"data/format/{FORMAT}.json")
    assert flags["--engine-data"] == value(found.argv, "--engine-data")


def test_a_showdown_run_on_a_host_without_a_gpu_plays_with_the_shipped_python(root: Path) -> None:
    write(root / ".tmp/run-host/installed.json", {"node_bin": "/n", "native": None})
    found = made(root, NATIVE | {"generation": {}}, None)
    assert found.argv[0] == str(root / ".venv/bin/python")
    assert "--native-profile" not in found.argv
    assert set(found.env) == {"PATH"}


def test_the_engine_data_table_is_the_one_the_record_names(root: Path) -> None:
    folder = root / "fixtures/showdown" / FORMAT
    assert sr.engine_data(root, FORMAT) == folder / "engine-data.json"
    write(root / sr.TABLES, {"versions": {FORMAT: 2, "older": 1}})
    assert sr.engine_data(root, FORMAT) == folder / "engine-data-2.json"
    assert sr.engine_data(root, "older").name == "engine-data.json"
    with pytest.raises(sr.Refused, match="names no table"):
        sr.engine_data(root, "unknown")


def test_the_table_of_this_checkout_exists() -> None:
    assert sr.engine_data(ROOT, FORMAT).is_file()


AWARE = {"backends": [{}], "baseline_games": [{"actor": "damage-aware"}]}


@pytest.mark.parametrize(
    ("config", "native", "play", "rule"),
    [
        (NATIVE | {"generation": {}}, {}, "a-card", "is for a run whose config names"),
        (NATIVE, None, "a-card", "set up without"),
        (NATIVE, {}, None, "needs --native-play"),
        (NATIVE, {}, "b-card", "names no file"),
        (NATIVE | {"generation": AWARE}, {}, "a-card", "damage-aware opponent"),
        ([], {}, "a-card", "not a JSON object"),
    ],
)
def test_a_start_that_cannot_work_is_refused(
    root: Path, config: object, native: object, play: str | None, rule: str
) -> None:
    write(root / ".tmp/run-host/installed.json", {"node_bin": "/n", "native": native})
    with pytest.raises(sr.Refused, match=rule):
        made(root, config, play)


def test_the_start_becomes_the_watchdog_in_the_checkout(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(ROOT)
    seen: list[Mapping[str, str]] = []

    def start(argv: Sequence[str], env: Mapping[str, str]) -> int:
        seen.append(env)
        assert Path.cwd() == root
        return 7

    config = write(root / "run.json", NATIVE)
    words = ["--config", str(config), "--native-play", "a-card", "--check-only"]
    assert sr.main(words, root=root, start=start) == 7
    assert "HOME" in seen[0]  # the environment of the start stays
    assert "start-run: " in capsys.readouterr().err
    assert sr.main(["--config", str(root / "none.json")], root=root, start=start) == 2
    assert "refused: the run config cannot be read" in capsys.readouterr().err


def test_paths_are_read_from_where_the_command_is_given(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    here = tmp_path / "elsewhere"
    here.mkdir()
    write(here / "run.json", NATIVE)
    monkeypatch.chdir(here)
    given: list[Sequence[str]] = []

    def start(argv: Sequence[str], env: Mapping[str, str]) -> int:
        given.append(argv)
        return 0

    words = ["--config", "run.json", "--limits=limits.json", "--run-dir", "run", "--generations"]
    words += ["2", "--native-play", "a-card"]
    assert sr.main(words, root=root, start=start) == 0
    (argv,) = given
    for flag, name in (("--config", "run.json"), ("--limits", "limits.json"), ("--run-dir", "run")):
        assert argv[argv.index(flag) + 1] == str(here / name)
    assert argv[-2:] == ["--generations", "2"]


def test_it_keeps_its_process_number() -> None:
    code = (
        "import os; from scripts import start_run; print(os.getpid(), flush=True); "
        f"start_run.become([{sys.executable!r}, '-c', 'import os; print(os.getpid())'], os.environ)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": f"{ROOT}:{ROOT / 'ml'}:{ROOT / 'packages/schema/python'}"},
        capture_output=True,
        text=True,
        check=True,
    )
    first, second = done.stdout.split()
    assert first == second


def test_it_needs_nothing_installed_and_names_the_loops_own_service() -> None:
    """The pilot's notebook imports it before the project is installed."""
    code = "import sys; sys.path.insert(0, '.'); from scripts import learning_rate_pilot, start_run"
    code += "; print('areneon_ml' in sys.modules)"
    asked = [sys.executable, "-I", "-S", "-c", code]
    done = subprocess.run(asked, cwd=ROOT, capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "False"
    assert run_host.SERVICE_MODULE == native_service.SERVICE_MODULE
