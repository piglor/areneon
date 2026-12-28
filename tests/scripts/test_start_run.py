"""scripts/start_run.py: the watchdog's command line and environment from a config and the host."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.inspector import collapse_check
from areneon_ml.loop import native_service, watchdog
from areneon_ml.loop.native_profile import SPEED_VARIABLES
from areneon_ml.native_play import service as wave_service
from areneon_ml.regulation import ACTIVE_FORMAT

from scripts import run_host, run_status
from scripts import start_run as sr
from tests.ml.inspector.test_collapse_check import RULE, committed, output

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
    assert "--keep-records" in found.argv
    assert found.env["PATH"].startswith("/n:")
    assert found.env["ARENEON_NINJASK_DATA"] == str(root / run_host.MODULE / "data")
    # The loop takes this command beside a settings file, and finds what it adds to it.
    service = native_service.service_command(found.env, 512)
    flags = native_service.profiled_flags(service)
    assert set(flags) == {"--worker-bin", "--dex", "--root", "--engine-data", "--slots"}
    assert flags["--dex"] == str(root / run_host.MODULE / f"data/format/{FORMAT}.json")
    assert flags["--engine-data"] == value(found.argv, "--engine-data")


def test_both_kinds_of_games_at_once_is_a_variable_the_service_reads(root: Path) -> None:
    alone = made(root, NATIVE, "a-card", "--profile")
    found = made(root, NATIVE, "a-card", "--regimes-together", "--profile")
    assert found.argv == alone.argv, "the run knows no such option"
    assert found.env == alone.env | {wave_service.REGIMES_ENV: "together"}
    assert "together" in wave_service.REGIMES
    assert sr.REGIMES_ENV == wave_service.REGIMES_ENV in SPEED_VARIABLES
    with pytest.raises(sr.Refused, match="names a native engine"):
        made(root, NATIVE | {"generation": {}}, None, "--regimes-together")


def test_the_trapping_scenarios_left_out_are_a_variable_the_play_process_reads(root: Path) -> None:
    alone = made(root, NATIVE, "a-card", "--profile")
    found = made(root, NATIVE, "a-card", "--needed-trap-scenarios", "--profile")
    assert found.argv == alone.argv, "the run knows no such option"
    assert found.env == alone.env | {sr.TRAP_SCENARIOS_ENV: "needed"}
    assert sr.TRAP_SCENARIOS_ENV in SPEED_VARIABLES
    pool = (ROOT / "packages/team-dataset/src/sheet-pool.ts").read_text()
    assert f'TRAP_SCENARIOS_ENV = "{sr.TRAP_SCENARIOS_ENV}"' in pool
    assert 'asked !== "all" && asked !== "needed"' in pool
    with pytest.raises(sr.Refused, match="--needed-trap-scenarios is for a run whose config names"):
        made(root, NATIVE | {"generation": {}}, None, "--needed-trap-scenarios")


@pytest.mark.parametrize("units", [["--native-units", "2"], ["--native-units=2"]])
def test_a_run_played_in_shares_leaves_no_trapping_scenario_out(
    root: Path, units: list[str]
) -> None:
    with pytest.raises(sr.Refused, match="not for a run with --native-units"):
        made(root, NATIVE, "a-card", "--needed-trap-scenarios", *units)
    assert made(root, NATIVE, "a-card", *units).argv[-len(units) :] == units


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


def stopped(root: Path, *accepted: int, pid: int = 0) -> Path:
    folder = root / "a.watch"
    write(folder / "watch.json", {"pid": pid})
    write(folder / "stop.json", {"format": "run-stop/1", "cause": "forfeits"})
    for number in accepted:
        write(folder / f"accepted-stop-{number}.json", {"accepted": True})
    return folder


def accept(root: Path, number: int, *more: str) -> int:
    words = ["--accept-stop", str(number), "--run-dir", str(root / "a"), *more]
    return sr.main(words, root=root, start=lambda argv, env: 7)


def test_a_stop_is_accepted_once_by_its_number_and_keeps_its_cause(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = stopped(root, 1)
    assert accept(root, 3) == 2
    assert "the open stop is number 2, not 3" in capsys.readouterr().err
    assert accept(root, 1) == 0  # an old command accepts nothing new
    assert (folder / "stop.json").exists()
    assert accept(root, 2) == 0
    assert "accepted stop 2 (forfeits)" in capsys.readouterr().err
    assert not (folder / "stop.json").exists()
    assert json.loads((folder / "accepted-stop-2.json").read_text())["cause"] == "forfeits"
    assert accept(root, 3) == 2
    assert "no open stop 3" in capsys.readouterr().err


def test_a_stop_is_accepted_only_after_the_watchdog_and_only_by_a_start_that_can_work(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = stopped(root, pid=5)
    monkeypatch.setattr(run_status, "watching", lambda pid: pid == 5)
    assert accept(root, 1) == 2
    assert "still ending the run" in capsys.readouterr().err
    monkeypatch.setattr(run_status, "watching", lambda pid: False)
    config = str(write(root / "run.json", NATIVE))
    assert accept(root, 1, "--config", config) == 2  # no --native-play
    assert (folder / "stop.json").exists()
    assert accept(root, 1, "--config", config, "--native-play", "a-card") == 7
    assert not (folder / "stop.json").exists()


def test_a_check_that_was_not_made_is_accepted_only_with_its_own_output(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = stopped(root)
    run = committed(root / "x")
    run.rename(root / "a")
    open_stop = {"format": "run-stop/1", "cause": "collapse_unchecked", "generation": 3}
    write(folder / "stop.json", open_stop)
    write(root / sr.EXPERIMENT, {"collapse_rule": RULE})
    assert accept(root, 1) == 2
    said = capsys.readouterr().err
    assert "make the check first" in said
    assert "areneon_ml.inspector.collapse_check" in said
    kept = collapse_check.output_file(root / "a", 3)
    pair: dict[int, tuple[str, str]] = {g: ("preview", "value_sd") for g in (2, 3)}
    for bad, why in ((output(root / "a", 2), "does not end"), (output(root / "a", 3, pair), "row")):
        write(kept, bad)
        assert accept(root, 1) == 2
        assert why in capsys.readouterr().err
        assert json.loads((folder / "stop.json").read_text()) == open_stop
    good = output(root / "a", 3)
    write(kept, good)
    assert accept(root, 1) == 0
    accepted = json.loads((folder / "accepted-stop-1.json").read_text())
    assert accepted == open_stop | {"collapse_check": good}
    assert not (folder / "stop.json").exists()


def test_only_a_run_of_the_experiment_needs_that_output(root: Path) -> None:
    folder = stopped(root)
    write(root / "a/run-config.json", {"seeds": {"run_key": "another-run"}})
    write(folder / "stop.json", {"cause": "collapse_unchecked", "generation": 3})
    assert accept(root, 1) == 0


@pytest.mark.parametrize("words", [[], ["--accept-stop", "1"]])
def test_a_start_needs_a_config_and_an_accepted_stop_its_run(words: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        sr.main(words)
    assert caught.value.code == 2


def test_the_command_to_go_on_makes_the_same_start_again(root: Path) -> None:
    config = str(write(root / "run.json", NATIVE))
    seen: list[tuple[Sequence[str], Mapping[str, str]]] = []

    def start(argv: Sequence[str], env: Mapping[str, str]) -> int:
        seen.append((argv, env))
        return 0

    words = ["--config", config, "--native-play", "a-card", "--run-dir", str(root / "a")]
    assert sr.main([*words, "--generations", "2"], root=root, start=start) == 0
    line = seen[0][1][sr.GO_ON]
    assert line.startswith(f"cd {root} && {{ nohup setsid .venv/bin/python -m scripts.start_run ")
    assert subprocess.run(["bash", "-n", "-c", line], check=False).returncode == 0
    assert line.endswith(f"tail -n 3 {root}/a.watch/start.log; }}")  # a refusal is seen
    stopped(root)
    again = line.replace("{stop}", "1").split("scripts.start_run ")[1].split(" >> ")[0]
    assert sr.main(shlex.split(again), root=root, start=start) == 0
    assert seen[1] == seen[0]


def test_a_service_goes_on_as_a_service(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYSTEMD_EXEC_PID", str(os.getpid()))
    monkeypatch.setattr(sr, "unit_name", lambda cgroup: "areneon-run")
    line = sr.go_on(root, root / "a", ["--config", "x"])
    assert line.endswith(f"--run-dir {root / 'a'} && systemctl --user start areneon-run")


def test_the_unit_is_the_last_part_of_the_control_group() -> None:
    there = "0::/user.slice/user-1.slice/user@1.service/app.slice/areneon-run.service\n"
    assert sr.unit_name(there) == "areneon-run"
    assert sr.unit_name("0::/user.slice/user-1.slice/session-3.scope\n") is None


def test_it_needs_nothing_installed_and_names_the_loops_own_service() -> None:
    """The pilot's notebook imports it before the project is installed."""
    code = "import sys; sys.path.insert(0, '.'); from scripts import learning_rate_pilot, start_run"
    code += "; print('areneon_ml' in sys.modules)"
    asked = [sys.executable, "-I", "-S", "-c", code]
    done = subprocess.run(asked, cwd=ROOT, capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "False"
    assert run_host.SERVICE_MODULE == native_service.SERVICE_MODULE
