"""How the loop starts a native run's play processes (``loop.native_service``): as the throughput
window's launcher starts them, with the inference service checked before anything runs."""

from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import __main__ as main_module
from areneon_ml.loop.native_run import NativeRequest
from areneon_ml.loop.native_service import (
    AUDIT_COMMAND,
    SERVICE_COMMAND,
    PlayFiles,
    ServiceCommandError,
    native_environment,
    native_flags,
    profiled_flags,
    service_command,
)
from areneon_ml.loop.play import NodePlayer, PlayRequest
from areneon_ml.native_play.service import parse_args

FIXTURE = Path(__file__).parents[3] / "fixtures" / "native-loop" / "session-command.json"
EXPECTED: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))
RUN = EXPECTED["run"]
GOOD = ["python", "-m", "areneon_ml.native_play.service", "--slots", "512"]
FILES = PlayFiles(Path(RUN["config"]), Path(RUN["engine_data"]), RUN["worker_python"])


def native(**kw: Any) -> NativeRequest:
    return replace(NativeRequest(Path("s"), Path("u"), "routed:x", wave=True), **kw)


def player() -> NodePlayer:
    return NodePlayer(
        repo=Path("/repo"),
        node="node",
        worker_python=RUN["worker_python"],
        run_dir=Path(RUN["run_dir"]),
        config_path=Path(RUN["config"]),
        engine_data=Path(RUN["engine_data"]),
        encoder_version=RUN["encoder_version"],
        play_script=EXPECTED["play_script"],
        policy_workers=RUN["policy_workers"],
        session=True,
    )


def test_the_loop_starts_the_session_the_window_measures(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (AUDIT_COMMAND, "RAYON_NUM_THREADS", "ARENEON_NATIVE_THREADS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(SERVICE_COMMAND, json.dumps(RUN["service_command"]))
    asked = native(workers=RUN["native_workers"], threads=RUN["native_threads"])
    request = PlayRequest(1, "policy:a", "p", "b", Path("out"), asked)
    node, script, *arguments = player()._session_command(request)
    assert (node, script) == ("node", f"/repo/{EXPECTED['play_script']}")
    assert arguments == EXPECTED["arguments"]
    # Every variable the loop adds or changes, so one that only this side sets is found.
    before = {SERVICE_COMMAND: json.dumps(RUN["service_command"], indent=1), "PATH": "/bin"}
    found = native_environment(asked, FILES, before) or {}
    changed = {name: value for name, value in found.items() if before.get(name) != value}
    shown: dict[str, Any] = {
        name: json.loads(value) if value.startswith("[") else value
        for name, value in changed.items()
    }
    assert shown[AUDIT_COMMAND][0] == RUN["worker_python"]
    shown[AUDIT_COMMAND][0] = "<audit-python>"
    assert shown == EXPECTED["environment"]
    assert before.keys() <= found.keys()
    assert not EXPECTED["differs"].keys() & found.keys()
    assert player()._environment(asked) == native_environment(asked, FILES, os.environ)


def test_a_run_without_the_service_keeps_its_command_line_and_environment() -> None:
    assert native_flags(None) == ()
    assert native_flags(native(wave=False, workers=3)) == ()
    assert native_flags(native(routed=2)) == ("--native-wave", "--native-routed", "2")
    assert native_environment(None, FILES, {}) is None
    assert native_environment(native(wave=False), FILES, {}) is None
    request = PlayRequest(1, "policy:a", "p", "b", Path("out"), native())
    command = player()._session_command(request)
    assert "--policy-workers" not in command
    assert "--game-processes" not in command


def test_the_environment_is_the_drivers_with_the_runs_settings_over_it() -> None:
    env = {"PATH": "/bin", AUDIT_COMMAND: '["own"]', "RAYON_NUM_THREADS": "9"}
    found = native_environment(native(), FILES, env)
    assert found == env
    assert found is not env
    threaded = native_environment(native(threads=4), FILES, env) or {}
    assert (threaded["RAYON_NUM_THREADS"], threaded["ARENEON_NATIVE_THREADS"]) == ("4", "4")
    assert threaded[AUDIT_COMMAND] == '["own"]'


@pytest.mark.parametrize(
    ("value", "rule"),
    [
        (None, "needs ARENEON_WAVE_SERVICE_COMMAND"),
        ("", "needs ARENEON_WAVE_SERVICE_COMMAND"),
        ("python -m x", "not a JSON list"),
        ("{}", "not a JSON list"),
        (json.dumps([*GOOD, 1]), "not a JSON list"),
        (json.dumps(["python"]), "does not run"),
        (json.dumps([*GOOD, "--preview", "a"]), "--preview"),
        (json.dumps([*GOOD, "--battle=b"]), "--battle"),
        (json.dumps([*GOOD, "--seeded-config", "c"]), "--seeded-config"),
    ],
)
def test_a_service_command_that_cannot_serve_a_run_is_refused(value: str | None, rule: str) -> None:
    with pytest.raises(ServiceCommandError, match=rule):
        service_command({} if value is None else {SERVICE_COMMAND: value})


def test_a_good_service_command_is_read_as_it_is() -> None:
    assert service_command({SERVICE_COMMAND: json.dumps(GOOD)}) == GOOD


def test_the_profiles_slots_are_added_once_and_never_contradicted() -> None:
    bare = GOOD[:3]
    env = {SERVICE_COMMAND: json.dumps(bare)}
    assert service_command(env, 512) == GOOD
    for given in (["--slots", "512"], ["--slots=512"]):
        named = {SERVICE_COMMAND: json.dumps([*bare, *given])}
        assert service_command(named, 512) == [*bare, *given]
        with pytest.raises(ServiceCommandError, match="512 and the native profile 64"):
            service_command(named, 64)
    with pytest.raises(ServiceCommandError, match="gives --slots"):
        service_command({SERVICE_COMMAND: json.dumps([*bare, "--slots"])}, 512)
    found = native_environment(native(workers=3, slots=512), FILES, env) or {}
    assert json.loads(found[SERVICE_COMMAND]) == GOOD


COMMANDS = json.loads((FIXTURE.parent / "profiled-command-cases.json").read_text())["cases"]


@pytest.mark.parametrize("case", COMMANDS, ids=lambda case: case["case"])
def test_beside_a_profile_the_command_gives_files_only(case: dict[str, Any]) -> None:
    if case["rule"] == "":
        assert profiled_flags(case["command"])["--slots"] == "512"
        return
    with pytest.raises(ServiceCommandError, match=re.escape(case["rule"])):
        profiled_flags(case["command"])


def test_the_service_reads_no_shortened_flag(capsys: pytest.CaptureFixture[str]) -> None:
    needed = ["--run-id", "a", "--workers", "1", "--worker-bin", "w", "--environment-dir", "e"]
    assert parse_args([*needed, "--slots", "512"]).slots == 512
    with pytest.raises(SystemExit):
        parse_args([*needed, "--slot", "64"])
    assert "--slot" in capsys.readouterr().err


def test_the_run_command_uses_the_script_the_window_uses() -> None:
    source = Path(main_module.__file__).read_text(encoding="utf-8")
    assert f'"{EXPECTED["play_script"]}"' in source
