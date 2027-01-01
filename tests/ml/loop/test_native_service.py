"""How the loop starts a native run's play processes (``loop.native_service``): as the throughput
window's launcher starts them, with the inference service checked before anything runs."""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import __main__ as main_module
from areneon_ml.loop.games_overlap import CALLS_AHEAD, GamesOverlap
from areneon_ml.loop.native_run import NativeRequest
from areneon_ml.loop.native_service import (
    AUDIT_COMMAND,
    SERVICE_COMMAND,
    PlayFiles,
    ServiceCommandError,
    features_file,
    native_environment,
    native_flags,
    profiled_flags,
    service_command,
    sheet_flags,
)
from areneon_ml.loop.play import NodePlayer, PlayError, PlayRequest
from areneon_ml.native_play.service import CALLS_AHEAD as SERVICE_CALLS_AHEAD
from areneon_ml.native_play.service import parse_args
from areneon_ml.node_flags import NODE_FLAGS

from tests.ml.learner.support import tiny_config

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


@pytest.fixture(autouse=True)
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The run's config, at the relative path the fixture names."""
    monkeypatch.chdir(tmp_path)
    Path(RUN["config"]).write_text(json.dumps(tiny_config().raw))
    return tmp_path


def test_the_loop_starts_the_session_the_window_measures(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (AUDIT_COMMAND, "RAYON_NUM_THREADS", "ARENEON_NATIVE_THREADS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(SERVICE_COMMAND, json.dumps(RUN["service_command"]))
    asked = native(workers=RUN["native_workers"], threads=RUN["native_threads"])
    request = PlayRequest(1, "policy:a", "p", "b", Path("out"), asked)
    node, *command = player()._session_command(request)
    assert node == "node"
    assert command[: len(NODE_FLAGS)] == [*NODE_FLAGS]
    script, *arguments = command[len(NODE_FLAGS) :]
    assert script == f"/repo/{EXPECTED['play_script']}"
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
    assert native_flags(native(workers=3, units=2))[-2:] == ("--native-units", "2")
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


def test_only_the_profile_names_the_rows_of_a_graph() -> None:
    env = {SERVICE_COMMAND: json.dumps(GOOD[:3])}
    with_rows = [*GOOD, "--rows", "128"]
    assert service_command(env, 512, 128) == with_rows
    assert profiled_flags(with_rows, 128)["--rows"] == "128"
    for rows in (None, 64):
        with pytest.raises(ServiceCommandError, match="gives --rows"):
            profiled_flags(with_rows, rows)
    for given in (["--rows", "128"], ["--rows=64"]):
        with pytest.raises(ServiceCommandError, match="gives --rows"):
            service_command({SERVICE_COMMAND: json.dumps([*GOOD, *given])}, 512, 128)
    found = native_environment(native(workers=3, slots=512, rows=128), FILES, env) or {}
    assert json.loads(found[SERVICE_COMMAND]) == with_rows


def test_only_the_runs_options_ask_for_more_at_the_same_time() -> None:
    env = {SERVICE_COMMAND: json.dumps(GOOD[:3])}
    alone = {
        ("--in-flight", "all"): GamesOverlap(all_games=True),
        ("--halves", "go-on"): GamesOverlap(halves_go_on=True),
        ("--calls-ahead", "2"): GamesOverlap(calls_ahead=2),
    }
    for (flag, value), overlap in alone.items():
        command = service_command(env, 512, None, overlap)
        assert command == [*GOOD, flag, value]
        assert profiled_flags(command, None, overlap)[flag] == value
        for other in (GamesOverlap(), *(o for o in alone.values() if o != overlap)):
            with pytest.raises(ServiceCommandError, match=f"gives {flag}"):
                profiled_flags(command, None, other)
        for given in ([flag, value], [f"{flag}={value}"]):
            with pytest.raises(ServiceCommandError, match=f"gives {flag}"):
                service_command({SERVICE_COMMAND: json.dumps([*GOOD, *given])})
    every = GamesOverlap(True, True, 2)
    found = native_environment(native(workers=3, slots=512, rows=128, overlap=every), FILES, env)
    command = json.loads((found or {})[SERVICE_COMMAND])
    assert command == [*GOOD, "--rows", "128", *(part for flag in alone for part in flag)]
    with pytest.raises(ServiceCommandError, match="gives --calls-ahead"):
        profiled_flags([*GOOD, "--calls-ahead", "1"], None, every)
    needed = ["--run-id", "a", "--workers", "1", "--worker-bin", "w", "--environment-dir", "e"]
    read = parse_args([*needed, *command[3:]])
    assert (read.in_flight, read.halves, read.calls_ahead) == ("all", "go-on", 2)
    assert SERVICE_CALLS_AHEAD == CALLS_AHEAD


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


# -- a run whose pair reads the opponent sheet -------------------------------------------------


def sheet_config(regimes: bool) -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(json.dumps(tiny_config().raw))
    raw["model"]["encoder"]["options"] = {
        "opponent_sheet": {"feature_set": "opponent-sheet/1", "feature_set_hash": "a" * 64}
    }
    if regimes:
        raw["sheet_regimes"] = {"open_format": "opened"}
    return raw


def test_the_runs_config_adds_the_sheet_and_the_open_format(tmp_path: Path) -> None:
    (tmp_path / "opened.json").write_text("{}")
    dex, sheet = str(tmp_path / "closed.json"), Path("sheet.json")
    opened = str(tmp_path / "opened.json")
    assert sheet_flags(tiny_config().raw, GOOD, sheet) == {}
    assert sheet_flags(sheet_config(False), GOOD, sheet) == {"--sheet-config": "sheet.json"}
    both = {"--sheet-config": "sheet.json", "--open-dex": opened}
    assert sheet_flags(sheet_config(True), [*GOOD, "--dex", dex], sheet) == both
    assert sheet_flags(sheet_config(True), [*GOOD, f"--dex={dex}"], sheet) == both
    # What the command names itself is left as it is.
    own = [*GOOD, "--sheet-config=mine.json", "--open-dex", "other.json"]
    assert sheet_flags(sheet_config(True), own, sheet) == {}


def test_an_open_format_that_was_not_exported_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ServiceCommandError, match="names no --dex"):
        sheet_flags(sheet_config(True), GOOD, Path("s"))
    with pytest.raises(ServiceCommandError, match=r"opened\.json is not beside the --dex"):
        sheet_flags(sheet_config(True), [*GOOD, "--dex", str(tmp_path / "c.json")], Path("s"))


def writing_node(tmp_path: Path) -> Path:
    """A stand-in for Node that writes its own arguments into the file it was asked for."""
    node = tmp_path / "node"
    node.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        "open(sys.argv[-1], 'w').write(json.dumps(sys.argv[1:]))\n"
    )
    node.chmod(0o755)
    return node


def test_the_play_writes_the_sheet_file_and_starts_the_service_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    node = writing_node(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    made = replace(player(), node=str(node), node_flags=(), run_dir=run_dir)
    monkeypatch.setenv(SERVICE_COMMAND, json.dumps(GOOD))
    out = run_dir / "native" / "sheet-config.json"

    def service(asked: NativeRequest) -> Any:
        return json.loads((made._environment(asked) or {})[SERVICE_COMMAND])

    assert service(native(workers=3)) == GOOD
    assert not out.exists()
    Path(RUN["config"]).write_text(json.dumps(sheet_config(False)))
    assert service(native(workers=3)) == [*GOOD, "--sheet-config", str(out)]
    asked = json.loads(out.read_text())
    assert asked == [
        "/repo/packages/team-dataset/scripts/native-sheet-config.ts",
        *("--config", RUN["config"]),
        *("--out", str(out)),
    ]
    # The in-process host of a run without workers builds its blocks by itself.
    assert SERVICE_COMMAND not in made._sheet(native())

    node.write_text("#!/bin/sh\necho 'the run names another opponent sheet source' >&2\nexit 1\n")
    with pytest.raises(PlayError, match="another opponent sheet source"):
        service(native(workers=3))


# -- a run whose pair reads damage rows --------------------------------------------------------


def rows_config() -> dict[str, Any]:
    raw = sheet_config(False)
    raw["model"]["encoder"]["options"]["candidate_features"] = {
        "feature_set": "probe-damage-sheet/1",
        "feature_set_hash": "a" * 64,
    }
    return raw


def test_the_damage_rows_configuration_is_found_from_the_command() -> None:
    command, out = [*GOOD, "--dex", "/data/format/closed.json"], Path("f.json")
    assert features_file(sheet_config(False), command, out) is None
    assert features_file(tiny_config().raw, command, out) is None
    wanted = features_file(rows_config(), command, out)
    assert wanted is not None
    assert (wanted.exports, wanted.flags) == (Path("/data"), {"--features-config": "f.json"})
    # What the command names itself is left as it is.
    assert features_file(rows_config(), [*command, "--features-config=mine.json"], out) is None
    with pytest.raises(ServiceCommandError, match="names no --dex"):
        features_file(rows_config(), GOOD, out)
    with pytest.raises(ServiceCommandError, match="not in a directory named format"):
        features_file(rows_config(), [*GOOD, "--dex", "/data/closed.json"], out)


def test_the_play_writes_the_damage_rows_file_beside_the_run_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    made = replace(player(), node=str(writing_node(tmp_path)), run_dir=run_dir)
    command = [*GOOD, "--dex", "/data/format/closed.json"]
    monkeypatch.setenv(SERVICE_COMMAND, json.dumps(command))
    Path(RUN["config"]).write_text(json.dumps(rows_config()))
    environment = made._environment(native(workers=3)) or {}
    # The file holds this machine's paths, and the archive refuses those: it is not in the run.
    out = tmp_path / "run.play" / "features-config.json"
    sheet = run_dir / "native" / "sheet-config.json"
    assert json.loads(environment[SERVICE_COMMAND]) == [
        *command,
        *("--sheet-config", str(sheet)),
        *("--features-config", str(out)),
    ]
    assert json.loads(out.read_text()) == [
        *NODE_FLAGS,
        "/repo/packages/team-dataset/scripts/native-features-config.ts",
        *("--config", RUN["config"]),
        *("--ninjask-data", "/data"),
        *("--out", str(out)),
    ]
    assert [p.name for p in run_dir.rglob("*") if p.is_file()] == ["sheet-config.json"]
    assert made._features(native()) == {}  # a run without workers starts no service
