"""scripts/start_settings.py: every start of a declared run has the settings that were declared."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop.__main__ import _parser
from areneon_ml.loop.learner_profile import read_profile
from areneon_ml.loop.memory_guard import GIB, NativePlay
from areneon_ml.loop.native_profile import Machine, machine_differences
from areneon_ml.loop.native_profile import read_profile as read_native

from scripts import start_run
from scripts import start_settings as ss

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT, PRODUCTION = "sheet-experiment-sheet-a", "a-production-1"
SETTINGS: dict[str, Any] = {
    "--native-play": "a-card",
    "--learner-profile": "config/learner/a-card.json",
    "--parallel-checks": True,
    "--check-processes": "3",
}


def write(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def test_the_settings_on_record_name_files_of_this_checkout() -> None:
    found = ss.on_record(ROOT, ss.L4)
    assert (ROOT / f"config/native-play/{found['--native-play']}.json").is_file()
    # A minibatch in one part fits beside the inference service of an L4 only with shared parts.
    profile = read_profile(ROOT / found["--learner-profile"])
    assert (profile.micro_batch, profile.shared_parts) == (256, True)
    assert "--learner-micro-batch" not in found
    # Measured together on an L4: the round is shorter and leaves the same games and weights.
    assert found["--early-start-check"] is found["--load-beside-checks"] is True
    assert profile.early_load_workers, "--load-beside-checks needs them"


def test_the_earlier_settings_on_record_are_kept_for_the_runs_that_used_them() -> None:
    first, second = (
        ss.on_record(ROOT, f"config/experiments/start-settings-l4-v{n}.json") for n in (1, 2)
    )
    added = {"--early-start-check": True, "--load-beside-checks": True}
    assert not set(added) & set(first)
    assert first | added == second
    now = ss.on_record(ROOT, ss.L4)
    assert second | {ss.PLAY: now[ss.PLAY]} == now
    before, after = (
        read_native(ROOT / f"config/native-play/{found[ss.PLAY]}.json") for found in (second, now)
    )
    # Only the engine's threads: each worker has two, where it had one.
    old: dict[str, Any] = {"name": before.name, "sha256": before.sha256}
    assert replace(after, native_threads=before.native_threads, **old) == before
    per_worker = [int(p.native_threads) // int(p.native_workers) for p in (before, after)]
    assert per_worker == [0, 2]


def test_the_settings_with_both_kinds_of_games_at_once_add_only_that() -> None:
    found = ss.on_record(ROOT, "config/experiments/start-settings-l4-v4.json")
    assert found == ss.on_record(ROOT, ss.L4) | {"--regimes-together": True}
    assert ss.words(found)[-1] == "--regimes-together"


def test_the_settings_that_leave_trapping_scenarios_out_add_only_that() -> None:
    files = [f"config/experiments/start-settings-l4-v{version}.json" for version in (4, 5)]
    before, found = (ss.on_record(ROOT, file) for file in files)
    assert found == before | {"--needed-trap-scenarios": True}
    assert "--needed-trap-scenarios" not in ss.on_record(ROOT, ss.L4), "a run says that it uses it"


def test_the_settings_with_the_writers_on_threads_add_only_that() -> None:
    files = [f"config/experiments/start-settings-l4-v{version}.json" for version in (8, 9)]
    before, found = (ss.on_record(ROOT, file) for file in files)
    assert found == before | {"--writer-threads": True}


def test_the_settings_for_a_g4_train_as_an_l4s_and_fit_its_main_memory() -> None:
    found, l4 = (ss.on_record(ROOT, file) for file in (ss.G4, ss.L4))
    sizes = ("--native-play", "--learner-profile", "--check-processes")
    assert {k: v for k, v in found.items() if k not in sizes} == {
        k: v for k, v in l4.items() if k not in sizes
    }
    native = read_native(ROOT / f"config/native-play/{found['--native-play']}.json")
    learner, other = (read_profile(ROOT / s["--learner-profile"]) for s in (found, l4))
    # Another size of the parts would round the weights differently.
    assert (learner.micro_batch, learner.shared_parts) == (other.micro_batch, other.shared_parts)
    card = Machine(48, "NVIDIA RTX PRO 6000 Blackwell Server Edition", 97887)
    assert machine_differences(native, card) == machine_differences(learner, card) == []
    checks = int(found["--check-processes"])
    base = ["run", "--config", "c", "--run-dir", "r", "--engine-data", "e", "--generations", "1"]
    rest = {k: v for k, v in found.items() if k != ss.PLAY}
    words = [w for k, v in rest.items() for w in ((k,) if v is True else (k, v))]
    assert _parser().parse_args([*base, *words]).check_processes == checks <= 8
    workers, writers = native.native_workers, native.writers
    assert isinstance(workers, int)
    assert isinstance(writers, int)
    play = NativePlay(
        service_workers=workers,
        sheet_threads=writers,
        audit_processes=writers,
        early_load_workers=learner.early_load_workers,
        early_load_mb=4096,
        check_processes=checks,
    )
    assert sum(play.parts.values()) < 40 * GIB, "a machine with 64 GiB has room for the rest"


def test_the_words_of_the_settings_have_one_order() -> None:
    turned = dict(reversed(SETTINGS.items()))
    assert ss.words(turned) == ss.words(SETTINGS)
    assert ss.words(SETTINGS) == [
        *("--native-play", "a-card", "--learner-profile", "config/learner/a-card.json"),
        *("--check-processes", "3", "--parallel-checks"),
    ]


@pytest.mark.parametrize(
    ("value", "rule"),
    [
        (None, "names no start settings"),
        ([], "names no start settings"),
        ({}, "--native-play"),
        ({"--native-play": ""}, "--native-play is a text"),
        (SETTINGS | {"--check-processes": 3}, "--check-processes is a text"),
        (SETTINGS | {"--parallel-checks": "yes"}, "--parallel-checks is true"),
        (SETTINGS | {"--parallel-checks": False}, "--parallel-checks is true"),
        (SETTINGS | {"--switch-learner-path": True}, "--switch-learner-path is no start setting"),
        (SETTINGS | {"--generations": "40"}, "--generations is no start setting"),
    ],
)
def test_what_is_not_a_set_of_start_settings_is_refused(value: object, rule: str) -> None:
    with pytest.raises(ss.Wrong, match=rule):
        ss.check(value, "the declaration")


def test_a_file_of_another_format_is_refused(tmp_path: Path) -> None:
    write(tmp_path / "x.json", {"format": "other/1", ss.FIELD: SETTINGS})
    with pytest.raises(ss.Wrong, match=ss.FORMAT):
        ss.on_record(tmp_path, "x.json")


@pytest.mark.parametrize("text", ["{", "[]"])
def test_a_file_that_cannot_be_read_is_refused(tmp_path: Path, text: str) -> None:
    (tmp_path / "x.json").write_text(text)
    with pytest.raises(ss.Wrong, match=r"^x\.json "):
        ss.on_record(tmp_path, "x.json")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A machine with a declared run of the experiment and one of production."""
    write(
        tmp_path / ".tmp/run-host/installed.json",
        {"node_bin": "/n", "native": {}, "gpu_torch": "x"},
    )
    write(tmp_path / "config/native-play/a-card.json", {})
    write(tmp_path / "config/native-play/b-card.json", {})
    write(tmp_path / start_run.EXPERIMENT, {ss.FIELD: SETTINGS})
    write(tmp_path / "config/production/other.json", {"run_key": "other", ss.FIELD: None})
    write(
        tmp_path / "config/production/this.json",
        {"run_key": PRODUCTION, ss.FIELD: SETTINGS | {"--check-processes": "2"}},
    )
    return tmp_path


@pytest.fixture
def started(root: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Starts a run by its name: the exit code, and the watchdog's command and environment."""
    monkeypatch.setattr(start_run, "check_experiment", lambda *_: None)
    monkeypatch.setattr(start_run, "check_budget", lambda *_: None)
    # A production run also needs a record of its own; another test covers that.
    monkeypatch.setattr(start_run, "check_production", lambda *_: None, raising=False)
    monkeypatch.chdir(root)

    def begin(key: str, *words: str) -> tuple[int, Sequence[str], Mapping[str, str]]:
        config = {
            "format_id": "f",
            "seeds": {"run_key": key},
            "generation": {"backends": [{"kind": "battle-native"}]},
        }
        write(root / "run.json", config)
        seen: list[Any] = [[], {}]

        def become(argv: Sequence[str], env: Mapping[str, str]) -> int:
            seen[:] = [argv, env]
            return 0

        given = ["--config", "run.json", "--run-dir", "run", *words]
        return start_run.main(given, root=root, start=become), *seen

    return begin


@pytest.mark.parametrize(("key", "parts"), [(EXPERIMENT, "3"), (PRODUCTION, "2")])
@pytest.mark.parametrize(
    "words",
    [
        [],
        ["--native-play", "a-card", "--parallel-checks"],
        ["--learner-profile=config/learner/a-card.json", "--native-play", "a-card"],
    ],
)
def test_a_declared_run_gets_the_declared_settings_whether_they_are_typed_or_not(
    started: Any, key: str, parts: str, words: list[str]
) -> None:
    code, argv, env = started(key, "--generations", "40", *words, "--check-only")
    assert code == 0
    assert argv[argv.index("--native-profile") + 1] == "config/native-play/a-card.json"
    end = ["--learner-profile", "config/learner/a-card.json", "--check-processes", parts]
    assert list(argv[-8:]) == [*end, "--parallel-checks", "--generations", "40", "--check-only"]
    assert all(argv.count(word) == 1 for word in ("--learner-profile", "--parallel-checks"))
    # The command that goes on after a stop is refused or filled in by the same rule.
    assert "--generations 40" in env[start_run.GO_ON]


@pytest.mark.parametrize("key", [EXPERIMENT, PRODUCTION])
@pytest.mark.parametrize(
    ("words", "rule"),
    [
        (["--native-play", "b-card"], "--native-play is a-card there"),
        (["--check-processes", "4"], "--check-processes is .* there"),
        (["--check-processes=4"], "--check-processes is .* there"),
        (["--check-processes"], "--check-processes needs a value"),
        (["--learner-micro-batch", "64"], "--learner-micro-batch is not among"),
        (["--learner-shared-parts"], "--learner-shared-parts is not among"),
        (["--switch-learner-path"], "--switch-learner-path is not among"),
        (["--no-teacher-prefetch"], "--no-teacher-prefetch is not among"),
        (["--early-start-check"], "--early-start-check is not among"),
        (["--load-beside-checks"], "--load-beside-checks is not among"),
        (["--parallel-checks=no"], "--parallel-checks takes no value"),
        (["40"], "40 is not among"),
    ],
)
def test_a_start_with_other_settings_is_refused(
    started: Any, capsys: pytest.CaptureFixture[str], key: str, words: list[str], rule: str
) -> None:
    code, argv, _ = started(key, *words)
    assert (code, argv) == (2, [])
    said = capsys.readouterr().err
    assert "refused" in said
    assert re.search(rule, said), said


def test_a_declaration_without_settings_starts_nothing(
    started: Any, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write(root / start_run.EXPERIMENT, {})
    assert started(EXPERIMENT, "--native-play", "a-card")[0] == 2
    assert started("other", "--native-play", "a-card")[0] == 2
    assert capsys.readouterr().err.count("names no start settings") == 2


def test_any_other_run_is_started_as_it_was(started: Any) -> None:
    code, argv, _ = started("mine", "--native-play", "b-card", "--learner-micro-batch", "64")
    assert code == 0
    assert list(argv[-2:]) == ["--learner-micro-batch", "64"]
    assert "config/native-play/b-card.json" in argv
    assert "--parallel-checks" not in argv
    assert os.fspath(argv[0]).endswith("python")


@pytest.mark.parametrize(
    "file", sorted(path.name for path in (ROOT / "config/experiments").glob("start-settings-*"))
)
def test_every_file_on_record_holds_settings_the_run_command_takes(file: str) -> None:
    settings = ss.on_record(ROOT, f"config/experiments/{file}")
    play, *rest = ss.words(settings)[1:]
    assert (ROOT / f"config/native-play/{play}.json").is_file()
    assert (ROOT / settings["--learner-profile"]).is_file()
    placed = ["--config", "c", "--run-dir", "r", "--engine-data", "e", "--generations", "1"]
    # `scripts/start_run.py` turns these into variables of the environment.
    passed = [word for word in rest if word not in (ss.REGIMES_TOGETHER, ss.NEEDED_SCENARIOS)]
    args = _parser().parse_args(["run", *placed, *passed])
    assert args.parallel_checks is settings.get("--parallel-checks", False)
    assert args.check_processes == int(settings.get("--check-processes", 1))
    rows = settings.get("--rows-check-threads")
    assert args.rows_check_threads == (None if rows is None else int(rows))
    assert args.writer_threads is settings.get("--writer-threads", False)
    assert args.early_checks is settings.get("--early-checks", False)
    assert args.all_games_at_once is settings.get("--all-games-at-once", False)
    assert args.halves_go_on is settings.get("--halves-go-on", False)
    assert args.calls_ahead == int(settings.get("--calls-ahead", 1))
    assert args.learner_ready_actions is settings.get("--learner-ready-actions", False)
    assert args.early_start_check is settings.get("--early-start-check", False)
    assert args.load_beside_checks is settings.get("--load-beside-checks", False)
