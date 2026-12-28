"""The declared limits and every refusal of a run's start, on a stand-in checkout."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import layout
from areneon_ml.loop import run_limits as rl
from areneon_ml.regulation import ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT

LIMITS: dict[str, Any] = {
    "format": "run-limits/1",
    "run_key": "a-run",
    "max_hours": 10,
    "max_generations": 50,
    "calibration_generation": 2,
    "calibration_seconds": 100,
    "calibration_permille": 1300,
    "clip_ppm": 300_000,
    "kl_ppm": 30_000,
    "forfeit_ppm": 20_000,
    "collapse_generations": [1],
    "disk_used_permille": 900,
    "max_unpushed_generations": 3,
    "plateau_every": 25,
    "plateau_games": 200,
    "plateau_score_ppm": 520_000,
    "plateau_results": 2,
}
HEAD = "c" * 40
LEDGER = "1" * 64


def write(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def limits(tmp: Path, **change: object) -> rl.RunLimits:
    return rl.read_limits(write(tmp / "limits.json", LIMITS | change))


def test_the_limits_are_read_and_named_by_their_content(tmp_path: Path) -> None:
    found = limits(tmp_path)
    assert (found.max_hours, found.collapse_generations) == (10, (1,))
    assert limits(tmp_path).hash == found.hash
    assert limits(tmp_path, max_hours=11).hash != found.hash


def test_one_alarm_stops_a_run_whose_limits_say_nothing_else(tmp_path: Path) -> None:
    found = limits(tmp_path)
    assert found.collapse_alarms_in_a_row == 1
    twice = limits(tmp_path, collapse_generations=[1, 2, 3], collapse_alarms_in_a_row=2)
    assert twice.collapse_alarms_in_a_row == 2


def test_the_strength_check_may_have_teams_of_its_own(tmp_path: Path) -> None:
    plain = limits(tmp_path)
    assert plain.plateau_teams_hash is None
    found = limits(tmp_path, plateau_teams_hash="a" * 64)
    assert found.plateau_teams_hash == "a" * 64
    assert found.hash != plain.hash


@pytest.mark.parametrize(
    "change",
    [
        {"plateau_teams_hash": "a" * 63},
        {"plateau_teams_hash": 1},
        {"plateau_teams_hash": None},
        {"real_teams": False},
        {"real_teams": 1},
        {"max_hours": 0},
        {"max_hours": 1.5},
        {"max_hours": True},
        {"extra": 1},
        {"format": "run-limits/2"},
        {"run_key": 1},
        {"collapse_generations": []},
        {"collapse_generations": [0]},
        {"collapse_generations": 1},
        {"plateau_games": 201},
        {"collapse_alarms_in_a_row": 0},
        {"collapse_alarms_in_a_row": 2, "collapse_generations": [1, 3]},
        {"collapse_alarms_in_a_row": 2, "collapse_generations": [2, 1]},
    ],
)
def test_a_limits_file_that_is_not_complete_whole_numbers_is_refused(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    with pytest.raises(rl.PreflightError, match="limits_invalid"):
        limits(tmp_path, **change)


def test_a_missing_key_or_file_is_refused(tmp_path: Path) -> None:
    short = {k: v for k, v in LIMITS.items() if k != "max_hours"}
    for path in (write(tmp_path / "short.json", short), tmp_path / "none.json"):
        with pytest.raises(rl.PreflightError, match="limits_invalid"):
            rl.read_limits(path)


# ---- the start ----

PROBE = {"kind": "probe-native", "admission_hash": "3" * 64, "backend_commit": "ab12cd34" * 5}
PROBE_LEDGER = "config/backends/afmt.native-probe.admission.11111111-ab12cd34.jsonl"
PROFILE = ("--native-profile", "a-profile.json")
CONFIG: dict[str, Any] = {
    "seeds": {"run_key": "a-run"},
    "lineage_id": "public-main",
    "team_dataset": {"path": "data"},
    "generation": {"backends": [{"admission_hash": LEDGER}]},
}


@pytest.fixture
def start(tmp_path: Path) -> rl.Start:
    """A start that may go ahead."""
    write(tmp_path / "data/manifest.json", {"data_class": "synthetic"})
    files = [write(tmp_path / ".tmp" / name, name) for name in ("worker", "ledger")]
    native = {
        "ledger_hash": LEDGER,
        "files": {str(p.relative_to(tmp_path)): layout.sha256_file(p) for p in files},
    }
    write(tmp_path / rl.INSTALLED, {"commit": HEAD, "native": native})
    return rl.Start(
        limits=limits(tmp_path),
        config=write(tmp_path / "config.json", CONFIG),
        generations=50,
        argv=[
            "--config",
            "x",
            "--engine-data=a-token-file",
            "--tokenizer",
            "secret-name",
            *PROFILE,
        ],
        environ={"PATH": "/bin", "AWS_SESSION_TOKEN": "", "AWS_REGION": "x", "AWS_PROFILE": "y"},
        repo=tmp_path,
        head=HEAD,
        dirty=False,
        stopped=False,
    )


def codes(start: rl.Start) -> tuple[str, ...]:
    with pytest.raises(rl.PreflightError) as caught:
        rl.preflight(start)
    return caught.value.codes


def test_a_valid_start_passes_with_and_without_a_native_engine(start: rl.Start) -> None:
    rl.preflight(start)
    write(start.repo / rl.INSTALLED, {"commit": HEAD, "native": None})
    write(start.config, CONFIG | {"generation": {}})
    rl.preflight(start)
    write(start.config, CONFIG)
    assert codes(start) == ("ledger_other",)


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"generations": 51}, "limits_generations"),
        ({"argv": ["--secret-access-key=x", *PROFILE]}, "credentials_on_command_line"),
        ({"argv": ["AWS_SECRET_ACCESS_KEY=x", *PROFILE]}, "credentials_on_command_line"),
        ({"argv": ["--api-token=x", *PROFILE]}, "credentials_on_command_line"),
        ({"argv": ["--r2-secret", "x", *PROFILE]}, "credentials_on_command_line"),
        ({"argv": ["--My_Api-Key=x", *PROFILE]}, "credentials_on_command_line"),
        ({"argv": ["aws_session_token=x", *PROFILE]}, "credentials_on_command_line"),
        ({"environ": {"r2_secret": "x"}}, "credentials_in_environment"),
        ({"environ": {"AWS_ACCESS_KEY_ID": "x"}}, "credentials_in_environment"),
        ({"environ": {"GH_TOKEN": "x"}}, "credentials_in_environment"),
        ({"environ": {"SOME_API_KEY": "x"}}, "credentials_in_environment"),
        ({"environ": {"DB_PASSWORD": "x"}}, "credentials_in_environment"),
        ({"config": Path("/nowhere")}, "config_unreadable"),
        ({"head": "d" * 40}, "host_other_commit"),
        ({"dirty": True}, "tree_dirty"),
        ({"stopped": True}, "run_stopped"),
    ],
)
def test_each_broken_start_has_its_own_code(
    start: rl.Start, change: dict[str, Any], code: str
) -> None:
    assert codes(replace(start, **change)) == (code,)


@pytest.mark.parametrize(
    ("change", "wanted"),
    [
        ({"seeds": {"run_key": "CHANGE-ME-1"}}, ("run_key_placeholder", "limits_other_run")),
        ({"seeds": {"run_key": "b-run"}}, ("limits_other_run",)),
        ({"population": {"members": 4}}, ("population_run",)),
        ({"lineage_id": "private-main"}, ("private_run",)),
        ({"public_teams": {"share_permille": 100}}, ("private_run",)),
        ({"private_pool": {"share_permille": 100}}, ("private_run",)),
        ({"team_dataset": None}, ("dataset_missing",)),
        ({"team_dataset": {"path": "other"}}, ("dataset_missing",)),
        ({"generation": {"backends": [{"admission_hash": "2" * 64}]}}, ("ledger_other",)),
        (
            {"generation": {"backends": [{"admission_hash": LEDGER}, PROBE]}},
            ("probe_ledger_missing",),
        ),
    ],
)
def test_a_config_that_is_not_the_declared_public_run_is_refused(
    start: rl.Start, change: dict[str, Any], wanted: tuple[str, ...]
) -> None:
    write(start.config, CONFIG | change)
    assert codes(start) == wanted


@pytest.mark.parametrize("manifest", [{"data_class": "private"}, {}, []])
def test_a_dataset_without_the_synthetic_label_is_refused(start: rl.Start, manifest: Any) -> None:
    write(start.repo / "data/manifest.json", manifest)
    assert codes(start) == ("dataset_not_synthetic",)


def test_a_config_that_is_not_an_object_is_refused(start: rl.Start) -> None:
    write(start.config, [])
    assert codes(start) == ("config_unreadable",)


@pytest.mark.parametrize(
    ("format_id", "commit", "wanted"),
    [
        ("afmt", PROBE["backend_commit"], ()),
        ("afmt", "0" * 40, ("probe_ledger_missing",)),
        ("other", PROBE["backend_commit"], ("probe_ledger_missing",)),
    ],
)
def test_a_native_probe_is_served_by_the_recorded_ledger_of_its_own_engine_commit(
    start: rl.Start, format_id: str, commit: str, wanted: tuple[str, ...]
) -> None:
    path = start.repo / PROBE_LEDGER
    path.parent.mkdir(parents=True)
    path.write_text("a ledger")
    host = json.loads((start.repo / rl.INSTALLED).read_text())
    host["native"]["files"][PROBE_LEDGER] = layout.sha256_file(path)
    write(start.repo / rl.INSTALLED, host)
    probe = PROBE | {"backend_commit": commit}
    generation = {"backends": [{"admission_hash": LEDGER}, probe]}
    write(start.config, CONFIG | {"format_id": format_id, "generation": generation})
    if wanted:
        assert codes(start) == wanted
        return
    rl.preflight(start)
    path.write_text("another ledger")
    assert codes(start) == ("native_changed",)


def test_the_host_must_be_the_installed_one(start: rl.Start) -> None:
    worker = start.repo / ".tmp/worker"
    worker.write_text("another build")
    assert codes(start) == ("native_changed",)
    worker.unlink()
    assert codes(start) == ("native_changed",)
    old = {"ledger_hash": LEDGER, "sha256": {"worker": "x"}}  # by an earlier version
    write(start.repo / rl.INSTALLED, {"commit": HEAD, "native": old})
    assert codes(start) == ("host_not_installed",)
    (start.repo / rl.INSTALLED).unlink()
    assert codes(start) == ("host_not_installed",)


@pytest.mark.parametrize(
    ("words", "wanted"),
    [
        ([], ("native_play_slow",)),
        (["--backend-ledger", "x", "--profile"], ("native_play_slow",)),
        (["--unmeasured-native-settings"], ("native_play_slow",)),
        (["--switch-native-profile"], ("native_play_slow",)),
        (["--native-wave"], ("native_profile_missing",)),
        (["--native-wave", "--native-workers", "3"], ("native_profile_missing",)),
        (["--native-wave", "--unmeasured-native-settings"], ()),
        (["--native-profile=a-profile.json"], ()),
        (["--native-wave", *PROFILE], ()),
    ],
)
def test_a_native_run_is_not_started_on_the_slow_path_unnoticed(
    start: rl.Start, words: list[str], wanted: tuple[str, ...]
) -> None:
    given = replace(start, argv=words)
    if wanted:
        assert codes(given) == wanted
    else:
        rl.preflight(given)


def test_the_slow_path_is_open_on_request_and_to_a_run_without_a_native_engine(
    start: rl.Start,
) -> None:
    experiment = ["--unaudited-experiment"]
    rl.preflight(replace(start, argv=experiment, slow_native=True))
    # The run command refuses the slow path without that word: said here, not by a run that ends.
    assert codes(replace(start, argv=[], slow_native=True)) == ("native_unaudited",)
    assert codes(replace(start, argv=experiment)) == ("native_play_slow",)
    # The request is for the slow path only: fast play still needs its measured settings.
    asked = replace(start, argv=["--native-wave"], slow_native=True)
    assert codes(asked) == ("native_profile_missing",)
    write(start.config, CONFIG | {"generation": {}})
    rl.preflight(replace(start, argv=[]))


# The run command takes a shortened option as well.
@pytest.mark.parametrize("word", ["--no-memory-guard", "--no-memory", "--no-m"])
def test_the_memory_guard_is_off_only_on_request(start: rl.Start, word: str) -> None:
    given = replace(start, argv=[word, *PROFILE])
    assert codes(given) == ("memory_guard_off",)
    rl.preflight(replace(given, unguarded_memory=True))
    rl.preflight(replace(start, argv=["--node-heap-mb", "4096", *PROFILE]))


def test_every_broken_rule_is_named_and_no_value_is_shown(start: rl.Start) -> None:
    broken = replace(
        start,
        environ={"AWS_SECRET_ACCESS_KEY": "canary-value"},
        argv=["--api-token=canary-value", *PROFILE],
        dirty=True,
    )
    with pytest.raises(rl.PreflightError) as caught:
        rl.preflight(broken)
    assert caught.value.codes == (
        "credentials_on_command_line",
        "credentials_in_environment",
        "tree_dirty",
    )
    assert "canary-value" not in str(caught.value)


def test_no_committed_config_of_the_format_starts_at_the_rate_that_collapsed(
    start: rl.Start,
) -> None:
    folder = Path(rl.__file__).resolve().parents[3] / "config/training"
    found = [json.loads(path.read_text()) for path in sorted(folder.glob("*.json"))]
    configs = [c for c in found if c["format_id"] == ACTIVE_FORMAT]
    assert configs
    for config in configs:
        fixed = config | CONFIG | {"format_id": ACTIVE_FORMAT}
        write(start.config, fixed)
        rl.preflight(start)
        for ppo in (
            {"learning_rate_micro": 300},
            {"learning_rate_micro": 1000},
            {"learning_rate_schedule": {"kind": "linear", "final_micro": 300, "generations": 9}},
        ):
            write(start.config, fixed | {"ppo": config["ppo"] | ppo})
            assert codes(start) == ("learning_rate_collapsed",)


@pytest.mark.parametrize(
    ("change", "refused"),
    [
        ({}, True),
        ({"format_id": ACTIVE_OPEN_FORMAT}, True),
        ({"format_id": "afmt"}, False),
        ({"model": {"d_model": 16}}, False),  # the small networks of the smokes
        ({"ppo": {"learning_rate_micro": 150}}, False),
        ({"ppo": {}}, True),  # nothing says what it learns at
    ],
)
def test_the_collapsed_rate_is_of_one_format_and_of_full_size_networks(
    start: rl.Start, change: dict[str, Any], refused: bool
) -> None:
    config = CONFIG | {
        "format_id": ACTIVE_FORMAT,
        "model": {"d_model": 256},
        "ppo": {"learning_rate_micro": 300},
    }
    write(start.config, config | change)
    if refused:
        assert codes(start) == ("learning_rate_collapsed",)
    else:
        rl.preflight(start)


def test_a_start_whose_strength_check_could_not_be_played_is_refused(
    start: rl.Start, tmp_path: Path
) -> None:
    """It would be known only generations later, and two such checks stop the run."""
    own = limits(tmp_path, plateau_teams_hash="a" * 64)
    named = replace(start, limits=own)
    folder = tmp_path / "strength"
    assert codes(named) == ("plateau_teams_missing",)
    assert codes(replace(named, plateau_teams=folder)) == ("plateau_teams_missing",)
    manifest = {"data_class": "synthetic", "splits": [{"split": "validation", "teams": 199}]}
    write(folder / "manifest.json", manifest)
    assert codes(replace(named, plateau_teams=folder)) == ("plateau_teams_few",)
    manifest["splits"] = [{"split": "validation", "teams": 200}]
    write(folder / "manifest.json", manifest)
    rl.preflight(replace(named, plateau_teams=folder))
    write(folder / "manifest.json", manifest | {"data_class": "public"})
    assert codes(replace(named, plateau_teams=folder)) == ("plateau_teams_missing",)
    # The hash is what holds them: teams that the limits do not name are not taken.
    assert codes(replace(start, plateau_teams=folder)) == ("plateau_teams_not_declared",)
