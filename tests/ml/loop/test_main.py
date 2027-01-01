"""``python -m areneon_ml.loop``: exit codes and the printed line (ADR-010 §1)."""

from __future__ import annotations

import argparse
import json
import os
import signal
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from areneon_contracts.backend_admission import admission_hash, backend_admission_lines
from areneon_contracts.contracts import jcs
from areneon_ml.learner.__main__ import main as learner_main
from areneon_ml.learner.trainer import LearnerError
from areneon_ml.loop import __main__ as module
from areneon_ml.loop import layout, state_rows
from areneon_ml.loop.__main__ import EXIT_FAULT, EXIT_PLAY, EXIT_REFUSED, main
from areneon_ml.loop.audit_schedule import ProgramFiles
from areneon_ml.loop.driver import ConfigRefusedError, Loop, LoopError
from areneon_ml.loop.games_overlap import GamesOverlap
from areneon_ml.loop.native_install import NativeInstallError
from areneon_ml.loop.native_profile import Machine, read_profile
from areneon_ml.loop.native_run import NativeRun
from areneon_ml.loop.play import PlayError
from areneon_ml.regulation import ACTIVE_FORMAT, engine_data_path

from tests.ml.learner.support import edited_config, tiny_config
from tests.ml.loop.support import FakePlayer
from tests.ml.loop.test_population import FakePopulationPlayer, population_config

DATA = engine_data_path(ACTIVE_FORMAT)
ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(tiny_config().raw))
    return path


@pytest.fixture(autouse=True)
def install(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    """The checks of the installed native programs, recorded: the commands here name none."""
    asked: list[tuple[str, Any]] = []
    monkeypatch.setattr(
        module,
        "check_worker_build",
        lambda _path, commit, *, required: asked.append((commit, required)),
    )
    monkeypatch.setattr(
        module, "check_service_python", lambda command: asked.append(("python", command[0]))
    )
    return asked


def fake_node(
    monkeypatch: pytest.MonkeyPatch, player: FakePlayer | None = None
) -> list[dict[str, Any]]:
    """Replace the Node player by the fake; the kwargs it was built with are recorded."""
    built: list[dict[str, Any]] = []

    def make(**kwargs: Any) -> FakePlayer:
        built.append(kwargs)
        return player or FakePlayer()

    monkeypatch.setattr(module, "NodePlayer", make)
    return built


def run(config_file: Path, run_dir: Path, generations: int, *extra: str) -> list[str]:
    return [
        "run", "--config", str(config_file), "--run-dir", str(run_dir),
        "--engine-data", str(DATA), "--generations", str(generations), *extra,
    ]  # fmt: skip


def test_run_prints_one_canonical_line_and_builds_the_node_player_from_its_flags(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    built = fake_node(monkeypatch)
    code = main(
        run(config_file, tmp_path / "r", 1, "--node", "/n/node", "--worker-python", "/w/py")
    )
    out = capsys.readouterr().out
    assert code == 0
    printed = json.loads(out)
    assert out == jcs(printed).decode() + "\n"
    assert printed["generation"] == 1
    assert printed["played"] == [1]
    assert printed["resumed_from"] is None
    assert printed["policy_id"].startswith("policy:")
    assert set(printed["checkpoints"]) == {"battle", "preview"}
    (kwargs,) = built
    assert kwargs["node"] == "/n/node"
    assert kwargs["worker_python"] == "/w/py"
    assert kwargs["run_dir"] == (tmp_path / "r").resolve()
    assert kwargs["config_path"] == (tmp_path / "r").resolve() / "run-config.json"
    assert kwargs["engine_data"] == DATA.resolve()
    assert kwargs["encoder_version"].startswith("enc5:")
    assert kwargs["play_script"] == "packages/showdown-bridge/scripts/play-generation.ts"
    assert (kwargs["policy_workers"], kwargs["game_processes"]) == (1, 1)


@pytest.mark.parametrize("short", [["--gen", "5"], ["--run-d", "x"], ["--conf=x"]])
def test_a_shortened_option_is_a_usage_error(
    short: list[str], config_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    whole = ["--config", str(config_file), "--run-dir", str(tmp_path / "run")]
    whole += ["--engine-data", str(DATA), "--generations", "1"]
    with pytest.raises(SystemExit) as refused:
        main(["run", *whole, *short])
    assert refused.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_worker_and_process_counts_are_flags_of_the_player_not_of_the_config(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = fake_node(monkeypatch)
    before = config_file.read_text()
    assert (
        main(run(config_file, tmp_path / "r", 1, "--policy-workers", "3", "--game-processes", "4"))
        == 0
    )
    assert (built[0]["policy_workers"], built[0]["game_processes"]) == (3, 4)
    assert config_file.read_text() == before
    # the run's own copy of the config, which is hashed, is the same bytes for any count
    other = fake_node(monkeypatch)
    assert main(run(config_file, tmp_path / "s", 1)) == 0
    assert (tmp_path / "r" / "run-config.json").read_bytes() == (
        tmp_path / "s" / "run-config.json"
    ).read_bytes()
    assert other[0]["policy_workers"] == 1


def test_the_node_heap_cap_is_a_flag_of_the_player_only(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = fake_node(monkeypatch)
    assert main(run(config_file, tmp_path / "r", 1, "--node-heap-mb", "640")) == 0
    assert built[0]["node_heap_mb"] == 640
    other = fake_node(monkeypatch)
    assert main(run(config_file, tmp_path / "s", 1)) == 0
    assert other[0]["node_heap_mb"] is None


def test_start_cap_and_memory_guard_are_flags_of_the_player_only(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = fake_node(monkeypatch)
    assert main(run(config_file, tmp_path / "r", 1)) == 0
    assert (built[0]["max_concurrent_starts"], built[0]["memory_guard"]) == (None, True)
    other = fake_node(monkeypatch)
    extra = ("--max-concurrent-starts", "4", "--no-memory-guard")
    assert main(run(config_file, tmp_path / "s", 1, *extra)) == 0
    assert (other[0]["max_concurrent_starts"], other[0]["memory_guard"]) == (4, False)


def test_the_generation_time_limit_is_a_flag_of_the_player_only(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = fake_node(monkeypatch)
    assert main(run(config_file, tmp_path / "r", 1)) == 0
    assert built[0]["generation_timeout_s"] == 180 * 60.0
    other = fake_node(monkeypatch)
    assert main(run(config_file, tmp_path / "s", 1, "--generation-timeout-minutes", "5")) == 0
    assert other[0]["generation_timeout_s"] == 300.0
    assert (tmp_path / "r" / "run-config.json").read_bytes() == (
        tmp_path / "s" / "run-config.json"
    ).read_bytes()


def test_the_load_workers_are_a_flag_of_the_loop_only(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_node(monkeypatch)
    seen: list[tuple[int, int | None]] = []
    real = Loop

    class Spy(real):  # type: ignore[valid-type, misc]
        def run(self, generations: int) -> Any:
            seen.append((self.load_processes, self.load_memory_mb))
            return super().run(generations)

    monkeypatch.setattr("areneon_ml.loop.__main__.Loop", Spy)
    assert (
        main(
            run(config_file, tmp_path / "r", 1, "--load-processes", "3", "--load-memory-mb", "900")
        )
        == 0
    )
    assert main(run(config_file, tmp_path / "s", 1)) == 0
    assert seen == [(3, 900), (1, None)]
    assert (tmp_path / "r" / "run-config.json").read_bytes() == (
        tmp_path / "s" / "run-config.json"
    ).read_bytes()


def test_load_processes_auto_is_opt_in_and_is_not_resolved_at_start(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_node(monkeypatch)
    seen: list[tuple[int, bool]] = []
    real = Loop

    class Spy(real):  # type: ignore[valid-type, misc]
        def run(self, generations: int) -> Any:
            seen.append((self.load_processes, self.load_auto))
            return super().run(generations)

    monkeypatch.setattr("areneon_ml.loop.__main__.Loop", Spy)
    assert main(run(config_file, tmp_path / "r", 1, "--load-processes", "auto")) == 0
    assert main(run(config_file, tmp_path / "s", 1)) == 0
    assert seen == [(1, True), (1, False)]


@pytest.mark.parametrize(
    "flag",
    [
        "--policy-workers",
        "--game-processes",
        "--node-heap-mb",
        "--generation-timeout-minutes",
        "--load-processes",
        "--load-memory-mb",
    ],
)
@pytest.mark.parametrize("value", ["0", "-2"])
def test_a_count_below_one_is_a_usage_error(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch, flag: str, value: str
) -> None:
    built = fake_node(monkeypatch)
    with pytest.raises(SystemExit) as stop:
        main(run(config_file, tmp_path / "r", 1, flag, value))
    assert stop.value.code == 2
    assert built == []


def test_a_placeholder_run_key_is_refused_before_anything_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = fake_node(monkeypatch)
    raw = tiny_config().raw
    placeholder = {**raw, "seeds": {**raw["seeds"], "run_key": "CHANGE-ME-PER-RUN"}}
    config = tmp_path / "placeholder.json"
    config.write_text(json.dumps(placeholder))
    assert main(run(config, tmp_path / "r", 1)) != 0
    assert "CHANGE-ME" in capsys.readouterr().err
    assert built == []


def test_a_config_naming_a_team_dataset_starts_the_script_that_can_read_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = fake_node(monkeypatch)
    named = {**tiny_config().raw, "team_dataset": {"path": "d", "dataset_hash": "a" * 64}}
    config = tmp_path / "named.json"
    config.write_text(json.dumps(named))
    main(
        run(config, tmp_path / "r", 1)
    )  # the fake player's records are the tiny config's: the run itself is not the point
    assert built[0]["play_script"] == "packages/team-dataset/scripts/play-generation.ts"


def test_a_second_call_resumes_and_says_so(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    fake_node(monkeypatch)
    assert main(run(config_file, tmp_path / "r", 1)) == 0
    first = json.loads(capsys.readouterr().out)
    assert main(run(config_file, tmp_path / "r", 1)) == 0
    again = json.loads(capsys.readouterr().out)
    assert (again["resumed_from"], again["played"]) == (1, [])
    assert again["learner_state_hash"] == first["learner_state_hash"]


def test_a_refused_config_or_directory_exits_3(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    fake_node(monkeypatch)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**tiny_config().raw, "notes": "x"}))
    assert main(run(bad, tmp_path / "r", 1)) == EXIT_REFUSED
    assert "training-run-config" in capsys.readouterr().err
    assert main(run(config_file, tmp_path / "r", 1)) == 0
    other = tmp_path / "other.json"
    raw = tiny_config().raw
    raw["ppo"]["epochs"] = 3
    other.write_text(json.dumps(raw))
    capsys.readouterr()
    assert main(run(other, tmp_path / "r", 1)) == EXIT_REFUSED
    assert "another TrainingRunConfig" in capsys.readouterr().err


@pytest.mark.parametrize("error", [OSError, LearnerError, LoopError])
def test_a_fault_of_the_run_that_may_pass_exits_5(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str], error: type[Exception],
) -> None:  # fmt: skip
    class Broken(FakePlayer):
        def play(self, request: Any) -> None:
            raise error("the disk does not answer")

    fake_node(monkeypatch, Broken())
    assert main(run(config_file, tmp_path / "r", 1)) == EXIT_FAULT
    assert "the disk does not answer" in capsys.readouterr().err
    assert main(run(tmp_path / "missing.json", tmp_path / "r", 1)) == EXIT_FAULT


def test_a_simulator_failure_exits_4(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    class Broken(FakePlayer):
        def play(self, request: Any) -> None:
            raise PlayError("play-generation.ts failed (exit 1): boom")

    fake_node(monkeypatch, Broken())
    assert main(run(config_file, tmp_path / "r", 1)) == EXIT_PLAY
    assert "boom" in capsys.readouterr().err


def test_provenance_exports_the_records_and_prints_the_registry_hash(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    fake_node(monkeypatch)
    assert main(run(config_file, tmp_path / "r", 2)) == 0
    capsys.readouterr()
    assert (
        main(["provenance", "--run-dir", str(tmp_path / "r"), "--out", str(tmp_path / "out")]) == 0
    )
    assert len(json.loads(capsys.readouterr().out)["sources_hash"]) == 64
    assert len(list((tmp_path / "out" / "records").iterdir())) == 6
    assert (
        main(["provenance", "--run-dir", str(tmp_path / "none"), "--out", str(tmp_path / "o2")])
        == EXIT_REFUSED
    )


def test_a_population_config_runs_the_population_loop_and_prints_every_member(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = population_config()
    path = tmp_path / "pop.json"
    path.write_text(json.dumps(config.raw))
    built = fake_node(monkeypatch, FakePopulationPlayer(config))  # type: ignore[arg-type]
    assert main(run(path, tmp_path / "r", 1)) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["generation"] == 1
    assert printed["played"] == [1]
    assert sorted(printed["members"]) == ["m0", "m1"]
    assert printed["members"]["m1"]["policy_id"].startswith("policy:")
    assert built[0]["play_script"] == "packages/showdown-bridge/scripts/play-generation.ts"


def test_a_population_run_takes_worker_and_process_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = population_config()
    path = tmp_path / "pop.json"
    path.write_text(json.dumps(config.raw))
    built = fake_node(monkeypatch, FakePopulationPlayer(config))  # type: ignore[arg-type]
    args = run(path, tmp_path / "r", 1, "--game-processes", "2", "--policy-workers", "2")
    assert main(args) == 0
    assert built[0]["game_processes"] == 2
    assert built[0]["policy_workers"] == 2


def test_a_population_run_cannot_be_profiled_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = population_config()
    path = tmp_path / "pop.json"
    path.write_text(json.dumps(config.raw))
    fake_node(monkeypatch, FakePopulationPlayer(config))  # type: ignore[arg-type]
    assert main(run(path, tmp_path / "r", 1, "--profile")) == EXIT_REFUSED
    assert "--profile does not apply to a population run" in capsys.readouterr().err


def test_a_population_run_cannot_load_early_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = population_config()
    path = tmp_path / "pop.json"
    path.write_text(json.dumps(config.raw))
    fake_node(monkeypatch, FakePopulationPlayer(config))  # type: ignore[arg-type]
    assert main(run(path, tmp_path / "r", 1, "--early-load-workers", "2")) == EXIT_REFUSED
    said = capsys.readouterr().err
    assert "--early-load-workers" in said


def test_a_population_run_cannot_keep_records_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = population_config()
    path = tmp_path / "pop.json"
    path.write_text(json.dumps(config.raw))
    fake_node(monkeypatch, FakePopulationPlayer(config))  # type: ignore[arg-type]
    assert main(run(path, tmp_path / "r", 1, "--keep-records")) == EXIT_REFUSED
    assert "--keep-records does not apply to a population run" in capsys.readouterr().err


def test_a_population_run_cannot_use_the_batch_seam_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = population_config()
    path = tmp_path / "pop.json"
    path.write_text(json.dumps(config.raw))
    fake_node(monkeypatch, FakePopulationPlayer(config))  # type: ignore[arg-type]
    assert main(run(path, tmp_path / "r", 1, "--batch-seam")) == EXIT_REFUSED
    assert "--batch-seam does not apply to a population run" in capsys.readouterr().err


def test_the_cuda_graphs_flag_is_refused_off_a_cuda_learner(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    fake_node(monkeypatch)
    code = main(run(config_file, tmp_path / "r", 1, "--learner-cuda-graphs"))
    assert code == EXIT_REFUSED
    assert "--learner-cuda-graphs needs learner.device cuda" in capsys.readouterr().err


def test_a_population_run_refuses_the_cuda_graphs_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = population_config()
    path = tmp_path / "pop.json"
    path.write_text(json.dumps(config.raw))
    fake_node(monkeypatch, FakePopulationPlayer(config))  # type: ignore[arg-type]
    assert main(run(path, tmp_path / "r", 1, "--learner-cuda-graphs")) == EXIT_REFUSED
    assert "--learner-cuda-graphs does not apply to a population run" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "1048577"])
def test_the_learner_micro_batch_is_bounded_at_parse_time(value: str) -> None:
    with pytest.raises(SystemExit) as loop_exit:
        main(
            [
                "run",
                "--config",
                "c",
                "--run-dir",
                "r",
                "--engine-data",
                "e",
                "--generations",
                "1",
                "--learner-micro-batch",
                value,
            ]
        )
    assert loop_exit.value.code == 2
    with pytest.raises(SystemExit) as learner_exit:
        learner_main(
            [
                "bench",
                "--config",
                "c",
                "--engine-data",
                "e",
                "--stream-dir",
                "s",
                "--learner-micro-batch",
                value,
            ]
        )
    assert learner_exit.value.code == 2


def backend_config(tmp_path: Path) -> tuple[Path, Path]:
    """A run config that declares a native backend, and the root ledger it names."""
    samples = ROOT / "fixtures/contracts/v1"
    ledger = json.loads(
        (samples / "backend-admission/valid/battle-step-provisional.json").read_text()
    )
    # the contract sample names the frozen sample engine; the run checks the live pin
    engine_data = json.loads((engine_data_path(ACTIVE_FORMAT)).read_text())
    ledger["showdown_commit"] = engine_data["showdown_commit"]
    raw = tiny_config().raw
    raw["generation"]["backends"] = [
        {
            "kind": "battle-native",
            "backend_format": ledger["backend"]["backend_format"],
            "backend_commit": ledger["backend"]["backend_commit"],
            "admission_hash": admission_hash(ledger),
            "tier": "provisional",
            "routing_format": 2,
        }
    ]
    raw["experiment_arm"] = True
    config = tmp_path / "backend.json"
    config.write_text(json.dumps(raw))
    path = tmp_path / "ledger.jsonl"
    path.write_text(backend_admission_lines(ledger))
    return config, path


UNAUDITED = "--unaudited-experiment"


def test_a_run_with_a_native_backend_needs_its_ledger_and_checks_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    assert main(run(config, tmp_path / "r", 1)) != 0
    assert "--backend-ledger" in capsys.readouterr().err
    assert built == []
    ledger.write_text(ledger.read_text() + "\n")  # a blank line is not an admission line
    assert main(run(config, tmp_path / "r", 1, "--backend-ledger", str(ledger), UNAUDITED)) != 0
    assert "backend ledger" in capsys.readouterr().err
    assert built == []


def test_a_native_backend_run_refuses_more_than_one_game_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    args = run(config, tmp_path / "r", 1, "--backend-ledger", str(ledger), "--game-processes", "2")
    assert main(args) != 0
    assert "--game-processes" in capsys.readouterr().err
    assert built == []


def test_early_loading_is_for_natively_played_games_and_off_by_default(
    tmp_path: Path,
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    built = fake_node(monkeypatch)
    assert main(run(config_file, tmp_path / "r", 1, "--early-load-workers", "4")) == EXIT_REFUSED
    assert "--early-load-workers: the run config declares no native" in capsys.readouterr().err
    assert built == []
    seen: list[tuple[int, int]] = []

    def spy(self: Loop, generations: int) -> Any:
        seen.append((self.early_load_workers, self.early_load_mb))
        raise LoopError("seen")

    monkeypatch.setattr(Loop, "run", spy)
    config, ledger = backend_config(tmp_path)
    native = ("--backend-ledger", str(ledger), UNAUDITED)
    main(run(config, tmp_path / "s", 1, *native))
    main(run(config, tmp_path / "t", 1, *native, "--early-load-workers", "4"))
    file = str(ROOT / "config/learner/colab-l4-shared-v1.json")
    main(run(config, tmp_path / "u", 1, *native, "--learner-profile", file))
    assert seen == [(0, 4096), (4, 4096), (4, 4096)]
    assert (built[1]["early_load_workers"], built[1]["early_load_mb"]) == (4, 4096)


def test_a_run_with_its_ledger_starts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    # the fake player writes records of the tiny config, so the run ends there;
    # the check passed once the player was built
    main(run(config, tmp_path / "r", 1, "--backend-ledger", str(ledger), UNAUDITED))
    assert len(built) == 1


def test_a_native_run_without_a_tensor_audit_is_refused_unless_it_is_an_experiment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    with_ledger = ("--backend-ledger", str(ledger))
    assert main(run(config, tmp_path / "r", 1, *with_ledger)) != 0
    assert "needs --native-wave" in capsys.readouterr().err
    assert main(run(config, tmp_path / "r", 1, *with_ledger, "--native-wave", UNAUDITED)) != 0
    assert "without --native-wave" in capsys.readouterr().err
    assert built == []
    assert main(run(config, tmp_path / "r", 0, *with_ledger)) == 0  # it plays nothing


def test_the_experiment_flag_is_refused_for_a_run_that_plays_on_showdown(
    tmp_path: Path, config_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(run(config_file, tmp_path / "r", 1, UNAUDITED)) != 0
    assert "is for a run with a native battle backend" in capsys.readouterr().err


def test_a_ledger_for_a_run_without_a_backend_is_refused(
    tmp_path: Path,
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    built = fake_node(monkeypatch)
    _, ledger = backend_config(tmp_path)
    assert main(run(config_file, tmp_path / "r", 1, "--backend-ledger", str(ledger))) != 0
    assert "declares no native" in capsys.readouterr().err
    assert built == []


def test_an_engine_data_file_without_a_pin_is_refused_not_a_key_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    table = json.loads(DATA.read_text())
    table.pop("showdown_commit")
    bad = tmp_path / "engine-data.json"
    bad.write_text(json.dumps(table))
    args = run(config, tmp_path / "r", 1, "--backend-ledger", str(ledger), UNAUDITED)
    args[args.index("--engine-data") + 1] = str(bad)
    assert main(args) != 0
    assert "showdown_commit" in capsys.readouterr().err
    assert built == []


def test_a_native_wave_needs_the_backend_and_a_routed_count_in_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    with_ledger = ("--backend-ledger", str(ledger))
    assert main(run(config, tmp_path / "r", 1, "--native-wave")) != 0
    assert "--native-wave" in capsys.readouterr().err
    assert main(run(config, tmp_path / "r", 1, "--switch-play-host")) != 0
    assert "--switch-play-host" in capsys.readouterr().err
    assert main(run(config, tmp_path / "r", 1, *with_ledger, "--native-routed", "2")) != 0
    assert "--native-routed" in capsys.readouterr().err
    for bad in ("9", "-1"):
        wave = ("--native-wave", "--native-routed", bad)
        assert main(run(config, tmp_path / "r", 1, *with_ledger, *wave)) != 0
        assert "--native-routed" in capsys.readouterr().err
    assert built == []


def test_parallel_checks_are_asked_for_and_only_with_the_native_wave(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    with_ledger = ("--backend-ledger", str(ledger))
    assert main(run(config, tmp_path / "r", 1, *with_ledger, "--parallel-checks")) != 0
    assert "--parallel-checks is for a --native-wave run" in capsys.readouterr().err
    assert built == []
    made: list[NativeRun] = []
    real = NativeRun

    def record(*args: Any, **named: Any) -> NativeRun:
        made.append(real(*args, **named))
        return made[-1]

    monkeypatch.setattr(module, "NativeRun", record)
    main(run(config, tmp_path / "r1", 1, *with_ledger, "--native-wave"))
    main(run(config, tmp_path / "r2", 1, *with_ledger, "--native-wave", "--parallel-checks"))
    assert [native.parallel_checks for native in made] == [False, True]


def test_a_look_at_every_graph_is_asked_for_and_only_with_the_native_wave(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    asked = ("--backend-ledger", str(ledger), "--rescore-every-graph")
    assert main(run(config, tmp_path / "r", 1, *asked)) != 0
    assert "--rescore-every-graph is for a --native-wave run" in capsys.readouterr().err
    assert built == []
    made: list[NativeRun] = []
    real = NativeRun

    def record(*args: Any, **named: Any) -> NativeRun:
        made.append(real(*args, **named))
        return made[-1]

    monkeypatch.setattr(module, "NativeRun", record)
    main(run(config, tmp_path / "r1", 1, *asked[:2], "--native-wave"))
    main(run(config, tmp_path / "r2", 1, *asked, "--native-wave"))
    assert [native.rescore_every_graph for native in made] == [False, True]


def test_the_parts_of_the_checks_are_asked_for_and_only_with_the_native_wave(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    with_ledger = ("--backend-ledger", str(ledger))
    for number, (flags, said) in enumerate(
        [
            (("--check-processes", "2"), "--check-processes is for a --native-wave run"),
            (("--native-wave", "--check-processes", "0"), "a whole number from 1 to 8"),
            (("--native-wave", "--check-processes", "9"), "a whole number from 1 to 8"),
            (("--native-wave", "--rows-check-threads", "4"), "needs --parallel-checks"),
            (("--writer-threads",), "--writer-threads is for a --native-wave run"),
            (("--native-wave", "--keep-writer-threads"), "needs --writer-threads"),
            (
                (
                    "--native-wave",
                    "--writer-threads",
                    "--keep-writer-threads",
                    "--per-generation-process",
                ),
                "a run that keeps one play session",
            ),
            (("--early-checks",), "--early-checks is for a --native-wave run"),
            (("--native-wave", "--early-checks"), "--early-checks needs --parallel-checks"),
            *(
                (
                    ("--native-wave", "--parallel-checks", "--rows-check-threads", number),
                    "--rows-check-threads is a whole number from 1 to 8",
                )
                for number in ("0", "9")
            ),
        ]
    ):
        assert main(run(config, tmp_path / f"no{number}", 1, *with_ledger, *flags)) != 0
        assert said in capsys.readouterr().err
    assert built == []
    made: list[NativeRun] = []
    real = NativeRun

    def record(*args: Any, **named: Any) -> NativeRun:
        made.append(real(*args, **named))
        return made[-1]

    monkeypatch.setattr(module, "NativeRun", record)
    main(run(config, tmp_path / "r1", 1, *with_ledger, "--native-wave"))
    main(run(config, tmp_path / "r2", 1, *with_ledger, "--native-wave", "--check-processes", "3"))
    own = ("--native-wave", "--parallel-checks", "--rows-check-threads", "4")
    main(run(config, tmp_path / "r3", 1, *with_ledger, *own, "--writer-threads", "--early-checks"))
    main(
        run(
            config,
            tmp_path / "r4",
            1,
            *with_ledger,
            *own,
            "--writer-threads",
            "--keep-writer-threads",
        )
    )
    assert [native.keep_writer_threads for native in made] == [False, False, False, True]
    assert [native.check_processes for native in made] == [1, 3, 1, 1]
    assert [native.rows_check_threads for native in made] == [None, None, 4, 4]
    assert [native.writer_threads for native in made] == [False, False, True, True]
    assert [native.early_checks for native in made] == [False, False, True, False]


def test_the_writers_have_no_threads_for_a_pair_that_reads_opponent_sheets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "_native_profile", lambda args, config, sizes: None)
    monkeypatch.setattr(module, "_check_native_wave", lambda args, raw, profile: None)
    config, _ = backend_config(tmp_path)
    raw = json.loads(config.read_text())
    raw["model"]["encoder"]["options"] = {"opponent_sheet": {}}
    for asked in (False, True):
        args = argparse.Namespace(writer_threads=asked)
        read = cast("Any", SimpleNamespace(raw=raw))
        if asked:
            with pytest.raises(ConfigRefusedError, match="reads opponent sheets"):
                module._native_settings(args, read)
        else:
            assert module._native_settings(args, read) is None


def test_training_beside_the_checks_is_asked_for_and_only_with_loading_beside_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    more = ("--backend-ledger", str(ledger), "--native-wave", "--early-load-workers", "2")
    assert main(run(config, tmp_path / "no", 1, *more, "--train-beside-checks")) != 0
    assert "--train-beside-checks needs --load-beside-checks" in capsys.readouterr().err
    assert built == []
    asked: list[bool] = []

    def stop(loop: Loop, *_: Any, **__: Any) -> None:
        asked.append(loop.train_beside_checks)
        raise LoopError("only the option is wanted")

    monkeypatch.setattr(Loop, "run", stop)
    for number, last in enumerate([(), ("--train-beside-checks",)]):
        words = run(config, tmp_path / f"r{number}", 1, *more, "--load-beside-checks", *last)
        assert main(words) != 0
    assert asked == [False, True]


def test_training_before_the_stream_is_asked_for_and_only_with_training_beside_the_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    wave = ("--backend-ledger", str(ledger), "--native-wave", "--early-load-workers", "2")
    more = (*wave, "--load-beside-checks", "--train-before-stream")
    assert main(run(config, tmp_path / "no", 1, *more)) != 0
    assert "--train-before-stream needs --train-beside-checks" in capsys.readouterr().err
    late = (*wave, "--load-beside-checks", "--train-beside-checks", "--hand-over-early")
    assert main(run(config, tmp_path / "no", 1, *late)) != 0
    assert "--hand-over-early needs --train-before-stream" in capsys.readouterr().err
    asked: list[tuple[bool, bool]] = []

    def stop(loop: Loop, *_: Any, **__: Any) -> None:
        asked.append((loop.train_before_stream, loop.hand_over_early))
        raise LoopError("only the option is wanted")

    monkeypatch.setattr(Loop, "run", stop)
    assert main(run(config, tmp_path / "yes", 1, *more, "--train-beside-checks")) != 0
    assert main(run(config, tmp_path / "too", 1, *late, "--train-before-stream")) != 0
    assert asked == [(True, False), (True, True)]


def test_hashing_beside_the_training_is_off_unless_it_is_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    asked: list[bool] = []

    def stop(loop: Loop, *_: Any, **__: Any) -> None:
        asked.append(loop.hash_beside_training)
        raise LoopError("only the option is wanted")

    monkeypatch.setattr(Loop, "run", stop)
    wave = ("--backend-ledger", str(ledger), "--native-wave")
    for name, more in (("no", ()), ("yes", ("--hash-beside-training",))):
        assert main(run(config, tmp_path / name, 1, *wave, *more)) != 0
    assert asked == [False, True]


def test_keeping_the_loaders_is_asked_for_and_only_with_early_load_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    wave = ("--backend-ledger", str(ledger), "--native-wave")
    assert main(run(config, tmp_path / "no", 1, *wave, "--keep-loaders")) != 0
    assert "--keep-loaders needs --early-load-workers" in capsys.readouterr().err
    assert built == []
    asked: list[bool] = []

    def stop(loop: Loop, *_: Any, **__: Any) -> None:
        asked.append(loop.keep_loaders)
        raise LoopError("only the option is wanted")

    monkeypatch.setattr(Loop, "run", stop)
    early = ("--early-load-workers", "2")
    for number, more in enumerate([(), ("--keep-loaders",)]):
        assert main(run(config, tmp_path / f"r{number}", 1, *wave, *early, *more)) != 0
    assert asked == [False, True]


def test_sharing_memory_with_the_loaders_is_asked_for_and_only_with_early_load_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    wave = ("--backend-ledger", str(ledger), "--native-wave")
    assert main(run(config, tmp_path / "no", 1, *wave, "--share-loader-memory")) != 0
    assert "--share-loader-memory needs --early-load-workers" in capsys.readouterr().err
    assert built == []
    asked: list[bool] = []

    def stop(loop: Loop, *_: Any, **__: Any) -> None:
        asked.append(loop.share_loader_memory)
        raise LoopError("only the option is wanted")

    monkeypatch.setattr(Loop, "run", stop)
    early = ("--early-load-workers", "2")
    for number, more in enumerate([(), ("--share-loader-memory",)]):
        assert main(run(config, tmp_path / f"r{number}", 1, *wave, *early, *more)) != 0
    assert asked == [False, True]


def test_loading_beside_the_checks_is_asked_for_and_only_with_early_load_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    wave = ("--backend-ledger", str(ledger), "--native-wave")
    assert main(run(config, tmp_path / "no", 1, *wave, "--load-beside-checks")) != 0
    assert "--load-beside-checks needs --early-load-workers" in capsys.readouterr().err
    assert built == []
    asked: list[bool] = []

    def stop(loop: Loop, *_: Any, **__: Any) -> None:
        asked.append(loop.load_beside_checks)
        raise LoopError("only the option is wanted")

    monkeypatch.setattr(Loop, "run", stop)
    early = ("--early-load-workers", "2")
    for number, more in enumerate([(), ("--load-beside-checks",)]):
        assert main(run(config, tmp_path / f"r{number}", 1, *wave, *early, *more)) != 0
    assert asked == [False, True]


@pytest.mark.parametrize("flag", ["--early-start-check", "--next-round-early"])
def test_what_a_service_does_early_is_for_one_that_lives_for_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], flag: str
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    wave = ("--backend-ledger", str(ledger), "--native-wave", flag)
    workers = ("--native-workers", "2")
    for number, more in enumerate(
        [(), (*workers, "--per-generation-process"), (*workers, "--native-units", "2")]
    ):
        assert main(run(config, tmp_path / f"no{number}", 1, *wave, *more)) != 0
        assert f"{flag} is for a run with one play unit" in capsys.readouterr().err
    assert built == []


def test_the_next_round_early_is_asked_of_the_loop_and_of_the_player(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    monkeypatch.setenv("ARENEON_WAVE_SERVICE_COMMAND", ON_CPU)
    asked: list[bool] = []

    def stop(loop: Loop, *_: Any, **__: Any) -> None:
        asked.append(loop.next_round_early)
        raise LoopError("only the option is wanted")

    monkeypatch.setattr(Loop, "run", stop)
    wave = ("--backend-ledger", str(ledger), "--native-wave", "--native-workers", "2")
    for number, more in enumerate([(), ("--next-round-early",)]):
        assert main(run(config, tmp_path / f"r{number}", 1, *wave, *more)) != 0
    assert asked == [False, True]
    assert [kwargs["next_round_early"] for kwargs in built] == [False, True]


def test_a_native_wave_run_refused_by_the_predicate_never_builds_a_player(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    monkeypatch.setattr(module, "native_wave_refusals", lambda raw: ["a rule of the predicate"])
    args = run(config, tmp_path / "r", 1, "--backend-ledger", str(ledger), "--native-wave")
    assert main(args) != 0
    assert "a rule of the predicate" in capsys.readouterr().err
    assert built == []


def test_a_native_wave_run_starts_with_its_choice_of_routed_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    wave = ("--backend-ledger", str(ledger), "--native-wave", "--native-routed", "2")
    made: list[Any] = []
    real = NativeRun

    def record(*args: Any, **named: Any) -> Any:
        made.append(args)
        return real(*args, **named)

    monkeypatch.setattr(module, "NativeRun", record)
    main(run(config, tmp_path / "r", 1, *wave))
    assert len(built) == 1
    assert [(a[3], a[4]) for a in made] == [(True, 2)]
    main(run(config, tmp_path / "r2", 1, "--backend-ledger", str(ledger), "--native-wave"))
    assert [(a[3], a[4], a[5]) for a in made][1:] == [(True, None, False)]
    main(run(config, tmp_path / "r3", 1, *wave, "--switch-play-host"))
    assert made[-1][5] is True


SERVICE = json.dumps(["p", "-m", "areneon_ml.native_play.service", "--worker-bin", str(DATA)])
ON_CPU = json.dumps([*json.loads(SERVICE), "--device", "cpu"])


def test_the_service_flags_reach_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    made: list[NativeRun] = []

    def record(*args: Any, **named: Any) -> NativeRun:
        made.append(NativeRun(*args, **named))
        return made[-1]

    monkeypatch.setattr(module, "NativeRun", record)
    monkeypatch.setenv("ARENEON_WAVE_SERVICE_COMMAND", ON_CPU)
    flags = ("--backend-ledger", str(ledger), "--native-wave", "--native-workers", "3")
    main(run(config, tmp_path / "r", 1, *flags, "--native-threads", "2", "--native-units", "2"))
    main(run(config, tmp_path / "s", 1, *flags, "--per-generation-process"))
    assert [native.units for native in made] == [2, 1]
    assert [(native.workers, native.threads, native.per_generation) for native in made] == [
        (3, 2, False),
        (3, None, True),
    ]
    assert {native.programs for native in made} == {ProgramFiles(DATA, ROOT)}
    assert len(built) == 2


@pytest.mark.parametrize(
    ("flags", "units", "parallel"),
    [
        ((), 1, False),
        (("--native-units", "2"), 2, False),
        (("--parallel-checks",), 1, True),
    ],
)
def test_the_units_and_the_parallel_checks_are_not_taken_for_each_other(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
    units: int,
    parallel: bool,
) -> None:
    fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    made: list[NativeRun] = []

    def record(*args: Any, **named: Any) -> NativeRun:
        made.append(NativeRun(*args, **named))
        return made[-1]

    monkeypatch.setattr(module, "NativeRun", record)
    monkeypatch.setenv("ARENEON_WAVE_SERVICE_COMMAND", ON_CPU)
    service = ("--backend-ledger", str(ledger), "--native-wave", "--native-workers", "3")
    main(run(config, tmp_path / "r", 1, *service, *flags))
    # Identity, because True == 1 and False == 0 would hide a swap.
    assert [(type(native.units), native.units) for native in made] == [(int, units)]
    assert [native.parallel_checks is parallel for native in made] == [True]


@pytest.mark.parametrize(
    "refused",
    [
        (("--native-workers", "3"), ON_CPU, "--native-workers is for a --native-wave run"),
        (("--native-threads", "3"), ON_CPU, "--native-threads is for a --native-wave run"),
        (("--native-wave", "--native-workers", "0"), ON_CPU, "from 1 to 999"),
        (("--native-wave", "--native-threads", "1025"), ON_CPU, "from 1 to 1024"),
        (("--native-units", "0"), ON_CPU, "--native-units is a whole number from 1 to 16"),
        (("--native-units", "17"), ON_CPU, "--native-units is a whole number from 1 to 16"),
        (("--native-wave", "--native-units", "2"), ON_CPU, "--native-units is for a run on"),
        (
            ("--native-wave", "--native-workers=3", "--native-units=2", "--per-generation-process"),
            ON_CPU,
            "--native-units is for a run on",
        ),
        (
            ("--native-wave", "--native-workers=3", "--native-units=2", "--parallel-checks"),
            ON_CPU,
            "--parallel-checks is for a run with one play unit",
        ),
        (
            ("--native-wave", "--native-workers=3", "--native-units=2", "--check-processes=2"),
            ON_CPU,
            "--check-processes is for a run with one play unit",
        ),
        (
            ("--native-wave", "--native-workers=3", "--native-units=2", "--writer-threads"),
            ON_CPU,
            "--writer-threads is for a run with one play unit",
        ),
        *(
            (("--native-wave", *flag), ON_CPU, "are for a run on the inference service")
            for flag in (("--all-games-at-once",), ("--halves-go-on",), ("--calls-ahead", "2"))
        ),
        (("--native-wave", "--native-workers", "3"), "", "needs ARENEON_WAVE_SERVICE_COMMAND"),
    ],
)
def test_service_flags_that_cannot_work_are_refused_before_a_player_is_built(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    refused: tuple[tuple[str, ...], str, str],
) -> None:
    flags, service, rule = refused
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    monkeypatch.setenv("ARENEON_WAVE_SERVICE_COMMAND", service)
    assert main(run(config, tmp_path / "r", 1, "--backend-ledger", str(ledger), *flags)) != 0
    assert rule in capsys.readouterr().err
    assert built == []


def test_the_service_is_refused_for_a_run_whose_policy_workers_are_on_the_gpu() -> None:
    args = module._parser().parse_args(
        [
            *("run", "--config", "c", "--run-dir", "r", "--engine-data", "e"),
            *("--generations", "1", "--backend-ledger", "l", "--native-wave"),
            *("--native-workers", "3"),
        ]
    )
    raw = {"generation": {"inference": {"max_batch": 2, "device": "cuda"}}}
    with pytest.raises(LoopError, match=r"generation\.inference names a device"):
        module._check_native_wave(args, raw)


PROFILE = ROOT / "config/native-play/colab-l4-v1.json"


def test_a_start_on_an_older_damage_set_says_so_and_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_node(monkeypatch)
    monkeypatch.setattr(state_rows, "ACTIVE_FORMAT", tiny_config().format_id)
    for name, told in (("probe-damage/1", 1), ("probe-damage/4", 0)):

        def rows(raw: dict[str, Any], name: str = name) -> None:
            raw["model"]["encoder"]["options"] = {
                "candidate_features": {"feature_set": name, "feature_set_hash": "a" * 64}
            }

        config = tmp_path / f"{told}.json"
        config.write_text(json.dumps(edited_config(rows).raw))
        assert main(run(config, tmp_path / f"r{told}", 0)) == 0
        assert capsys.readouterr().err.count("WARNING: the damage rows of") == told


def test_a_profile_takes_the_place_of_the_typed_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    made: list[Any] = []

    overlaps: list[GamesOverlap] = []

    def record(*args: Any, **named: Any) -> NativeRun:
        made.append(args)
        overlaps.append(named["overlap"])
        return NativeRun(*args, **named)

    monkeypatch.setattr(module, "NativeRun", record)
    monkeypatch.setenv("ARENEON_WAVE_SERVICE_COMMAND", SERVICE)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setattr(module, "read_machine", lambda: Machine(48, None, None))
    flags = ("--backend-ledger", str(ledger), "--native-profile", str(PROFILE))
    main(run(config, tmp_path / "r", 1, *flags))
    assert (made[0][3], made[0][6:8]) == (True, (3, 2))
    assert made[0][10] == read_profile(PROFILE)
    # What this start is on goes into the run's record too, not only on the error output.
    start = made[0][12]
    assert start.machine.logical_cpus >= 1
    assert start.environment["OMP_NUM_THREADS"] == "2"
    assert set(start.service.files) == {"interpreter", "--worker-bin"}
    assert start.service.files["--worker-bin"] == layout.sha256_file(DATA)
    assert built[0]["policy_workers"] == 1
    # The machine of a test is not the profile's: said, and not refused.
    assert "WARNING: the native profile colab-l4-v1 was made for another machine" in (
        capsys.readouterr().err
    )
    main(run(config, tmp_path / "s", 1, *flags, "--native-workers", "3", "--switch-native-profile"))
    assert made[1][11] is True
    # What the run asks the service to do at the same time is in the record of its command.
    asked = ("--all-games-at-once", "--halves-go-on", "--calls-ahead", "2")
    main(run(config, tmp_path / "t", 1, *flags, *asked))
    more = ("--in-flight", "all", "--halves", "go-on", "--calls-ahead", "2")
    assert made[2][12].service.command == (*start.service.command, *more)
    assert overlaps == [GamesOverlap(), GamesOverlap(), GamesOverlap(True, True, 2)]


ANY_MACHINE = PROFILE.with_name("any-machine-v1.json")
LEARNER_L4 = PROFILE.parents[1] / "learner" / "colab-l4-shared-v1.json"


def started_on(
    monkeypatch: pytest.MonkeyPatch, processors: int, run_args: list[str]
) -> tuple[NativeRun, Any]:
    """The native settings and the play side of a start on a machine with these processors."""
    built = fake_node(monkeypatch)
    made: list[NativeRun] = []

    def record(*args: Any, **named: Any) -> NativeRun:
        made.append(NativeRun(*args, **named))
        return made[-1]

    monkeypatch.setattr(module, "NativeRun", record)
    monkeypatch.setenv("ARENEON_WAVE_SERVICE_COMMAND", SERVICE)
    monkeypatch.setattr(module, "read_machine", lambda: Machine(processors, None, None))
    monkeypatch.setattr(module, "allowed_processors", lambda: processors)
    monkeypatch.setattr(module, "allowed_memory_mb", lambda: None)
    main(run_args)
    return made[0], built[0]


def test_a_run_works_its_sizes_out_once_and_keeps_them_on_another_machine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config, ledger = backend_config(tmp_path)
    flags = ["--backend-ledger", str(ledger), "--native-profile", str(ANY_MACHINE)]
    flags += ["--check-processes", "auto", "--parallel-checks", "--rows-check-threads", "auto"]
    flags += ["--early-load-workers", "auto", "--learner-profile", str(LEARNER_L4)]
    args = run(config, tmp_path / "r", 1, *flags)

    native, play = started_on(monkeypatch, 12, args)
    assert native.profile is not None
    assert (native.workers, native.threads, native.profile.writers) == (3, 6, 6)
    assert (native.check_processes, native.rows_check_threads) == (3, 4)
    assert play["early_load_workers"] == 6  # not the 4 of the learner's file
    assert native.profile.sha256 == read_profile(ANY_MACHINE).sha256
    assert "sizes worked out for 12 processors" in capsys.readouterr().err
    written = (tmp_path / "r" / "native" / "sizes.json").read_bytes()

    native, _ = started_on(monkeypatch, 48, args)
    assert (native.workers, native.threads, native.check_processes) == (3, 6, 3)
    assert "keeps the sizes worked out for 12 processors" in capsys.readouterr().err
    assert (tmp_path / "r" / "native" / "sizes.json").read_bytes() == written

    native, play = started_on(monkeypatch, 48, [*args, "--work-out-sizes-again"])
    assert (native.workers, native.threads, native.check_processes) == (6, 24, 6)
    assert play["early_load_workers"] == 24


def test_two_rounds_at_once_get_the_sizes_of_half_the_processors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, ledger = backend_config(tmp_path)
    flags = ("--backend-ledger", str(ledger), "--native-profile", str(ANY_MACHINE))
    args = run(config, tmp_path / "r", 1, *flags, "--next-round-early")
    native, _ = started_on(monkeypatch, 24, args)
    assert native.profile is not None
    assert (native.workers, native.threads, native.profile.writers) == (3, 6, 6)


def test_a_typed_number_wins_over_a_size_left_to_the_machine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, ledger = backend_config(tmp_path)
    flags = ("--backend-ledger", str(ledger), "--native-profile", str(ANY_MACHINE))
    args = run(config, tmp_path / "r", 1, *flags, "--native-workers", "2", "--native-threads", "5")
    native, _ = started_on(monkeypatch, 48, args)
    assert native.profile is not None
    assert (native.workers, native.threads, native.profile.writers) == (2, 5, 12)
    assert native.sizes is not None
    assert native.sizes.sizes == {"writers": 12}


@pytest.mark.parametrize(
    ("flags", "rule"),
    [
        (("--native-profile", str(PROFILE), "--work-out-sizes-again"), "no size of this run is au"),
        (("--native-profile", str(ANY_MACHINE), "--native-units", "2"), "with one play unit"),
        (("--early-load-workers", "auto", "--native-profile", "/absent.json"), "cannot be read"),
    ],
)
def test_sizes_that_cannot_be_worked_out_are_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: tuple[str, ...],
    rule: str,
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    monkeypatch.setenv("ARENEON_WAVE_SERVICE_COMMAND", SERVICE)
    assert main(run(config, tmp_path / "r", 1, "--backend-ledger", str(ledger), *flags)) != 0
    assert rule in capsys.readouterr().err
    assert built == []


def test_a_damaged_record_of_the_sizes_stops_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    monkeypatch.setenv("ARENEON_WAVE_SERVICE_COMMAND", SERVICE)
    (tmp_path / "r" / "native").mkdir(parents=True)
    (tmp_path / "r" / "native" / "sizes.json").write_text("{")
    flags = ("--backend-ledger", str(ledger), "--native-profile", str(ANY_MACHINE))
    assert main(run(config, tmp_path / "r", 1, *flags)) != 0
    assert "native/sizes.json cannot be read" in capsys.readouterr().err
    assert built == []


@pytest.mark.parametrize(
    ("flags", "rule"),
    [
        (("--native-profile", str(PROFILE), "--native-workers", "2"), "colab-l4-v1 says 3"),
        (("--native-profile", str(PROFILE), "--native-threads", "4"), "colab-l4-v1 says 2"),
        (("--native-profile", str(PROFILE), "--policy-workers", "4"), "colab-l4-v1 says 1"),
        (("--native-profile", str(PROFILE), "--unmeasured-native-settings"), "without --native-pr"),
        (("--native-profile", "/absent.json"), "cannot be read"),
        (("--switch-native-profile",), "for a run on the inference service"),
    ],
)
def test_a_profile_and_what_contradicts_it_are_refused_together(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: tuple[str, ...],
    rule: str,
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    monkeypatch.setenv("ARENEON_WAVE_SERVICE_COMMAND", SERVICE)
    assert main(run(config, tmp_path / "r", 1, "--backend-ledger", str(ledger), *flags)) != 0
    assert rule in capsys.readouterr().err
    assert built == []


def test_a_run_on_a_gpu_does_not_play_natively_on_settings_typed_by_hand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def settings(config: Any, *flags: str) -> Any:
        base = ["run", "--config", "c", "--run-dir", "r", "--engine-data", "e"]
        args = module._parser().parse_args(
            [*base, "--generations", "1", "--backend-ledger", "l", *flags]
        )
        return module._native_settings(args, config)

    gpu = edited_config(lambda raw: raw["learner"].update(device="cuda"))
    typed = ("--native-wave", "--native-workers", "3")
    # The learner is on a GPU, or only the inference service is (it takes one unless told not to).
    for config, command in ((gpu, ON_CPU), (tiny_config(), SERVICE)):
        monkeypatch.setenv("ARENEON_WAVE_SERVICE_COMMAND", command)
        with pytest.raises(LoopError, match="--unmeasured-native-settings"):
            settings(config, *typed)
        assert settings(config, *typed, "--unmeasured-native-settings") is None
    monkeypatch.setenv("ARENEON_WAVE_HOST_COMMAND", json.dumps(["p", "--device=cpu"]))
    assert settings(tiny_config(), "--native-wave") is None
    monkeypatch.setenv("ARENEON_WAVE_HOST_COMMAND", json.dumps(["p"]))
    with pytest.raises(LoopError, match="--unmeasured-native-settings"):
        settings(tiny_config(), "--native-wave")
    assert settings(gpu, "--native-profile", str(PROFILE)) == read_profile(PROFILE)
    assert settings(gpu) is None  # a run that plays on Showdown needs none


def test_a_profile_is_held_against_what_was_typed_even_where_it_is_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    monkeypatch.setenv("ARENEON_WAVE_SERVICE_COMMAND", SERVICE)
    two = tmp_path / "two.json"
    two.write_text(json.dumps({**json.loads(PROFILE.read_text()), "policy_workers": 2}))
    flags = ("--backend-ledger", str(ledger), "--native-profile", str(two))
    assert main(run(config, tmp_path / "r", 1, *flags, "--policy-workers", "1")) != 0
    assert "--policy-workers 1: the native profile colab-l4-v1 says 2" in capsys.readouterr().err
    assert built == []
    main(run(config, tmp_path / "s", 1, *flags))
    assert built[0]["policy_workers"] == 2


def test_a_profile_refuses_what_its_measurement_never_saw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    flags = ("--backend-ledger", str(ledger), "--native-profile", str(PROFILE))
    seat = tmp_path / "seat.json"
    seat.write_text(json.dumps({"shadow_rate_ppm": 1_000_000, "shadow_seed": "1"}))
    for command, more, rule in (
        (json.loads(SERVICE), ["--per-generation-process"], "keeps one play session"),
        ([*json.loads(SERVICE), "--rows", "1"], [], "gives --rows"),
        ([*json.loads(SERVICE), "--slots", "512", "--slot", "64"], [], "gives --slot:"),
        ([*json.loads(SERVICE), "--damage-aware-config", str(seat)], [], "1000000 ppm"),
    ):
        monkeypatch.setenv("ARENEON_WAVE_SERVICE_COMMAND", json.dumps(command))
        assert main(run(config, tmp_path / "r", 1, *flags, *more)) != 0
        assert rule in capsys.readouterr().err
    assert built == []


def test_the_play_session_is_the_default_and_its_start_limit_is_a_flag(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = fake_node(monkeypatch)
    assert main(run(config_file, tmp_path / "a", 1)) == 0
    flags = ("--per-generation-process", "--session-start-minutes", "2")
    assert main(run(config_file, tmp_path / "b", 1, *flags)) == 0
    assert (built[0]["session"], built[0]["session_start_wait_s"]) == (True, None)
    assert (built[1]["session"], built[1]["session_start_wait_s"]) == (False, 120.0)


def stop_inside() -> None:
    with module._sigterm_as_exit():
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(1)


def test_sigterm_ends_the_run_as_an_exit_and_the_handler_is_given_back() -> None:
    before = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        with pytest.raises(SystemExit) as stopped:
            stop_inside()
        assert stopped.value.code == 128 + signal.SIGTERM
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    finally:
        signal.signal(signal.SIGTERM, before)


def test_a_sigterm_handler_of_the_callers_is_kept_and_so_are_other_threads() -> None:
    def mine(*_a: object) -> None:
        return None

    before = signal.signal(signal.SIGTERM, mine)
    try:
        with module._sigterm_as_exit():
            assert signal.getsignal(signal.SIGTERM) is mine
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        seen: list[object] = []

        def other() -> None:
            with module._sigterm_as_exit():
                seen.append(signal.getsignal(signal.SIGTERM))

        worker = threading.Thread(target=other)
        worker.start()
        worker.join()
        assert seen == [signal.SIG_DFL]
    finally:
        signal.signal(signal.SIGTERM, before)


@pytest.mark.parametrize(
    "case", [(ON_CPU, [False]), (SERVICE, [True, "python"])], ids=["cpu", "gpu"]
)
def test_the_installed_programs_are_checked_before_anything_plays(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    install: list[tuple[str, Any]],
    case: tuple[str, list[Any]],
) -> None:
    command, asked = case
    built = fake_node(monkeypatch)
    config, ledger = backend_config(tmp_path)
    commit = json.loads(config.read_text())["generation"]["backends"][0]["backend_commit"]
    monkeypatch.setenv("ARENEON_WAVE_SERVICE_COMMAND", command)
    flags = ["--backend-ledger", str(ledger), "--native-wave", "--native-workers", "3"]
    flags.append("--unmeasured-native-settings")
    main(run(config, tmp_path / "r", 1, *flags))
    assert install[0] == (commit, asked[0])
    assert [name for name, _ in install[1:]] == asked[1:]

    def refuse(*_: Any, **__: Any) -> None:
        raise NativeInstallError("the game worker was built for engine commit 00000000")

    monkeypatch.setattr(module, "check_worker_build", refuse)
    built.clear()
    assert main(run(config, tmp_path / "s", 1, *flags)) != 0
    assert "was built for engine commit" in capsys.readouterr().err
    assert built == []


def test_only_the_battle_engine_is_held_to_the_game_workers_build(
    monkeypatch: pytest.MonkeyPatch, install: list[tuple[str, Any]]
) -> None:
    monkeypatch.setenv("ARENEON_WAVE_SERVICE_COMMAND", ON_CPU)
    raw = tiny_config().raw
    raw["generation"]["backends"] = [
        {"kind": "battle-native", "backend_commit": "a" * 40},
        {"kind": "probe-native", "backend_commit": "b" * 40},
    ]
    given = argparse.Namespace(switch_native_profile=False, native_workers=3)
    module._check_service(given, raw, None)
    assert install == [("a" * 40, False)]


def test_several_units_on_gpus_are_held_to_a_gpu_each(
    monkeypatch: pytest.MonkeyPatch, install: list[tuple[str, Any]]
) -> None:
    monkeypatch.setenv("ARENEON_WAVE_SERVICE_COMMAND", ON_CPU.replace('"cpu"', '"cuda"'))
    asked: list[int] = []
    monkeypatch.setattr(module, "check_unit_gpus", lambda _command, units: asked.append(units))
    raw = tiny_config().raw
    raw["generation"]["backends"] = [{"kind": "battle-native", "backend_commit": "a" * 40}]
    for units in (1, 4):
        given = argparse.Namespace(
            switch_native_profile=False, native_workers=3, native_units=units
        )
        module._check_service(given, raw, None)
    assert asked == [4]
