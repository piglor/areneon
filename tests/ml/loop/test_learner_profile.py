"""The learner's settings file: what it may say, and that a run trains with exactly that."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop import __main__ as module
from areneon_ml.loop.driver import ConfigRefusedError
from areneon_ml.loop.learner_profile import LearnerProfileError, parse_profile, read_profile
from areneon_ml.loop.native_profile import Machine

ROOT = Path(__file__).resolve().parents[3]
FILES = sorted((ROOT / "config/learner").glob("*.json"))
PROFILE = ROOT / "config/learner/colab-l4-shared-v1.json"
L4 = Machine(12, "NVIDIA L4", 23034)


def settings(monkeypatch: pytest.MonkeyPatch, machine: Machine, *flags: str) -> tuple[Any, ...]:
    monkeypatch.setattr("areneon_ml.loop.learner_profile.read_machine", lambda: machine)
    base = ["run", "--config", "c", "--run-dir", "r", "--engine-data", "e", "--generations", "1"]
    args = module._parser().parse_args([*base, *flags])
    module._learner_profile(args)
    return (
        args.learner_micro_batch,
        args.learner_resident_mb,
        args.learner_shared_parts,
        args.early_load_workers,
    )


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.stem)
def test_every_file_is_read_and_has_its_own_name(path: Path) -> None:
    assert read_profile(path).name == path.stem


def test_the_file_for_an_l4_takes_the_whole_minibatch_of_a_production_run() -> None:
    raw = json.loads((ROOT / "config/training/colab-speed-test.json").read_text())
    profile = read_profile(PROFILE)
    assert profile.shared_parts
    assert profile.micro_batch == read_run_config(raw).ppo.minibatch_size


def test_a_run_trains_with_the_files_settings_and_without_a_file_nothing_changes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    given = ("--learner-profile", str(PROFILE))
    assert settings(monkeypatch, L4) == (None, None, False, 0)
    assert settings(monkeypatch, L4, *given) == (256, 4096, True, 4)
    typed = ("--learner-micro-batch", "256", "--learner-shared-parts")
    assert settings(monkeypatch, L4, *given, *typed) == (256, 4096, True, 4)
    assert capsys.readouterr().err == ""
    settings(monkeypatch, Machine(8, "NVIDIA T4", 15360), *given)
    said = capsys.readouterr().err
    assert "the learner profile colab-l4-shared-v1 was made for another machine" in said
    assert "NVIDIA T4" in said


@pytest.mark.parametrize(
    "typed",
    [
        ("--learner-micro-batch", "64"),
        ("--learner-resident-mb", "1"),
        ("--early-load-workers", "2"),
    ],
)
def test_what_is_typed_beside_the_file_has_to_agree(
    monkeypatch: pytest.MonkeyPatch, typed: tuple[str, str]
) -> None:
    with pytest.raises(ConfigRefusedError, match=f"{typed[0]}: the learner profile colab-l4"):
        settings(monkeypatch, L4, "--learner-profile", str(PROFILE), *typed)


@pytest.mark.parametrize(
    "flag", ["--learner-micro-batch", "--learner-resident-mb", "--early-load-workers"]
)
def test_a_typed_zero_is_refused_and_never_replaced_by_the_file(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], flag: str
) -> None:
    with pytest.raises(SystemExit):
        settings(monkeypatch, L4, "--learner-profile", str(PROFILE), flag, "0")
    assert f"argument {flag}: must be at least 1" in capsys.readouterr().err


def test_a_file_without_shared_parts_refuses_them_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps(json.loads(PROFILE.read_text()) | {"shared_parts": False}))
    assert settings(monkeypatch, L4, "--learner-profile", str(plain))[2] is False
    with pytest.raises(ConfigRefusedError, match="--learner-shared-parts"):
        settings(monkeypatch, L4, "--learner-profile", str(plain), "--learner-shared-parts")


def test_a_file_that_is_not_there_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ConfigRefusedError, match="the learner profile cannot be read"):
        settings(monkeypatch, L4, "--learner-profile", "/absent.json")


@pytest.mark.parametrize(
    ("change", "rule"),
    [
        ({"extra": 1}, "fields are exactly"),
        ({"format": "learner-profile/2"}, "format is learner-profile/1"),
        ({"status": "guessed"}, "status is one of"),
        ({"basis": ""}, "basis is a text"),
        ({"micro_batch": 0}, "micro_batch is a whole number"),
        ({"micro_batch": True}, "micro_batch is a whole number"),
        ({"resident_mb": "4096"}, "resident_mb is a whole number"),
        ({"shared_parts": 1}, "shared_parts is true or false"),
        ({"machine": []}, "machine is an object"),
        ({"machine": {"gpu_name": "L4"}}, "machine's fields are exactly"),
    ],
)
def test_a_file_that_says_something_else_is_refused(change: dict[str, Any], rule: str) -> None:
    with pytest.raises(LearnerProfileError, match=rule):
        parse_profile(json.loads(PROFILE.read_text()) | change)


def test_the_second_file_for_a_g4_only_has_more_workers_for_early_loading() -> None:
    before, now = (read_profile(ROOT / f"config/learner/g4-shared-v{n}.json") for n in (1, 2))
    assert (before.early_load_workers, now.early_load_workers) == (8, 16)
    same: dict[str, Any] = {"name": now.name, "early_load_workers": now.early_load_workers}
    assert dataclasses.replace(before, **same) == now
