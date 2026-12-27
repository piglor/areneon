"""A run that goes on in another environment: the message, the record and the full audits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import environment_change, layout
from areneon_ml.loop.audit_schedule import ENVIRONMENT, FULL, SAMPLED, ProgramFiles
from areneon_ml.loop.driver import LoopError
from areneon_ml.loop.environment_change import ENVIRONMENT_CHANGE, EnvironmentChange, read_change
from areneon_ml.loop.native_run import NativeRun
from areneon_ml.loop.play import PlayRequest
from areneon_ml.native_play import fingerprint

from tests.ml.loop.support import make_loop
from tests.ml.loop.test_audit_schedule import AuditedPlayer, tree
from tests.ml.loop.test_native_run import NativePlayer

A = {
    "gpu_name": "card A",
    "driver_version": "1",
    "torch_version": "2",
    "processor": {"model": "cpu A"},
    "workers": 3,
    "batching": "mixed",
}
B = A | {"gpu_name": "card B", "driver_version": "2"}


def test_the_names_are_those_the_file_is_written_with() -> None:
    assert environment_change.SERVICE_FIELDS == fingerprint.SERVICE_FIELDS
    assert ENVIRONMENT == fingerprint.FINGERPRINT_FILE
    assert set(fingerprint.FIELDS) - {"r_inv"} == environment_change.COMPARED_FIELDS


class Moving(AuditedPlayer):
    """Plays each generation in the environment named for it (None: it leaves no record of one,
    as a generation played on Showdown), else in the last one."""

    def __init__(self, environments: dict[int, dict[str, Any] | None]) -> None:
        super().__init__()
        self.environments = environments
        self.scheduled = True

    def play(self, request: PlayRequest) -> None:
        if self.scheduled:
            super().play(request)
        else:
            NativePlayer.play(self, request)
        at = max(g for g in self.environments if g <= request.generation)
        path = request.out_dir / "inference-env.json"
        path.unlink(missing_ok=True)
        environment = self.environments[at]
        if environment is not None:
            # the outcome of the row-invariance check differs in every generation
            r_inv = {"queries": 1, "report_sha256": f"report {request.generation}"}
            layout.write_json(path, environment | {"r_inv": r_inv})


def played(
    tmp_path: Path, player: Moving, generations: int, units: int = 1, programs: bool = True
) -> list[str | None]:
    """Play up to ``generations`` in a new process; the audits it asked for."""
    first = not (tmp_path / "worker").exists()
    files = tree(tmp_path) if first else ProgramFiles(tmp_path / "worker", tmp_path / "repo")
    loop = make_loop(tmp_path / "run", player=player)
    player.scheduled = programs
    loop.native = NativeRun(
        {}, {}, wave=True, workers=3, programs=files if programs else None, units=units
    )
    loop.run(generations)
    return [state.get("audit") for state in player.states]


def changes(run: Path) -> dict[int, EnvironmentChange]:
    found = {g: read_change(layout.generation_dir(run, g)) for g in range(1, 20)}
    return {g: change for g, change in found.items() if change is not None}


def test_a_run_goes_on_in_another_environment_says_so_records_it_and_audits_five_in_full(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    assert played(tmp_path, Moving({1: A}), 6) == [FULL] * 5 + [SAMPLED]
    assert capfd.readouterr().err.count("environment") == 0
    # a new machine takes the run over
    assert played(tmp_path, Moving({1: B}), 13) == [FULL] * 5 + [SAMPLED] * 2
    said = [line for line in capfd.readouterr().err.splitlines() if "environment" in line]
    assert len(said) == 1  # once, and not for every later generation
    assert "generation 7 was played in another environment than generation 6" in said[0]
    assert 'driver_version ("1", now "2"), gpu_name ("card A", now "card B")' in said[0]
    assert "full for five generations" in said[0]
    run = tmp_path / "run"
    assert changes(run) == {7: EnvironmentChange(6, ("driver_version", "gpu_name"))}
    seventh = layout.generation_dir(run, 7)
    assert ENVIRONMENT_CHANGE in layout.read_json(seventh / layout.MANIFEST)["files"]


def test_how_the_service_is_run_and_what_its_check_found_are_no_other_environment(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    played(tmp_path, Moving({1: A, 2: A | {"workers": 5, "batching": "per_worker"}}), 3)
    assert changes(tmp_path / "run") == {}
    assert "another environment" not in capfd.readouterr().err


def test_a_generation_without_an_environment_is_passed_over(tmp_path: Path) -> None:
    played(tmp_path, Moving({1: None, 2: A, 3: None, 5: B, 6: None, 7: B}), 7)
    # the first ones have nothing to differ from, and 5 is compared with 2
    assert changes(tmp_path / "run") == {5: EnvironmentChange(2, ("driver_version", "gpu_name"))}


def test_a_field_that_only_one_record_has_is_a_change(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    old = {k: v for k, v in A.items() if k != "processor"}
    played(tmp_path, Moving({1: old, 2: A}), 2)
    assert changes(tmp_path / "run") == {2: EnvironmentChange(1, ("processor",))}
    assert 'processor (not recorded, now {"model":"cpu A"})' in capfd.readouterr().err


def test_a_run_whose_audit_is_set_by_hand_is_not_promised_five_full_ones(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    played(tmp_path, Moving({1: A, 2: B}), 2, programs=False)
    said = capfd.readouterr().err
    assert "another environment" in said
    assert "five generations" not in said


def test_a_run_with_shares_refuses_another_environment_and_keeps_nothing_of_the_generation(
    tmp_path: Path,
) -> None:
    played(tmp_path, Moving({1: A}), 1, units=2)
    with pytest.raises(LoopError, match=r"generation 2 .* driver_version, gpu_name .* play units"):
        played(tmp_path, Moving({1: B}), 2, units=2)
    run = tmp_path / "run"
    assert not layout.generation_dir(run, 2).exists()
    played(tmp_path, Moving({1: A}), 2, units=2)  # on the first kind of machine it goes on
    assert changes(run) == {}
    assert layout.generation_dir(run, 2).exists()


def test_after_a_generation_with_one_unit_there_several_units_go_on(tmp_path: Path) -> None:
    played(tmp_path, Moving({1: A}), 1, units=2)
    played(tmp_path, Moving({1: B}), 2, units=1)
    played(tmp_path, Moving({1: B}), 3, units=2)
    assert list(changes(tmp_path / "run")) == [2]


@pytest.mark.parametrize(
    "raw",
    [
        [],
        {"after_generation": 1},
        {"after_generation": True, "fields": ["gpu_name"]},
        {"after_generation": -1, "fields": ["gpu_name"]},
        {"after_generation": 1, "fields": []},
        {"after_generation": 1, "fields": "gpu_name"},
        {"after_generation": 1, "fields": [1]},
        {"after_generation": 1, "fields": ["gpu_name"], "more": 1},
    ],
)
def test_a_malformed_record_is_refused(tmp_path: Path, raw: Any) -> None:
    (tmp_path / ENVIRONMENT_CHANGE).write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="environment-change"):
        read_change(tmp_path)
