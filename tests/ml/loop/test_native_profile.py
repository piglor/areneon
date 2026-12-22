"""The named settings of a native run (``loop.native_profile``): the reader the throughput
launcher shares, the machine's warning, and a run that keeps the profile it was started with."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop.audit_schedule import FULL_GENERATIONS, SAMPLED
from areneon_ml.loop.driver import LoopError
from areneon_ml.loop.native_profile import (
    AUDIT,
    Machine,
    NativeProfile,
    ProfileError,
    bind_profile,
    machine_differences,
    parse_profile,
    read_profile,
)
from areneon_ml.loop.native_run import NativeRun

from tests.ml.loop.support import Killed, make_loop
from tests.ml.loop.test_native_run import NativePlayer

ROOT = Path(__file__).parents[3]
CASES = json.loads((ROOT / "fixtures/native-loop/native-profile-cases.json").read_text())["cases"]
FILES = sorted((ROOT / "config/native-play").glob("*.json"))
ONE = read_profile(ROOT / "config/native-play/colab-l4-v1.json")
OTHER = replace(ONE, name="other", sha256="f" * 64)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["case"])
def test_the_reader_accepts_and_refuses_what_the_launchers_does(case: dict[str, Any]) -> None:
    if case["rule"] == "":
        assert parse_profile(case["profile"]).native_workers == 3
        return
    with pytest.raises(ProfileError, match=f"native play profile's {case['rule']} "):
        parse_profile(case["profile"])


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.stem)
def test_every_profile_reads_and_is_named_as_its_file(path: Path) -> None:
    assert read_profile(path).name == path.stem


def test_a_profile_states_the_schedules_own_audit() -> None:
    assert f"full:{FULL_GENERATIONS},{SAMPLED}" == AUDIT


def test_the_speed_tests_plan_measures_its_profile() -> None:
    plan = json.loads((ROOT / "config/throughput/colab-speed-test.json").read_text())
    assert plan["native_workers"] == ONE.native_workers
    assert plan["service_slots"] == ONE.service_slots
    assert ONE.native_threads in plan["native_threads"]
    assert AUDIT.endswith(f",{plan['audit_mode']}")


def test_a_file_that_is_no_profile_is_refused(tmp_path: Path) -> None:
    for text in (None, "no json"):
        path = tmp_path / "profile.json"
        if text is not None:
            path.write_text(text)
        with pytest.raises(ProfileError, match="cannot be read"):
            read_profile(path)


def test_another_machine_is_described_and_an_equal_one_is_not() -> None:
    assert machine_differences(ONE, Machine(12, "Tesla L4", 23034)) == []
    assert machine_differences(ONE, Machine(48, "NVIDIA A100", 40960)) == [
        "48 logical CPUs, not 12",
        "the GPU NVIDIA A100, not a L4",
        "40960 MiB of GPU memory, not 24576",
    ]
    assert machine_differences(ONE, Machine(12, None, None)) == ["no visible GPU, not a L4"]


def uses(directory: Path) -> list[tuple[int, str | None]]:
    record = json.loads((directory / "profile.json").read_text())
    return [(use["from_generation"], use["name"]) for use in record["profiles"]]


def bind(directory: Path, profile: NativeProfile | None, last: int, switch: bool = False) -> None:
    bind_profile(directory, profile, last, switch=switch)


def test_a_run_keeps_its_profile_unless_a_switch_is_asked_for(tmp_path: Path) -> None:
    bind(tmp_path, ONE, 0)
    bind(tmp_path, ONE, 4)
    assert uses(tmp_path) == [(1, ONE.name)]
    for changed in (OTHER, None, replace(ONE, sha256="e" * 64)):  # the last: an edited file
        with pytest.raises(ProfileError, match="--switch-native-profile"):
            bind(tmp_path, changed, 4)
    bind(tmp_path, OTHER, 4, switch=True)
    bind(tmp_path, OTHER, 4)
    bind(tmp_path, None, 6, switch=True)
    assert uses(tmp_path) == [(1, ONE.name), (5, OTHER.name), (7, None)]


def test_a_profile_that_committed_nothing_binds_nothing(tmp_path: Path) -> None:
    bind(tmp_path, ONE, 0)
    bind(tmp_path, OTHER, 0)
    assert uses(tmp_path) == [(1, OTHER.name)]


def test_a_run_typed_by_hand_has_no_record_and_takes_a_profile_only_when_asked(
    tmp_path: Path,
) -> None:
    bind(tmp_path, None, 3)
    assert not (tmp_path / "profile.json").exists()
    with pytest.raises(ProfileError, match="native profile None"):
        bind(tmp_path, ONE, 3)
    bind(tmp_path, ONE, 3, switch=True)
    assert uses(tmp_path) == [(1, None), (4, ONE.name)]


@pytest.mark.parametrize(
    "text",
    [
        "no json",
        "{}\n",
        '{"format":"native-profile-use/2","profiles":[{"from_generation":1,"name":"a","sha256":"b"}]}\n',
        '{"format":"native-profile-use/1","profiles":[]}\n',
        '{"format":"native-profile-use/1","profiles":[{"from_generation":0,"name":"a","sha256":"b"}]}\n',
    ],
)  # fmt: skip
def test_a_record_that_cannot_be_read_is_refused(tmp_path: Path, text: str) -> None:
    (tmp_path / "profile.json").write_text(text)
    with pytest.raises(ProfileError, match=r"profile\.json"):
        bind(tmp_path, ONE, 1, switch=True)


def test_the_driver_holds_a_run_on_the_service_to_its_profile_and_hands_out_its_slots(
    tmp_path: Path,
) -> None:
    def loop(profile: NativeProfile | None, player: NativePlayer) -> Any:
        made = make_loop(tmp_path, player=player)
        made.native = NativeRun({}, {}, wave=True, workers=3, profile=profile)
        return made

    first = NativePlayer()
    loop(ONE, first).run(1)
    assert first.requests[0].native is not None
    assert first.requests[0].native.slots == ONE.service_slots
    refused = NativePlayer()
    with pytest.raises(LoopError, match="--switch-native-profile"):
        loop(OTHER, refused).run(2)
    assert refused.requests == []


def test_a_kill_while_the_record_is_written_leaves_the_old_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bind(tmp_path, ONE, 0)

    def cut(path: Path, data: bytes) -> None:
        path.write_bytes(data[: len(data) // 2])
        raise Killed("killed while writing")

    with monkeypatch.context() as patch:
        patch.setattr("areneon_ml.loop.layout.write_file", cut)
        with pytest.raises(Killed):
            bind(tmp_path, OTHER, 2, switch=True)
    assert uses(tmp_path) == [(1, ONE.name)]
    bind(tmp_path, OTHER, 2, switch=True)
