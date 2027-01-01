"""The named settings of a native run (``loop.native_profile``): the reader the throughput
launcher shares, the machine's warning, and a run that keeps the profile it was started with."""

from __future__ import annotations

import hashlib
import json
import pwd
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from areneon_ml.loop.audit_schedule import FULL_GENERATIONS, SAMPLED
from areneon_ml.loop.driver import LoopError
from areneon_ml.loop.games_overlap import GamesOverlap
from areneon_ml.loop.native_profile import (
    AUDIT,
    Machine,
    NativeProfile,
    ProfileError,
    ServiceRecord,
    Start,
    bind_profile,
    check_seat_shadow,
    kept_text,
    machine_differences,
    machine_user,
    parse_profile,
    read_machine,
    read_profile,
    service_record,
    speed_environment,
)
from areneon_ml.loop.native_run import NativeRequest, NativeRun
from areneon_ml.loop.play import PlayRequest

from tests.ml.loop.support import Killed, make_loop
from tests.ml.loop.test_native_run import NativePlayer

ROOT = Path(__file__).parents[3]
CASES = json.loads((ROOT / "fixtures/native-loop/native-profile-cases.json").read_text())["cases"]
FILES = sorted((ROOT / "config/native-play").glob("*.json"))
ONE = read_profile(ROOT / "config/native-play/colab-l4-v1.json")
FOUR = read_profile(ROOT / "config/native-play/colab-l4-4-threads-v1.json")
OTHER = replace(ONE, name="other", sha256="f" * 64)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["case"])
def test_the_reader_accepts_and_refuses_what_the_launchers_does(case: dict[str, Any]) -> None:
    if case["rule"] == "":
        assert parse_profile(case["profile"]).native_workers == case["profile"]["native_workers"]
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
    assert plan["seat_shadow"] == {"rate_ppm": ONE.shadow_rate_ppm, "seed": ONE.shadow_seed}
    assert FOUR.native_threads in plan["native_threads"]
    assert ONE.native_threads in plan["native_threads"]
    assert AUDIT.endswith(f",{plan['audit_mode']}")


def test_the_colab_profiles_differ_in_their_threads_and_the_newer_ones_name_the_writers() -> None:
    same: dict[str, Any] = {"name": "", "sha256": "", "native_threads": 1}
    assert replace(ONE, **same) == replace(FOUR, **same)
    assert (ONE.native_threads, FOUR.native_threads) == (2, 4)
    for old in (ONE, FOUR):
        new = read_profile(ROOT / f"config/native-play/{old.name.removesuffix('-v1')}-v2.json")
        assert (old.writers, new.writers) == (None, 4)
        kept: dict[str, Any] = {"name": old.name, "sha256": old.sha256, "writers": None}
        assert replace(new, **kept) == old


@pytest.mark.parametrize("writers", [None, 4])
def test_the_play_is_told_the_profiles_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writers: int | None
) -> None:
    player = NativePlayer()
    asked: list[NativeRequest | None] = []
    play = player.play

    def seen(request: PlayRequest) -> None:
        asked.append(request.native)
        play(request)

    monkeypatch.setattr(player, "play", seen)
    made = make_loop(tmp_path, player=player)
    made.native = NativeRun({}, {}, wave=True, workers=3, profile=replace(ONE, writers=writers))
    made.run(1)
    assert player.states[0].get("writers") == writers
    # For the memory guard: the play script's default is 2, and this pair reads no sheet.
    assert asked[0] is not None
    assert (asked[0].writers, asked[0].sheet) == (writers or 2, False)
    sheet = {"feature_set": "opponent-sheet/1", "feature_set_hash": "b" * 64}
    made.config.raw["model"]["encoder"]["options"] = {"opponent_sheet": sheet}
    reading = made._native_request(2, "a" * 64, 1)
    assert reading is not None
    assert reading.sheet is True


def test_a_whole_number_is_read_as_the_launcher_reads_it() -> None:
    raw = json.loads((ROOT / "config/native-play/colab-l4-v1.json").read_text())
    assert parse_profile({**raw, "native_workers": 3.0}) == ONE
    assert parse_profile({**raw, "native_workers": 3.0}).sha256 == ONE.sha256


def test_the_damage_aware_seat_shadows_as_the_profile_says(tmp_path: Path) -> None:
    seat = tmp_path / "seat.json"
    seat.write_text(json.dumps({"shadow_rate_ppm": 100000, "shadow_seed": "1"}))
    check_seat_shadow(ONE, seat)
    seat.write_text(json.dumps({"shadow_rate_ppm": 1000000, "shadow_seed": "1"}))
    with pytest.raises(ProfileError, match="1000000 ppm"):
        check_seat_shadow(ONE, seat)
    for text in ("{}", "[]", "no json"):
        seat.write_text(text)
        with pytest.raises(ProfileError, match="sets no shadow_rate_ppm"):
            check_seat_shadow(ONE, seat)


def test_the_machine_is_read_without_starting_cuda() -> None:
    def said(text: str) -> list[str]:
        return [sys.executable, "-c", f"print({text!r})"]

    found = read_machine(said("Tesla L4, 23034\nTesla L4, 23034"))
    assert (found.gpu_name, found.gpu_memory_mib) == ("Tesla L4", 23034)
    assert found.logical_cpus >= 1
    for query in (said("no devices were found"), ["/absent"], [sys.executable, "-c", "exit(9)"]):
        assert read_machine(query).gpu_name is None


def test_the_variables_that_change_speed_are_kept_and_no_others() -> None:
    given = {"OMP_NUM_THREADS": "2", "ARENEON_RINV_CACHE": "/home/ada/cache", "HOME": "/h"}
    kept = {"OMP_NUM_THREADS": "2", "ARENEON_RINV_CACHE": "~/cache"}
    assert speed_environment(given, ROOT) == kept


def test_the_record_keeps_no_users_name() -> None:
    texts = json.loads((ROOT / "fixtures/native-loop/kept-text-cases.json").read_text())
    for case in texts["cases"]:
        user = case.get("user", texts["user"])
        kept = kept_text(case["given"], Path(texts["root"]), (user["home"], user["name"]))
        assert kept == case["kept"], case["given"]


def test_the_machines_own_user_is_the_one_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", "/data/ada")
    monkeypatch.setattr(pwd, "getpwuid", lambda _uid: SimpleNamespace(pw_name="ada"))
    assert kept_text("/data/ada/x /scratch/ada/x", ROOT) == "~/x /scratch/<user>/x"

    def unknown(_uid: int) -> None:
        raise KeyError

    monkeypatch.setattr(pwd, "getpwuid", unknown)
    assert machine_user() == ("/data/ada", "")


def test_the_record_keeps_the_service_and_what_its_files_held(tmp_path: Path) -> None:
    dex = tmp_path / "dex.json"
    dex.write_bytes(b"{}")
    head = ["env", f"PYTHONPATH={tmp_path}/ml", "/absent/python", "-m"]
    command = [*head, "areneon_ml.native_play.service", "--dex", str(dex), "--root", str(tmp_path)]
    kept = service_record([*command, "--slots=512"], tmp_path)
    assert kept.command[1] == "PYTHONPATH=ml"
    assert kept.command[-4:] == ("dex.json", "--root", ".", "--slots=512")
    assert kept.files == {"interpreter": None, "--dex": hashlib.sha256(b"{}").hexdigest()}
    rows = service_record([*command, "--rows", "128"], tmp_path, 128)
    assert (rows.command[-2:], rows.files) == (("--rows", "128"), kept.files)
    ahead = [*command, "--calls-ahead", "2"]
    two = service_record(ahead, tmp_path, None, GamesOverlap(calls_ahead=2))
    assert (two.command[-2:], two.files) == (("--calls-ahead", "2"), kept.files)
    relative = [*head, "areneon_ml.native_play.service", "--dex", "dex.json"]
    assert service_record(relative, tmp_path).files == kept.files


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
        "40960 MiB of GPU memory, not 22528",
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
        '{"format":"native-profile-use/2","profiles":[{"from_generation":1,"name":"a","sha256":"b"}],"starts":[]}\n',
        '{"format":"native-profile-use/1","profiles":[],"starts":[]}\n',
        '{"format":"native-profile-use/1","profiles":[{"from_generation":0,"name":"a","sha256":"b"}],"starts":[]}\n',
        '{"format":"native-profile-use/1","profiles":[{"from_generation":1,"name":"a","sha256":"b"}],"starts":[{}]}\n',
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
    assert first.requests[0].native.rows is None
    refused = NativePlayer()
    with pytest.raises(LoopError, match="--switch-native-profile"):
        loop(OTHER, refused).run(2)
    assert refused.requests == []


def test_the_play_is_told_the_profiles_rows_and_the_older_files_name_none(tmp_path: Path) -> None:
    old, new = (
        read_profile(ROOT / f"config/native-play/colab-l4-6-writers-6-threads-{version}.json")
        for version in ("v3", "v4")
    )
    assert (old.service_rows, new.service_rows) == (None, 128)
    assert replace(new, name=old.name, sha256=old.sha256, service_rows=None) == old
    player = NativePlayer()
    made = make_loop(tmp_path, player=player)
    made.native = NativeRun({}, {}, wave=True, workers=3, profile=new)
    made.run(1)
    assert player.requests[0].native is not None
    assert player.requests[0].native.rows == 128


def test_every_start_on_something_else_is_kept(tmp_path: Path) -> None:
    service = ServiceRecord(("p",), {"--dex": "a" * 64})
    here = Start(Machine(12, "Tesla L4", 23034), (), {}, service)
    there = Start(
        Machine(48, None, None), ("48 logical CPUs, not 12",), {"OMP_NUM_THREADS": "1"}, service
    )
    rebuilt = replace(here, service=ServiceRecord(("p",), {"--dex": "b" * 64}))
    for last, start in ((0, here), (3, here), (5, there), (5, there), (9, here), (12, rebuilt)):
        bind_profile(tmp_path, ONE, last, switch=False, start=start)
    starts = json.loads((tmp_path / "profile.json").read_text())["starts"]
    assert [start["from_generation"] for start in starts] == [1, 6, 10, 13]
    assert starts[1]["machine"] == {"logical_cpus": 48, "gpu_name": None, "gpu_memory_mib": None}
    assert starts[1]["differs"] == ["48 logical CPUs, not 12"]
    assert starts[1]["environment"] == {"OMP_NUM_THREADS": "1"}
    assert uses(tmp_path) == [(1, ONE.name)]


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
