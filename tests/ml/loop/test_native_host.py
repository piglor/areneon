"""The native host a run is held to (``loop.native_host``): recorded at the start, the same at
every resume, changed only when the operator asks, and never by a run that committed nothing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import layout
from areneon_ml.loop.driver import LoopError
from areneon_ml.loop.native_host import (
    ENGINE,
    SERVICE,
    SERVICE_PER_GENERATION,
    WAVE_HOST,
    bind_host,
    host_of,
)
from areneon_ml.loop.native_run import NativeRun, NativeStandingError

from tests.ml.loop.support import Killed, make_loop
from tests.ml.loop.test_native_run import NativePlayer


def native(host: str, switch: bool = False) -> NativeRun:
    return NativeRun({}, {}, wave=host == WAVE_HOST, switch_host=switch)


def test_the_flags_name_the_host() -> None:
    assert host_of(NativeRun({}, {})) == ENGINE
    assert host_of(NativeRun({}, {}, wave=True, per_generation=True)) == WAVE_HOST
    assert host_of(NativeRun({}, {}, wave=True, workers=3)) == SERVICE
    fresh = NativeRun({}, {}, wave=True, workers=3, per_generation=True)
    assert host_of(fresh) == SERVICE_PER_GENERATION


def record(run: Path) -> Any:
    return json.loads((run / "native" / "host.json").read_text())


def entry(start: int, host: str) -> dict[str, Any]:
    return {"from_generation": start, "host": host}


def test_a_new_run_writes_its_host_and_a_resume_with_it_changes_nothing(tmp_path: Path) -> None:
    bind_host(tmp_path, native(WAVE_HOST), 0)
    written = (tmp_path / "native" / "host.json").read_bytes()
    assert record(tmp_path) == {"format": "native-host/1", "hosts": [entry(1, WAVE_HOST)]}
    bind_host(tmp_path, native(WAVE_HOST), 5)
    bind_host(tmp_path, native(WAVE_HOST, switch=True), 5)
    assert (tmp_path / "native" / "host.json").read_bytes() == written


def test_another_host_is_refused_and_the_record_stays(tmp_path: Path) -> None:
    bind_host(tmp_path, native(WAVE_HOST), 0)
    written = (tmp_path / "native" / "host.json").read_bytes()
    with pytest.raises(NativeStandingError, match=r"'wave-host'.*'engine'.*from generation 4"):
        bind_host(tmp_path, native(ENGINE), 3)
    assert (tmp_path / "native" / "host.json").read_bytes() == written


def test_an_asked_for_switch_is_recorded_with_its_first_generation(tmp_path: Path) -> None:
    bind_host(tmp_path, native(WAVE_HOST), 0)
    bind_host(tmp_path, native(ENGINE, switch=True), 3)
    assert record(tmp_path)["hosts"] == [entry(1, WAVE_HOST), entry(4, ENGINE)]
    bind_host(tmp_path, native(ENGINE), 3)  # a restart before anything committed: still switched
    bind_host(tmp_path, native(ENGINE), 6)
    assert record(tmp_path)["hosts"] == [entry(1, WAVE_HOST), entry(4, ENGINE)]
    with pytest.raises(NativeStandingError):
        bind_host(tmp_path, native(WAVE_HOST), 6)


def test_a_host_that_committed_nothing_binds_nothing(tmp_path: Path) -> None:
    bind_host(tmp_path, native(WAVE_HOST), 0)
    bind_host(tmp_path, native(ENGINE), 0)
    assert record(tmp_path)["hosts"] == [entry(1, ENGINE)]
    bind_host(tmp_path, native(WAVE_HOST, switch=True), 2)
    bind_host(tmp_path, native(ENGINE), 2)  # back to the host of the committed generations
    assert record(tmp_path)["hosts"] == [entry(1, ENGINE)]


@pytest.mark.parametrize(("summary", "host"), [({"wave": {}}, WAVE_HOST), ({}, ENGINE)])
def test_a_run_older_than_the_record_is_read_from_its_last_summary(
    tmp_path: Path, summary: dict[str, Any], host: str
) -> None:
    (tmp_path / "native").mkdir()
    layout.write_json(tmp_path / "native" / "g000002.json", summary)
    other = ENGINE if host == WAVE_HOST else WAVE_HOST
    with pytest.raises(NativeStandingError, match=f"'{host}'"):
        bind_host(tmp_path, native(other), 2)
    bind_host(tmp_path, native(host), 2)
    assert record(tmp_path)["hosts"] == [entry(1, host)]


def test_a_run_that_does_not_say_its_host_continues_only_when_asked(tmp_path: Path) -> None:
    with pytest.raises(NativeStandingError, match="does not say which native host"):
        bind_host(tmp_path, native(WAVE_HOST), 2)
    bind_host(tmp_path, native(WAVE_HOST, switch=True), 2)
    assert record(tmp_path)["hosts"] == [entry(3, WAVE_HOST)]


@pytest.mark.parametrize(
    "text",
    [
        "no json",
        "[]",
        '{"format":"native-host/1"}',
        '{"format":"native-host/2","hosts":[{"from_generation":1,"host":"engine"}]}',
        '{"format":"native-host/1","hosts":[]}',
        '{"format":"native-host/1","hosts":[{"from_generation":1,"host":"another"}]}',
        '{"format":"native-host/1","hosts":[{"from_generation":true,"host":"engine"}]}',
        '{"format":"native-host/1","hosts":[{"from_generation":2,"host":"engine"},'
        '{"from_generation":2,"host":"wave-host"}]}',
    ],
)
def test_a_record_that_cannot_be_read_is_refused(tmp_path: Path, text: str) -> None:
    (tmp_path / "native").mkdir()
    (tmp_path / "native" / "host.json").write_text(text)
    with pytest.raises(NativeStandingError, match=r"host\.json"):
        bind_host(tmp_path, native(ENGINE, switch=True), 1)


def test_a_kill_while_the_record_is_written_leaves_the_old_one_or_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = layout.write_file

    def cut(path: Path, data: bytes) -> None:
        real(path, data[: len(data) // 2])
        raise Killed("killed while writing")

    def killed(run: NativeRun, last_committed: int) -> None:
        with monkeypatch.context() as patch:
            patch.setattr(layout, "write_file", cut)
            with pytest.raises(Killed):
                bind_host(tmp_path, run, last_committed)

    killed(native(WAVE_HOST), 0)
    assert not (tmp_path / "native" / "host.json").exists()
    bind_host(tmp_path, native(WAVE_HOST), 0)  # over the cut file the kill left
    assert record(tmp_path)["hosts"] == [entry(1, WAVE_HOST)]
    killed(native(ENGINE, switch=True), 3)
    assert record(tmp_path)["hosts"] == [entry(1, WAVE_HOST)]  # the history is whole
    bind_host(tmp_path, native(ENGINE, switch=True), 3)
    assert record(tmp_path)["hosts"] == [entry(1, WAVE_HOST), entry(4, ENGINE)]


def test_the_driver_holds_a_resumed_run_to_its_host(tmp_path: Path) -> None:
    def loop(host: str, switch: bool = False) -> tuple[Any, NativePlayer]:
        player = NativePlayer()
        made = make_loop(tmp_path, player=player)
        made.native = native(host, switch)
        return made, player

    loop(ENGINE)[0].run(1)
    refused, player = loop(WAVE_HOST)
    with pytest.raises(LoopError, match="--switch-play-host"):
        refused.run(2)
    assert player.requests == []
    loop(WAVE_HOST, switch=True)[0].run(2)
    assert record(tmp_path)["hosts"] == [entry(1, ENGINE), entry(2, WAVE_HOST)]
