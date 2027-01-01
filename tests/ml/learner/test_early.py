"""Finished Episodes encoded while others are still played: the trajectories of a plain load, tensor
for tensor, whatever became of the early results, and a count of what became of each."""

from __future__ import annotations

import json
import multiprocessing
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_contracts.training import TrainingStreamError, stream_episodes
from areneon_ml.learner import early, parallel
from areneon_ml.learner.data import LearnerDataError, trajectories
from areneon_ml.learner.early import EarlyLoad, Follow, Look, SpoolDirectory

from tests.ml.learner.support import POLICY, stream_of
from tests.ml.learner.test_parallel import damaged, encoders, examples_of, same, write

ROOT = Path(__file__).resolve().parents[3]
WAIT = 60.0


@pytest.fixture(autouse=True)
def small_pieces(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallel, "MIN_PIECE_BYTES", 1)


@pytest.fixture
def started() -> Iterator[list[EarlyLoad]]:
    """The loads a test starts; their workers are gone after it, passed or failed."""
    loads: list[EarlyLoad] = []
    yield loads
    for load in loads:
        load.close()


def bodies(text: str) -> dict[str, str]:
    """Each Episode's part of a stream, by its hash."""
    found: dict[str, str] = {}
    for line in text.splitlines(keepends=True):
        episode = json.loads(line)["episode_hash"]
        found[episode] = found.get(episode, "") + line
    return found


def spool(out: Path, attempt: int, episode: str, body: str, **header: Any) -> Path:
    """Leave one finished Episode as the play side does: written beside its name, then renamed."""
    directory = out / "attempts" / str(attempt) / "spool"
    directory.mkdir(parents=True, exist_ok=True)
    head = {
        "format": early.SPOOL_FORMAT,
        "episode_hash": episode,
        "setup": "0" * 64,
        "lines": body.count("\n"),
        "chars": len(body),
        **header,
    }
    path = directory / f"{episode}.jsonl"
    part = path.with_suffix(".tmp")
    part.write_bytes(jcs(head) + b"\n" + body.encode("utf-8"))
    part.rename(path)
    return path


def begin(started: list[EarlyLoad], source: Any, coded: Any, **options: Any) -> EarlyLoad:
    load = EarlyLoad.start(source, coded, **{"workers": 2, "limit_mb": 512, **options})
    assert load is not None
    started.append(load)
    return load


def until(ready: Callable[[], bool]) -> None:
    deadline = time.monotonic() + WAIT
    while not ready():
        assert time.monotonic() < deadline, "the workers did not get there"
        time.sleep(0.02)


def holds(load: EarlyLoad, episodes: int) -> None:
    until(lambda: load.held().episodes == episodes)


def commit(out: Path, text: str) -> Path:
    """What the play side leaves of an attempt that counted: the stream, and no attempts."""
    path = out / "stream.jsonl"
    path.write_text(text, encoding="utf-8")
    for file in sorted((out / "attempts").rglob("*"), reverse=True):
        file.rmdir() if file.is_dir() else file.unlink()
    (out / "attempts").rmdir()
    return path


def test_every_finished_episode_is_used_and_gives_the_serial_trajectories(
    tmp_path: Path, started: list[EarlyLoad]
) -> None:
    text, manifest = stream_of(examples_of())
    coded = encoders()
    load = begin(started, SpoolDirectory(tmp_path), coded)  # before any game has finished
    for episode, body in bodies(text).items():
        spool(tmp_path, 1, episode, body)
    holds(load, 12)
    path = commit(tmp_path, text)
    found = trajectories(path, manifest, coded, POLICY, 2, early=load)
    same(found, trajectories(text, manifest, coded, POLICY))
    report = load.report
    assert report is not None
    assert (report.episodes, report.used, report.loaded) == (12, 12, {})
    assert report.held_bytes > 0
    assert report.cpu_ms > 0
    assert not any(p.is_alive() for p in load.processes)


def test_the_labels_of_the_options_are_the_serial_ones(
    tmp_path: Path, started: list[EarlyLoad]
) -> None:
    text, manifest = stream_of(examples_of())
    coded = encoders()
    options: dict[str, Any] = {"shaping": True, "aux_moves": True, "aux_opponent": ("action",)}
    load = begin(started, SpoolDirectory(tmp_path), coded, **options)
    for episode, body in bodies(text).items():
        spool(tmp_path, 1, episode, body)
    holds(load, 12)
    path = commit(tmp_path, text)
    found = trajectories(path, manifest, coded, POLICY, 2, early=load, **options)
    plain = trajectories(text, manifest, coded, POLICY, **options)
    same(found, plain)
    for one, other in zip(found, plain, strict=True):
        for a, b in zip(one.steps, other.steps, strict=True):
            assert (a.potential_d, a.aux, a.aux_masked, a.opp) == (
                b.potential_d,
                b.aux,
                b.aux_masked,
                b.opp,
            )


def test_an_early_result_made_with_other_options_is_refused(
    tmp_path: Path, started: list[EarlyLoad]
) -> None:
    text, manifest = stream_of(examples_of())
    path, manifest = write(tmp_path, text, manifest)
    coded = encoders()
    load = begin(started, SpoolDirectory(tmp_path), coded)
    with pytest.raises(LearnerDataError, match="other options"):
        trajectories(path, manifest, coded, POLICY, 2, early=load, shaping=True)
    with pytest.raises(LearnerDataError, match="other options"):
        trajectories(path, manifest, encoders(), POLICY, 2, early=load)


def test_missing_changed_and_refused_episodes_are_loaded_as_before_and_counted(
    tmp_path: Path, started: list[EarlyLoad]
) -> None:
    text, manifest = stream_of(examples_of())
    coded = encoders()
    parts = list(bodies(text).items())
    other = bodies(stream_of(examples_of(seed=5))[0])
    changed = next(e for e, body in parts if other[e] != body)
    rest = [(e, body) for e, body in parts if e != changed]
    load = begin(started, SpoolDirectory(tmp_path), coded)
    spool(tmp_path, 1, changed, other[changed])
    spool(tmp_path, 1, rest[0][0], rest[0][1], format="training-spool/0")
    spool(tmp_path, 1, rest[1][0], "not an example\n")
    (tmp_path / "attempts/1/spool/notes.jsonl").write_text("not an Episode's name")
    for episode, body in rest[4:]:  # 2 and 3 never arrive
        spool(tmp_path, 1, episode, body)
    until(lambda: load.held().episodes == len(rest) - 4 + 1 and load.held().refused == 2)
    path = commit(tmp_path, text)
    same(
        trajectories(path, manifest, coded, POLICY, 2, early=load),
        trajectories(text, manifest, coded, POLICY),
    )
    report = load.report
    assert report is not None
    assert report.loaded == {"changed": 1, "missing": 2, "refused": 2}
    assert report.used == len(parts) - 5
    assert report.errors == {"EarlyLoadError": 1, "TrainingStreamError": 1}


def test_a_voided_attempt_leaves_nothing(tmp_path: Path, started: list[EarlyLoad]) -> None:
    text, manifest = stream_of(examples_of())
    coded = encoders()
    load = begin(started, SpoolDirectory(tmp_path), coded)
    parts = list(bodies(text).items())
    for episode, body in parts:
        spool(tmp_path, 1, episode, body)
    holds(load, 12)
    commit(tmp_path, "").unlink()  # the attempt goes, and no stream is there: it did not count
    holds(load, 0)
    assert load.held().bytes == 0
    for episode, body in parts[:5]:
        spool(tmp_path, 2, episode, body)
    holds(load, 5)
    path = commit(tmp_path, text)
    same(
        trajectories(path, manifest, coded, POLICY, 2, early=load),
        trajectories(text, manifest, coded, POLICY),
    )
    assert load.report is not None
    assert (load.report.used, load.report.loaded) == (5, {"missing": 7})


def test_the_end_of_the_spool_alone_does_not_void_an_attempt(
    tmp_path: Path, started: list[EarlyLoad]
) -> None:
    # The play side removes the spool when the games are written and checks the attempt after it.
    text, _ = stream_of(examples_of())
    load = begin(started, SpoolDirectory(tmp_path), encoders())
    for episode, body in bodies(text).items():
        spool(tmp_path, 1, episode, body)
    holds(load, 12)
    for file in (tmp_path / "attempts/1/spool").iterdir():
        file.unlink()
    (tmp_path / "attempts/1/spool").rmdir()
    time.sleep(3 * early.LOOK_SECONDS)
    assert load.held().episodes == 12


def test_above_the_memory_limit_the_rest_is_loaded_as_before(
    tmp_path: Path, started: list[EarlyLoad], monkeypatch: pytest.MonkeyPatch
) -> None:
    text, manifest = stream_of(examples_of())
    coded = encoders()
    monkeypatch.setattr(early, "MIB", 1 << 10)  # the limit in KiB: the fixtures are small
    load = begin(started, SpoolDirectory(tmp_path), coded, limit_mb=400)
    for episode, body in bodies(text).items():
        spool(tmp_path, 1, episode, body)
    until(lambda: load.held().episodes + load.held().over_limit == 12)
    held = load.held()
    assert held.over_limit > 0
    assert held.bytes <= 400 << 10
    path = commit(tmp_path, text)
    same(
        trajectories(path, manifest, coded, POLICY, 2, early=load),
        trajectories(text, manifest, coded, POLICY),
    )
    report = load.report
    assert report is not None
    assert report.loaded == {"limit": held.over_limit}
    assert report.used == held.episodes


def test_a_killed_worker_costs_time_and_nothing_else(
    tmp_path: Path, started: list[EarlyLoad]
) -> None:
    text, manifest = stream_of(examples_of())
    coded = encoders()
    load = begin(started, SpoolDirectory(tmp_path), coded)
    for episode, body in bodies(text).items():
        spool(tmp_path, 1, episode, body)
    holds(load, 12)
    victim = load.processes[0]
    assert victim.pid is not None
    os.kill(victim.pid, signal.SIGKILL)
    victim.join()
    path = commit(tmp_path, text)
    same(
        trajectories(path, manifest, coded, POLICY, 2, early=load),
        trajectories(text, manifest, coded, POLICY),
    )
    report = load.report
    assert report is not None
    lost = sum(early.worker_of(e, 2) == 0 for e in bodies(text))
    assert report.loaded == {"worker": lost}
    assert report.used == 12 - lost


def test_a_worker_that_does_not_answer_is_ended_and_its_part_loaded_as_before(
    tmp_path: Path, started: list[EarlyLoad], monkeypatch: pytest.MonkeyPatch
) -> None:
    text, manifest = stream_of(examples_of())
    path, manifest = write(tmp_path, text, manifest)
    coded = encoders()
    load = begin(started, SpoolDirectory(tmp_path), coded, workers=1)
    monkeypatch.setattr(early, "ANSWER_SECONDS", 0.2)
    pid = load.processes[0].pid
    assert pid is not None
    os.kill(pid, signal.SIGSTOP)
    same(
        trajectories(path, manifest, coded, POLICY, 2, early=load),
        trajectories(text, manifest, coded, POLICY),
    )
    assert load.report is not None
    assert load.report.loaded == {"worker": 12}
    assert not load.processes[0].is_alive()


def test_a_stopped_worker_cannot_hold_the_driver_with_a_large_ask(
    tmp_path: Path, started: list[EarlyLoad], monkeypatch: pytest.MonkeyPatch
) -> None:
    load = begin(started, SpoolDirectory(tmp_path), encoders(), workers=1)
    load.held()
    pid = load.processes[0].pid
    assert pid is not None
    os.kill(pid, signal.SIGSTOP)
    monkeypatch.setattr(early, "ANSWER_SECONDS", 0.2)
    before = time.monotonic()
    [worker], [connection] = load.processes, load._connections
    assert early._send(worker, connection, "x" * (8 << 20)) is False  # more than a pipe holds
    assert time.monotonic() - before < 10


@pytest.mark.parametrize("case", ["not ready", "not a file"])
def test_the_workers_end_also_when_the_set_is_refused_before_they_are_asked(
    tmp_path: Path, started: list[EarlyLoad], case: str
) -> None:
    text, manifest = stream_of(examples_of())
    load = begin(started, SpoolDirectory(tmp_path), encoders())
    if case == "not ready":
        path, manifest = write(tmp_path, text, {**manifest, "learner_ready": False})
        with pytest.raises(LearnerDataError, match="not learner_ready"):
            trajectories(path, manifest, load.encoders, POLICY, early=load)
    else:
        with pytest.raises(LearnerDataError, match="stream file"):
            trajectories(text, manifest, load.encoders, POLICY, early=load)
    assert not any(p.is_alive() for p in load.processes)


class Units:
    """Another source: the finished games of several play units, each a directory of its own."""

    def __init__(self, units: dict[str, Path]) -> None:
        self.units = units

    def look(self) -> Look:
        return Look(
            {(name, file.stem): file for name, at in self.units.items() for file in at.iterdir()},
            None,
        )

    def body(self, path: Path, episode: str) -> bytes:
        return path.read_bytes()


def test_the_loader_takes_any_source_of_finished_episodes(
    tmp_path: Path, started: list[EarlyLoad]
) -> None:
    text, manifest = stream_of(examples_of())
    coded = encoders()
    units = {name: tmp_path / name for name in ("a", "b")}
    for index, (episode, body) in enumerate(bodies(text).items()):
        at = units["ab"[index % 2]]
        at.mkdir(exist_ok=True)
        (at / episode).write_text(body)
    load = begin(started, Units(units), coded)
    holds(load, 12)
    path, manifest = write(tmp_path, text, manifest)
    same(
        trajectories(path, manifest, coded, POLICY, 2, early=load),
        trajectories(text, manifest, coded, POLICY),
    )
    assert load.report is not None
    assert load.report.used == 12


def refusal(path: Path, manifest: dict[str, Any], *args: Any, **options: Any) -> tuple[type, str]:
    with pytest.raises(ValueError) as error:  # noqa: PT011 (the caller compares class and words)
        trajectories(path, manifest, *args, **options)
    return error.type, str(error.value)


def test_every_refusal_is_the_plain_one(tmp_path: Path, started: list[EarlyLoad]) -> None:
    text, manifest = stream_of(examples_of())
    lines = text.splitlines(keepends=True)

    def edit(example: dict[str, Any]) -> None:
        example["choice"] = "no such choice"

    broken = "".join([*lines[:-1], damaged(lines[-1], edit), "\n"])
    nameless = "".join(['{"a":1}\n', *lines[1:]])
    resealed = [
        (t, {**manifest, "stream_sha256": sha256_hex(t.encode())}) for t in (broken, nameless)
    ]
    cases = [
        *resealed,
        (text, {**manifest, "stream_sha256": "0" * 64}),
        (text, {**manifest, "examples": len(lines) + 1}),
        (text, {**manifest, "data_class": "nonsense"}),
        (
            text,
            {**manifest, "episode_hashes": sorted([*manifest["episode_hashes"], "f" * 64])},
        ),
        (text, {**manifest, "episode_hashes": manifest["episode_hashes"][1:]}),
        (text[:-1], {**manifest, "stream_sha256": sha256_hex(text[:-1].encode())}),
    ]
    for index, (stream, against) in enumerate(cases):
        out = tmp_path / str(index)
        out.mkdir()
        load = begin(started, SpoolDirectory(out), encoders())
        for episode, body in bodies(text).items():
            spool(out, 1, episode, body)
        holds(load, 12)
        path = commit(out, stream)
        found = refusal(path, against, load.encoders, POLICY, 2, early=load)
        assert found == refusal(path, against, load.encoders, POLICY), index
        assert not any(p.is_alive() for p in load.processes)


def test_a_stream_whose_episodes_are_not_together_is_read_as_before(
    tmp_path: Path, started: list[EarlyLoad]
) -> None:
    text, manifest = stream_of(examples_of())
    lines = text.splitlines(keepends=True)
    apart = "".join([*lines[1:], lines[0]])
    manifest = {**manifest, "stream_sha256": sha256_hex(apart.encode())}
    coded = encoders()
    load = begin(started, SpoolDirectory(tmp_path), coded)
    for episode, body in bodies(text).items():
        spool(tmp_path, 1, episode, body)
    holds(load, 12)
    path = commit(tmp_path, apart)
    same(
        trajectories(path, manifest, coded, POLICY, 2, early=load),
        trajectories(apart, manifest, coded, POLICY),
    )
    assert load.report is not None
    assert (load.report.used, load.report.loaded) == (0, {"apart": 12})


def test_the_workers_end_with_the_driver_also_when_it_is_killed(tmp_path: Path) -> None:
    script = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from areneon_ml.learner.early import EarlyLoad, SpoolDirectory\n"
        "from tests.ml.learner.test_parallel import encoders\n"
        "source = SpoolDirectory(Path(sys.argv[1]))\n"
        "load = EarlyLoad.start(source, encoders(), workers=2, limit_mb=64)\n"
        "load.held()\n"
        "print(*[p.pid for p in load.processes], flush=True)\n"
        "time.sleep(600)\n"
    )
    driver = subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path)], cwd=ROOT, stdout=subprocess.PIPE, text=True
    )
    try:
        assert driver.stdout is not None
        pids = [int(p) for p in driver.stdout.readline().split()]
        assert len(pids) == 2
        assert all(running(p) for p in pids)
    finally:
        driver.kill()
        driver.communicate()
    until(lambda: not any(running(p) for p in pids))


def running(pid: int) -> bool:
    """Whether a process still runs: one that ended and is not reaped yet does not."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


def test_closing_ends_the_workers_at_any_time_and_twice(tmp_path: Path) -> None:
    load = EarlyLoad.start(SpoolDirectory(tmp_path), encoders(), workers=2, limit_mb=64)
    assert load is not None
    load.close()
    load.close()
    assert not any(p.is_alive() for p in load.processes)


def test_no_early_load_without_fork_or_without_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = SpoolDirectory(tmp_path)
    assert EarlyLoad.start(source, encoders(), workers=0, limit_mb=64) is None
    monkeypatch.setattr(multiprocessing, "get_all_start_methods", lambda: ["spawn"])
    assert EarlyLoad.start(source, encoders(), workers=2, limit_mb=64) is None


def test_the_spool_format_is_the_one_the_play_side_writes() -> None:
    source = (ROOT / "packages/showdown-bridge/src/training-loader.ts").read_text()
    found = re.search(r'const SPOOL_FORMAT = "([^"]+)"', source)
    assert found is not None
    assert found.group(1) == early.SPOOL_FORMAT


def test_the_spans_cover_the_file_one_for_each_run_of_an_episode(tmp_path: Path) -> None:
    text, manifest = stream_of(examples_of())
    path, manifest = write(tmp_path, text, manifest)
    data = path.read_bytes()
    spans = stream_episodes(path, manifest)
    assert [s.episode for s in spans] == manifest["episode_hashes"]
    assert [data[s.start : s.end].decode() for s in spans] == list(bodies(text).values())
    assert [s.start for s in spans[1:]] == [s.end for s in spans[:-1]]
    assert [s.first for s in spans] == [data[: s.start].count(b"\n") + 1 for s in spans]
    # The first Episode's first line moved to the end: that Episode has two spans.
    lines = text.splitlines(keepends=True)
    apart = "".join([*lines[1:], lines[0]])
    path.write_text(apart)
    spans = stream_episodes(path, {**manifest, "stream_sha256": sha256_hex(apart.encode())})
    assert spans[0].episode == spans[-1].episode
    path.write_text("")
    empty = {**manifest, "stream_sha256": sha256_hex(b"")}
    with pytest.raises(TrainingStreamError, match="must end with a newline"):
        stream_episodes(path, empty)


# ---- the worker's own steps, in this process ----


def keeper(source: Any, limit: int = 1 << 30, index: int = 0, workers: int = 1) -> early._Keeper:
    return early._Keeper(source, encoders(), early.Options(), index, workers, limit)


def test_a_worker_takes_only_its_own_episodes_and_one_at_a_time(tmp_path: Path) -> None:
    text, _ = stream_of(examples_of())
    for episode, body in bodies(text).items():
        spool(tmp_path, 1, episode, body)
    both = [keeper(SpoolDirectory(tmp_path), index=i, workers=2) for i in range(2)]
    for one in both:
        turns = 0
        while one.turn():
            turns += 1
        assert turns == len(one.kept)
    names = [{episode for _, episode in one.kept} for one in both]
    assert names[0] | names[1] == set(bodies(text))
    assert not names[0] & names[1]


def test_a_worker_works_through_what_it_saw_before_it_looks_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text, _ = stream_of(examples_of())
    for episode, body in bodies(text).items():
        spool(tmp_path, 1, episode, body)
    source = SpoolDirectory(tmp_path)
    looks: list[float] = []
    real = source.look
    now = [0.0]
    monkeypatch.setattr(early, "_now", lambda: now[0])

    def look() -> Look:
        looks.append(now[0])
        return real()

    monkeypatch.setattr(source, "look", look)
    one = keeper(source)
    for _ in range(6):
        assert one.turn()
    assert looks == [0.0]
    now[0] += early.LOOK_SECONDS  # but a voided attempt is seen in time
    commit(tmp_path, "").unlink()
    assert one.turn() is False
    assert one.held() == early.Held()


def test_a_worker_answers_with_the_reason_for_every_episode_it_cannot_give(tmp_path: Path) -> None:
    text, _ = stream_of(examples_of())
    parts = list(bodies(text).items())
    for episode, body in parts[:3]:
        spool(tmp_path, 1, episode, body)
    one = keeper(SpoolDirectory(tmp_path))
    while one.turn():
        pass
    waiting = spool(tmp_path, 1, *parts[3])
    one.look()
    waiting.unlink()  # seen, and gone before its turn
    assert one.turn() is False
    path = tmp_path / "stream.jsonl"
    path.write_bytes(text.encode())
    at = 0
    asked = []
    for episode, body in parts[:5]:
        asked.append((episode, at, at + len(body.encode())))
        at = asked[-1][2]
    asked[0] = (asked[0][0], asked[0][1], asked[0][2] - 1)  # not the same bytes
    given, reasons = one.answer(str(path), asked)
    assert [episode for _, episode in given] == [parts[1][0], parts[2][0]]
    assert reasons == {parts[0][0]: "changed", parts[3][0]: "unfinished", parts[4][0]: "missing"}


def test_a_worker_whose_source_fails_ends_and_names_only_the_class(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], started: list[EarlyLoad]
) -> None:
    class Broken(Units):
        def look(self) -> Look:
            raise RuntimeError("a value nobody should print")

    load = begin(started, Broken({}), encoders(), workers=1)
    load.processes[0].join(WAIT)
    assert load.processes[0].exitcode == 1
    printed = capfd.readouterr().err
    assert "RuntimeError" in printed
    assert "nobody" not in printed
    text, manifest = stream_of(examples_of())
    path, manifest = write(tmp_path, text, manifest)
    same(
        trajectories(path, manifest, load.encoders, POLICY, 2, early=load),
        trajectories(text, manifest, load.encoders, POLICY),
    )
    assert load.report is not None
    assert load.report.loaded == {"worker": 12}


def test_the_threads_of_torch_in_this_process_are_left_alone(
    tmp_path: Path, started: list[EarlyLoad]
) -> None:
    before = torch.get_num_threads()
    begin(started, SpoolDirectory(tmp_path), encoders()).held()
    assert torch.get_num_threads() == before


def drained(one: early._Keeper) -> early._Keeper:
    while one.turn():
        pass
    return one


def test_a_worker_keeps_a_reason_and_no_data_for_what_does_not_pass(tmp_path: Path) -> None:
    text, _ = stream_of(examples_of())
    parts = list(bodies(text).items())

    def unreadable(example: dict[str, Any]) -> None:
        example["observation"]["log"].append("|no-such-line|")

    lines = parts[2][1].splitlines()
    spool(tmp_path, 1, parts[0][0], parts[0][1], episode_hash="0" * 64)
    spool(tmp_path, 1, parts[1][0], parts[2][1])  # another Episode's lines
    spool(tmp_path, 1, parts[2][0], damaged(lines[0], unreadable) + "\n")
    (tmp_path / "attempts/1/spool" / f"{parts[3][0]}.jsonl").write_text("no header")
    one = drained(keeper(SpoolDirectory(tmp_path)))
    assert one.kept == {}
    assert set(one.reasons.values()) == {"refused"}
    assert one.errors == {
        ("1", parts[0][0]): "EarlyLoadError",
        ("1", parts[1][0]): "TrainingStreamError",
        ("1", parts[2][0]): "UnknownLineError",
        ("1", parts[3][0]): "EarlyLoadError",
    }
    assert one.held() == early.Held(refused=4)


def test_a_worker_over_its_limit_encodes_no_more_until_the_attempt_is_voided(
    tmp_path: Path,
) -> None:
    text, _ = stream_of(examples_of())
    parts = list(bodies(text).items())
    for episode, body in parts:
        spool(tmp_path, 1, episode, body)
    whole = drained(keeper(SpoolDirectory(tmp_path)))
    one = drained(keeper(SpoolDirectory(tmp_path), limit=whole.bytes // 2))
    held = one.held()
    assert 0 < held.bytes <= whole.bytes // 2
    assert held.bytes == sum(len(blob) for _, blob in one.kept.values() if blob is not None)
    keys, blobs, _ = one.give()
    assert (len(keys), sum(map(len, blobs))) == (held.episodes, held.bytes)
    assert one.held() == held  # what the driver has counts as well
    assert held.episodes + held.over_limit == len(parts)
    commit(tmp_path, "").unlink()
    assert one.turn() is False
    assert (one.held(), one.reasons, one.kept) == (early.Held(), {}, {})
    new, bodies_of_them, dropped = one.give()
    assert (new, bodies_of_them, sorted(dropped)) == ([], [], sorted(keys))  # told once
    assert one.give() == ([], [], [])
    spool(tmp_path, 2, *parts[0])
    assert drained(one).held().episodes == 1


def test_a_worker_serves_until_it_is_asked_and_then_hands_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # This process keeps its signals, its priority and its threads.
    monkeypatch.setattr(early, "set_pdeathsig", lambda: None)
    monkeypatch.setattr(os, "nice", lambda _by: 0)
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    monkeypatch.setattr(torch, "set_num_threads", lambda _n: None)
    monkeypatch.setattr(early, "LOOK_SECONDS", 0.01)
    text, _ = stream_of(examples_of(episodes=[(0, "p1")]))
    ((episode, body),) = bodies(text).items()
    spool(tmp_path, 1, episode, body)
    path = tmp_path / "stream.jsonl"
    path.write_text(text)
    ours, theirs = multiprocessing.Pipe()
    ours.send_bytes(b"null")
    ask = {"path": str(path), "episodes": [[episode, 0, len(body)]], "finish_s": 0.0}
    ours.send_bytes(json.dumps(ask).encode())
    with ThreadPoolExecutor(1) as pool:  # a result is larger than the pipe holds
        answers = pool.submit(lambda: [ours.recv_bytes() for _ in range(3)])
        early._serve(keeper(SpoolDirectory(tmp_path)), theirs, os.getppid())
        held, answer, blob = answers.result(WAIT)
    assert json.loads(held)["episodes"] == 1
    head = json.loads(answer)
    assert (head["given"], head["sent"]) == ([["1", episode]], [True])
    assert (head["reasons"], head["errors"]) == ({}, {})
    piece = parallel.unpack_piece(blob)
    assert piece.collected.order == [episode]
    early._serve(keeper(SpoolDirectory(tmp_path)), theirs, -1)  # its parent is gone: it ends
    ours.close()
    with pytest.raises(SystemExit):
        early._serve(keeper(SpoolDirectory(tmp_path)), theirs, os.getppid())
    assert "an early load worker ended: " in capsys.readouterr().err


def test_the_comparing_process_answers_with_the_digest_of_every_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(early, "set_pdeathsig", lambda: None)
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    text, manifest = stream_of(examples_of())
    path, manifest = write(tmp_path, text, manifest)
    ours, theirs = multiprocessing.Pipe()
    ask = {"path": str(path), "manifest": manifest, "private_pool": False}
    ours.send_bytes(json.dumps(ask).encode())
    early._serve_digests(theirs, os.getppid())
    answer = json.loads(ours.recv_bytes())
    assert {span["episode"]: digest for span, digest in answer} == {
        episode: sha256_hex(body.encode()) for episode, body in bodies(text).items()
    }
    early._serve_digests(theirs, -1)  # its parent is gone: it ends
    path.write_text(text[:-1])  # not the TrainingSet's bytes: no answer
    ours.send_bytes(json.dumps(ask).encode())
    with pytest.raises(SystemExit):
        early._serve_digests(theirs, os.getppid())
    assert not ours.poll()
    said = capsys.readouterr().err
    assert said == "the comparison with the stream ended: TrainingStreamError\n"


def test_a_worker_lost_while_it_hands_over_loses_only_what_it_had_left(
    tmp_path: Path, started: list[EarlyLoad], monkeypatch: pytest.MonkeyPatch
) -> None:
    text, manifest = stream_of(examples_of())
    coded = encoders()
    load = begin(started, SpoolDirectory(tmp_path), coded, workers=1)
    for episode, body in bodies(text).items():
        spool(tmp_path, 1, episode, body)
    holds(load, 12)
    path = commit(tmp_path, text)
    answers = iter(range(100))
    real = early._receive
    # The answer and three results arrive, then nothing more.
    monkeypatch.setattr(early, "_receive", lambda w, c: real(w, c) if next(answers) < 4 else None)
    same(
        trajectories(path, manifest, coded, POLICY, 2, early=load),
        trajectories(text, manifest, coded, POLICY),
    )
    assert load.report is not None
    assert (load.report.used, load.report.loaded) == (3, {"worker": 9})


def test_a_start_that_fails_leaves_no_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = multiprocessing.get_context("fork")
    real = context.Process.start
    begun: list[Any] = []

    def start(process: Any) -> None:
        if begun:
            raise OSError("no more processes")
        begun.append(process)
        real(process)

    monkeypatch.setattr(context.Process, "start", start)
    with pytest.raises(OSError, match="no more processes"):
        EarlyLoad.start(SpoolDirectory(tmp_path), encoders(), workers=2, limit_mb=64)
    assert not begun[0].is_alive()


def played(out: Path, attempt: int, text: str, manifest: dict[str, Any], marker: Path) -> Path:
    """What the play side leaves before its checks: an attempt's stream, and word of it."""
    path = out / "attempts" / str(attempt) / "stream.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    part = marker.with_suffix(".tmp")
    part.write_bytes(jcs({"attempt": attempt, "stream_path": str(path), "training_set": manifest}))
    part.rename(marker)
    return path


def adopt(out: Path, attempt: int) -> Path:
    """The attempt passed its checks: its stream is the generation's."""
    path = out / "stream.jsonl"
    (out / "attempts" / str(attempt) / "stream.jsonl").rename(path)
    shutil.rmtree(out / "attempts")
    return path


@dataclass
class Beside:
    """A set played with early workers that are to read it while its checks run."""

    out: Path
    load: EarlyLoad
    text: str
    manifest: dict[str, Any]
    coded: Any
    marker: Path
    link: Path

    def ready(self) -> bool:
        ahead = self.load._ahead
        return ahead is not None and not ahead._thread.is_alive()

    def found(self, path: Path, processes: int = 2) -> Any:
        return trajectories(path, self.manifest, self.coded, POLICY, processes, early=self.load)

    def plain(self) -> Any:
        return trajectories(self.text, self.manifest, self.coded, POLICY)


@pytest.fixture
def beside(tmp_path: Path, started: list[EarlyLoad]) -> Beside:
    text, manifest = stream_of(examples_of())
    coded = encoders()
    out = tmp_path / "out"
    out.mkdir()
    marker, link = tmp_path / ".played.json", tmp_path / ".stream.jsonl"
    marker.write_text("left by a killed run")
    link.write_text("left by a killed run")
    load = begin(started, SpoolDirectory(out), coded)
    load.follow(Follow(marker, link))
    return Beside(out, load, text, manifest, coded, marker, link)


def forbid_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: Any, **__: Any) -> Any:
        raise AssertionError("a process was started to read the stream")

    monkeypatch.setattr(parallel, "run_pieces", fail)


def test_a_stream_read_beside_the_checks_gives_the_serial_trajectories(
    beside: Beside, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log = tmp_path / "phases.jsonl"
    monkeypatch.setenv("ARENEON_PHASE_LOG", str(log))
    forbid_processes(monkeypatch)
    for episode, body in bodies(beside.text).items():
        spool(beside.out, 1, episode, body)  # not awaited: the workers finish them first
    played(beside.out, 1, beside.text, beside.manifest, beside.marker)
    until(beside.ready)
    path = adopt(beside.out, 1)
    # Nothing is read twice: the workers have ended, and the stream is not opened again.
    monkeypatch.setattr(early, "stream_episodes", None)
    same(beside.found(path), beside.plain())
    report = beside.load.report
    assert report is not None
    assert (report.episodes, report.used, report.loaded) == (12, 12, {})
    assert "12 of 12 Episodes were ready, loaded beside the checks" in report.words()
    assert "beside" not in report.record()
    assert not beside.marker.exists()
    assert not beside.link.exists()
    assert [json.loads(line)["phase"] for line in log.read_text().splitlines()] == ["load_beside"]


def test_what_the_workers_did_not_have_is_read_in_the_load_phase(beside: Beside) -> None:
    for episode, body in list(bodies(beside.text).items())[:7]:
        spool(beside.out, 1, episode, body)
    played(beside.out, 1, beside.text, beside.manifest, beside.marker)
    until(beside.ready)
    same(beside.found(adopt(beside.out, 1)), beside.plain())
    report = beside.load.report
    assert report is not None
    assert (report.used, report.loaded) == (7, {"missing": 5})


def test_the_load_phase_waits_for_a_read_under_way(
    beside: Beside, monkeypatch: pytest.MonkeyPatch
) -> None:
    real, entered, go = stream_episodes, threading.Event(), threading.Event()

    def slow(*args: Any) -> Any:
        entered.set()
        assert go.wait(WAIT)
        return real(*args)

    monkeypatch.setattr(early, "stream_episodes", slow)
    for episode, body in bodies(beside.text).items():
        spool(beside.out, 1, episode, body)
    played(beside.out, 1, beside.text, beside.manifest, beside.marker)
    assert entered.wait(WAIT)
    path = adopt(beside.out, 1)  # moved while it is read
    threading.Timer(0.2, go.set).start()
    same(beside.found(path), beside.plain())
    assert beside.load.report is not None
    assert beside.load.report.beside


def test_the_stream_of_a_voided_attempt_is_never_used(beside: Beside) -> None:
    for episode, body in bodies(beside.text).items():
        spool(beside.out, 1, episode, body)
    played(beside.out, 1, beside.text, beside.manifest, beside.marker)
    until(beside.ready)
    shutil.rmtree(beside.out / "attempts" / "1")
    # The second attempt has the same bytes, but it is another file: it is read itself.
    played(beside.out, 2, beside.text, beside.manifest, beside.marker)
    same(beside.found(adopt(beside.out, 2)), beside.plain())
    report = beside.load.report
    assert report is not None
    assert not report.beside
    assert (report.used, report.loaded) == (0, {"worker": 12})


def test_another_training_set_than_the_one_read_is_not_answered_from_it(beside: Beside) -> None:
    for episode, body in bodies(beside.text).items():
        spool(beside.out, 1, episode, body)
    played(beside.out, 1, beside.text, beside.manifest, beside.marker)
    until(beside.ready)
    path = adopt(beside.out, 1)
    beside.manifest = {**beside.manifest, "stream_sha256": "0" * 64}
    with pytest.raises(LearnerDataError):
        beside.found(path)


def test_word_that_cannot_be_read_costs_time_and_nothing_else(
    beside: Beside, capfd: pytest.CaptureFixture[str]
) -> None:
    beside.marker.write_text("{")
    until(beside.ready)
    for episode, body in bodies(beside.text).items():
        spool(beside.out, 1, episode, body)
    holds(beside.load, 12)
    same(beside.found(commit(beside.out, beside.text)), beside.plain())
    assert beside.load.report is not None
    assert (beside.load.report.used, beside.load.report.beside) == (12, False)
    assert "loading beside the checks ended: JSONDecodeError\n" in capfd.readouterr().err


def test_a_stream_that_is_refused_is_refused_in_the_load_phase_in_the_plain_words(
    beside: Beside, capfd: pytest.CaptureFixture[str]
) -> None:
    played(beside.out, 1, beside.text[:-1], beside.manifest, beside.marker)
    until(beside.ready)
    path = adopt(beside.out, 1)
    said = refusal(path, beside.manifest, beside.coded, POLICY, 2, early=beside.load)
    assert said == refusal(path, beside.manifest, beside.coded, POLICY)
    assert "loading beside the checks ended: LearnerDataError\n" in capfd.readouterr().err


def test_a_play_without_word_of_a_stream_is_read_as_before(beside: Beside) -> None:
    for episode, body in bodies(beside.text).items():
        spool(beside.out, 1, episode, body)
    holds(beside.load, 12)
    same(beside.found(commit(beside.out, beside.text)), beside.plain())
    assert beside.load.report is not None
    assert (beside.load.report.used, beside.load.report.beside) == (12, False)


def test_closing_ends_a_read_under_way_and_leaves_no_file(beside: Beside) -> None:
    for episode, body in bodies(beside.text).items():
        spool(beside.out, 1, episode, body)
    for process in beside.load.processes:
        assert process.pid is not None
        os.kill(process.pid, signal.SIGSTOP)  # they never answer
    played(beside.out, 1, beside.text, beside.manifest, beside.marker)
    until(beside.link.exists)
    began = time.monotonic()
    beside.load.close()
    assert time.monotonic() - began < early.ANSWER_SECONDS / 2
    assert beside.ready()
    assert not beside.marker.exists()
    assert not beside.link.exists()


@dataclass
class Early:
    """A set whose update is to begin when its last game is finished, before its stream is there."""

    beside: Beside
    finished: Path
    given: list[Any]
    voided: list[bool]

    def finish(self) -> None:
        """Every game is played: their Episodes are there, and word of them."""
        found = bodies(self.beside.text)
        for episode, body in found.items():
            spool(self.beside.out, 1, episode, body)
        part = self.finished.with_suffix(".tmp")
        where = str(self.beside.out / "attempts" / "1" / "spool")
        part.write_bytes(jcs({"attempt": 1, "spool": where, "episodes": list(found)}))
        part.rename(self.finished)

    def play(self) -> None:
        one = self.beside
        played(one.out, 1, one.text, one.manifest, one.marker)


def before_stream(  # noqa: PLR0913, PLR0917
    tmp_path: Path,
    started: list[EarlyLoad],
    take_over: bool,
    workers: int = 2,
    may_begin: threading.Event | None = None,
    stream_only: bool = False,
) -> Early:
    text, manifest = stream_of(examples_of())
    coded = encoders()
    out = tmp_path / "out"
    out.mkdir()
    marker, link = tmp_path / ".played.json", tmp_path / ".stream.jsonl"
    finished = tmp_path / ".finished.json"
    load = begin(started, SpoolDirectory(out), coded, workers=workers)
    made = Early(Beside(out, load, text, manifest, coded, marker, link), finished, [], [])
    games = Follow(finished, tmp_path / ".episode.jsonl")
    load.follow(
        Follow(marker, link),
        made.given.append,
        lambda: made.voided.append(True),
        None if stream_only else games,
        take_over,
        may_begin,
    )
    return made


@pytest.mark.parametrize("stream_only", [False, True])
def test_results_are_loaded_but_not_given_away_before_that_is_allowed(
    tmp_path: Path, started: list[EarlyLoad], stream_only: bool
) -> None:
    """The whole play may have ended by then, and its attempt's directory is gone."""
    may_begin = threading.Event()
    made = before_stream(
        tmp_path, started, not stream_only, may_begin=may_begin, stream_only=stream_only
    )
    made.finish()
    made.play()
    load = made.beside.load
    until(lambda: load._over == len(load.processes))
    until(made.beside.link.exists)
    path = adopt(made.beside.out, 1)
    time.sleep(3 * early.MARKER_SECONDS)
    assert made.given == []
    may_begin.set()
    until(lambda: made.given != [])
    found = made.beside.found(path)
    assert made.given[0] is found
    same(found, made.beside.plain())
    assert made.voided == []


def test_a_load_that_ends_before_its_results_may_be_given_away_keeps_them(
    tmp_path: Path, started: list[EarlyLoad]
) -> None:
    made = before_stream(tmp_path, started, True, may_begin=threading.Event())
    made.finish()
    load = made.beside.load
    until(lambda: load._over == len(load.processes))
    load.close()
    assert made.given == []
    assert not any(thread.name == "load-beside" for thread in threading.enumerate())


def test_a_play_that_ends_before_the_results_are_here_throws_nothing_away(
    tmp_path: Path, started: list[EarlyLoad], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The generation takes the attempt's stream away by a move, and its directory goes."""
    go_on = threading.Event()
    real = EarlyLoad._read_games

    def slow(self: EarlyLoad, episodes: list[str]) -> Any:
        assert go_on.wait(30)
        return real(self, episodes)

    monkeypatch.setattr(EarlyLoad, "_read_games", slow)
    forbid_processes(monkeypatch)
    made = before_stream(tmp_path, started, False)
    made.finish()
    until((tmp_path / ".episode.jsonl").exists)
    holds(made.beside.load, 12)
    made.play()
    until(made.beside.link.exists)
    path = adopt(made.beside.out, 1)
    go_on.set()
    found = made.beside.found(path)
    same(found, made.beside.plain())
    assert len(made.given) == 1
    assert made.given[0] is found
    assert made.voided == []
    assert not any(thread.name == "keep-stream" for thread in threading.enumerate())


def test_an_attempt_voided_before_the_results_are_here_still_counts_for_nothing(
    tmp_path: Path, started: list[EarlyLoad], monkeypatch: pytest.MonkeyPatch
) -> None:
    go_on = threading.Event()
    real = EarlyLoad._read_games

    def slow(self: EarlyLoad, episodes: list[str]) -> Any:
        assert go_on.wait(30)
        return real(self, episodes)

    monkeypatch.setattr(EarlyLoad, "_read_games", slow)
    made = before_stream(tmp_path, started, False)
    made.finish()
    until((tmp_path / ".episode.jsonl").exists)
    holds(made.beside.load, 12)
    made.play()
    until(made.beside.link.exists)
    shutil.rmtree(made.beside.out / "attempts" / "1")
    go_on.set()
    until(made.beside.ready)
    assert made.given == made.voided == []  # the workers have dropped its results themselves
    played(made.beside.out, 2, made.beside.text, made.beside.manifest, made.beside.marker)
    path = adopt(made.beside.out, 2)
    found = made.beside.found(path)
    same(found, made.beside.plain())
    assert made.beside.load.report is not None
    assert not made.beside.load.report.beside


@pytest.mark.parametrize(("take_over", "workers"), [(False, 2), (True, 1), (True, 2), (True, 5)])
def test_results_come_over_while_the_workers_still_encode(
    tmp_path: Path,
    started: list[EarlyLoad],
    monkeypatch: pytest.MonkeyPatch,
    take_over: bool,
    workers: int,
) -> None:
    """After the last game as well: unpacking begins with the first result, not after the last."""
    monkeypatch.setattr(early, "TAKE_SECONDS", 1000.0)  # so nothing came over during the games
    real_encode, real_send = early._Keeper._encode, early._send

    def encode(self: early._Keeper, key: Any, body: bytes) -> None:
        time.sleep(0.1)
        real_encode(self, key, body)

    made: list[Early] = []
    here: list[int] = []
    shares: list[int] = []

    def send(worker: Any, connection: Any, message: Any) -> bool:
        if isinstance(message, dict) and "give" in message:
            shares.append(len(made[0].beside.load._taken))
        if isinstance(message, dict) and "ready" in message:
            here.append(len(made[0].beside.load._taken))
        return real_send(worker, connection, message)

    monkeypatch.setattr(early._Keeper, "_encode", encode)
    monkeypatch.setattr(early, "_send", send)
    made.append(before_stream(tmp_path, started, take_over, workers))
    made[0].finish()
    until(lambda: bool(made[0].given))
    assert set(here) == ({12} if take_over else {0})
    assert any(0 < n < 12 for n in shares) is take_over
    made[0].play()
    until(made[0].beside.link.exists)
    same(made[0].beside.found(adopt(made[0].beside.out, 1)), made[0].beside.plain())
    assert made[0].voided == []


def test_a_slow_machine_has_time_as_long_as_results_come(
    tmp_path: Path, started: list[EarlyLoad], monkeypatch: pytest.MonkeyPatch
) -> None:
    """One worker needs far longer for all the games than the longest wait for one result."""
    real = early._Keeper._encode

    def encode(self: early._Keeper, key: Any, body: bytes) -> None:
        time.sleep(0.25)
        real(self, key, body)

    monkeypatch.setattr(early._Keeper, "_encode", encode)
    monkeypatch.setattr(early, "FINISH_SECONDS", 1.0)
    made = before_stream(tmp_path, started, True, 1)
    made.finish()
    until(lambda: bool(made.given))
    made.play()
    until(made.beside.link.exists)
    found = made.beside.found(adopt(made.beside.out, 1))
    assert found is made.given[0]
    same(found, made.beside.plain())


def test_a_game_that_is_refused_does_not_keep_the_taking_over_waiting(
    tmp_path: Path, started: list[EarlyLoad]
) -> None:
    made = before_stream(tmp_path, started, True)
    first = next(iter(bodies(made.beside.text)))
    made.finish()
    spool(made.beside.out, 1, first, "{}\n")
    began = time.monotonic()
    made.play()
    path = adopt(made.beside.out, 1)
    same(made.beside.found(path), made.beside.plain())
    assert time.monotonic() - began < early.FINISH_SECONDS / 2
