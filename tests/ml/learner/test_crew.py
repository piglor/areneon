"""``Crew``: the early load workers of a run, forked once and given one generation after another.
What they answer is what workers forked for that generation answer."""

from __future__ import annotations

import gc
import json
import multiprocessing
import os
import signal
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.learner import early, parallel
from areneon_ml.learner.data import LearnerDataError, trajectories
from areneon_ml.learner.early import Crew, EarlyLoad, SpoolDirectory
from areneon_ml.learner.room import Room

from tests.ml.learner.support import POLICY, stream_of
from tests.ml.learner.test_early import WAIT, bodies, commit, holds, spool
from tests.ml.learner.test_parallel import encoders, examples_of, same


@pytest.fixture(autouse=True)
def often(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallel, "MIN_PIECE_BYTES", 1)
    monkeypatch.setattr(early, "LOOK_SECONDS", 0.02)


@pytest.fixture
def crew() -> Iterator[Crew]:
    found = Crew()
    yield found
    found.end()


def pids(load: EarlyLoad) -> list[int | None]:
    return [process.pid for process in load.processes]


def begin(crew: Crew, out: Path, coded: Any, **options: Any) -> EarlyLoad:
    out.mkdir(exist_ok=True)
    load = EarlyLoad.start(
        SpoolDirectory(out), coded, **{"workers": 2, "limit_mb": 64, **options}, crew=crew
    )
    assert load is not None
    return load


def play(load: EarlyLoad, out: Path, games: list[tuple[int, str]]) -> None:
    """One generation: its games finish, their stream is written, the load phase reads it."""
    text, manifest = stream_of(examples_of(episodes=games))
    for episode, body in bodies(text).items():
        spool(out, 1, episode, body)
    holds(load, len(games))
    path = commit(out, text)
    found = trajectories(path, manifest, load.encoders, POLICY, 2, early=load)
    same(found, trajectories(text, manifest, load.encoders, POLICY))
    assert load.report is not None
    assert (load.report.used, load.report.loaded) == (len(games), {})


ONE = [(0, "p1"), (0, "p2"), (1, "p1")]
TWO = [(2, "p1"), (3, "p1"), (3, "p2"), (4, "p2")]


def test_the_same_workers_serve_one_generation_after_another(tmp_path: Path, crew: Crew) -> None:
    coded = encoders()
    first = begin(crew, tmp_path / "1", coded)
    workers = pids(first)
    play(first, tmp_path / "1", ONE)
    assert first.processes == []  # they are the crew's again
    second = begin(crew, tmp_path / "2", coded)
    assert pids(second) == workers
    play(second, tmp_path / "2", TWO)
    first.close()  # nothing of it is left: the workers are not touched
    third = begin(crew, tmp_path / "3", coded)
    assert pids(third) == workers
    processes = list(third.processes)
    third.close()  # before they have handed over: nobody knows what they would answer
    assert not any(process.is_alive() for process in processes)


def test_the_processor_time_is_that_of_the_generation(tmp_path: Path, crew: Crew) -> None:
    coded = encoders()
    spent = []
    for number in range(4):
        load = begin(crew, tmp_path / str(number), coded, workers=1)
        play(load, tmp_path / str(number), ONE)
        assert load.report is not None
        spent.append(load.report.cpu_ms)
    # Counted from the fork on, the last would hold all of them.
    assert spent[-1] < sum(spent[:-1])


@pytest.mark.parametrize("change", ["encoders", "workers", "limit_mb", "shaping"])
def test_workers_made_for_something_else_are_not_used_again(
    tmp_path: Path, crew: Crew, change: str
) -> None:
    coded = encoders()
    first = begin(crew, tmp_path / "1", coded)
    processes = list(first.processes)
    play(first, tmp_path / "1", ONE)
    options: dict[str, dict[str, Any]] = {
        "workers": {"workers": 3},
        "limit_mb": {"limit_mb": 32},
        "shaping": {"shaping": True},
    }
    second = begin(
        crew,
        tmp_path / "2",
        encoders() if change == "encoders" else coded,
        **options.get(change, {}),
    )
    assert not any(process.is_alive() for process in processes)
    assert not set(pids(second)) & {process.pid for process in processes}
    second.close()


@pytest.mark.parametrize("how", ["killed", "stopped"])
def test_a_worker_lost_between_two_generations_means_new_ones(
    tmp_path: Path, crew: Crew, how: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    coded = encoders()
    first = begin(crew, tmp_path / "1", coded)
    processes = list(first.processes)
    play(first, tmp_path / "1", ONE)
    pid = processes[1].pid
    assert pid is not None
    if how == "killed":
        os.kill(pid, signal.SIGKILL)
        processes[1].join()
    else:
        os.kill(pid, signal.SIGSTOP)
        monkeypatch.setattr(early, "ANSWER_SECONDS", 0.2)
    second = begin(crew, tmp_path / "2", coded)
    monkeypatch.undo()
    assert not any(process.is_alive() for process in processes)
    play(second, tmp_path / "2", TWO)


def test_workers_that_did_not_hand_over_are_not_kept(tmp_path: Path, crew: Crew) -> None:
    text, manifest = stream_of(examples_of(episodes=ONE))
    load = begin(crew, tmp_path, encoders())
    processes = list(load.processes)
    (tmp_path / "stream.jsonl").write_text(text)
    with pytest.raises(LearnerDataError):
        trajectories(
            tmp_path / "stream.jsonl",
            {**manifest, "learner_ready": False},
            load.encoders,
            POLICY,
            early=load,
        )
    assert not any(process.is_alive() for process in processes)


def test_the_crew_ends_its_workers_also_twice(tmp_path: Path, crew: Crew) -> None:
    load = begin(crew, tmp_path, encoders())
    processes = list(load.processes)
    play(load, tmp_path, ONE)
    assert all(process.is_alive() for process in processes)
    crew.end()
    crew.end()
    assert not any(process.is_alive() for process in processes)


def served(monkeypatch: pytest.MonkeyPatch) -> None:
    """This process acts as a worker: it keeps its signals, its priority and its threads."""
    monkeypatch.setattr(early, "set_pdeathsig", lambda: None)
    monkeypatch.setattr(os, "nice", lambda _by: 0)
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    monkeypatch.setattr(torch, "set_num_threads", lambda _n: None)
    monkeypatch.setattr(gc, "freeze", lambda: None)


def keeper(out: Path) -> early._Keeper:
    return early._Keeper(SpoolDirectory(out), encoders(), early.Options(), 0, 1, 1 << 30)


def test_a_kept_worker_takes_the_next_generation_and_ends_at_any_other_word(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served(monkeypatch)
    ours, theirs = multiprocessing.Pipe()
    done = json.dumps({"path": None, "episodes": [], "finish_s": 0.0}).encode()
    ours.send_bytes(done)
    ours.send_bytes(b'{"next": true}')
    ours.send(SpoolDirectory(tmp_path / "2"))
    ours.send_bytes(b"null")  # how much it holds: an answer of a worker in its generation
    ours.send_bytes(done)
    ours.send_bytes(b"null")  # between two generations it is no question
    early._serve(keeper(tmp_path / "1"), theirs, os.getppid(), keep=True)
    answers = [json.loads(ours.recv_bytes()) for _ in range(4)]
    assert answers[1] is True
    assert answers[2]["episodes"] == 0
    assert answers[0]["given"] == answers[3]["given"] == []
    assert not ours.poll()


def test_a_kept_worker_ends_with_its_parent_while_it_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served(monkeypatch)
    ours, theirs = multiprocessing.Pipe()
    ours.send_bytes(json.dumps({"path": None, "episodes": [], "finish_s": 0.0}).encode())
    parents = iter([7, 7, 1])
    monkeypatch.setattr(os, "getppid", lambda: next(parents))
    early._serve(keeper(tmp_path), theirs, 7, keep=True)
    assert json.loads(ours.recv_bytes())["given"] == []


def test_the_comparing_process_is_kept_as_well_and_replaced_when_it_has_ended(
    tmp_path: Path, crew: Crew
) -> None:
    coded = encoders()
    seen: list[int | None] = []
    for number in range(3):
        out = tmp_path / str(number)
        load = begin(crew, out, coded)
        text, manifest = stream_of(examples_of(episodes=ONE))
        names = [out.parent / f"{kind}{number}" for kind in ("w", "l", "W", "L")]
        load.follow(early.Follow(*names[:2]), lambda _games: None, None, early.Follow(*names[2:]))
        assert load._reader is not None
        seen.append(load._reader[0].pid)
        for episode, body in bodies(text).items():
            spool(out, 1, episode, body)
        episodes = sorted(bodies(text))
        word = {"episodes": episodes, "spool": str(out / "attempts" / "1" / "spool")}
        names[2].with_suffix(".tmp").write_text(json.dumps(word))
        names[2].with_suffix(".tmp").rename(names[2])
        path = tmp_path / f"stream{number}.jsonl"
        path.write_text(text)
        part = names[0].with_suffix(".tmp")
        part.write_text(json.dumps({"stream_path": str(path), "training_set": manifest}))
        part.rename(names[0])
        deadline = time.monotonic() + WAIT
        assert load._ahead is not None
        while load._ahead._found is None:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        reader = load._reader[0]
        found = trajectories(path, manifest, coded, POLICY, 2, early=load)
        same(found, trajectories(text, manifest, coded, POLICY))
        assert reader.is_alive()
        if number == 1:
            reader.kill()
            reader.join()
    assert seen[0] == seen[1] != seen[2]


def test_an_error_while_the_workers_are_asked_leaves_them_to_the_crew(
    tmp_path: Path, crew: Crew, monkeypatch: pytest.MonkeyPatch
) -> None:
    coded = encoders()
    first = begin(crew, tmp_path / "1", coded)
    processes = list(first.processes)
    play(first, tmp_path / "1", ONE)

    def stop(*_: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(early, "_receive", stop)
    with pytest.raises(KeyboardInterrupt):
        begin(crew, tmp_path / "2", coded)
    crew.end()
    assert not any(process.is_alive() for process in processes)


def test_a_comparing_process_whose_answer_was_not_read_is_ended(
    tmp_path: Path, crew: Crew, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = begin(crew, tmp_path, encoders())
    load._reader = process, _ = load._start_reader()
    assert process.pid is not None
    os.kill(process.pid, signal.SIGSTOP)  # it does not end by itself

    def no_memory(*_: Any) -> None:
        raise MemoryError

    monkeypatch.setattr(early, "_receive", no_memory)
    with pytest.raises(MemoryError):
        load._stream_digests(tmp_path / "stream.jsonl", {})
    process.join(WAIT)
    assert not process.is_alive()
    load.close()


def test_a_worker_drops_what_was_not_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served(monkeypatch)
    ours, theirs = multiprocessing.Pipe()
    ours.send_bytes(json.dumps({"path": None, "episodes": [], "finish_s": 0.0}).encode())
    ours.send_bytes(b"null")
    first = keeper(tmp_path)
    early._serve(first, theirs, os.getppid(), keep=True)
    assert vars(first) == {}


@pytest.mark.parametrize("kept", [True, False])
def test_shared_results_are_the_same_and_come_from_the_room(
    tmp_path: Path, crew: Crew, kept: bool
) -> None:
    coded = encoders()
    workers = []
    for number, games in enumerate([ONE, TWO, ONE]):
        load = begin(crew if kept else Crew(), tmp_path / str(number), coded, share=True)
        workers.append(pids(load))
        processes = list(load.processes)
        play(load, tmp_path / str(number), games)
        assert load.report is not None
        assert load.report.shared == len(games)
        assert f"{len(games)} results in shared memory" in load.report.words()
        if not kept:
            early._end([(process, multiprocessing.Pipe()[0]) for process in processes])
    assert (workers[0] == workers[1] == workers[2]) is kept


def test_results_still_in_use_are_not_written_over(tmp_path: Path, crew: Crew) -> None:
    coded = encoders()
    text, manifest = stream_of(examples_of(episodes=ONE))
    first = begin(crew, tmp_path / "1", coded, share=True)
    for episode, body in bodies(text).items():
        spool(tmp_path / "1", 1, episode, body)
    holds(first, len(ONE))
    held = trajectories(commit(tmp_path / "1", text), manifest, coded, POLICY, 2, early=first)
    workers = []
    for number, shared in ((2, 0), (3, len(TWO))):
        load = begin(crew, tmp_path / str(number), coded, share=True)
        workers.append(pids(load))
        play(load, tmp_path / str(number), TWO)
        assert load.report is not None
        if number == 2:
            assert load.report.shared is not None
            assert load.report.shared < len(TWO)  # a worker whose room is in use has the pipe
            same(held, trajectories(text, manifest, coded, POLICY))
            del held
        else:
            assert load.report.shared == shared
    assert workers[0] == workers[1]


def test_workers_without_rooms_are_not_used_for_shared_results(tmp_path: Path, crew: Crew) -> None:
    coded = encoders()
    first = begin(crew, tmp_path / "1", coded)
    processes = list(first.processes)
    play(first, tmp_path / "1", ONE)
    assert first.report is not None
    assert "shared" not in first.report.words()
    second = begin(crew, tmp_path / "2", coded, share=True)
    assert not any(process.is_alive() for process in processes)
    play(second, tmp_path / "2", TWO)


def test_a_result_without_room_goes_through_the_pipe(
    tmp_path: Path, crew: Crew, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(early, "Room", lambda _size: Room(1))
    load = begin(crew, tmp_path, encoders(), share=True)
    play(load, tmp_path, ONE)
    assert load.report is not None
    assert load.report.shared == 0


@pytest.mark.parametrize("share", [True, False])
def test_the_comparing_process_goes_with_the_rooms_it_was_forked_with(
    tmp_path: Path, crew: Crew, share: bool
) -> None:
    coded = encoders()
    first = begin(crew, tmp_path / "1", coded, share=share)
    first._reader = reader, _ = first._start_reader()
    workers = list(first.processes)
    play(first, tmp_path / "1", ONE)
    workers[0].kill()
    workers[0].join()
    second = begin(crew, tmp_path / "2", coded, share=share)
    assert not any(process.is_alive() for process in workers)
    assert reader.is_alive() is not share
    play(second, tmp_path / "2", TWO)
