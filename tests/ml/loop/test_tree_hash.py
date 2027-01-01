"""``--hash-beside-training``: a round's files are flushed and hashed while the learner trains.
Only a file nobody has touched since keeps its early hash, so the manifest is the one of today."""

from __future__ import annotations

import hashlib
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.contracts import sha256_hex
from areneon_ml.learner.trainer import Learner
from areneon_ml.loop import layout, tree_hash
from areneon_ml.loop.driver import Loop
from areneon_ml.loop.tree_hash import TreeHash

from tests.ml.loop.test_early_load import CheckedPlayer, beside_loop
from tests.ml.loop.test_layout import build
from tests.ml.loop.test_train_beside import ahead_loop, files, plain

__all__ = ["plain"]
OLD = {"games/a.json": b"one", "games/b.json": b"two", "stream.jsonl": b"three" * 1000}


@pytest.fixture(autouse=True)
def no_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tests' files are new; only one test is about that."""
    monkeypatch.setattr(tree_hash, "RECENT_NS", 0)


def hashed(work: Path) -> dict[str, tuple[tuple[int, ...], str]]:
    running = TreeHash(work)
    try:
        return running.take()
    finally:
        running.close()


def count_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    read: list[str] = []
    real = layout.sha256_file

    def sha256_file(path: Path) -> str:
        read.append(path.name)
        return real(path)

    monkeypatch.setattr(layout, "sha256_file", sha256_file)
    return read


def test_what_was_hashed_early_is_not_read_again_and_the_manifest_is_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for run in ("today", "early"):
        build(tmp_path / run, 1, OLD)
    known = hashed(layout.partial_dir(tmp_path / "early", 1))
    assert {name: digest for name, (_, digest) in known.items()} == {
        name: sha256_hex(data) for name, data in OLD.items()
    }
    for run in ("today", "early"):
        layout.write_file(layout.partial_dir(tmp_path / run, 1) / "learner.bin", b"new")
    plain_target = layout.commit_generation(tmp_path / "today", 1, {"x": 1})
    read = count_reads(monkeypatch)
    target = layout.commit_generation(tmp_path / "early", 1, {"x": 1}, known)
    assert read == ["learner.bin"]
    assert (target / layout.MANIFEST).read_bytes() == (plain_target / layout.MANIFEST).read_bytes()
    layout.verify_generation(target, 1)


def test_a_file_that_changed_since_is_read_again_and_one_that_went_is_not_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = build(tmp_path, 1, OLD)
    known = hashed(work)
    (work / "games/a.json").write_bytes(b"uno")  # as long as before
    (work / "games/b.json").unlink()
    replaced = work / "other"
    replaced.write_bytes(b"THREE" * 1000)
    os.utime(replaced, ns=(known["stream.jsonl"][0][3],) * 2)
    replaced.rename(work / "stream.jsonl")
    read = count_reads(monkeypatch)
    target = layout.commit_generation(tmp_path, 1, {}, known)
    assert sorted(read) == ["a.json", "stream.jsonl"]
    stated = layout.verify_generation(target, 1)["files"]
    assert stated == {
        "games/a.json": sha256_hex(b"uno"),
        "stream.jsonl": sha256_hex(b"THREE" * 1000),
    }


def test_a_file_changed_just_now_is_hashed_when_a_moment_has_passed(tmp_path: Path) -> None:
    work = build(tmp_path, 1, {"a": b"1"})
    moment = 200_000_000
    found = tree_hash.hash_files(work, moment)
    assert found == {"a": (tree_hash.seen((work / "a").stat()), sha256_hex(b"1"))}
    assert time.time_ns() - (work / "a").stat().st_ctime_ns >= moment


def test_a_file_written_while_it_is_hashed_or_not_readable_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = build(tmp_path, 1, OLD)
    (work / "gone").symlink_to(work / "nowhere")
    real = hashlib.file_digest

    def file_digest(handle: Any, name: str) -> Any:
        digest = real(handle, name)
        if handle.name.endswith("a.json"):
            (work / "games/a.json").write_bytes(b"longer")
        return digest

    monkeypatch.setattr(hashlib, "file_digest", file_digest)
    assert sorted(tree_hash.hash_files(work, 0)) == ["games/b.json", "stream.jsonl"]


@pytest.mark.parametrize("how", ["ended", "stopped", "absent"])
def test_a_hashing_process_that_gives_nothing_costs_only_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    work = build(tmp_path, 1, OLD)
    monkeypatch.setattr(tree_hash, "TAKE_SECONDS", 0.5)
    if how == "absent":
        monkeypatch.setattr(sys, "executable", str(tmp_path / "no-python"))
    running = TreeHash(work)
    if running.process is not None:
        running.process.send_signal(signal.SIGKILL if how == "ended" else signal.SIGSTOP)
    assert running.take() == {}
    # It has ended before the commit flushes: what it learns of a failed write would be lost.
    assert running.process is None or running.process.returncode is not None
    running.close()
    running.close()
    layout.verify_generation(layout.commit_generation(tmp_path, 1, {}, {}), 1)


def test_a_flush_that_fails_is_not_left_for_the_commit_to_repeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The system tells of a failed write once: the commit's own flush would then succeed."""
    (tmp_path / "a").write_bytes(b"1")

    def fsync(_descriptor: int) -> None:
        raise OSError("the disk failed")

    monkeypatch.setattr(os, "fsync", fsync)
    with pytest.raises(tree_hash.FlushError):
        tree_hash.hash_files(tmp_path, 0)


def test_a_failed_flush_in_the_other_process_stops_the_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    program = tmp_path / "program.py"
    program.write_text(
        "import os, runpy\n\ndef fsync(_):\n    raise OSError('the disk failed')\n\n"
        f"os.fsync = fsync\nrunpy.run_path({tree_hash.__file__!r}, run_name='__main__')\n"
    )
    monkeypatch.setattr(tree_hash, "PROGRAM", str(program))
    running = TreeHash(build(tmp_path, 1, OLD))
    with pytest.raises(OSError, match="could not be flushed"):
        layout.commit_generation(tmp_path, 1, {}, running.take())
    running.close()
    assert not layout.generation_dir(tmp_path, 1).exists()


def test_a_failed_flush_counts_also_when_the_answer_does_not_come(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The program has ended with its exit code, but something still holds its output open."""
    program = tmp_path / "program.py"
    program.write_text(
        "import subprocess, sys\nsubprocess.Popen(['sleep', '6'])\n"
        f"sys.exit({tree_hash.FLUSH_FAILED})\n"
    )
    monkeypatch.setattr(tree_hash, "PROGRAM", str(program))
    monkeypatch.setattr(tree_hash, "TAKE_SECONDS", 3.0)
    running = TreeHash(build(tmp_path, 1, OLD))
    with pytest.raises(OSError, match="could not be flushed"):
        running.take()


def test_a_clock_that_was_set_back_costs_one_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = build(tmp_path, 1, OLD)
    earlier = time.time_ns() - 3_600_000_000_000
    waits: list[float] = []
    monkeypatch.setattr(time, "time_ns", lambda: earlier)
    monkeypatch.setattr(time, "sleep", waits.append)
    assert tree_hash.hash_files(work, 1_000_000_000) == {}
    assert waits == [1.0]


def passes(_out: Path) -> None:
    """The checks find nothing."""


def hashing(loop: Loop) -> Loop:
    loop.hash_beside_training = True
    return loop


def test_rounds_hashed_beside_their_training_are_the_same_bytes(
    tmp_path: Path, plain: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    known: list[dict[str, Any]] = []
    real = layout.commit_generation

    def commit(run_dir: Path, generation: int, facts: Any, early: Any = None) -> Path:
        known.append(dict(early or {}))
        return real(run_dir, generation, facts, early)

    monkeypatch.setattr(layout, "commit_generation", commit)
    hashing(ahead_loop(tmp_path)).run(3)
    assert files(tmp_path) == files(plain)
    assert "stream.jsonl" not in known[0]  # the start of a run trains nothing
    assert all("stream.jsonl" in early for early in known[1:])


def test_a_round_that_fails_leaves_no_hashing_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[TreeHash] = []
    real = TreeHash.__init__

    def init(self: TreeHash, root: Path) -> None:
        real(self, root)
        started.append(self)

    def train(self: Learner, *args: Any) -> Any:
        raise RuntimeError("the update failed")

    monkeypatch.setattr(TreeHash, "__init__", init)
    monkeypatch.setattr(Learner, "train", train)
    with pytest.raises(RuntimeError, match="update failed"):
        hashing(beside_loop(tmp_path, CheckedPlayer(passes))).run(1)
    assert len(started) == 1
    assert started[0].process is not None
    assert started[0].process.returncode is not None
