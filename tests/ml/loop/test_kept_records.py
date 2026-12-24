"""The loop's copies of its changing records, for a results push that starts late."""

from __future__ import annotations

from pathlib import Path

from areneon_ml.loop.kept_records import keep_records, records_dir

from tests.ml.loop.support import make_loop


def tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_a_copy_holds_the_whole_lines_of_the_log_and_the_records_of_the_run(tmp_path: Path) -> None:
    run = tmp_path / "run"
    (run / "native").mkdir(parents=True)
    (run / "backend-events.jsonl").write_bytes(b"one\ntwo\ncut")
    for name in ("host.json", "g000001.json", ".own-model-check-next.json", "a.txt"):
        (run / "native" / name).write_bytes(name.encode())
    keep_records(run, 1)
    log = {"g000001/backend-events.jsonl": b"one\ntwo\n"}
    assert tree(records_dir(run)) == log | {"g000001/native/host.json": b"host.json"}

    # The same records again: the copy a push may be reading stays as it is.
    before = (records_dir(run) / "g000001").stat().st_ino
    keep_records(run, 1)
    assert (records_dir(run) / "g000001").stat().st_ino == before

    # A later look at the same generation takes its place, whatever a kill left behind.
    (run / "native/host.json").unlink()
    (records_dir(run) / ".g000001.partial").mkdir()
    keep_records(run, 1)
    assert tree(records_dir(run)) == log
    assert [p.name for p in records_dir(run).iterdir()] == ["g000001"]


def test_the_loop_keeps_one_of_every_generation_but_the_newest_when_asked(tmp_path: Path) -> None:
    make_loop(tmp_path / "plain").run(1)
    assert not records_dir(tmp_path / "plain").exists()
    loop = make_loop(tmp_path / "run")
    loop.keep_records = True
    loop.run(2)
    kept = records_dir(tmp_path / "run")
    # A run on Showdown has no such records: its copies are there, and empty.
    assert sorted(p.name for p in kept.iterdir()) == ["g000000", "g000001"]
    assert tree(kept) == {}
