"""A run rebuilt without its games goes on, and nothing else may be missing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import layout, refused_games
from areneon_ml.loop.left_out import LeftOutError, holds_games, left_out, left_out_file

GAMES = {
    "stream.jsonl": b"s",
    "episodes/a.json": b"e",
    "refused-games/game-4-aa.json": b'{"cause":"candidate_list","game":4}',
}


def committed(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    run_dir = tmp_path / "run"
    work = layout.partial_dir(run_dir, 0)
    for name, data in {**GAMES, "learner-0.safetensors": b"l"}.items():
        layout.write_file(work / name, data)
    folder = layout.commit_generation(run_dir, 0, {})
    stated: dict[str, str] = layout.read_json(folder / layout.MANIFEST)["files"]
    return run_dir, folder, stated


def write_list(run_dir: Path, files: dict[str, str], **change: Any) -> None:
    entry = {"files": files, "refused_games": {"refused_choice": 0, "wrong_list": 1}}
    value = {"format": "run-left-out/1", "generations": {"0": entry}, **change}
    left_out_file(run_dir).write_text(json.dumps(value), encoding="utf-8")


def test_the_files_named_in_the_list_may_be_missing_and_no_other(tmp_path: Path) -> None:
    run_dir, folder, stated = committed(tmp_path)
    for name in GAMES:
        (folder / name).unlink()
    with pytest.raises(layout.RunDirError, match="differ from its manifest"):
        layout.latest_complete(run_dir)
    write_list(run_dir, {name: stated[name] for name in GAMES})
    found = layout.latest_complete(run_dir)
    assert found is not None
    assert found.generation == 0
    # One that the list does not name.
    write_list(run_dir, {name: stated[name] for name in ("stream.jsonl", "episodes/a.json")})
    with pytest.raises(layout.RunDirError):
        layout.latest_complete(run_dir)
    # One with another hash than the manifest states.
    write_list(run_dir, {**{name: stated[name] for name in GAMES}, "stream.jsonl": "0" * 64})
    with pytest.raises(layout.RunDirError):
        layout.latest_complete(run_dir)


def test_a_missing_learner_state_is_refused_even_when_the_list_names_it(tmp_path: Path) -> None:
    run_dir, folder, stated = committed(tmp_path)
    (folder / "learner-0.safetensors").unlink()
    write_list(run_dir, {name: stated[name] for name in GAMES})
    with pytest.raises(layout.RunDirError):
        layout.latest_complete(run_dir)
    write_list(run_dir, stated)
    with pytest.raises(layout.RunDirError, match="holds no games"):
        layout.latest_complete(run_dir)


def test_a_file_that_is_there_must_still_be_the_committed_one(tmp_path: Path) -> None:
    run_dir, folder, stated = committed(tmp_path)
    write_list(run_dir, {name: stated[name] for name in GAMES})
    assert layout.latest_complete(run_dir) is not None
    (folder / "stream.jsonl").write_bytes(b"another")
    with pytest.raises(layout.RunDirError):
        layout.latest_complete(run_dir)
    (folder / "stream.jsonl").unlink()
    (folder / "episodes/b.json").write_bytes(b"added")
    with pytest.raises(layout.RunDirError):
        layout.latest_complete(run_dir)


def test_the_refused_games_count_on_without_their_records(tmp_path: Path) -> None:
    run_dir, folder, stated = committed(tmp_path)
    whole = refused_games.count(folder)
    assert whole == refused_games.Counted(1, 0)
    write_list(run_dir, {name: stated[name] for name in GAMES})
    assert refused_games.count(folder) == whole  # a record that is there is not counted twice
    (folder / "refused-games/game-4-aa.json").unlink()
    assert refused_games.count(folder) == whole


def test_a_record_that_is_gone_without_a_list_is_never_counted_as_no_game(tmp_path: Path) -> None:
    run_dir, folder, stated = committed(tmp_path)
    record = "refused-games/game-4-aa.json"
    (folder / record).unlink()
    with pytest.raises(ValueError, match="records of refused games are missing"):
        refused_games.count(folder)
    write_list(run_dir, {record: stated[record]})
    assert refused_games.count(folder) == refused_games.Counted(1, 0)


@pytest.mark.parametrize(
    "text",
    [
        "{",
        "[]",
        '{"format":"another"}',
        '{"format":"run-left-out/1","generations":{"0":{"files":{}}}}',
        '{"format":"run-left-out/1","generations":{"0":{"files":{"stream.jsonl":"x"},'
        '"refused_games":{"refused_choice":0,"wrong_list":0}}}}',
        '{"format":"run-left-out/1","generations":{"0":{"files":{},'
        '"refused_games":{"refused_choice":0,"wrong_list":-1}}}}',
    ],
)
def test_a_list_that_cannot_be_read_stops_the_run(tmp_path: Path, text: str) -> None:
    left_out_file(tmp_path / "run").write_text(text, encoding="utf-8")
    with pytest.raises(LeftOutError):
        left_out(tmp_path / "run", 0)


def test_a_generation_the_list_does_not_name_is_whole(tmp_path: Path) -> None:
    run_dir, _, _ = committed(tmp_path)
    write_list(run_dir, {})
    assert left_out(run_dir, 1).files == {}


def test_the_list_is_found_from_inside_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "run").mkdir()
    monkeypatch.chdir(tmp_path / "run")
    assert left_out_file(Path()) == tmp_path / "run.left-out.json"


def test_the_files_that_hold_games() -> None:
    assert all(holds_games(name) for name in GAMES)
    for name in ("learner-0.safetensors", "plan.json", "labels.jsonl", "x/stream.jsonl"):
        assert not holds_games(name)
