"""Pruning a run's bulk files: what goes, what stays, and a push state that is not this run's."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import layout
from areneon_ml.loop.prune import PruneError, Pruner, confirmed_generation

BULK = ("stream.jsonl", "learner-1.safetensors", "episodes/a.json")
KEPT = ("generation.json", "records/battle.json")


@pytest.fixture
def run(tmp_path: Path) -> Path:
    path = tmp_path / "run"
    layout.write_file(path / "x", b"")
    layout.write_json(path / layout.CONFIG, {"seeds": {"run_key": "a-run"}})
    for generation in range(4):
        work = layout.partial_dir(path, generation)
        for name in (*BULK, *KEPT):
            layout.write_file(work / name, b"12345")
        layout.commit_generation(path, generation, {})
    return path


def state(run: Path, **change: Any) -> None:
    value = {"format": "run-push/1", "run_key": "a-run", "confirmed_generation": 2} | change
    path = run.with_name("run.push") / "state.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(value))


def whole(run: Path) -> list[int]:
    folders = [layout.generation_dir(run, g) for g in range(4)]
    return [g for g, folder in enumerate(folders) if (folder / "stream.jsonl").exists()]


def test_only_confirmed_generations_that_nothing_reads_lose_their_bulk_files(run: Path) -> None:
    pruner = Pruner(run, 1)
    assert pruner.step(3, 4) == 0
    assert whole(run) == [0, 1, 2, 3]
    state(run, confirmed_generation=1)
    assert pruner.step(3, 1) == 15
    assert whole(run) == [1, 2, 3]
    assert pruner.step(3, 4) == 15
    assert whole(run) == [2, 3]
    assert pruner.step(3, 4) == 0
    state(run, confirmed_generation=3)
    pruner.step(3, 4)
    assert whole(run) == [3]
    for generation in range(4):  # what is left still matches its manifest
        folder = layout.generation_dir(run, generation)
        layout.verify_generation(folder, generation, allow_pruned=True)
    assert layout.latest_complete(run) is not None


def test_the_newest_generation_is_always_kept(run: Path) -> None:
    with pytest.raises(PruneError):
        Pruner(run, 0)


@pytest.mark.parametrize(
    "change",
    [
        {"run_key": "b-run"},
        {"format": "other"},
        {"confirmed_generation": -1},
        {"confirmed_generation": True},
        {"confirmed_generation": "3"},
    ],
)
def test_a_state_of_another_run_or_shape_is_refused(run: Path, change: dict[str, Any]) -> None:
    state(run, **change)
    with pytest.raises(PruneError, match="not of this run"):
        confirmed_generation(run)


def test_a_state_that_cannot_be_read_is_refused(run: Path) -> None:
    state(run)
    (run.with_name("run.push") / "state.json").write_text("{}")
    with pytest.raises(PruneError, match="cannot be read"):
        confirmed_generation(run)
