"""Pruning a run's bulk files: what goes, what stays, and a push state that is not this run's."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import layout
from areneon_ml.loop.prune import PruneError, Pruner, confirmed_manifests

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


def state(run: Path, confirmed: int = 2, **change: Any) -> None:
    """The push state after ``confirmed``: it names each generation's index and manifest."""
    entries = [
        {
            "index_hash": "a" * 64,
            "manifest_sha256": layout.sha256_file(layout.generation_dir(run, g) / layout.MANIFEST),
        }
        for g in range(confirmed + 1)
    ]
    value = {
        "format": "run-push/1",
        "run_key": "a-run",
        "confirmed_generation": confirmed,
        "generations": entries,
    }
    path = run.with_name("run.push") / "state.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(value | change))


def whole(run: Path) -> list[int]:
    folders = [layout.generation_dir(run, g) for g in range(4)]
    return [g for g, folder in enumerate(folders) if (folder / "stream.jsonl").exists()]


def test_only_confirmed_generations_that_nothing_reads_lose_their_bulk_files(run: Path) -> None:
    pruner = Pruner(run, 1)
    assert pruner.step(3, 4) == 0
    assert whole(run) == [0, 1, 2, 3]
    state(run, 1)
    assert pruner.step(3, 1) == 15
    assert whole(run) == [1, 2, 3]
    assert pruner.step(3, 4) == 15
    assert whole(run) == [2, 3]
    assert pruner.step(3, 4) == 0
    state(run, 3)
    pruner.step(3, 4)
    assert whole(run) == [3]
    for generation in range(4):  # what is left still matches its manifest
        folder = layout.generation_dir(run, generation)
        layout.verify_generation(folder, generation, allow_pruned=True)
    assert layout.latest_complete(run) is not None


def test_a_generation_whose_index_is_missing_is_never_deleted(run: Path) -> None:
    pruner = Pruner(run, 1)
    state(run, 0)  # generations 1 and 2 have no index in the bucket
    pruner.step(3, 4)
    assert whole(run) == [1, 2, 3]
    (run.with_name("run.push") / "state.json").unlink()  # the push found a confirmed index gone
    assert pruner.step(3, 4) == 0
    assert whole(run) == [1, 2, 3]


def test_a_generation_whose_hash_differs_from_its_index_is_never_deleted(run: Path) -> None:
    state(run)
    path = run.with_name("run.push") / "state.json"
    value = json.loads(path.read_text())
    value["generations"][1]["manifest_sha256"] = "b" * 64
    path.write_text(json.dumps(value))
    pruner = Pruner(run, 1)
    for _ in range(2):  # it stops there, also when it is asked again
        with pytest.raises(PruneError, match="another archive"):
            pruner.step(3, 4)
        assert whole(run) == [1, 2, 3]


def test_the_newest_generation_is_always_kept(run: Path) -> None:
    with pytest.raises(PruneError):
        Pruner(run, 0)


@pytest.mark.parametrize(
    "change",
    [
        {"run_key": "b-run"},
        {"format": "other"},
        {"confirmed_generation": 3},
        {"generations": []},
        {"generations": [{"index_hash": "", "manifest_sha256": "a"}], "confirmed_generation": 0},
    ],
)
def test_a_state_of_another_run_or_shape_is_refused(run: Path, change: dict[str, Any]) -> None:
    state(run, **change)
    with pytest.raises(PruneError, match="not of this run"):
        confirmed_manifests(run)


def test_a_state_that_cannot_be_read_is_refused(run: Path) -> None:
    state(run)
    (run.with_name("run.push") / "state.json").write_text("{}")
    with pytest.raises(PruneError, match="cannot be read"):
        confirmed_manifests(run)
