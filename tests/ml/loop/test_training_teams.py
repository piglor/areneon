"""A run on real teams plays with one training teams file, and refuses another on any machine."""

import json
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.learner.config import RunConfig, read_run_config
from areneon_ml.loop import layout
from areneon_ml.loop.driver import LoopError
from areneon_ml.loop.play import PlayRequest
from areneon_ml.loop.training_teams import (
    RECORD,
    TrainingTeamsError,
    file_path,
    pool_key,
    same_file,
)

from tests.ml.learner.support import tiny_config
from tests.ml.loop.support import make_loop
from tests.ml.loop.test_private_class import PrivatePlayer, _public_teams
from tests.ml.model.support import SAMPLES

OWNERS = {
    "data_class": "private",
    "snapshot_hash": "a" * 64,
    "pool_commitment": "a" * 64,
    "share_permille": 1,
}


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("tiny", "b7d539ffc00bc589dbc8718e4bd6c68e758207f456aecf34e1685705cb922b66"),
        ("public-teams", "1035bbc813b9afbfad1fcc8bc83227e3393d512315dd8bfd1ae1ebebd5082c34"),
        (
            "public-teams-weights",
            "b810950215872d61bfc866b2aafa9f599285bbf81d5284689c9b913bb9bf56ab",
        ),
    ],
)
def test_the_key_is_the_simulator_sides(name: str, key: str) -> None:
    """``packages/team-dataset/test/loop-pool.test.ts`` holds ``poolKey`` to the same keys."""
    raw = json.loads((SAMPLES / f"training-run-config/valid/{name}.json").read_text())
    assert pool_key(raw) == key


def test_the_key_with_the_owners_teams_is_the_simulator_sides() -> None:
    raw = json.loads((SAMPLES / "training-run-config/valid/tiny.json").read_text())
    same_on_both_sides = "bc6159828d849c37b8b2682d2de311dca2cce426036d6aa9c3c2cbcdc0ca9847"
    assert pool_key({**raw, "private_pool": OWNERS}) == same_on_both_sides


def with_teams(path: Path) -> RunConfig:
    raw = json.loads(json.dumps(_public_teams().raw))
    raw["public_teams"]["path"] = str(path)
    return read_run_config(raw)


def test_the_file_lies_beside_the_snapshots(tmp_path: Path) -> None:
    public = with_teams(tmp_path / "teams")
    where = file_path(public, tmp_path / "run")
    assert where == tmp_path / "teams" / "training-teams" / f"{pool_key(public.raw)}.json"
    own = read_run_config({**public.raw, "lineage_id": "private-x", "private_pool": OWNERS})
    data = tmp_path.resolve() / "private-data"
    assert file_path(own, data / "runs" / "one") == (
        data / "training-teams" / f"{pool_key(own.raw)}.json"
    )
    with pytest.raises(TrainingTeamsError, match="not below private-data"):
        file_path(own, tmp_path / "run")
    assert file_path(tiny_config(), tmp_path) is None


class Player(PrivatePlayer):
    """Counts the generations asked for, and can touch the file while it plays."""

    def __init__(self, config: RunConfig, touched: Path | None = None) -> None:
        super().__init__(config=config)
        self.touched = touched

    def play(self, request: PlayRequest) -> None:
        super().play(request)
        if self.touched is not None:
            self.touched.write_text("another")


def test_a_run_goes_on_with_the_same_file_only(tmp_path: Path) -> None:
    config, run = with_teams(tmp_path / "teams"), tmp_path / "run"
    file = file_path(config, run)
    assert file is not None
    file.parent.mkdir(parents=True)

    def play(generations: int, touched: Path | None = None) -> Player:
        player = Player(config, touched)
        make_loop(run, config, player).run(generations)
        return player

    play(1)  # at home, from the snapshots
    assert not (layout.generation_dir(run, 1) / RECORD).exists()
    file.write_text("the teams")
    play(2)
    sha256 = layout.sha256_file(file)
    assert layout.read_json(layout.generation_dir(run, 2) / RECORD) == {"sha256": sha256}
    manifest = layout.read_json(layout.generation_dir(run, 2) / layout.MANIFEST)
    assert RECORD in manifest["files"]

    file.write_text("other teams")
    before = layout.hash_tree(run / "generations")
    with pytest.raises(LoopError, match="is not the one this run has played with"):
        play(3)
    file.unlink()
    with pytest.raises(LoopError, match="is not there: put it back"):
        play(3)
    assert layout.hash_tree(run / "generations") == before  # nothing was played
    file.write_text("the teams")
    with pytest.raises(LoopError, match="is not the one this run has played with"):
        play(3, touched=file)
    assert not layout.generation_dir(run, 3).exists()
    file.write_text("the teams")
    play(3)
    assert layout.read_json(layout.generation_dir(run, 3) / RECORD) == {"sha256": sha256}


def test_a_file_that_changes_in_the_first_generation_is_refused_too(tmp_path: Path) -> None:
    config, run = with_teams(tmp_path / "teams"), tmp_path / "run"
    file = file_path(config, run)
    assert file is not None
    file.parent.mkdir(parents=True)
    file.write_text("the teams")
    with pytest.raises(LoopError, match="changed while a generation was played"):
        make_loop(run, config, Player(config, touched=file)).run(1)


@pytest.mark.parametrize("raw", [[], {}, {"sha256": 1}, {"sha256": "a", "more": 1}])
def test_a_record_of_another_form_is_refused(tmp_path: Path, raw: Any) -> None:
    layout.write_json(tmp_path / RECORD, raw)
    with pytest.raises(TrainingTeamsError, match="does not name one file"):
        same_file(with_teams(tmp_path), tmp_path, tmp_path)


def test_a_run_without_real_teams_has_no_record(tmp_path: Path) -> None:
    layout.write_json(tmp_path / RECORD, {"sha256": "a"})
    assert same_file(tiny_config(), tmp_path, tmp_path) is None
