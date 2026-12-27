"""What the loop writes into the records of natively played checkpoints (ADR-031 section 4), and
what adoption makes of it. The play is a stand-in that reports the native counts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.checkpoint.provenance import ProvenanceError
from areneon_ml.learner.config import RunConfig, read_run_config
from areneon_ml.loop import layout
from areneon_ml.loop.driver import provenance_graph, provenance_inputs
from areneon_ml.loop.play import PlayRequest
from areneon_ml.loop.warm_start import WarmStartError, import_clone

from tests.ml.learner.support import edited_config, tiny_config
from tests.ml.loop.support import FakePlayer, make_loop, manifests, reseal
from tests.ml.loop.test_sheet_regimes import MixedPlayer, mixed_config
from tests.ml.loop.test_warm_start import clone_ids, clone_output

BACKEND = {
    "kind": "battle-native",
    "backend_format": 1,
    "backend_commit": "3" * 40,
    "admission_hash": "a" * 64,
    "routing_format": 2,
    "tier": "full",
}


def natively(raw: dict[str, Any], **backend: Any) -> None:
    raw["generation"]["backends"] = [{**BACKEND, **backend}]
    if raw["generation"]["backends"][0]["tier"] == "provisional":
        raw["experiment_arm"] = True


class Counts:
    """Reports how many games of each generation were native, as the play script does."""

    def __init__(self, native_games: list[int], *args: Any, **options: Any) -> None:
        super().__init__(*args, **options)
        self.native_games = native_games

    def play(self, request: PlayRequest) -> None:
        super().play(request)  # type: ignore[misc]
        path = request.out_dir / "league-run.json"
        record = json.loads(path.read_text())
        native = self.native_games[request.generation - 1]
        record["native"] = {
            "native_games": native,
            "routed_games": record["games"] - native,
            "shadow_games": native,
            "divergences": 0,
            "unadmitted_pair_games": 0,
            "unadmitted_pair_sum": 0,
            "shadow_unadmitted_games": 0,
        }
        layout.write_json(path, record)


class NativePlayer(Counts, FakePlayer):
    pass


class NativeSheetPlayer(Counts, MixedPlayer):
    pass


def run(directory: Path, config: RunConfig, games: list[int], generations: int) -> None:
    make_loop(directory, config, NativePlayer(games, config=config)).run(generations)


def simulators(directory: Path, generation: int) -> list[Any]:
    """What both roles' records of a generation name."""
    records = layout.generation_dir(directory, generation) / "records"
    found = [json.loads((records / f"{r}.json").read_text()) for r in ("preview", "battle")]
    assert found[0].get("simulators") == found[1].get("simulators")
    return [record.get("simulators") for record in found][:1]


def test_the_records_name_the_engine_and_the_ledger_from_the_first_native_generation(
    tmp_path: Path,
) -> None:
    config = edited_config(natively)
    run(tmp_path, config, [2, 1], 2)
    assert simulators(tmp_path, 0) == [None]  # nothing was played yet
    assert simulators(tmp_path, 1) == [[BACKEND]]
    assert simulators(tmp_path, 2) == [[BACKEND]]
    # The share and the pin stand where they always did.
    generation = layout.generation_dir(tmp_path, 2)
    assert json.loads((generation / "league-run.json").read_text())["native"]["native_games"] == 1
    record = json.loads((generation / "records/battle.json").read_text())
    assert record["manifest"]["showdown_commit"]


def test_a_run_that_leaves_the_engine_and_comes_back_says_so_per_generation(
    tmp_path: Path,
) -> None:
    config = edited_config(natively)
    run(tmp_path, config, [2, 0, 1], 3)
    assert [simulators(tmp_path, g)[0] for g in range(1, 4)] == [[BACKEND], None, [BACKEND]]


def test_a_resumed_run_writes_what_an_uninterrupted_one_does(tmp_path: Path) -> None:
    config = edited_config(natively)
    run(tmp_path / "a", config, [2, 0, 1], 3)
    for generations in (1, 2, 3):
        run(tmp_path / "b", config, [2, 0, 1], generations)
    assert manifests(tmp_path / "a") == manifests(tmp_path / "b")


def test_a_run_with_the_opponent_sheet_names_both_its_formats_and_the_engine(
    tmp_path: Path,
) -> None:
    raw = json.loads(json.dumps(mixed_config().raw))
    natively(raw)
    config = read_run_config(raw)
    make_loop(tmp_path, config, NativeSheetPlayer([2], config)).run(1)
    assert simulators(tmp_path, 1) == [[BACKEND]]
    record = json.loads((layout.generation_dir(tmp_path, 1) / "records/battle.json").read_text())
    assert len(record["game_manifests"]) == 2


def test_a_warm_start_keeps_the_simulator_its_records_name(tmp_path: Path) -> None:
    other = {**BACKEND, "backend_commit": "4" * 40}
    clone = clone_output(
        tmp_path / "clone", record_edit=lambda _role, raw: raw.update(simulators=[other])
    )

    def edit(raw: dict[str, Any]) -> None:
        raw["warm_start"] = clone_ids(clone)

    config = edited_config(edit)
    directory = tmp_path / "run"
    import_clone(clone, directory)
    make_loop(directory, config, FakePlayer(config=config)).run(1)
    assert simulators(directory, 0) == [[other]]
    assert simulators(directory, 1) == [None]  # this run plays on Showdown
    newest = layout.latest_complete(directory)
    assert newest is not None
    # It started from a clone, not from a fresh network: no check with its own model is asked for.
    provenance_graph(directory).assert_adoptable(newest.manifest["checkpoints"]["battle"])


@pytest.mark.parametrize("tier", ["provisional", None])
def test_no_lineage_starts_from_a_native_engine_below_the_full_tier(
    tmp_path: Path, tier: str | None
) -> None:
    simulator = {key: value for key, value in BACKEND.items() if key != "tier"}
    if tier is not None:
        simulator["tier"] = tier
    clone = clone_output(
        tmp_path / "clone", record_edit=lambda _role, raw: raw.update(simulators=[simulator])
    )
    with pytest.raises(WarmStartError, match="below the full tier"):
        import_clone(clone, tmp_path / "run")


@pytest.mark.parametrize("tier", ["full", "provisional"])
def test_adoption_reads_the_tier_from_the_records_the_loop_wrote(tmp_path: Path, tier: str) -> None:
    config = edited_config(lambda raw: natively(raw, tier=tier))
    # The last generation is played on Showdown: its ancestry still holds the native ones.
    run(tmp_path, config, [2, 0], 2)
    newest = layout.latest_complete(tmp_path)
    assert newest is not None
    battle = newest.manifest["checkpoints"]["battle"]
    graph = provenance_graph(tmp_path)
    if tier == "full":
        assert graph.provisional_ancestry(battle) == ()
        with pytest.raises(ProvenanceError, match="without a passed check of the engine"):
            graph.assert_adoptable(battle)
        return
    with pytest.raises(ProvenanceError, match="provisional-tier native simulator"):
        graph.assert_adoptable(battle)


def test_an_evaluation_still_reads_a_native_run_from_before_the_field(tmp_path: Path) -> None:
    config = edited_config(natively)
    run(tmp_path, config, [2], 1)
    path = layout.generation_dir(tmp_path, 1) / "records" / "battle.json"
    record = json.loads(path.read_text())
    del record["simulators"]  # as the loop wrote it before
    layout.write_json(path, record)
    reseal(tmp_path, 1)
    assert record["checkpoint_id"] in {r.checkpoint_id for r in provenance_inputs(tmp_path)[0]}
    provenance_graph(tmp_path).ancestry(record["checkpoint_id"])


def test_a_run_without_a_native_backend_keeps_its_records(tmp_path: Path) -> None:
    make_loop(tmp_path, tiny_config()).run(1)
    text = (layout.generation_dir(tmp_path, 1) / "records/battle.json").read_text()
    assert "simulators" not in text
