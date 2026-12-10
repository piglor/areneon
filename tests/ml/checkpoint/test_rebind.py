"""The verified, declared-change rebind of the encoder identity across the cut of #1636.

The cut is the Showdown pin bump together with history-facts/3. A checkpoint made at the old cut
names the old engine-data hash and encoder version. It is read at the new cut only through a
committed rebind record that carries its approval, only when the current engine data and facts
format are the record's new ones, only for an option set the record verified, and only after the
old table (kept as history) is found to equal the current one in everything but the commit it was
exported at. Nothing else relaxes.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_contracts.contracts import jcs
from areneon_ml.checkpoint import rebind
from areneon_ml.checkpoint.files import (
    FORMAT,
    FORMAT_OPTIONS,
    PREFIX,
    CheckpointFileError,
    CheckpointRebindError,
    checkpoint_bytes,
    checkpoint_id,
    load_checkpoint,
    pack_safetensors,
    repack,
)
from areneon_ml.checkpoint.provenance import ProvenanceError, ProvenanceGraph
from areneon_ml.checkpoint.record import CheckpointRecord
from areneon_ml.model.encoder import encoder_version
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import init_network
from areneon_ml.model.options import read_options

from tests.ml.model.support import TINY_ENCODER, TINY_MODEL

REPO = Path(__file__).resolve().parents[3]
FORMAT_DIR = REPO / "fixtures/showdown/gen9championsvgc2026regmc"
SIDE_TABLES = FORMAT_DIR / "history" / "reducer-data.7244fe8e"
OLD_FORMAT = "history-facts/2"
TABLES = ("engine-data", "engine-data-2")
#: The lineage's option set: candidate matchup, recent history, history facts, probe-outcome/1.
LINEAGE = {
    "candidate_matchup": True,
    "history_facts": True,
    "recent_history": True,
    "candidate_features": {"feature_set": "probe-outcome/1", "feature_set_hash": "ab" * 32},
}
LINEAGE_MODEL = dataclasses.replace(
    TINY_MODEL,
    encoder=dataclasses.replace(TINY_ENCODER, options=read_options("encoder", LINEAGE)),
)
#: An option set the record did not verify.
UNVERIFIED_MODEL = dataclasses.replace(
    TINY_MODEL,
    encoder=dataclasses.replace(
        TINY_ENCODER,
        options=read_options("encoder", {"candidate_target": True, "history_facts": True}),
    ),
)
MODELS = {"tiny": TINY_MODEL, "lineage": LINEAGE_MODEL}


@cache
def old_game(name: str) -> GameData:
    table = json.loads((FORMAT_DIR / "history" / f"{name}.7244fe8e.json").read_text())
    return rebind.history_game(table, SIDE_TABLES)


@cache
def new_game(name: str) -> GameData:
    return GameData.from_table(json.loads((FORMAT_DIR / f"{name}.json").read_text()))


def old_checkpoint(name: str, model: Any = TINY_MODEL) -> tuple[bytes, str, Any]:
    """A checkpoint of the old cut: its engine-data hash and its version under history-facts/2."""
    old = old_game(name)
    network = init_network("battle", old, model, seed=7)
    state = {key: tensor.to(torch.float32) for key, tensor in network.state_dict().items()}
    data = pack_safetensors(
        state,
        {
            f"{PREFIX}format": FORMAT_OPTIONS if model.layout_changing else FORMAT,
            f"{PREFIX}role": "battle",
            f"{PREFIX}model_config": rebind_jcs(network.config.as_dict()),
            f"{PREFIX}encoder_version": encoder_version(old, model.encoder, OLD_FORMAT),
            f"{PREFIX}engine_data_hash": old.engine_data_hash,
        },
    )
    return data, checkpoint_id(data), network


def rebind_jcs(value: Any) -> str:
    return jcs(value).decode("utf-8")  # type: ignore[no-any-return]


def committed_raw() -> dict[str, Any]:
    (path,) = sorted((REPO / "config" / "identity").glob("encoder-rebind-*.json"))
    raw: dict[str, Any] = json.loads(path.read_text())
    return raw


def edited(change: Any = None, approval: int | None = 1) -> tuple[rebind.Rebind, ...]:
    """The committed record with ``approval`` filled in (the owner's journal), and ``change``."""
    raw = copy.deepcopy(committed_raw())
    raw.pop("approval_journal", None)
    if approval is not None:
        raw["approval_journal"] = approval
    if change is not None:
        change(raw)
    return (rebind.read_rebind(raw),)


def approved() -> tuple[rebind.Rebind, ...]:
    return edited()


@pytest.mark.parametrize("name", TABLES)
@pytest.mark.parametrize("model", ["tiny", "lineage"])
def test_the_cut_moves_the_engine_data_hash_and_the_encoder_version(name: str, model: str) -> None:
    old, new = old_game(name), new_game(name)
    assert old.engine_data_hash != new.engine_data_hash
    assert old.showdown_commit != new.showdown_commit
    config = MODELS[model].encoder
    assert encoder_version(old, config, OLD_FORMAT) != encoder_version(new, config)
    assert old.attribute_digest == new.attribute_digest


@pytest.mark.parametrize("name", TABLES)
@pytest.mark.parametrize("model", ["tiny", "lineage"])
def test_a_checkpoint_of_the_old_cut_is_refused_without_a_record(name: str, model: str) -> None:
    data, ident, _ = old_checkpoint(name, MODELS[model])
    with pytest.raises(CheckpointRebindError, match="another engine-data table"):
        load_checkpoint(data, new_game(name), ident, rebinds=())
    # The typed error is a checkpoint file error: every caller that refuses one still refuses this.
    assert issubclass(CheckpointRebindError, CheckpointFileError)


@pytest.mark.parametrize("name", TABLES)
def test_the_committed_record_without_its_approval_is_refused(name: str) -> None:
    data, ident, _ = old_checkpoint(name, LINEAGE_MODEL)
    with pytest.raises(rebind.RebindError, match="no approval"):
        load_checkpoint(data, new_game(name), ident, rebinds=edited(approval=None))


@pytest.mark.parametrize("name", TABLES)
@pytest.mark.parametrize("model", ["tiny", "lineage"])
def test_a_checkpoint_of_the_old_cut_is_read_through_the_approved_record(
    name: str, model: str
) -> None:
    data, ident, network = old_checkpoint(name, MODELS[model])
    loaded = load_checkpoint(data, new_game(name), ident, rebinds=approved())
    for key, value in network.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)


@pytest.mark.parametrize("name", TABLES)
def test_a_checkpoint_of_the_new_cut_still_loads_as_it_did(name: str) -> None:
    new = new_game(name)
    network = init_network("battle", new, LINEAGE_MODEL, seed=7)
    data = checkpoint_bytes(network, new)
    assert load_checkpoint(data, new, checkpoint_id(data), rebinds=()).role == "battle"


@pytest.mark.parametrize("name", TABLES)
def test_the_record_does_not_run_backwards(name: str) -> None:
    """A checkpoint of the new cut is not read at the old one: the record runs one way."""
    new = new_game(name)
    network = init_network("battle", new, TINY_MODEL, seed=7)
    data = checkpoint_bytes(network, new)
    with pytest.raises(CheckpointRebindError):
        load_checkpoint(data, old_game(name), checkpoint_id(data), rebinds=approved())


def test_a_record_of_another_table_does_not_cover_this_one() -> None:
    """Only the record's own tables: engine-data does not admit an engine-data-2 checkpoint."""
    data, ident, _ = old_checkpoint("engine-data-2")

    def only_first(raw: dict[str, Any]) -> None:
        raw["tables"] = [t for t in raw["tables"] if t["table"] == "engine-data"]

    with pytest.raises(CheckpointRebindError):
        load_checkpoint(data, new_game("engine-data-2"), ident, rebinds=edited(only_first))


def test_an_option_set_the_record_did_not_verify_is_not_covered() -> None:
    """The record relaxes nothing for another option set: its old version is not a rebind."""
    data, ident, _ = old_checkpoint("engine-data-2", UNVERIFIED_MODEL)
    with pytest.raises(CheckpointRebindError, match="another encoder version"):
        load_checkpoint(data, new_game("engine-data-2"), ident, rebinds=approved())


def test_a_forged_encoder_version_is_refused() -> None:
    """A checkpoint's encoder version must be the old version of ITS config."""
    data, _, _ = old_checkpoint("engine-data-2", LINEAGE_MODEL)
    real = encoder_version(old_game("engine-data-2"), LINEAGE_MODEL.encoder, OLD_FORMAT)
    forged = data.replace(real.encode(), ("enc1:" + "0" * 64).encode())
    assert forged != data
    with pytest.raises(CheckpointFileError):
        load_checkpoint(
            forged, new_game("engine-data-2"), checkpoint_id(forged), rebinds=approved()
        )


def test_the_version_under_the_new_facts_format_is_not_the_old_one() -> None:
    """A checkpoint the new format wrote, carrying the old engine data, is no rebound one."""
    old = old_game("engine-data-2")
    data, _, _ = old_checkpoint("engine-data-2", LINEAGE_MODEL)
    wrong = encoder_version(old, LINEAGE_MODEL.encoder)  # the old table under history-facts/3
    real = encoder_version(old, LINEAGE_MODEL.encoder, OLD_FORMAT)
    assert wrong != real
    forged = data.replace(real.encode(), wrong.encode())
    with pytest.raises(CheckpointFileError):
        load_checkpoint(
            forged, new_game("engine-data-2"), checkpoint_id(forged), rebinds=approved()
        )


def test_a_record_with_another_old_hash_is_refused() -> None:
    data, ident, _ = old_checkpoint("engine-data-2")

    def change(raw: dict[str, Any]) -> None:
        for table in raw["tables"]:
            table["old"]["engine_data_hash"] = "0" * 64

    # The checkpoint's own old hash is no longer one a record names: refused, as with no record.
    with pytest.raises(CheckpointRebindError, match="another engine-data table"):
        load_checkpoint(data, new_game("engine-data-2"), ident, rebinds=edited(change))


def test_a_record_whose_history_table_is_not_the_one_it_names_is_refused() -> None:
    data, ident, _ = old_checkpoint("engine-data-2")

    def change(raw: dict[str, Any]) -> None:
        for table in raw["tables"]:
            table["old"]["table_sha256"] = "1" * 64

    with pytest.raises(rebind.RebindError, match="history table"):
        load_checkpoint(data, new_game("engine-data-2"), ident, rebinds=edited(change))


def test_a_record_whose_history_file_is_not_the_one_it_names_is_refused() -> None:
    data, ident, _ = old_checkpoint("engine-data-2")

    def change(raw: dict[str, Any]) -> None:
        raw["history_files"][0]["sha256"] = "2" * 64

    with pytest.raises(rebind.RebindError, match="history file"):
        load_checkpoint(data, new_game("engine-data-2"), ident, rebinds=edited(change))


def test_a_record_whose_old_table_differs_in_data_is_refused(tmp_path: Path) -> None:
    """A history table that differs from the current one in more than the commit is no rebind."""
    table = json.loads((FORMAT_DIR / "history" / "engine-data-2.7244fe8e.json").read_text())
    table["species"][0]["base_stats"]["hp"] += 1
    forged_file = tmp_path / "forged.json"
    forged_file.write_text(json.dumps(table))
    forged = rebind.history_game(table, SIDE_TABLES)
    network = init_network("battle", forged, TINY_MODEL, seed=7)
    data = checkpoint_bytes(network, forged)

    def change(raw: dict[str, Any]) -> None:
        for entry in raw["tables"]:
            if entry["table"] == "engine-data-2":
                entry["old"]["table_file"] = str(forged_file)
                entry["old"]["table_sha256"] = hashlib.sha256(forged_file.read_bytes()).hexdigest()
                entry["old"]["engine_data_hash"] = forged.engine_data_hash
        for entry in raw["history_files"]:
            entry["path"] = str(REPO / entry["path"])

    with pytest.raises(rebind.RebindError, match="differs from the current"):
        load_checkpoint(
            data,
            new_game("engine-data-2"),
            checkpoint_id(data),
            rebinds=edited(change),
            root=Path("/"),
        )


def test_a_record_with_a_missing_history_file_or_table_or_side_directory_is_refused() -> None:
    data, ident, _ = old_checkpoint("engine-data-2")
    new = new_game("engine-data-2")

    def missing_file(raw: dict[str, Any]) -> None:
        raw["history_files"][0]["path"] = "fixtures/none.txt"

    def no_side_tables(raw: dict[str, Any]) -> None:
        raw["history_files"] = raw["history_files"][:1]

    def missing_table(raw: dict[str, Any]) -> None:
        for entry in raw["tables"]:
            entry["old"]["table_file"] = "fixtures/none.json"

    for change, why in (
        (missing_file, "cannot be read"),
        (no_side_tables, "no single directory"),
        (missing_table, "cannot be read"),
    ):
        with pytest.raises(rebind.RebindError, match=why):
            load_checkpoint(data, new, ident, rebinds=edited(change))


def test_no_record_directory_is_no_record(tmp_path: Path) -> None:
    assert rebind.load_rebinds(tmp_path / "none") == ()


def test_a_record_of_another_new_commit_or_facts_format_is_refused() -> None:
    data, ident, _ = old_checkpoint("engine-data-2")

    def commit(raw: dict[str, Any]) -> None:
        raw["new_showdown_commit"] = "1" * 40

    def facts(raw: dict[str, Any]) -> None:
        raw["new_history_facts_format"] = "history-facts/9"

    for change, why in ((commit, "new commit"), (facts, "facts format")):
        with pytest.raises(rebind.RebindError, match=why):
            load_checkpoint(data, new_game("engine-data-2"), ident, rebinds=edited(change))


def test_a_record_that_misdeclares_its_differences_does_not_read() -> None:
    def count(raw: dict[str, Any]) -> None:
        raw["verification"]["differing_records"] += 1

    def share(raw: dict[str, Any]) -> None:
        raw["verification"]["differing_share_ppm"] += 1

    def dropped(raw: dict[str, Any]) -> None:
        raw["verification"]["differences"].pop()

    def twice(raw: dict[str, Any]) -> None:
        raw["verification"]["differences"].append(raw["verification"]["differences"][0])
        raw["verification"]["differing_records"] += 1

    def small(raw: dict[str, Any]) -> None:
        raw["verification"]["records"] = 100

    def more_fields(raw: dict[str, Any]) -> None:
        raw["verification"]["table_fields_differing"] = ["showdown_commit", "species"]

    for change in (count, share, dropped, twice, small, more_fields):
        with pytest.raises(rebind.RebindError):
            edited(change)


def test_a_record_with_an_unknown_field_or_no_change_does_not_read() -> None:
    with pytest.raises(rebind.RebindError):
        edited(lambda raw: raw.update(trusted=True))

    def nothing(raw: dict[str, Any]) -> None:
        raw["new_showdown_commit"] = raw["old_showdown_commit"]
        raw["new_history_facts_format"] = raw["old_history_facts_format"]

    with pytest.raises(rebind.RebindError, match="neither"):
        edited(nothing)

    def same_hash(raw: dict[str, Any]) -> None:
        raw["tables"][0]["new"]["engine_data_hash"] = raw["tables"][0]["old"]["engine_data_hash"]

    with pytest.raises(rebind.RebindError, match="same engine-data hash"):
        edited(same_hash)

    def twice(raw: dict[str, Any]) -> None:
        raw["tables"].append(copy.deepcopy(raw["tables"][0]))

    with pytest.raises(rebind.RebindError, match="a table twice"):
        edited(twice)


def test_the_committed_record_names_the_cut_and_declares_its_differences() -> None:
    (record,) = edited()
    assert record.old_showdown_commit == "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b"
    assert record.new_showdown_commit == "27c735b68cf257c2c0c2d369c098d6a35ce7bdfa"
    assert (record.old_history_facts_format, record.new_history_facts_format) == (
        "history-facts/2",
        "history-facts/3",
    )
    assert sorted(t.table for t in record.tables) == ["engine-data", "engine-data-2"]
    shown = record.verification
    assert shown["records"] >= 20000
    assert shown["differing_records"] == len(shown["differences"]) > 0
    assert any("revival-attacked" in d["record"] for d in shown["differences"])
    # The lineage's option set is among the verified ones, once per table.
    lineage = rebind.option_tokens(LINEAGE_MODEL.encoder.options)
    assert lineage in record.option_sets


@pytest.mark.parametrize("name", TABLES)
def test_the_old_versions_of_a_config_are_listed_for_the_current_table(name: str) -> None:
    old, new = old_game(name), new_game(name)
    found = rebind.old_versions(new, LINEAGE_MODEL.encoder, approved())
    assert found == {encoder_version(old, LINEAGE_MODEL.encoder, OLD_FORMAT)}
    assert rebind.old_versions(old, LINEAGE_MODEL.encoder, approved()) == set()


def test_a_rebound_checkpoint_repacks_as_the_bytes_it_was_known_by() -> None:
    data, ident, _ = old_checkpoint("engine-data-2", LINEAGE_MODEL)
    new = new_game("engine-data-2")
    loaded = load_checkpoint(data, new, ident, rebinds=approved())
    assert checkpoint_id(repack(loaded, new, data)) == ident
    # Saved afresh it is a checkpoint of the new cut with another id: an id is the hash of the
    # bytes.
    assert checkpoint_id(checkpoint_bytes(loaded, new)) != ident


def _record(ident: str, version: str, parent: str | None = None) -> Any:
    return CheckpointRecord(
        checkpoint_id=ident,
        role="battle",
        lineage_id="public-main",
        parent=parent,
        league_opponents=(),
        exploiter_target=None,
        training_set_hashes=(),
        team_set_manifest_hash="a" * 64,
        run_config_hash="b" * 64,
        learner_state_hash="c" * 64,
        encoder_version=version,
        data_class="synthetic",
        manifest={"format_id": "gen9championsvgc2026regmc"},
    )


def test_a_provenance_edge_crosses_the_cut_only_through_the_version_map() -> None:
    old, new = old_game("engine-data-2"), new_game("engine-data-2")
    old_v = encoder_version(old, TINY_MODEL.encoder, OLD_FORMAT)
    new_v = encoder_version(new, TINY_MODEL.encoder)
    parent, child = _record("1" * 64, old_v), _record("2" * 64, new_v, parent="1" * 64)
    with pytest.raises(ProvenanceError, match="differ in encoder_version"):
        ProvenanceGraph([parent, child], {})
    mapping = rebind.version_map(new, TINY_MODEL.encoder, approved())
    assert mapping == {old_v: new_v}
    ProvenanceGraph([parent, child], {}, rebound=mapping)
    # Nothing else relaxes: another version pair is refused though a map exists.
    other = _record("3" * 64, "enc1:" + "0" * 64, parent="1" * 64)
    with pytest.raises(ProvenanceError, match="differ in encoder_version"):
        ProvenanceGraph([parent, other], {}, rebound=mapping)
