"""The verified, declared-change rebind of the encoder identity across one cut (#1636).

``encoder_version`` hashes the engine-data hash, and the engine-data hash covers the Showdown
commit, so a pin bump that changes no engine data still moves every encoder version (ADR-010
section 3: never a silent remap). The history facts format moves it too for a run with
``history_facts``. A checkpoint of the old cut is read at the new one only through a reviewed
record (``config/identity/encoder-rebind-*.json``, contract ``encoder-rebind``), and only when

* the record carries its approval (a Redmine journal id, filled in after the owner approves);
* the current engine data is the record's new table, the current history facts format is the
  record's new one, and the run's encoder options are one of the record's verified option sets;
* the old table and the old reducer side tables, kept in the repository as history, are the files
  the record names (their bytes are the record's), and the old table equals the current one in
  everything but the commit it was exported at (every vocabulary, attribute tensor, the type
  chart: ``same_data``);
* the checkpoint's own encoder version is the version of ITS encoder configuration on the old
  table and the old history facts format, computed by ``encoder_version`` itself.

The record is a declared change, not an identity: it lists the records of the verification corpus
whose tensors differ between the two cuts, each only in history-facts columns and only where the
channel holds a revive. Anything else is refused with a typed error. The corpus run that audits the
record is ``scripts/verify_encoder_rebind.py``; CI re-runs it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import torch
from areneon_contracts.contracts import ContractError, jcs, sha256_hex, validate

from areneon_ml.model.encoder import EncoderConfig, encoder_version
from areneon_ml.model.gamedata import GameData, IdVocab
from areneon_ml.model.options import FeatureSetOption, Options
from areneon_ml.reducer import vocab
from areneon_ml.reducer.history import HISTORY_FACTS_FORMAT

REPO = Path(__file__).resolve().parents[3]
IDENTITY_DIR = REPO / "config" / "identity"
CONTRACT = "encoder-rebind"
#: The fields of a game-data export that name where it was exported, not what it holds.
IDENTITY_FIELDS = frozenset({"engine_data_hash", "showdown_commit"})


class RebindError(ValueError):
    """A rebind record is malformed, forged, unapproved, or does not hold against its data."""


@dataclass(frozen=True)
class TableRebind:
    """One engine-data table's old and new identity."""

    table: str
    old_engine_data_hash: str
    old_table_file: str
    old_table_sha256: str
    new_engine_data_hash: str


@dataclass(frozen=True)
class Rebind:
    """A validated rebind record."""

    format_id: str
    old_showdown_commit: str
    new_showdown_commit: str
    old_history_facts_format: str
    new_history_facts_format: str
    approval_journal: int | None
    tables: tuple[TableRebind, ...]
    option_sets: tuple[frozenset[str], ...]
    history_files: tuple[Mapping[str, str], ...]
    verification: Mapping[str, Any]
    superseded: tuple[Mapping[str, str], ...]
    raw: Mapping[str, Any]


def option_tokens(options: Options) -> frozenset[str]:
    """An encoder's option names, a feature set as ``name:set`` (its hash is a run's own)."""
    return frozenset(
        f"{name}:{value.feature_set}" if isinstance(value, FeatureSetOption) else name
        for name, value in options
    )


def read_rebind(raw: object) -> Rebind:
    """Validate ``raw`` against its contract and the rules the schema cannot say."""
    try:
        validate(CONTRACT, raw)
    except ContractError as exc:
        raise RebindError(f"the rebind record is not a valid {CONTRACT}: {exc}") from exc
    assert isinstance(raw, dict)
    tables = tuple(
        TableRebind(
            table=t["table"],
            old_engine_data_hash=t["old"]["engine_data_hash"],
            old_table_file=t["old"]["table_file"],
            old_table_sha256=t["old"]["table_sha256"],
            new_engine_data_hash=t["new"]["engine_data_hash"],
        )
        for t in raw["tables"]
    )
    if len({t.table for t in tables}) != len(tables):
        raise RebindError("the rebind record lists a table twice")
    if raw["old_showdown_commit"] == raw["new_showdown_commit"] and (
        raw["old_history_facts_format"] == raw["new_history_facts_format"]
    ):
        raise RebindError("the rebind record changes neither the commit nor the facts format")
    for t in tables:
        if t.old_engine_data_hash == t.new_engine_data_hash:
            raise RebindError(f"the rebind of {t.table} names the same engine-data hash twice")
    verification = raw["verification"]
    differences = verification["differences"]
    if len(differences) != verification["differing_records"]:
        raise RebindError("the rebind record declares another count of differing records")
    if len({d["record"] for d in differences}) != len(differences):
        raise RebindError("the rebind record lists a differing record twice")
    share = verification["differing_records"] * 1_000_000 // verification["records"]
    if share != verification["differing_share_ppm"]:
        raise RebindError("the rebind record declares another share of differing records")
    return Rebind(
        format_id=raw["format_id"],
        old_showdown_commit=raw["old_showdown_commit"],
        new_showdown_commit=raw["new_showdown_commit"],
        old_history_facts_format=raw["old_history_facts_format"],
        new_history_facts_format=raw["new_history_facts_format"],
        approval_journal=raw.get("approval_journal"),
        tables=tables,
        option_sets=tuple(frozenset(o["options"]) for o in verification["option_sets"]),
        history_files=tuple(raw["history_files"]),
        verification=verification,
        superseded=tuple(raw["superseded"]),
        raw=raw,
    )


def load_rebinds(directory: Path = IDENTITY_DIR) -> tuple[Rebind, ...]:
    """Every committed ``encoder-rebind-*.json`` of ``directory``, in name order."""
    if not directory.is_dir():
        return ()
    return tuple(
        read_rebind(json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(directory.glob("encoder-rebind-*.json"))
    )


#: The reducer's side tables, keyed by the pin they were exported at and read by file, not from the
#: engine-data table: ``encoder_version`` does not hash them, so the loader does not compare
#: them; the
#: corpus run does (``scripts/verify_encoder_rebind.py``).
SIDE_FIELDS = frozenset({"stall_moves", "not_copied", "shed_tail_copies", "history_data"})


def _equal(a: Any, b: Any, include_side: bool) -> bool:
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, IdVocab) and isinstance(b, IdVocab):
        return (a.name, a.ids) == (b.name, b.ids)
    if dataclasses.is_dataclass(a) and dataclasses.is_dataclass(b) and type(a) is type(b):
        return not _differing(a, b, include_side)
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        drop = IDENTITY_FIELDS | {"history_facts_data_hash"}
        return {k: v for k, v in a.items() if k not in drop} == {
            k: v for k, v in b.items() if k not in drop
        }
    return bool(a == b)


def _differing(old: Any, new: Any, include_side: bool) -> list[str]:
    return [
        field.name
        for field in dataclasses.fields(old)
        if field.name not in IDENTITY_FIELDS
        and (include_side or field.name not in SIDE_FIELDS)
        and not _equal(getattr(old, field.name), getattr(new, field.name), include_side)
    ]


def same_data(old: GameData, new: GameData, include_side: bool = False) -> list[str]:
    """The fields of two game-data exports that differ, other than where they were exported.

    Empty means every vocabulary, attribute tensor, chart and flag the encoder reads is equal; with
    ``include_side`` the reducer's side tables too (they must then have been read for each pin)."""
    return _differing(old, new, include_side)


@contextmanager
def _data_dir(path: Path) -> Iterator[None]:
    """Read the reducer's side tables from ``path`` (the history copy for the old pin)."""
    saved = vocab.DATA_DIR
    vocab.DATA_DIR = path
    try:
        yield
    finally:
        vocab.DATA_DIR = saved


def history_game(table: Mapping[str, Any], side_tables: Path) -> GameData:
    """The game data of an old table, with the reducer's side tables of its own pin."""
    with _data_dir(side_tables):
        return GameData.from_table(dict(table))


@cache
def _history(path: Path, side_tables: Path) -> tuple[bytes, GameData]:
    data = path.read_bytes()
    return data, history_game(json.loads(data), side_tables)


def _history_files(record: Rebind, root: Path) -> Path:
    """Check the history files' bytes against the record; the directory of the side tables."""
    found: list[Path] = []
    for entry in record.history_files:
        path = root / entry["path"]
        try:
            matches = hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        except OSError as exc:
            raise RebindError("a history file of the rebind record cannot be read") from exc
        if not matches:
            raise RebindError("a history file is not the one the rebind record names")
        found.append(path)
    directories = {p.parent for p in found if p.name.endswith(".gen9championsvgc2026regmc.json")}
    if len(directories) != 1:
        raise RebindError("the rebind record names no single directory of old side tables")
    return directories.pop()


def _verified_old(entry: TableRebind, game: GameData, root: Path, side_tables: Path) -> GameData:
    """The old table's game data, once it is the file the record names and equals ``game``
    but for its pin."""
    path = root / entry.old_table_file
    try:
        data, old = _history(path, side_tables)
    except (OSError, ValueError, ContractError) as exc:
        raise RebindError(f"the history table of {entry.table} cannot be read") from exc
    if (
        hashlib.sha256(data).hexdigest() != entry.old_table_sha256
        or old.engine_data_hash != entry.old_engine_data_hash
    ):
        raise RebindError(
            f"the history table of {entry.table} is not the one the rebind record names"
        )
    differing = same_data(old, game)
    if differing:
        raise RebindError(
            f"the history table of {entry.table} differs from the current one in {differing}: "
            "that is no rebind"
        )
    return old


def old_versions(
    game: GameData,
    config: EncoderConfig,
    rebinds: Sequence[Rebind] | None = None,
    root: Path = REPO,
) -> set[str]:
    """The encoder versions of ``config`` on every old cut a verified record rebinds to ``game``.

    Empty when no record names the current engine data as its new one, or none covers the run's
    encoder options. A record that names the current engine data and does not hold (unapproved,
    forged, another facts format) raises ``RebindError``."""
    found: set[str] = set()
    for record in load_rebinds() if rebinds is None else rebinds:
        for entry in record.tables:
            if entry.new_engine_data_hash != game.engine_data_hash:
                continue
            if record.approval_journal is None:
                raise RebindError("the rebind record carries no approval")
            if record.new_showdown_commit != game.showdown_commit:
                raise RebindError("the rebind record's new commit is not the current engine data's")
            if record.new_history_facts_format != HISTORY_FACTS_FORMAT:
                raise RebindError("the rebind record's new facts format is not the current one")
            if option_tokens(config.options) not in record.option_sets:
                continue  # verified for other option sets only: nothing is relaxed for this one
            old = _verified_old(entry, game, root, _history_files(record, root))
            found.add(encoder_version(old, config, record.old_history_facts_format))
    return found


def old_engine_hashes(game: GameData, rebinds: Sequence[Rebind] | None = None) -> set[str]:
    """The engine-data hashes a record rebinds to ``game``'s (``old_versions`` verifies them)."""
    return {
        entry.old_engine_data_hash
        for record in (load_rebinds() if rebinds is None else rebinds)
        for entry in record.tables
        if entry.new_engine_data_hash == game.engine_data_hash
    }


def version_map(
    game: GameData,
    config: EncoderConfig,
    rebinds: Sequence[Rebind] | None = None,
    root: Path = REPO,
) -> dict[str, str]:
    """``{old encoder version: current encoder version}`` for ``config``: what a provenance graph
    may cross (a parent of the old version, a child of the new one)."""
    current = encoder_version(game, config)
    return {old: current for old in old_versions(game, config, rebinds, root)}


def record_sha256(raw: Mapping[str, Any]) -> str:
    """The identity of a record: the SHA-256 of its JCS bytes."""
    return str(sha256_hex(jcs(raw)))
