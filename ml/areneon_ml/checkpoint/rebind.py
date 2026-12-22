"""The verified, declared-change rebind of the encoder identity across one cut (#1636).

``encoder_version`` hashes the engine-data hash, and the engine-data hash covers the Showdown
commit, so a pin bump that changes no engine data still moves every encoder version (ADR-010
section 3: never a silent remap). The history facts format moves it too for a run with
``history_facts``. A checkpoint of the old cut is read at the new one only through a reviewed
record (``config/identity/encoder-rebind-*.json``, contract ``encoder-rebind``), and only when

* the record carries its approval (a Redmine journal id and the SHA-256 of the record's own content,
  filled in after the owner approves; any edit of the record voids it, and the declared
  differences must match the record's ``differences_digest``);
* at most one record maps to the current engine data, the current engine data is the record's new
  table, the current history facts format is the record's new one, and the run's whole encoder
  configuration (every numeric field, every option, a feature set with its hash) is one the record
  verified;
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
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import torch
from areneon_contracts.contracts import ContractError, jcs, validate

from areneon_ml.model.encoder import EncoderConfig, encoder_version
from areneon_ml.model.gamedata import GameData, IdVocab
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
    approval: Mapping[str, Any] | None
    tables: tuple[TableRebind, ...]
    configs: frozenset[str]
    history_files: tuple[Mapping[str, str], ...]
    verification: Mapping[str, Any]
    raw: Mapping[str, Any]


def config_text(config: EncoderConfig) -> str:
    """An encoder configuration as the record states it: the JCS text of ``as_dict()``."""
    return jcs(config.as_dict()).decode("utf-8")


def record_sha256(raw: Mapping[str, Any]) -> str:
    """The SHA-256 of a record's JCS bytes with its approval removed (what the approval binds)."""
    return hashlib.sha256(jcs({k: v for k, v in raw.items() if k != "approval"})).hexdigest()


def differences_digest(differences: Sequence[Mapping[str, Any]]) -> str:
    """The SHA-256 of the JCS bytes of the declared differences."""
    return hashlib.sha256(jcs(list(differences))).hexdigest()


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
        approval=raw.get("approval"),
        tables=tables,
        configs=frozenset(o["config"] for o in verification["option_sets"]),
        history_files=tuple(raw["history_files"]),
        verification=verification,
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


def history_game(table: Mapping[str, Any], side_tables: Path) -> GameData:
    """The game data of an old table, with the reducer's side tables of its own pin."""
    return GameData.from_table(dict(table), side_tables)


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
    directories = {p.parent for p in found if p.name.endswith(f".{record.format_id}.json")}
    if len(directories) != 1:
        raise RebindError("the rebind record names no single directory of old side tables")
    return directories.pop()


_FACTS_FORMAT = re.compile(r'^HISTORY_FACTS_FORMAT = "([^"]+)"$', re.MULTILINE)


def _facts_format(record: Rebind, root: Path) -> str:
    """The facts format the record's hashed reducer source declares."""
    for entry in record.history_files:
        if entry["path"].endswith(".py.txt"):
            found = _FACTS_FORMAT.search((root / entry["path"]).read_text(encoding="utf-8"))
            if found is not None:
                return found.group(1)
    raise RebindError("the rebind record names no history-facts source that declares its format")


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


def _matching(game: GameData, rebinds: Sequence[Rebind] | None) -> list[tuple[Rebind, TableRebind]]:
    """The records (and their table entries) that name ``game``'s engine data as their new one;
    at most one: two records for one cut would each stand for the other's approval."""
    found = [
        (record, entry)
        for record in (load_rebinds() if rebinds is None else rebinds)
        for entry in record.tables
        if entry.new_engine_data_hash == game.engine_data_hash
    ]
    if len(found) > 1:
        raise RebindError("more than one rebind record maps to the current engine data")
    return found


def _approved(record: Rebind) -> None:
    """Refuse a record whose approval is absent or names other content than the record holds."""
    if record.approval is None:
        raise RebindError("the rebind record carries no approval")
    if record.approval["record_sha256"] != record_sha256(record.raw):
        raise RebindError("the rebind record's approval names other content than the record holds")
    verification = record.verification
    if verification["differences_digest"] != differences_digest(verification["differences"]):
        raise RebindError("the rebind record's differences do not match its differences digest")


def old_versions(
    game: GameData,
    config: EncoderConfig,
    rebinds: Sequence[Rebind] | None = None,
    root: Path = REPO,
    facts_format: str = HISTORY_FACTS_FORMAT,
) -> set[str]:
    """The encoder versions of ``config`` on the old cut a verified record rebinds to ``game``.

    ``facts_format`` is the facts format the code applying the record runs (the current
    one). A record whose new facts format is another one is a historical cut and is refused,
    so a checkpoint of the old cut is never used silently with other facts. Only tests and
    the verifier name another value, to check a record against the formats it names.

    Empty when no record names the current engine data as its new one, or none verified this exact
    encoder configuration. A record that names the current engine data and does not hold
    (unapproved, edited since, forged, another facts format) raises ``RebindError``."""
    found: set[str] = set()
    for record, entry in _matching(game, rebinds):
        _approved(record)
        if record.new_showdown_commit != game.showdown_commit:
            raise RebindError("the rebind record's new commit is not the current engine data's")
        if record.new_history_facts_format != facts_format:
            raise RebindError(
                f"the rebind record is a historical cut: its new facts format is "
                f"{record.new_history_facts_format}, the current one is {facts_format}, "
                "so a checkpoint of that cut cannot be used with the current facts"
            )
        if config_text(config) not in record.configs:
            continue  # verified for other configurations only: nothing is relaxed for this one
        side_tables = _history_files(record, root)
        if _facts_format(record, root) != record.old_history_facts_format:
            raise RebindError("the history-facts source declares another format than the record's")
        old = _verified_old(entry, game, root, side_tables)
        found.add(encoder_version(old, config, record.old_history_facts_format))
    return found


def old_engine_hashes(game: GameData, rebinds: Sequence[Rebind] | None = None) -> set[str]:
    """The engine-data hashes a record rebinds to ``game``'s (``old_versions`` verifies them)."""
    return {entry.old_engine_data_hash for _, entry in _matching(game, rebinds)}
