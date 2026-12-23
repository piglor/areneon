"""Audit the encoder rebind across the cut of #1636: the Showdown pin bump and history-facts/3.

``uv run python -m scripts.verify_encoder_rebind`` re-runs the verification and compares the result
with the committed record ``config/identity/encoder-rebind-<old12>-<new12>.json`` (exit 1 on any
difference; the record's approval is the owner's and is not compared). ``--write`` writes the
record (without an approval: it binds the record's content, so a rewritten record needs the
owner's again) and the history list ``config/identity/superseded-records.json``.
It reads the corpus of the native-observation encoder
gate (the channel corpora of both seats, the A1/A2 pairs, the choice corpus, the hand-written
cases, the revival-attacked battle, and the gate of the ``probe-outcome/1`` feature sets) under the
OLD cut (the old table, the old reducer side tables and the history-facts/2 reducer, all kept as
history) and the NEW cut (the current ones), for the option-less harness configuration and the
option sets of ``OPTION_SETS`` (with and without ``history_facts``), once per table, and requires

a. every difference between the two encoders lies only in history-facts columns of the token and
   field tensors (any other tensor, any other column, or a refusal that differs fails);
b. in every differing record the Pokemon whose tokens differ is one the record's own lines show
   revived (it fainted and was healed on the bench; a difference of the field tensors alone needs a
   revive somewhere in the channel);
c. the differing records are exactly the record's declared ones.

Without ``history_facts`` the two encoders must agree on every record. The old and the new table
must differ in the commit they were exported at and in nothing else, and equal in every field of
the game data. A byte of the engine data changed in either table fails the verification.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
import re
import sys
import types
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from areneon_contracts.contracts import jcs
from areneon_ml.checkpoint.rebind import (
    config_text,
    differences_digest,
    history_game,
    same_data,
)
from areneon_ml.model import history as history_of
from areneon_ml.model.encoder import EncodedQuery, Encoder, EncoderConfig, encoder_version
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.options import feature_set, read_options
from areneon_ml.reducer import reducer

from scripts import native_encoder_features as features
from scripts import native_encoder_gate as gate
from scripts import native_encoder_subset as subset
from scripts.native_encoder_options import PORTED_SETS, config_with
from scripts.native_encoder_subset import HARNESS_CONFIG, Mode

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "gen9championsvgc2026regmc"
FORMAT_DIR = ROOT / "fixtures" / "showdown" / FORMAT
HISTORY_DIR = FORMAT_DIR / "history"
IDENTITY_DIR = ROOT / "config" / "identity"
OLD_COMMIT = "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b"
NEW_COMMIT = "27c735b68cf257c2c0c2d369c098d6a35ce7bdfa"
OLD_FORMAT = "history-facts/2"
#: The facts format the cut moved to. The audit measures the working tree against the old cut, so it
#: holds only while the tree runs this format; the record it wrote is a historical one after that.
NEW_FORMAT = "history-facts/3"
# The record was made under encoder format 1: its versions are stated under it, whatever the
# current `ENCODER_FORMAT` is (the record belongs to the older code, see the architecture doc).
RECORD_ENCODER_FORMAT = 1
TABLES = ("engine-data", "engine-data-2")
SIDE_TABLES = HISTORY_DIR / f"reducer-data.{OLD_COMMIT[:8]}"
SIDE_FILES = tuple(
    f"{name}.{FORMAT}.json"
    for name in ("field-conditions", "history-facts", "stall-moves", "volatile-copy")
)
OLD_SOURCE = HISTORY_DIR / "reducer-history.history-facts-2.py.txt"
REVIVAL_ATTACKED = FORMAT_DIR / "revival-attacked" / "battle.json"
#: The gate's option sets read besides the option-less configuration: the combinations with and
#: without ``history_facts``; the feature sets are those of ``native_encoder_features``.
OPTION_SETS = (
    "matchup-target-recent",
    "history",
    "matchup-recent-history",
    "matchup-target-recent-history",
)
FEATURE_SETS = tuple(stem for stem, _ in features.FEATURE_SETS)
#: The tensors that hold columns, with the layout field that names them.
COLUMN_TENSORS = {
    "mon_cat": "mon_cat",
    "mon_num": "mon_num",
    "field_cat": "field_cat",
    "field_num": "field_num",
}

#: Records bound to the old engine data that stay as history (byte-identical to main before the
#: bump) and the file that replaces each, or None (a record a run has used is never edited: a new
#: version is a new file). Written to ``SUPERSEDED_FILE``, which no rebind record or approval owns.
SUPERSEDED: tuple[tuple[str, str | None], ...] = (
    (
        "config/teams/gen9championsvgc2026regmc/usage/2026-09-1630.json",
        "config/teams/gen9championsvgc2026regmc/usage/2026-09-1630.27c735b6.json",
    ),
    (
        "config/teams/gen9championsvgc2026regmc/usage/2026-10-1630.json",
        "config/teams/gen9championsvgc2026regmc/usage/2026-10-1630.27c735b6.json",
    ),
    (
        "config/opponent-model/gen9championsvgc2026regmc/usage-prior.2026-09-1630.v2.json",
        "config/opponent-model/gen9championsvgc2026regmc/usage-prior.2026-09-1630.v2.27c735b6.json",
    ),
    (
        "config/opponent-model/gen9championsvgc2026regmc/generator-matched.mixture-r-v1.json",
        "config/opponent-model/gen9championsvgc2026regmc/generator-matched.mixture-r-v1.27c735b6.json",
    ),
    (
        "config/opponent-model/gen9championsvgc2026regmc/generator-matched.mixture-u-v1.json",
        "config/opponent-model/gen9championsvgc2026regmc/generator-matched.mixture-u-v1.27c735b6.json",
    ),
    (
        "config/opponent-model/gen9championsvgc2026regmc/generator-matched.uniform-v1.json",
        "config/opponent-model/gen9championsvgc2026regmc/generator-matched.uniform-v1.27c735b6.json",
    ),
    (
        "config/opponent-model/gen9championsvgc2026regmc/role-sets.fill-uniform-v1.json",
        "config/opponent-model/gen9championsvgc2026regmc/role-sets.fill-uniform-v1.27c735b6.json",
    ),
    (
        "config/engine-state/gen9championsvgc2026regmc/battle-state-spec.v1.json",
        "config/engine-state/gen9championsvgc2026regmc/battle-state-spec.v1.27c735b6.json",
    ),
    (
        "config/engine-state/gen9championsvgc2026regmc/battle-state-spec.v2.json",
        "config/engine-state/gen9championsvgc2026regmc/battle-state-spec.v2.27c735b6.json",
    ),
    (
        "config/diagnostics/gen9championsvgc2026regmc/dominated-move.v1.json",
        "config/diagnostics/gen9championsvgc2026regmc/dominated-move.v1.27c735b6.json",
    ),
    ("config/baselines/damage-aware.v2.json", "config/baselines/damage-aware.v2.27c735b6.json"),
    ("config/search/rerank-1.v1.json", "config/search/rerank-1.v1.27c735b6.json"),
    ("config/search/rerank-1-label.v1.json", "config/search/rerank-1-label.v1.27c735b6.json"),
    (
        "config/preview/gen9championsvgc2026regmc/preview-solve-1.v1.json",
        "config/preview/gen9championsvgc2026regmc/preview-solve-1.v1.27c735b6.json",
    ),
    (
        "config/teams/gen9championsvgc2026regmc/generator.mixture-r.json",
        "config/teams/gen9championsvgc2026regmc/generator.mixture-r.27c735b6.json",
    ),
    (
        "config/teams/gen9championsvgc2026regmc/generator.mixture-u.json",
        "config/teams/gen9championsvgc2026regmc/generator.mixture-u.27c735b6.json",
    ),
    (
        "config/teams/gen9championsvgc2026regmc/generator.role-sets-eval.json",
        "config/teams/gen9championsvgc2026regmc/generator.role-sets-eval.27c735b6.json",
    ),
    (
        "config/teams/gen9championsvgc2026regmc/generator.usage-eval-2026-10.json",
        "config/teams/gen9championsvgc2026regmc/generator.usage-eval-2026-10.27c735b6.json",
    ),
    (
        "config/backends/gen9championsvgc2026regmc.damage-kernel.effects.json",
        "config/backends/gen9championsvgc2026regmc.damage-kernel.effects.27c735b6.json",
    ),
    # The version 1 usage prior stays as history with NO replacement: the version 2 prior is its
    # own record version (the `.v2.27c735b6` file replaces the `.v2` one), not the v1 one rebuilt.
    ("config/opponent-model/gen9championsvgc2026regmc/usage-prior.2026-09-1630.json", None),
)


SUPERSEDED_FILE = IDENTITY_DIR / "superseded-records.json"


MIN_PARTS = 3  # "", the event, its first argument
_IDENT = re.compile(r"^(p[1-4])([a-d])?: (.+)$")


def revived(log: list[str]) -> set[tuple[str, str]]:
    """The Pokemon the record's own lines show revived: ``(side, name)`` of a bench Pokemon healed
    (an ident with no slot letter) that fainted earlier on its side."""
    fainted: set[tuple[str, str]] = set()
    found: set[tuple[str, str]] = set()
    for line in log:
        parts = line.split("|")
        if len(parts) < MIN_PARTS or parts[1] not in ("faint", "-heal"):
            continue
        match = _IDENT.match(parts[2])
        if match is None:
            continue
        side, letter, name = match.groups()
        if parts[1] == "faint":
            fainted.add((side, name))
        elif letter is None and (side, name) in fainted:
            found.add((side, name))
    return found


def has_revive(log: list[str]) -> bool:
    """Whether the channel holds a revive (``revived`` is not empty)."""
    return bool(revived(log))


@dataclass
class Difference:
    """One compared record whose old and new encodings differ."""

    record: str
    tensors: list[str]
    columns: list[str]
    revive: bool
    outside: list[str] = field(default_factory=list)  # why it is not a history-facts change

    def declared(self) -> dict[str, Any]:
        return {"record": self.record, "tensors": self.tensors, "columns": self.columns}


@dataclass
class Measure:
    """The two encoders run side by side over the corpus of one table."""

    table_fields_differing: list[str] = field(default_factory=list)
    data_fields_differing: list[str] = field(default_factory=list)
    jobs: int = 0
    records: int = 0
    differences: list[Difference] = field(default_factory=list)
    digests: dict[str, Any] = field(default_factory=dict)
    versions: dict[str, tuple[str, str]] = field(default_factory=dict)
    #: Per configuration: its jobs, records and the SHA-256 of its record digests.
    parts: dict[str, dict[str, Any]] = field(default_factory=dict)

    def problems(self) -> list[str]:
        """Why this is not a declared change of history facts alone (a, b of the module doc)."""
        found: list[str] = []
        if self.table_fields_differing != ["showdown_commit"]:
            found.append(f"the tables differ in {self.table_fields_differing}")
        if self.data_fields_differing:
            found.append(f"the game data differs in {self.data_fields_differing}")
        for item in self.differences:
            found += [f"{item.record}: {why}" for why in item.outside]
            if not item.revive:
                found.append(f"{item.record}: no revive in its channel")
        return found


#: The g200 lineage's exact encoder configuration (its run-config.json, ``model.encoder``): the
#: numeric fields, the options and the real hash of its feature set.
LINEAGE_HASH = "c0ba6961fb75fcca35b5c090cfb46de400bcecf7557b0a1b65f6b1945f489512"
LINEAGE_CONFIG = EncoderConfig(
    volatile_buckets=64,
    condition_buckets=64,
    max_moves=8,
    max_team=6,
    max_picks=4,
    stat_scale=500.0,
    turn_scale=100.0,
    options=read_options(
        "encoder",
        {
            "candidate_matchup": True,
            "history_facts": True,
            "recent_history": True,
            "candidate_features": {
                "feature_set": "probe-outcome/1",
                "feature_set_hash": LINEAGE_HASH,
            },
        },
    ),
)


@dataclass(frozen=True)
class Spec:
    """One configuration read: its name, encoder config and the jobs it reads."""

    name: str
    config: Any
    jobs: Callable[[Callable[[], Any]], Iterator[gate.Job]]


def configs() -> list[Spec]:
    """Every configuration read."""
    found = [Spec("harness", HARNESS_CONFIG, lambda _rows: gate.jobs(format_dir=FORMAT_DIR))]
    sets = dict(PORTED_SETS)
    for stem in OPTION_SETS:
        config = config_with(HARNESS_CONFIG, read_options("encoder", sets[stem]))
        found.append(
            Spec(
                stem,
                config,
                lambda _rows: with_revival(gate.jobs(option_cases=True, format_dir=FORMAT_DIR)),
            )
        )
    for stem, source in features.FEATURE_SETS:
        config = config_with(HARNESS_CONFIG, read_options("encoder", source))
        found.append(
            Spec(
                stem,
                config,
                lambda rows: with_revival(features.jobs(rows(), format_dir=FORMAT_DIR)),
            )
        )
    found.append(
        Spec(
            "lineage",
            LINEAGE_CONFIG,
            lambda rows: with_revival(features.jobs(rows(), format_dir=FORMAT_DIR)),
        )
    )
    return found


def with_revival(jobs: Iterator[gate.Job]) -> Iterator[gate.Job]:
    """``jobs`` and the revival-attacked battle (a revived Pokemon keeps its hits: history-facts/3)
    unless the corpus holds it already."""
    seen = False
    key = f"{gate.relative(REVIVAL_ATTACKED)}"
    for job in jobs:
        seen = seen or job[0].startswith(key)
        yield job
    if not seen:
        document = gate._read(REVIVAL_ATTACKED)
        for seat in ("p1", "p2"):
            player = document.get("as_player", {}).get(seat, seat)
            lines, team = document["channels"][seat]["lines"], document["teams"][seat]

            def run(
                encoder: Encoder,
                mode: Mode,
                player: str = player,
                team: list[dict[str, Any]] = team,
                lines: list[str] = lines,
            ) -> list[dict[str, Any]]:
                return list(subset.channel_records(encoder, player, team, lines, mode))

            yield f"{gate.relative(REVIVAL_ATTACKED)}|{seat}", True, run


@functools.cache
def _old_code() -> types.CodeType:
    """The history copy compiled once (code objects are immutable; each tracker still gets its own
    module namespace)."""
    return compile(OLD_SOURCE.read_text(encoding="utf-8"), str(OLD_SOURCE), "exec")


def old_tracker() -> type:
    """The history-facts/2 ``HistoryTracker`` of the old reducer, from its history copy."""
    name = "areneon_ml.reducer.history_facts_2"
    module = types.ModuleType(name)
    sys.modules[name] = module
    try:
        exec(_old_code(), module.__dict__)
    finally:
        del sys.modules[name]
    tracker: type = module.HistoryTracker
    assert module.HISTORY_FACTS_FORMAT == OLD_FORMAT
    return tracker


@contextmanager
def old_reducer() -> Iterator[None]:
    """The reducer reads its history facts as history-facts/2 did."""
    saved = getattr(reducer, "HistoryTracker")  # noqa: B009
    setattr(reducer, "HistoryTracker", old_tracker())  # noqa: B010
    try:
        yield
    finally:
        setattr(reducer, "HistoryTracker", saved)  # noqa: B010


#: One query encoded: its log, the encoded tensors (None for a refusal), the token rows' Pokemon.
Seen = tuple[list[str], EncodedQuery | None, list[tuple[str, str | None]]]


@contextmanager
def recording() -> Iterator[list[Seen]]:
    """Every query encoded: its log, the encoded tensors (None for a refusal) and the Pokemon of
    each token row, ``(side, name)`` in the encoder's order (own roster, then the opponent's)."""
    items: list[Seen] = []
    pending: list[EncodedQuery] = []
    real_session, real_value = subset.Session, subset.encoded_value

    def value(encoded: EncodedQuery) -> dict[str, Any]:
        pending.append(encoded)
        return real_value(encoded)

    class Recording(real_session):  # type: ignore[valid-type, misc]
        def encode(self, position: int, query: dict[str, Any]) -> dict[str, Any]:
            pending.clear()
            record: dict[str, Any] = super().encode(position, query)
            rows: list[tuple[str, str | None]] = []
            state = self._reducer.state if self._reducer is not None else None
            if state is not None and "value" in record:
                rows = [
                    (side.player, m.name)
                    for side in (state.own, state.opponent)
                    for m in side.roster
                ]
            items.append(
                (query["observation"]["log"], pending[-1] if "value" in record else None, rows)
            )
            return record

    setattr(subset, "Session", Recording)  # noqa: B010
    setattr(subset, "encoded_value", value)  # noqa: B010
    try:
        yield items
    finally:
        setattr(subset, "Session", real_session)  # noqa: B010
        setattr(subset, "encoded_value", real_value)  # noqa: B010


def history_columns(layout: Any) -> dict[str, set[int]]:
    """The indices of the history-facts columns of each column tensor of ``layout``."""
    cat = {c[0] for c in history_of.mon_cat_columns()}
    field_cat = {c[0] for c in history_of.field_cat_columns()}
    names = {
        "mon_cat": (layout.mon_cat, cat),
        "mon_num": (layout.mon_num, {n for n in layout.mon_num if n.startswith("hist_")}),
        "field_cat": (layout.field_cat, field_cat),
        "field_num": (layout.field_num, {n for n in layout.field_num if n.startswith("hist_")}),
    }
    return {
        tensor: {
            i for i, c in enumerate(columns) if (c[0] if isinstance(c, tuple) else c) in wanted
        }
        for tensor, (columns, wanted) in names.items()
    }


def column_name(layout: Any, tensor: str, index: int) -> str:
    column = getattr(layout, tensor)[index]
    return f"{tensor}.{column[0] if isinstance(column, tuple) else column}"


def explain(  # noqa: PLR0913, PLR0917
    record: str,
    old: tuple[dict[str, Any], EncodedQuery | None],
    new: tuple[dict[str, Any], EncodedQuery | None],
    layout: Any,
    log: list[str],
    rows: list[tuple[str, str | None]],
) -> Difference:
    """How one differing record differs, and why it is or is not a history-facts change.

    ``revive`` holds when every Pokemon token that differs is a Pokemon the log shows revived
    (``rows`` names each token row's Pokemon), or, when only field tensors differ, when the log
    shows a revive at all."""
    item = Difference(record, [], [], has_revive(log))
    seen_revived = revived(log)
    mon_rows: set[int] = set()
    (old_record, old_query), (new_record, new_query) = old, new
    if old_query is None or new_query is None:
        item.outside.append(
            f"a refusal differs ({sorted(old_record)} against {sorted(new_record)})"
        )
        return item
    allowed = history_columns(layout)
    new_tensors = new_query.tensors()
    for name, before in sorted(old_query.tensors().items()):
        after = new_tensors[name]
        if before.shape == after.shape and torch.equal(before, after):
            continue
        item.tensors.append(name)
        if name not in COLUMN_TENSORS or before.shape != after.shape:
            item.outside.append(f"tensor {name} differs")
            continue
        changed = (before != after).reshape(-1, before.shape[-1])
        if name.startswith("mon_"):
            mon_rows.update(torch.nonzero(changed.any(dim=1)).flatten().tolist())
        flat = changed.any(dim=0)
        for index in torch.nonzero(flat).flatten().tolist():
            item.columns.append(column_name(layout, name, index))
            if index not in allowed[name]:
                item.outside.append(
                    f"column {column_name(layout, name, index)} is no history-facts column"
                )
    if mon_rows:
        item.revive = all(i < len(rows) and rows[i] in seen_revived for i in mon_rows)
    if not item.tensors:
        item.outside.append("the whole-query digest differs while no tensor does")
        item.tensors.append("query_sha256")
        item.columns.append("query_sha256")
    return item


def measure(
    old_table: dict[str, Any],
    new_table: dict[str, Any],
    table: str = "",
    names: Sequence[str] | None = None,
    limit: int | None = None,
) -> Measure:
    """Read the corpus under both cuts' encoders; the result says how they differ.

    ``names`` restricts it to those configurations (every one by default), ``limit`` to the first
    jobs of each (a control reads a few; a verification all)."""
    result = Measure()
    result.table_fields_differing = sorted(
        key for key in set(old_table) | set(new_table) if old_table.get(key) != new_table.get(key)
    )
    old_data, new_data = history_game(old_table, SIDE_TABLES), GameData.from_table(new_table)
    result.data_fields_differing = same_data(old_data, new_data, include_side=True)
    outcome = dict(features.FEATURE_SETS)["outcome"]
    rows: dict[str, Any] = {}

    def synthesized() -> Any:
        """The probe rows the feature sets read: synthesized once, by the new encoder."""
        if not rows:
            encoder = Encoder(
                new_data, config_with(HARNESS_CONFIG, read_options("encoder", outcome))
            )
            rows.update(features.synthesized(encoder, FORMAT_DIR))
        return rows

    for spec in (c for c in configs() if names is None or c.name in names):
        old_encoder, new_encoder = Encoder(old_data, spec.config), Encoder(new_data, spec.config)
        if old_encoder.layout.as_dict() != new_encoder.layout.as_dict():
            result.data_fields_differing.append(f"layout of {spec.name}")
        result.versions[spec.name] = (
            encoder_version(old_data, spec.config, OLD_FORMAT, RECORD_ENCODER_FORMAT),
            encoder_version(new_data, spec.config, NEW_FORMAT, RECORD_ENCODER_FORMAT),
        )
        part: dict[str, Any] = {"jobs": 0, "records": 0, "digests": {}}
        result.parts[spec.name] = part
        for key, _channel, run in itertools.islice(spec.jobs(synthesized), limit):
            with old_reducer(), recording() as seen_old:
                old_records = run(old_encoder, Mode(digests=True))
            with recording() as seen_new:
                new_records = run(new_encoder, Mode(digests=True))
            count = max(len(old_records), len(new_records))
            old_digests, new_digests = record_digests(old_records, new_records)
            digest = [old_digests, new_digests]
            result.jobs += 1
            result.records += count
            result.digests[f"{spec.name}|{key}"] = digest
            part["jobs"] += 1
            part["records"] += count
            part["digests"][key] = digest
            if len(old_records) != len(new_records):
                result.data_fields_differing.append(f"record count of {spec.name}|{key}")
                continue
            for position, (a, b) in enumerate(zip(old_records, new_records, strict=True)):
                if exactly_equal(a, b):
                    continue
                record_id = f"{table}|{spec.name}|{key}|{a['index']}"
                result.differences.append(
                    explain(
                        record_id,
                        (a, seen_old[position][1]),
                        (b, seen_new[position][1]),
                        new_encoder.layout,
                        seen_new[position][0],
                        seen_new[position][2],
                    )
                )
    return result


def exactly_equal(a: object, b: object) -> bool:
    """Whether two records are equal and of the same type at every node.

    Python treats ``True == 1`` and ``1 == 1.0``, but the canonical form writes them differently,
    so two such records have different digests. The plain comparison runs first (it is fast and
    rejects most pairs); the type walk only runs on a pair that compares equal."""
    return a == b and _same_types(a, b)


def _same_types(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return all(_same_types(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return all(_same_types(x, y) for x, y in zip(a, b, strict=True))
    return True


def record_digests(
    old_records: Sequence[dict[str, Any]], new_records: Sequence[dict[str, Any]]
) -> tuple[list[list[Any]], list[list[Any]]]:
    """The ``[index, digest]`` lists of the old and the new records.

    A record the old and the new encoder read alike (same values and same types) is hashed once:
    the same bytes of the same record. A record that differs, or a refusal, is hashed again."""
    old_digests = [[r["index"], gate._digest(r)] for r in old_records]
    new_digests = [
        list(old_digests[at])
        if at < len(old_records) and exactly_equal(old_records[at], r)
        else [r["index"], gate._digest(r)]
        for at, r in enumerate(new_records)
    ]
    return old_digests, new_digests


def table_file(name: str, old: bool) -> Path:
    return HISTORY_DIR / f"{name}.{OLD_COMMIT[:8]}.json" if old else FORMAT_DIR / f"{name}.json"


def history_files() -> list[dict[str, str]]:
    """The old cut's history files (the reducer source and its side tables) with their hashes."""
    paths = [OLD_SOURCE, *(SIDE_TABLES / name for name in SIDE_FILES)]
    return [
        {
            "path": p.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in paths
    ]


def superseded() -> dict[str, Any]:
    """The history list: each record kept as history with the SHA-256 of its bytes and the file
    that replaces it (None: kept as history with no replacement)."""
    return {
        "schema_version": 1,
        "records": [
            {
                "path": old,
                "sha256": hashlib.sha256((ROOT / old).read_bytes()).hexdigest(),
                "replaced_by": new,
            }
            for old, new in SUPERSEDED
        ],
    }


def config_entry(spec: Spec, versions: list[dict[str, Any]]) -> dict[str, Any]:
    """One ``option_sets`` entry: the exact configuration, its feature set, its versions."""
    entry: dict[str, Any] = {"name": spec.name, "config": config_text(spec.config)}
    chosen = feature_set(spec.config.options)
    if chosen is not None:
        entry["feature_set"] = chosen.feature_set
        entry["feature_set_hash"] = chosen.feature_set_hash
    entry["versions"] = versions
    return entry


def build(names: Sequence[str] | None = None, limit: int | None = None) -> dict[str, Any]:
    """The rebind record, from a fresh verification (refused unless every table pair is a
    declared change of history facts alone)."""
    tables: list[dict[str, Any]] = []
    totals = Measure()
    parts: list[Any] = []
    versions: dict[str, list[dict[str, Any]]] = {}
    for name in TABLES:
        old_bytes, new_bytes = (
            table_file(name, True).read_bytes(),
            table_file(name, False).read_bytes(),
        )
        old_table, new_table = json.loads(old_bytes), json.loads(new_bytes)
        result = measure(old_table, new_table, name, names, limit)
        problems = result.problems()
        if problems:
            raise SystemExit(
                f"{name}: not a declared change of history facts alone: {problems[:5]}"
            )
        totals.jobs += result.jobs
        totals.records += result.records
        totals.differences += result.differences
        for option_set, (old_version, new_version) in result.versions.items():
            part = result.parts[option_set]
            digest = hashlib.sha256(jcs(part["digests"])).hexdigest()
            parts.append([name, option_set, digest])
            versions.setdefault(option_set, []).append(
                {
                    "table": name,
                    "old_encoder_version": old_version,
                    "new_encoder_version": new_version,
                    "jobs": part["jobs"],
                    "records": part["records"],
                    "corpus_digest": digest,
                }
            )
        old_data, new_data = history_game(old_table, SIDE_TABLES), GameData.from_table(new_table)
        tables.append(
            {
                "table": name,
                "old": {
                    "engine_data_hash": old_data.engine_data_hash,
                    "table_file": table_file(name, True).relative_to(ROOT).as_posix(),
                    "table_sha256": hashlib.sha256(old_bytes).hexdigest(),
                },
                "new": {"engine_data_hash": new_data.engine_data_hash},
            }
        )
    differences = [d.declared() for d in totals.differences]
    return {
        "schema_version": 1,
        "format_id": FORMAT,
        "old_showdown_commit": OLD_COMMIT,
        "new_showdown_commit": NEW_COMMIT,
        "old_history_facts_format": OLD_FORMAT,
        "new_history_facts_format": NEW_FORMAT,
        "tables": tables,
        "history_files": history_files(),
        "verification": {
            "corpus": "native-observation-encoder-gate",
            "option_sets": [
                config_entry(spec, versions[spec.name])
                for spec in configs()
                if names is None or spec.name in names
            ],
            "jobs": totals.jobs,
            "records": totals.records,
            "differing_records": len(differences),
            "differing_share_ppm": len(differences) * 1_000_000 // totals.records,
            "table_fields_differing": ["showdown_commit"],
            "differences": differences,
            "differences_digest": differences_digest(differences),
            "corpus_digest": hashlib.sha256(jcs(parts)).hexdigest(),
        },
    }


def part_problems(record: dict[str, Any], table: str, name: str) -> list[str]:
    """How the committed ``record`` differs from a fresh reading of one part (a configuration on one
    table): its problems, its versions, jobs, records and digest, and its declared differences."""
    old_table = json.loads(table_file(table, True).read_bytes())
    new_table = json.loads(table_file(table, False).read_bytes())
    result = measure(old_table, new_table, table, [name])
    found = result.problems()
    part = result.parts[name]
    fresh = {
        "table": table,
        "old_encoder_version": result.versions[name][0],
        "new_encoder_version": result.versions[name][1],
        "jobs": part["jobs"],
        "records": part["records"],
        "corpus_digest": hashlib.sha256(jcs(part["digests"])).hexdigest(),
    }
    (entry,) = [e for e in record["verification"]["option_sets"] if e["name"] == name]
    if fresh not in entry["versions"]:
        found.append(f"{table}|{name}: the declared part is not the measured one")
    prefix = f"{table}|{name}|"
    declared = [d for d in record["verification"]["differences"] if d["record"].startswith(prefix)]
    if declared != [d.declared() for d in result.differences]:
        found.append(f"{table}|{name}: the declared differences are not the measured ones")
    return found


def record_path(record: dict[str, Any]) -> Path:
    first = record["tables"][0]
    old, new = first["old"]["engine_data_hash"][:12], first["new"]["engine_data_hash"][:12]
    return IDENTITY_DIR / f"encoder-rebind-{old}-{new}.json"


def text(record: dict[str, Any]) -> str:
    return json.dumps(record, indent=2) + "\n"


def unapproved(record: dict[str, Any]) -> dict[str, Any]:
    """The record without its approval: what ``record_sha256`` hashes and the verifier compares."""
    return {k: v for k, v in record.items() if k != "approval"}


def undeclared(record: dict[str, Any], fresh: dict[str, Any]) -> list[str]:
    """How the committed ``record`` differs from a fresh verification (its approval aside):
    the declared differing records are the measured ones, exactly (c of the module doc)."""
    found: list[str] = []
    declared = {d["record"]: d for d in record["verification"]["differences"]}
    measured = {d["record"]: d for d in fresh["verification"]["differences"]}
    found += [f"undeclared difference {r}" for r in sorted(measured.keys() - declared.keys())]
    found += [
        f"declared difference {r} not measured" for r in sorted(declared.keys() - measured.keys())
    ]
    found += [
        f"difference {r} differs in its tensors or columns"
        for r in sorted(declared.keys() & measured.keys())
        if declared[r] != measured[r]
    ]
    if not found and unapproved(record) != unapproved(fresh):
        found.append("the record is not what a fresh verification gives")
    return found


def main(argv: list[str]) -> int:
    record = build()
    path = record_path(record)
    if "--write" in argv:
        IDENTITY_DIR.mkdir(parents=True, exist_ok=True)
        # An existing approval survives only for unchanged content (it binds that content).
        kept = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if "approval" in kept and unapproved(kept) == unapproved(record):
            record = {**unapproved(record), "approval": kept["approval"]}
        path.write_text(text(record), encoding="utf-8")
        SUPERSEDED_FILE.write_text(json.dumps(superseded(), indent=2) + "\n", encoding="utf-8")
    else:
        if not path.exists():
            print(f"{path.name} is missing", file=sys.stderr)
            return 1
        problems = undeclared(json.loads(path.read_text(encoding="utf-8")), record)
        if problems:
            print("\n".join(problems[:20]), file=sys.stderr)
            return 1
    shown = record["verification"]
    print(
        f"{path.name}: {shown['records']} records, "
        f"{shown['differing_records']} differing ({shown['differing_share_ppm']} ppm)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
