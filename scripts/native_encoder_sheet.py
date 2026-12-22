"""The ``opponent_sheet`` gate of the native encoder (the sheet columns of ADR-033).

``uv run python -m scripts.native_encoder_sheet`` writes ``fixtures/native-observation/
encoder-view/sheet/``:

* ``blocks.json``: the ``opponent_sheet`` block of every query of the gate's decision jobs (the A1
  and A2 forms of ``a2-pairs.json`` and the golden choice corpus, both seats), as ``synthesize``
  builds it from the query's own channel;
* ``cases/``: the hand-written cases (a block the encoder refuses in each of its ways, every source
  and every refusal code, an entry past ``k``, an id the engine data lacks, every shape the native
  driver reads as a crash), run under the sets without ``candidate_features``;
* ``<set>.json`` for each set of ``SHEET_SETS``: the set's options, ``encoder_version`` and column
  widths, and the SHA-256 of the JCS record of each query of each job (the per-tensor SHA-256 and
  the whole-query digest in one record) and of the same jobs read as ``value_only`` queries (which
  an encoder that reads the block refuses).

The jobs: the decision jobs with their blocks (and, under the set with ``probe-damage/2``, the rows
of ``features/rows.json``, so the speed columns that follow the sheet's are written beside them)
and the hand-written cases. A channel job has no block to read, so it is not a job of this gate.

**The blocks are synthetic.** The real blocks are the TS builders' (the engine-sent sheet in the
open regime, the belief's marginals in the closed one); the gate needs the encoder's reading of a
block, so ``synthesize`` gives each previewed opponent of the query's reduced state a slot with
deterministic values derived from its key: every source, between none and ``k`` entries per field
with ids of the engine data (a null item id among them), parts per million that vary, and a refusal
code on about one block in eleven. The two sides read the same file.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Iterator
from typing import Any

from areneon_contracts.opponent_sheet import engine_sheet_hash
from areneon_ml.model import sheet as sheet_of
from areneon_ml.model.encoder import Encoder, encoder_version
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.options import read_options
from areneon_ml.reducer.reducer import ChannelReducer

from scripts import native_encoder_features as features
from scripts import native_encoder_gate as gate
from scripts import native_reducer_gate as reducer_gate
from scripts.native_encoder_options import HASH, config_with, widths_of
from scripts.native_encoder_subset import HARNESS_CONFIG, Mode

SHEET_DIR = gate.GATE_DIR / "sheet"
CASES_DIR = SHEET_DIR / "cases"
PPM = sheet_of.PPM
SHEET = {"opponent_sheet": {"feature_set": "opponent-sheet/1", "feature_set_hash": HASH}}
LINEAGE = {
    "candidate_matchup": True,
    "candidate_target": True,
    "recent_history": True,
    "history_facts": True,
}
# The sets of the gate: file stem, options. The third carries the damage rows too, so the speed
# columns that follow the sheet's are checked in place.
SHEET_SETS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("sheet", SHEET),
    ("matchup-target-recent-history-sheet", {**LINEAGE, **SHEET}),
    ("matchup-target-recent-history-damage-2-sheet", {**LINEAGE, **features.DAMAGE_TWO, **SHEET}),
)
NATURES = (
    "adamant",
    "bashful",
    "bold",
    "brave",
    "calm",
    "careful",
    "docile",
    "gentle",
    "hardy",
    "hasty",
    "impish",
    "jolly",
    "lax",
    "lonely",
    "mild",
    "modest",
    "naive",
    "naughty",
    "quiet",
    "quirky",
    "rash",
    "relaxed",
    "sassy",
    "serious",
    "timid",
)
KINDS = ("engine-sheet", "belief", "revealed-only")


def _hash(*key: object) -> int:
    return int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], "big")


def _reduced(game: GameData, query: dict[str, Any]) -> Any:
    """The reduced state of a query's channel, or None when the reference cannot read it."""
    observation = query["observation"]
    try:
        reducer = ChannelReducer(
            observation["player"], observation["team"]["team"], game.vocabulary
        )
        for line in observation["log"]:
            reducer.feed(line)
        return reducer.state
    except Exception:
        return None


def _ids(vocabulary: Any, h: int, count: int) -> list[str]:
    """``count`` distinct ids of an engine-data vocabulary, chosen by ``h``."""
    names = sorted(vocabulary.index)
    step = (h >> 20) % 97 + 1
    while math.gcd(step, len(names)) != 1:
        step += 1
    return [names[(h + j * step) % len(names)] for j in range(count)]


def _weights(h: int, count: int, top: int) -> list[int]:
    """``count`` descending parts per million, the largest at most ``top``."""
    values = sorted({1 + (h >> (4 * j)) % (top // 2 + 1) for j in range(count)}, reverse=True)
    while len(values) < count:
        values.append(max(1, values[-1] // 2))
    return [min(top, max(1, v)) for v in values[:count]]


def _field(
    game: GameData, key: tuple[object, ...], name: str, k: int, refused: bool
) -> dict[str, Any]:
    h = _hash("field", *key, name)
    source = "unknown" if refused else sheet_of.SOURCES[h % len(sheet_of.SOURCES)]
    count = 0 if source == "unknown" else min(k, (h >> 8) % (k + 1))
    if source == "revealed":
        count = min(count, 1) or 1
    vocabulary = {"item": game.items, "ability": game.abilities, "moves": game.moves}.get(name)
    ids: list[str | None] = (
        list(dict.fromkeys(NATURES[(h >> (3 * j)) % len(NATURES)] for j in range(count)))
        if name == "nature"
        else list(_ids(vocabulary, h >> 5, count))
    )
    if name == "item" and ids and (h >> 16) % 5 == 0:
        ids[-1] = None
    top = PPM if source == "revealed" else PPM - 1
    values = _weights(h >> 24, len(ids), top)
    key_name = "inclusion_ppm" if name == "moves" else "ppm"
    entries = [
        {"id": i, key_name: PPM if source == "revealed" else v}
        for i, v in zip(ids, values, strict=True)
    ]
    if name == "moves":
        return {"source": source, "entries": entries, "slots_known": min(4, len(entries))}
    other = 0 if source in ("unknown", "revealed") else max(0, PPM - sum(values))
    return {"source": source, "entries": entries, "other_ppm": other}


def _slot(game: GameData, key: tuple[object, ...], species: str, refused: bool) -> dict[str, Any]:
    h = _hash("slot", *key)
    brought = "unknown" if refused else ("revealed", "predicted", "unknown")[h % 3]
    ppm = {"revealed": PPM, "unknown": 0}.get(brought, (h >> 8) % (PPM + 1))
    return {
        "species": species,
        "brought_ppm": ppm,
        "brought_source": brought,
        "item": _field(game, key, "item", sheet_of.K_ITEM, refused),
        "ability": _field(game, key, "ability", sheet_of.K_ABILITY, refused),
        "nature": _field(game, key, "nature", sheet_of.K_NATURE, refused),
        "moves": _field(game, key, "moves", sheet_of.K_MOVES, refused),
    }


def synthesize(
    game: GameData, query: dict[str, Any], key: tuple[object, ...]
) -> dict[str, Any] | None:
    """The ``opponent_sheet`` of a query's channel: one slot per previewed opponent, or None when
    the channel is not one the reference reads."""
    state = _reduced(game, query)
    if state is None:
        return None
    h = _hash("block", *key)
    refusal = sheet_of.REFUSALS[(h >> 8) % len(sheet_of.REFUSALS)] if h % 11 == 0 else None
    slots = []
    for i, mon in enumerate(m for m in state.opponent.roster if not m.phantom):
        shown = mon.species if mon.species else mon.base_species
        base_of = game.vocabulary.species_base
        species = shown if base_of.get(shown) == mon.base_species else mon.base_species
        slots.append(_slot(game, (*key, i), species, refusal is not None))
    source: dict[str, Any] = {"kind": KINDS[(h >> 16) % len(KINDS)], "hash": HASH}
    if refusal is not None:
        source["refusal"] = refusal
    return {"source": source, "slots": slots}


def synthesized(game: GameData) -> dict[str, list[dict[str, Any] | None]]:
    """The block of every query of the decision jobs, by rows key."""
    return {
        rows_key: [synthesize(game, q, (rows_key, i)) for i, q in enumerate(queries)]
        for _, rows_key, queries in features.decision_queries()
    }


def _as_sent(block: Any) -> Any:
    """The block as the encoder reads it: an engine-sheet block names the option's hash through the
    derived one (the worker's rule; the committed blocks keep the option's hash, which the Rust gate
    reads as is)."""
    if not isinstance(block, dict):
        return block
    source = block.get("source")
    # Only a block naming the option's hash is rewritten: a case with another hash stays negative.
    if (
        not isinstance(source, dict)
        or source.get("kind") != "engine-sheet"
        or source.get("hash") != HASH
    ):
        return block
    return {**block, "source": {**block["source"], "hash": engine_sheet_hash(HASH)}}


def _with(
    queries: list[dict[str, Any]],
    blocks: list[dict[str, Any] | None],
    rows: list[dict[str, Any] | None] | None,
) -> list[dict[str, Any]]:
    out = []
    for i, (query, block) in enumerate(zip(queries, blocks, strict=True)):
        row = dict(query)
        if block is not None:
            row["opponent_sheet"] = _as_sent(block)
        if rows is not None and rows[i] is not None:
            row["candidate_features"] = features.for_set(rows[i], features.DAMAGE_2)
        out.append(row)
    return out


def jobs(
    blocks: dict[str, list[dict[str, Any] | None]],
    rows: dict[str, list[dict[str, Any] | None]],
    with_rows: bool,
) -> Iterator[gate.Job]:
    """Every job of the sheet gate under a set: the decision jobs with their blocks (and rows) and,
    under a set without ``candidate_features``, the hand-written cases."""
    for key, rows_key, queries in features.decision_queries():
        found = _with(queries, blocks[rows_key], rows[rows_key] if with_rows else None)
        yield key, False, gate._queries_run(found)
    if not with_rows:
        for path in sorted(CASES_DIR.glob("*.json")):
            yield (
                f"{gate.relative(path)}|q",
                False,
                gate._queries_run(
                    [
                        {**q, "opponent_sheet": _as_sent(q["opponent_sheet"])}
                        if "opponent_sheet" in q
                        else q
                        for q in gate.case_queries(gate._read(path))
                    ]
                ),
            )


def sheet_expected(
    stem: str,
    source: dict[str, Any],
    game: GameData,
    blocks: dict[str, Any],
    rows: dict[str, Any],
) -> dict[str, Any]:
    """The file of one sheet set: its identity and the digest of each record of every job, plain
    and as ``value_only`` queries."""
    config = config_with(HARNESS_CONFIG, read_options("encoder", source))
    encoder = Encoder(game, config)
    records: dict[str, Any] = {}
    value_only: dict[str, Any] = {}
    with_rows = "candidate_features" in source
    for key, _, run in jobs(blocks, rows, with_rows):
        records[key] = [[r["index"], gate._digest(r)] for r in run(encoder, Mode(digests=True))]
        only = run(encoder, Mode(value_only=True, digests=True))
        value_only[key] = [[r["index"], gate._digest(r)] for r in only]
    return {
        "data_class": "synthetic",
        "name": stem,
        "options": source,
        "encoder_version": encoder_version(game, config),
        "layout": widths_of(encoder.layout),
        "records": records,
        "value_only": value_only,
    }


def build() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """``blocks.json`` and the file of each sheet set."""
    game = GameData.from_table(gate._read(reducer_gate.ENGINE_FILE))
    blocks = synthesized(game)
    rows = gate._read(features.FEATURES_DIR / "rows.json")["rows"]
    document = {"data_class": "synthetic", "blocks": blocks}
    files = {stem: sheet_expected(stem, source, game, blocks, rows) for stem, source in SHEET_SETS}
    return document, files


def write() -> dict[str, int]:
    document, files = build()
    SHEET_DIR.mkdir(parents=True, exist_ok=True)
    (SHEET_DIR / "blocks.json").write_text(
        json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    for stem, body in files.items():
        (SHEET_DIR / f"{stem}.json").write_text(
            json.dumps(body, separators=(",", ":")) + "\n", encoding="utf-8"
        )
    return {
        "sets": len(files),
        "records": sum(len(v) for body in files.values() for v in body["records"].values()),
    }


if __name__ == "__main__":
    print(json.dumps(write()), file=sys.stderr)
