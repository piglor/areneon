"""The Python encoder's reading of real ``probe-damage/4`` and ``probe-damage-sheet/1`` rows.

``uv run --locked python -m scripts.native_state_rows_reference --rows DIR --out FILE`` reads the
files ``native-rows-ref.ts DIR --field-state`` wrote (the TypeScript builders' rows of both sets at
the move requests of the committed battles, closed-sheet and open-sheet games), gives each request
to the Python ``Encoder`` with those rows and the request's candidates, and writes the whole-query
digest (``areneon_ml.model.query_digest``) of each. The Rust test
(``crates/areneon-observe/tests/state_rows.rs``) runs it in CI, encodes the same queries and holds
every digest equal. Nothing is committed.

A run names ``probe-damage-sheet/1`` only beside the ``opponent_sheet`` option, so those queries
also carry a block: the synthetic one of ``scripts/native_encoder_sheet.py`` (the gate is the
encoder's reading of rows beside a block, not the block's builder), written out so that both sides
read the same.

The file is ``{"data_class": "synthetic", "sets": {set: {"options": ..., "jobs": {file name:
[[line index, digest, block]]}}}}``: every open-sheet game and every fourth closed one, the digest
``null`` for a refusal and the block ``null`` under ``probe-damage/4``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from areneon_ml.model.encoder import Encoder
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.options import read_options

from scripts import native_encoder_gate as gate
from scripts import native_encoder_sheet as sheet
from scripts import native_reducer_gate as reducer_gate
from scripts.native_encoder_options import config_with
from scripts.native_encoder_subset import HARNESS_CONFIG, Mode, make_query

ROOT = Path(__file__).resolve().parents[1]
STATE = "probe-damage/4"
SHEET = "probe-damage-sheet/1"
#: Of the closed-sheet games, one file in this many; the open-sheet ones are all read.
CLOSED_STEP = 4
#: Closed-sheet games that are all read too, outside that count: they move no other choice.
ADDED = ("asleep-in-terrain__", "held-berry__")


def options_of(name: str, feature_set_hash: str) -> dict[str, Any]:
    """The encoder options of a run that names the set."""
    rows = {"candidate_features": {"feature_set": name, "feature_set_hash": feature_set_hash}}
    return {**rows, **sheet.SHEET} if name == SHEET else rows


def chosen(directory: Path) -> list[tuple[str, dict[str, Any]]]:
    """The files of the reference that are read, by name."""
    files = [
        (path.name, json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(directory.glob("*.json"))
    ]
    closed = [item for item in files if item[1]["team_sheets"] == "closed"]
    counted = [item for item in closed if not item[0].startswith(ADDED)]
    added = [item for item in closed if item[0].startswith(ADDED)]
    opened = [item for item in files if item[1]["team_sheets"] == "open"]
    return counted[::CLOSED_STEP] + added + opened


def job(encoder: Encoder, game: GameData, name: str, key: str, file: dict[str, Any]) -> Any:
    """``[line index, digest, block]`` of each request the builders gave rows for."""
    battle = json.loads((ROOT / file["file"]).read_text(encoding="utf-8"))
    seat = file["seat"]
    lines, team = battle["channels"][seat]["lines"], battle["teams"][seat]
    candidates = {r["index"]: r["candidates"] for r in file["requests"]}
    queries, blocks, indices = [], [], []
    for record in file["records"]:
        if "refusal" in record:
            continue
        index = record["index"]
        listed = [(choice, False) for choice in candidates[index]]
        query = make_query("battle", seat, team, lines[: index + 1], listed)
        query["candidate_features"] = record["value"][name]
        block = sheet.synthesize(game, query, (key, index)) if name == SHEET else None
        if block is not None:
            query["opponent_sheet"] = sheet._as_sent(block)
        queries.append(query)
        blocks.append(block)
        indices.append(index)
    records = gate._queries_run(queries)(encoder, Mode(digests=True))
    return [
        [index, r["value"]["query_sha256"] if "value" in r else None, block]
        for index, r, block in zip(indices, records, blocks, strict=True)
    ]


def reference(directory: Path) -> dict[str, Any]:
    """The digests of every chosen file under each set."""
    game = GameData.from_table(json.loads(reducer_gate.ENGINE_FILE.read_text(encoding="utf-8")))
    files = chosen(directory)
    out: dict[str, Any] = {}
    for name in (STATE, SHEET):
        hashes = {file["hashes"][name] for _, file in files}
        if len(hashes) != 1:
            raise ValueError(f"{len(hashes)} feature set hashes of {name} in one reference")
        source = options_of(name, hashes.pop())
        encoder = Encoder(game, config_with(HARNESS_CONFIG, read_options("encoder", source)))
        jobs = {key: job(encoder, game, name, key, file) for key, file in files}
        out[name] = {"options": source, "jobs": jobs}
    return out


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    body = {"data_class": "synthetic", "sets": reference(args.rows)}
    args.out.write_text(json.dumps(body, separators=(",", ":")) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
