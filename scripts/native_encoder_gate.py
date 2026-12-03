"""The encoder-view gate fixtures of the native observation path (ADR-033 step A3).

``uv run python -m scripts.native_encoder_gate`` writes ``fixtures/native-observation/encoder-view/
data.json`` (the engine-data table and the reducer-view data the reference builds its game data
from, by SHA-256, the option-less encoder configuration and its ``encoder_version``) and
``expected.json`` (the SHA-256 of the JCS bytes of each record the Python encoder gives). The Rust
test (``crates/areneon-observe/tests/encoder_tensors.rs``) recomputes the records from the same data
and the same queries and compares the digests, so the comparison runs without Python;
``tests/scripts/test_native_encoder_gate.py`` holds these files equal to a fresh reference run.

A record is ``{"index", "value": {"kind", "n_own", "tensors": {name: {"dtype", "shape",
"sha256"}}}}``
(the SHA-256 is over the tensor's exact bytes, little endian and row major) or ``{"index",
"refusal"}``. The jobs:

* every channel of every channel corpus, both seats: each ``|request|`` line that asks for a
  decision,
  encoded as the query its prefix makes with no candidates (``index`` is the line); a refusal ends
  it;
* ``a2-pairs.json``, the A1 and A2 form of every decision, with the enumerator's candidates;
* the golden choice corpus (``choices/*.json``): the player's own channel up to the request and
  every
  candidate of the case;
* the hand-written cases under ``cases/``: ``{"data_class": "synthetic", "teams": {...}, "queries":
  [{"player", "team", "kind", "log", "candidates"}]}`` where ``team`` names an entry of ``teams``
  and
  each candidate is ``[choice, pending]``; the queries are read by one session, in order, and a
  refusal does not end it (``index`` is the position).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs
from areneon_ml.model.encoder import ENCODER_FORMAT, Encoder, encoder_version
from areneon_ml.model.gamedata import GameData

from scripts import native_reducer_gate as reducer_gate
from scripts.native_encoder_subset import (
    HARNESS_CONFIG,
    channel_records,
    make_query,
    query_records,
)

ROOT = Path(__file__).resolve().parents[1]
GATE_DIR = ROOT / "fixtures" / "native-observation" / "encoder-view"
FORMAT_DIR = reducer_gate.FORMAT_DIR
PAIRS_FILE = FORMAT_DIR / "a2-pairs.json"
CHOICES_DIR = FORMAT_DIR / "choices"
CHOICE_CHANNELS = FORMAT_DIR / "choice-channels" / "channels.json"
Expected = dict[str, list[list[Any]]]


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(record: dict[str, Any]) -> str:
    return hashlib.sha256(jcs(record)).hexdigest()


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def pair_queries(document: dict[str, Any], side: str) -> list[dict[str, Any]]:
    """Each decision of the pairs file as the A1 (``a1``) or A2 (``a2``) form of its query."""
    out = []
    for decision in document["decisions"]:
        shown = decision[side]
        log = document["streams"][side][shown["stream"]][: shown["length"]]
        out.append(
            make_query(
                decision["kind"],
                decision["seat"],
                document["teams"][decision["team"]],
                log,
                decision["candidates"],
            )
        )
    return out


def choice_query(case: dict[str, Any], lines: list[str]) -> dict[str, Any]:
    """The single query of a golden choice case: the player's channel and every candidate."""
    player = case["player"]
    kind = "preview" if case["phase"] == "preview" else "battle"
    candidates = [(c["choice"], c["pending"]) for c in case["candidates"]]
    return make_query(kind, player, case["teams"][player], lines, candidates)


def case_queries(document: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for q in document["queries"]:
        query = make_query(
            q["kind"], q["player"], document["teams"][q["team"]], q["log"], q["candidates"]
        )
        query.update({k: q[k] for k in ("candidate_features", "opponent_sheet") if k in q})
        out.append(query)
    return out


def build() -> tuple[dict[str, Any], Expected, dict[str, int]]:
    """The data file, the expected digests and the counts of the run."""
    vocab_data = _read(reducer_gate.GATE_DIR / "data.json")
    table = _read(reducer_gate.ENGINE_FILE)
    game = GameData.from_table(table)
    encoder = Encoder(game, HARNESS_CONFIG)
    data = {
        "engine_data_sha256": hashlib.sha256(reducer_gate.ENGINE_FILE.read_bytes()).hexdigest(),
        "reducer_view_data_sha256": hashlib.sha256(
            (reducer_gate.GATE_DIR / "data.json").read_bytes()
        ).hexdigest(),
        "encoder_format": ENCODER_FORMAT,
        "config": HARNESS_CONFIG.as_dict(),
        "encoder_version": encoder_version(game, HARNESS_CONFIG),
        "attribute_digest": game.attribute_digest,
    }
    assert vocab_data["engine_data_sha256"] == data["engine_data_sha256"]
    expected: Expected = {}
    counts = {"records": 0, "jobs": 0, "refused": 0, "values": 0}

    def keep(key: str, records: list[dict[str, Any]]) -> None:
        expected[key] = [[r["index"], _digest(r)] for r in records]
        counts["jobs"] += 1
        counts["records"] += len(records)
        counts["refused"] += sum("refusal" in r for r in records)
        counts["values"] += sum("value" in r for r in records)

    for directory, numbered in reducer_gate.CORPORA:
        for name in reducer_gate._names(FORMAT_DIR / directory, numbered):
            path = FORMAT_DIR / directory / name
            document = _read(path)
            for seat in reducer_gate.SEATS:
                player = document.get("as_player", {}).get(seat, seat)
                lines = document["channels"][seat]["lines"]
                records = list(channel_records(encoder, player, document["teams"][seat], lines))
                keep(f"{relative(path)}|{seat}", records)
    pairs = _read(PAIRS_FILE)
    for side in ("a1", "a2"):
        keep(
            f"{relative(PAIRS_FILE)}|{side}",
            list(query_records(encoder, pair_queries(pairs, side))),
        )
    channels = _read(CHOICE_CHANNELS)
    for path in sorted(CHOICES_DIR.glob("*.json")):
        case = _read(path)
        query = choice_query(case, channels[path.name]["lines"])
        keep(f"{relative(path)}|{case['player']}", list(query_records(encoder, [query])))
    for path in sorted((GATE_DIR / "cases").glob("*.json")):
        keep(f"{relative(path)}|q", list(query_records(encoder, case_queries(_read(path)))))
    return data, expected, counts


def write() -> dict[str, int]:
    data, expected, counts = build()
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    (GATE_DIR / "data.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    body = {"data_class": "synthetic", "records": expected}
    (GATE_DIR / "expected.json").write_text(
        json.dumps(body, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    return counts


if __name__ == "__main__":
    print(json.dumps(write()), file=sys.stderr)
