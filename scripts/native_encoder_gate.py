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

Step A3b adds three files beside ``expected.json`` (which stays byte for byte as A3a wrote it):

* ``expected-query.json``: ``digests``, per job key, ``[index, whole-query digest]`` of each record
  (``null`` for a refusal; the digest of ``areneon_ml.model.query_digest``, ADR-033 section 5.4),
  and ``value_only``, the SHA-256 of the JCS record of every job that is not a channel corpus read
  with ``value_only=True`` (a channel job has no candidates, so its value-only records must equal
  the ordinary ones, which the build asserts);
* ``option-sets.json``: the list of encoder option sets (``scripts/native_encoder_options.py``)
  with the result the native subset gives each and, where the reference can build it, its
  ``encoder_version`` and the widths of its column tables;
* ``digest-vectors.json``: tensors as hex with their whole-query digest or refusal.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from areneon_contracts.contracts import jcs
from areneon_ml.model.encoder import ENCODER_FORMAT, Encoder, encoder_version
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.query_digest import DigestError, tensors_digest

from scripts import native_reducer_gate as reducer_gate
from scripts.native_encoder_options import option_rows
from scripts.native_encoder_subset import (
    HARNESS_CONFIG,
    Mode,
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
DTYPES = {"int64": torch.int64, "float32": torch.float32}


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


def _hex(tensor: torch.Tensor) -> str:
    flat = tensor.contiguous().reshape(-1)
    return bytes(flat.view(torch.uint8).tolist()).hex() if flat.numel() else ""


def _bits(*patterns: int) -> torch.Tensor:
    return torch.frombuffer(
        bytearray(struct.pack(f"<{len(patterns)}I", *patterns)), dtype=torch.float32
    )


def digest_vectors() -> list[dict[str, Any]]:
    """Tensors as hex with their digest or refusal: the vectors the Rust digest must equal."""
    ints = torch.tensor([0, -1, 2**63 - 1, -(2**63), 7, 42], dtype=torch.int64)
    floats = _bits(
        0x00000000, 0x80000000, 0x00000001, 0x3FC00000, 0x7F7FFFFF, 0x7F800000, 0xFF800000
    )
    cases: list[tuple[str, dict[str, torch.Tensor]]] = [
        ("no tensors", {}),
        ("an empty tensor", {"pending": torch.empty(0, dtype=torch.float32)}),
        ("an empty matrix", {"mon_cat": torch.empty((0, 13), dtype=torch.int64)}),
        ("integers", {"mon_cat": ints.reshape(2, 3)}),
        ("floats with both zeros, a subnormal and both infinities", {"field_num": floats}),
        ("the same bytes as a matrix", {"field_num": floats.reshape(1, 7)}),
        ("one 1.0", {"x": _bits(0x3F800000)}),
        ("one 1.0 and one unit in the last place", {"x": _bits(0x3F800001)}),
        ("positive zero", {"x": _bits(0x00000000)}),
        ("negative zero", {"x": _bits(0x80000000)}),
        ("two tensors in name order", {"a": ints, "b": floats}),
        ("two tensors given in the other order", {"b": floats, "a": ints}),
        ("a quiet NaN", {"x": _bits(0x3F800000, 0x7FC00000)}),
        ("a negative NaN", {"x": _bits(0xFFC00000)}),
        ("a NaN with a payload", {"x": _bits(0x7FC00001)}),
        ("a signalling NaN", {"y": _bits(0x7F800001)}),
    ]
    out = []
    for name, tensors in cases:
        entry: dict[str, Any] = {
            "name": name,
            "tensors": [
                {
                    "name": tensor_name,
                    "dtype": "int64" if tensor.dtype == torch.int64 else "float32",
                    "shape": list(tensor.shape),
                    "hex": _hex(tensor),
                }
                for tensor_name, tensor in tensors.items()
            ],
        }
        try:
            entry["digest"] = tensors_digest(tensors)
        except DigestError as error:
            entry["refusal"] = str(error)
        out.append(entry)
    return out


@dataclass
class Gate:
    """Everything a run of the reference states."""

    data: dict[str, Any]
    expected: Expected
    counts: dict[str, int]
    query: dict[str, Any]
    options: dict[str, Any]
    vectors: dict[str, Any]


def _split(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[list[Any]]]:
    """The records without their ``query_sha256`` and the digest of each (None for a refusal)."""
    plain, digests = [], []
    for record in records:
        if "value" in record:
            value = dict(record["value"])
            digests.append([record["index"], value.pop("query_sha256")])
            plain.append({"index": record["index"], "value": value})
        else:
            digests.append([record["index"], None])
            plain.append(record)
    return plain, digests


def build() -> Gate:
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
    digests: Expected = {}
    value_only: Expected = {}
    counts = {
        "records": 0,
        "jobs": 0,
        "refused": 0,
        "values": 0,
        "query_digests": 0,
        "value_only_records": 0,
    }

    def keep(key: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        plain, digests[key] = _split(records)
        expected[key] = [[r["index"], _digest(r)] for r in plain]
        counts["jobs"] += 1
        counts["records"] += len(plain)
        counts["refused"] += sum("refusal" in r for r in plain)
        counts["values"] += sum("value" in r for r in plain)
        counts["query_digests"] += sum(d is not None for _, d in digests[key])
        return plain

    def keep_value_only(key: str, records: list[dict[str, Any]]) -> None:
        value_only[key] = [[r["index"], _digest(r)] for r in records]
        counts["value_only_records"] += len(records)

    for directory, numbered in reducer_gate.CORPORA:
        for name in reducer_gate._names(FORMAT_DIR / directory, numbered):
            path = FORMAT_DIR / directory / name
            document = _read(path)
            for seat in reducer_gate.SEATS:
                player = document.get("as_player", {}).get(seat, seat)
                lines = document["channels"][seat]["lines"]
                team = document["teams"][seat]
                plain = keep(
                    f"{relative(path)}|{seat}",
                    list(channel_records(encoder, player, team, lines, Mode(digests=True))),
                )
                # A channel query has no candidates: value-only changes nothing.
                only = list(channel_records(encoder, player, team, lines, Mode(value_only=True)))
                assert only == plain, f"{path} {seat}: value-only differs"
    pairs = _read(PAIRS_FILE)
    for side in ("a1", "a2"):
        key, queries = f"{relative(PAIRS_FILE)}|{side}", pair_queries(pairs, side)
        keep(key, list(query_records(encoder, queries, Mode(digests=True))))
        keep_value_only(
            key, list(query_records(encoder, queries, Mode(value_only=True, digests=True)))
        )
    channels = _read(CHOICE_CHANNELS)
    for path in sorted(CHOICES_DIR.glob("*.json")):
        case = _read(path)
        queries = [choice_query(case, channels[path.name]["lines"])]
        key = f"{relative(path)}|{case['player']}"
        keep(key, list(query_records(encoder, queries, Mode(digests=True))))
        keep_value_only(
            key, list(query_records(encoder, queries, Mode(value_only=True, digests=True)))
        )
    for path in sorted((GATE_DIR / "cases").glob("*.json")):
        queries = case_queries(_read(path))
        keep(f"{relative(path)}|q", list(query_records(encoder, queries, Mode(digests=True))))
        keep_value_only(
            f"{relative(path)}|q",
            list(query_records(encoder, queries, Mode(value_only=True, digests=True))),
        )
    rows = option_rows(game, HARNESS_CONFIG)
    counts["option_sets"] = len(rows)
    counts["digest_vectors"] = len(digest_vectors())
    return Gate(
        data,
        expected,
        counts,
        {"data_class": "synthetic", "digests": digests, "value_only": value_only},
        {"data_class": "synthetic", "sets": rows},
        {"data_class": "synthetic", "vectors": digest_vectors()},
    )


def write() -> dict[str, int]:
    gate = build()
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    (GATE_DIR / "data.json").write_text(json.dumps(gate.data, indent=1) + "\n", encoding="utf-8")
    body = {"data_class": "synthetic", "records": gate.expected}
    (GATE_DIR / "expected.json").write_text(
        json.dumps(body, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    for name, document in (
        ("expected-query.json", gate.query),
        ("option-sets.json", gate.options),
        ("digest-vectors.json", gate.vectors),
    ):
        (GATE_DIR / name).write_text(
            json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8"
        )
    return gate.counts


if __name__ == "__main__":
    print(json.dumps(write()), file=sys.stderr)
