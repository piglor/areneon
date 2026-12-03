"""The reducer-view gate fixtures of the native observation path (ADR-033 step A2e-1).

``uv run python -m scripts.native_reducer_gate`` writes ``fixtures/native-observation/reducer-
view/data.json``
(the engine-data table the reference builds its vocabulary from, by SHA-256, and the reviewed
history data
the reference merges into it) and ``expected.json`` (the SHA-256 of the JCS bytes of each record
the Python
reducer gives, for every channel of every channel corpus and both seats, and for the hand-
written cases under
``cases/``). The Rust test recomputes the records from the same data and channels and compares
the digests,
so the comparison runs without Python; ``tests/scripts/test_native_reducer_gate.py`` holds these
files equal
to a fresh reference run.

A case file is ``{"data_class": "synthetic", "channels": {"p1": {"lines": [...]}, "p2": ...},
"teams":
{"p1": [...], "p2": [...]}}``; an optional ``"as_player": {"p1": "p3"}`` names the player the
reducer is built
for (the seat only selects the channel, the team and the record key).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs
from areneon_ml.reducer import Vocabulary

from scripts.native_reducer_subset import DEFERRED_MESSAGE, reducer_records

ROOT = Path(__file__).resolve().parents[1]
GATE_DIR = ROOT / "fixtures" / "native-observation" / "reducer-view"
FORMAT_DIR = ROOT / "fixtures" / "showdown" / "gen9championsvgc2026regmc"
ENGINE_FILE = FORMAT_DIR / "engine-data-2.json"
# The channel corpora (the harness's ``Kind::Channels``): directory and whether the files are
# numbered.
CORPORA = (
    ("random", True),
    ("unavailable", True),
    ("illusion", False),
    ("transform", False),
    ("baton-pass", False),
    ("fling", False),
    ("revival", False),
    ("search-fidelity", True),
)
SEATS = ("p1", "p2")
Expected = dict[str, list[list[Any]]]


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _names(directory: Path, numbered: bool) -> list[str]:
    if numbered:
        found = [p.name for p in directory.glob("b*.json") if p.stem[1:].isdigit()]
    else:
        found = ["battle.json"]
    return sorted(found)


def _digest(record: dict[str, Any]) -> str:
    return hashlib.sha256(jcs(record)).hexdigest()


def load_vocabulary() -> tuple[Vocabulary, str]:
    text = ENGINE_FILE.read_bytes()
    return Vocabulary.from_engine_data(json.loads(text)), hashlib.sha256(text).hexdigest()


def _records(document: dict[str, Any], seat: str, vocab: Vocabulary) -> list[dict[str, Any]]:
    player = document.get("as_player", {}).get(seat, seat)
    lines = document["channels"][seat]["lines"]
    return list(reducer_records(player, lines, document["teams"][seat], vocab))


def build() -> tuple[dict[str, Any], Expected, dict[str, int]]:
    """The data file, the expected digests and the counts of the run (records and deferred
    records)."""
    vocab, engine_sha = load_vocabulary()
    data = {"engine_data_sha256": engine_sha, "history_data": vocab.history_data}
    expected: Expected = {}
    counts = {"records": 0, "channels": 0, "deferred": 0, "unsupported": 0, "refused": 0}
    targets: list[tuple[str, Path]] = []
    for directory, numbered in CORPORA:
        for name in _names(FORMAT_DIR / directory, numbered):
            path = FORMAT_DIR / directory / name
            targets.append((path.relative_to(ROOT).as_posix(), path))
    for path in sorted((GATE_DIR / "cases").glob("*.json")):
        targets.append((path.relative_to(ROOT).as_posix(), path))
    for file, path in targets:
        document = _read(path)
        for seat in (s for s in SEATS if s in document["channels"]):
            records = _records(document, seat, vocab)
            expected[f"{file}|{seat}"] = [[r["index"], _digest(r)] for r in records]
            counts["records"] += len(records)
            counts["channels"] += 1
            refusal = records[-1].get("refusal")
            if refusal is not None:
                counts["refused"] += 1
                if refusal["class"] == "Unsupported":
                    counts["unsupported"] += 1
                    counts["deferred"] += refusal["message"] == DEFERRED_MESSAGE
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
