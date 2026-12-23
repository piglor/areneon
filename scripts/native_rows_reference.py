"""The Python reference of the native loop's encoder rows (ADR-032 step L3c, #1537, #1538).

``uv run --locked python -m scripts.native_rows_reference --out FILE`` encodes the committed
corpora of the encoder-view gate with the Python ``Encoder`` and writes the whole-query digest of
every decision (ADR-033 section 5.4, ``areneon_ml.model.query_digest``). The Rust test
of the loop crate (``tests/rows_gate.rs``) runs it in CI into ``$RUNNER_TEMP``, feeds the same
channels through the loop's row path (its ``src/encode.rs``) and holds every digest
equal. Nothing is committed: the reference is generated where it is compared.

The file is ``{"data_class": "synthetic", "configs": {name: {job key: [[index, digest]]}},
"features": {job key: [[candidate_features, digest]]}}``, a digest being ``null`` for a refusal.
``features`` holds the decision jobs under ``probe-damage/1``, each query with the rows the
encoder's feature gate gives it (``scripts/native_encoder_features.py``) or ``null`` for none.
The jobs of ``configs`` are those of ``scripts/native_encoder_gate.py`` except
the hand-written case files, whose queries may carry ``candidate_features`` or ``opponent_sheet``,
which the loop's rows do not take; the encoder gate holds those.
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

from scripts import native_encoder_features as features
from scripts import native_encoder_gate as gate
from scripts import native_reducer_gate as reducer_gate
from scripts.native_encoder_options import PORTED_SETS, config_with
from scripts.native_encoder_subset import HARNESS_CONFIG, Mode

# The option sets the rows are held to: none, and the main lineage's combination.
LINEAGE = "matchup-recent-history"
CONFIGS: tuple[str, ...] = ("harness", LINEAGE)
# The one feature set the loop's arena holds the tensors of.
FEATURES = "damage-1"


def _encoder(name: str, game: GameData) -> Encoder:
    if name == "harness":
        return Encoder(game, HARNESS_CONFIG)
    source = dict(PORTED_SETS)[name]
    return Encoder(game, config_with(HARNESS_CONFIG, read_options("encoder", source)))


def _kept(key: str) -> bool:
    return "/cases/" not in key and "/option-cases/" not in key


def reference(names: tuple[str, ...] = CONFIGS) -> dict[str, dict[str, list[list[Any]]]]:
    """The digests of every kept job under each named encoder configuration."""
    game = GameData.from_table(json.loads(reducer_gate.ENGINE_FILE.read_text(encoding="utf-8")))
    out: dict[str, dict[str, list[list[Any]]]] = {}
    for name in names:
        encoder = _encoder(name, game)
        jobs: dict[str, list[list[Any]]] = {}
        for key, _channel, run in gate.jobs():
            if not _kept(key):
                continue
            jobs[key] = [
                [r["index"], r["value"]["query_sha256"] if "value" in r else None]
                for r in run(encoder, Mode(digests=True))
            ]
        out[name] = jobs
    return out


def feature_reference() -> dict[str, list[list[Any]]]:
    """The rows and the digest of every query of the decision jobs under ``probe-damage/1``."""
    game = GameData.from_table(json.loads(reducer_gate.ENGINE_FILE.read_text(encoding="utf-8")))
    rows = json.loads((features.FEATURES_DIR / "rows.json").read_text(encoding="utf-8"))["rows"]
    source = dict(features.FEATURE_SETS)[FEATURES]
    encoder = Encoder(game, config_with(HARNESS_CONFIG, read_options("encoder", source)))
    out: dict[str, list[list[Any]]] = {}
    for key, rows_key, queries in features.decision_queries():
        found = [features.for_set(item, features.DAMAGE_1) for item in rows[rows_key]]
        run = gate._queries_run(features.with_rows(queries, found))
        records = run(encoder, Mode(digests=True))
        out[key] = [
            [item, r["value"]["query_sha256"] if "value" in r else None]
            for item, r in zip(found, records, strict=True)
        ]
    return out


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", action="append", choices=CONFIGS, help="default: all")
    args = parser.parse_args(argv)
    names = tuple(args.config) if args.config else CONFIGS
    body = {
        "data_class": "synthetic",
        "configs": reference(names),
        "features": feature_reference(),
    }
    args.out.write_text(json.dumps(body, separators=(",", ":")) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
