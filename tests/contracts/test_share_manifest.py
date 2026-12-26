"""The ShareManifest reader on the corpus samples.

The TS reader refuses the same ones with the same words (``share-manifest.test.ts`` of
``@areneon/showdown-bridge``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.share_manifest import (
    ShareManifestError,
    read_share_manifest,
    share_manifest_hash,
)

CORPUS = Path(__file__).resolve().parents[2] / "fixtures/contracts"
DIR = "v1/share-manifest"
HASHES = json.loads((CORPUS / "hashes.json").read_text())
SORTED = "a list of games must be sorted"
ONCE = "a game is listed twice"
ENVIRONMENT = "graph_config_hash and r_inv are given for native play and only then"
AUDIT = (
    "an audit compares no more decisions than there are "
    "and finds no more differences than it compares"
)
SHADOW = "the shadow replays games that were played to an end, and only those can differ"
READER_INVALID = {
    "audit-finds-more-than-it-compares": AUDIT,
    "audits-compare-more-than-there-is": AUDIT,
    "extra-audit-finds-more-than-it-compares": AUDIT,
    "file-is-directory": "a path cannot be both a file and a directory",
    "game-both-played-and-skipped": ONCE,
    "game-listed-twice": ONCE,
    "games-unsorted": SORTED,
    "instruction-sets-unsorted": "instruction_sets must be sorted, each once",
    "native-without-r-inv": ENVIRONMENT,
    "no-games-part": "a share holds at least one part of kind games",
    "pair-of-the-same-generation": "the pair that played must be of an earlier generation",
    "parts-unsorted": "files must be sorted by path, each once",
    "path-parent-segment": "paths must be safe relative paths",
    "paths-differ-by-case": "paths must differ ignoring case",
    "shadow-difference-in-a-game-not-replayed": SHADOW,
    "shadow-game-both-replayed-and-not": ONCE,
    "shadow-games-unsorted": SORTED,
    "shadow-of-a-forfeited-game": SHADOW,
    "showdown-with-a-graph": ENVIRONMENT,
}


def load(kind: str, name: str) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((CORPUS / DIR / kind / f"{name}.json").read_text())
    return found


def listed(kind: str) -> list[str]:
    return sorted(path.stem for path in (CORPUS / DIR / kind).glob("*.json"))


@pytest.mark.parametrize("name", listed("valid"))
def test_valid_samples_read_as_a_copy_and_hash_as_on_the_ts_side(name: str) -> None:
    raw = load("valid", name)
    manifest = read_share_manifest(raw)
    assert manifest == raw
    assert manifest is not raw
    assert share_manifest_hash(manifest) == HASHES[f"{DIR}/valid/{name}.json"]


@pytest.mark.parametrize("name", listed("invalid"))
def test_invalid_samples_are_refused_by_the_schema(name: str) -> None:
    with pytest.raises(ShareManifestError, match="share-manifest v1"):
        read_share_manifest(load("invalid", name))


def test_every_reader_invalid_sample_is_listed() -> None:
    assert listed("reader-invalid") == sorted(READER_INVALID)


@pytest.mark.parametrize("name", sorted(READER_INVALID))
def test_reader_invalid_samples_are_refused(name: str) -> None:
    with pytest.raises(ShareManifestError, match=READER_INVALID[name]):
        read_share_manifest(load("reader-invalid", name))
