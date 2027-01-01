"""The policy id with search and the search identity (ADR-026 §5): ids agree with the TS twin."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_ml.loop.records import policy_id, search_identity_hash
from areneon_ml.regulation import ACTIVE_FORMAT

ROOT = Path(__file__).resolve().parents[3]
CONFIG = json.loads((ROOT / "config/search/rerank-1.v3.a2eddd7d.json").read_text())
EXISTING = json.loads((ROOT / "fixtures/policy-ids/existing.json").read_text())
H = "a" * 64
# Vectors shared with packages/showdown-bridge/test/search-config.test.ts.
CONFIG_HASH = "e66597ae12fc3798f00b9b1c3150a15ad88214fc768f488a82b480514b2bb9d7"
# Hidden formes moved CONFIG_HASH and SEARCH_HASH (the v2 config names the belief identity with its
# shown-species part) and SEARCH_HASH once more with WORLD_BUILDER_FORMAT 3.
# Moved by #248's format bumps (WORLD_BUILDER_FORMAT 2, world-facts/3), by #1282 (world-facts/4;
# sha256 of the sorted-key compact JSON of these inputs with hashlib; /3 gave 3508d46a...), and by
# belief/5 to belief/8 through the belief identity hash named in the config, and by #1287
# (LEAF_FORMAT 2: value-only leaf queries; leaf_format 1 gave 17e58d7c...), and by
# WORLD_BUILDER_FORMAT 4 (the writers of the stay facts; 3 gave 171e9fec...).
SEARCH_HASH = "0a8fc4358524699b1673a27eb596a90f8b7c8d66921b71392f563df9dcf710ba"
# The policy-id vectors take a search hash as an opaque string and keep the one
# they were computed with.
ID_VECTOR_SEARCH = "edd348bdf8b9f5069ada74afae22d3ba99e1b349e2748b245de73384c9d666b9"


def identity() -> dict[str, Any]:
    return {
        "search_config_hash": CONFIG_HASH,
        "belief_identity_hash": CONFIG["belief_identity_hash"],
        "mechanics_config_hash": "1" * 64,
        "mechanics_adapter_format": 2,
        "damage_aware_config_hash": "2" * 64,
        "damage_value_format": 1,
        "world_writers_hash": "3" * 64,
        "world_builder_format": 4,
        "world_facts_format": "world-facts/5",
        "reply_model_format": 1,
        "leaf_format": 2,
        "reader_sha256": "4" * 64,
        "version_manifest": {
            "showdown_commit": "c" * 40,
            "format_id": ACTIVE_FORMAT,
            "regulation": "M-C",
            "ruleset_hash": "5" * 64,
            "format_rules_hash": "6" * 64,
        },
    }


def test_committed_config_hash_is_the_ts_one() -> None:
    assert sha256_hex(jcs(CONFIG)) == CONFIG_HASH


def test_search_identity_hash_vector() -> None:
    assert search_identity_hash(identity()) == SEARCH_HASH


def test_search_identity_moves_with_every_input() -> None:
    base = search_identity_hash(identity())
    for key in identity():
        changed = identity()
        value = changed[key]
        if isinstance(value, int):
            changed[key] = value + 1
        elif isinstance(value, dict):
            changed[key] = {**value, "regulation": "M-D"}
        elif key == "world_facts_format":
            changed[key] = "world-facts/6"
        else:
            changed[key] = "9" * 64
        assert search_identity_hash(changed) != base, key


def test_search_identity_refuses_a_wrong_shape() -> None:
    with pytest.raises(ValueError, match="thirteen"):
        search_identity_hash({**identity(), "extra": 1})
    with pytest.raises(ValueError, match="SHA-256"):
        search_identity_hash({**identity(), "reader_sha256": "abc"})


@pytest.mark.parametrize("case", EXISTING)
def test_every_existing_policy_id_is_unchanged(case: dict[str, Any]) -> None:
    kwargs = {k: v for k, v in case.items() if k != "id"}
    assert policy_id(**kwargs) == case["id"]


def test_policy_id_gains_search_only_when_present() -> None:
    assert (
        policy_id(H, "b" * 64, "argmax", search=ID_VECTOR_SEARCH)
        == "policy:86611a1d2e6ce20f8e0a1a1f4b61cf3a88d27229bc18ef2a80ec4990b1797453"
    )
    full = policy_id(
        H,
        "b" * 64,
        "sample",
        temperature_ppm=700000,
        truncation={"kind": "threshold", "min_ppm": 30000},
        features="f" * 64,
        search=ID_VECTOR_SEARCH,
    )
    assert full == "policy:7cbab00c7c5aac1f95f622fec925b0ddf5bf0097d0d05352911b6ceb6174fb26"
    assert policy_id(H, "b" * 64, "sample", search=SEARCH_HASH) != policy_id(H, "b" * 64, "sample")
    assert policy_id(H, "b" * 64, "sample", search=SEARCH_HASH) != policy_id(
        H, "b" * 64, "argmax", search=SEARCH_HASH
    )


def test_policy_id_refuses_a_search_that_is_not_a_hash() -> None:
    with pytest.raises(ValueError, match="search"):
        policy_id(H, "b" * 64, search="nope")
