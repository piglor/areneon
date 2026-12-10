"""The Python ledger reader at the native-battle ledger's size (ADR-031 E31.1 item 6)."""

from __future__ import annotations

import copy
import time
from typing import Any

import pytest
from areneon_contracts.backend_admission import (
    AdmissionError,
    admission_hash,
    backend_admission_lines,
    fresh_seed,
    read_backend_admission,
    read_backend_admission_lines,
)

PIN = "27c735b68cf257c2c0c2d369c098d6a35ce7bdfa"
BACKEND: dict[str, Any] = {"kind": "toy", "backend_format": 3, "backend_commit": "b" * 40}
# A CI runner is several times slower than a workstation (read, hash, lines: about 1, 3 and 6 s on
# one; 40 s for the first two there), and the reader this guards against (jsonschema on every pair,
# or a quadratic walk) takes about 50 s on a workstation: far above one, below the other.
LIMIT_SECONDS = 120.0


def big_ledger(entities: int) -> dict[str, Any]:
    ids = [f"move:e{i:05d}" for i in range(entities)]
    fresh = {
        "id": "fresh-x",
        "kind": "fresh",
        "seed": fresh_seed(BACKEND["backend_commit"], BACKEND["backend_format"]),
        "pool_hash": "9" * 64,
        "content_hash": "8" * 64,
        "tally_hash": "7" * 64,
        "items": 200_000,
        "distinct_items": 200_000,
        "count_mismatches": 0,
        "battles": 20_000,
    }
    count = {"corpus": "fresh-x", "present": 100, "exercised": 100, "equal": 100, "differing": 0}
    pairs = [
        {"a": a, "b": b, "co_present": 20, "co_exercised": 10, "co_equal": 10, "admitted": True}
        for i, a in enumerate(ids)
        for b in ids[i + 1 :]
    ]
    return {
        "schema_version": 1,
        "data_class": "synthetic",
        "rule": "admission/1",
        "level": "battle-step",
        "backend": BACKEND,
        "showdown_commit": PIN,
        "corpora": [fresh],
        "entities": [{"id": i, "admitted": True, "counts": [count], "kinds": []} for i in ids],
        "pairs": pairs,
        "revoked": [],
        "tier": "provisional",
        "audits": ["1" * 64, "2" * 64, "3" * 64],
    }


def test_a_ledger_of_about_575k_pairs_is_read_and_hashed_in_acceptable_time() -> None:
    ledger = big_ledger(1073)
    assert len(ledger["pairs"]) >= 575_000
    start = time.perf_counter()
    read = read_backend_admission(ledger, PIN)
    admission_hash(read)
    assert time.perf_counter() - start < LIMIT_SECONDS
    # the lines form (what the driver loads) reads back to the same ledger within the same bound
    text = backend_admission_lines(read)
    start = time.perf_counter()
    back = read_backend_admission_lines(text, PIN)
    assert time.perf_counter() - start < LIMIT_SECONDS
    assert admission_hash(back) == admission_hash(read)


@pytest.mark.parametrize(
    "damage",
    [
        lambda row: row.update(note="x"),
        lambda row: row.pop("admitted"),
        lambda row: row.update(admitted=1),
        lambda row: row.update(co_present=True),
        lambda row: row.update(co_present=-1),
        lambda row: row.update(co_equal=1.5),
        lambda row: row.update(co_equal="1"),
        lambda row: row.update(a="Move:x"),
        lambda row: row.update(b="move:" + "x" * 100),
        lambda row: row.update(b=None),
    ],
)
def test_the_fast_pair_check_refuses_what_the_schema_refuses(damage: Any) -> None:
    ledger = big_ledger(4)
    damage(ledger["pairs"][2])
    with pytest.raises(AdmissionError, match="backend-admission v1: /pairs"):
        read_backend_admission(copy.deepcopy(ledger), PIN)


def test_a_non_object_pair_and_too_many_pairs_are_refused() -> None:
    ledger = big_ledger(4)
    ledger["pairs"][0] = "x"
    with pytest.raises(AdmissionError, match="/pairs"):
        read_backend_admission(ledger, PIN)
    ledger["pairs"] = [ledger["pairs"][1]] * 1_000_001
    with pytest.raises(AdmissionError, match="too many items"):
        read_backend_admission(ledger, PIN)
