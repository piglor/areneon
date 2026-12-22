"""The NativeCheckResult reader (ADR-031 erratum E31.2, Check 2) on the corpus samples.

The TS reader refuses the same ones with the same words
(``native-check-result.test.ts`` of ``@areneon/differential``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_contracts.native_check_result import (
    MAX_LISTED_DIFFERENCES,
    NativeCheckResultError,
    native_check_result_text,
    read_native_check_result,
    read_native_check_result_text,
)

SAMPLES = Path(__file__).resolve().parents[2] / "fixtures" / "contracts"
DIR = "v1/native-check-result"
HASHES = json.loads((SAMPLES / "hashes.json").read_text())
READER_INVALID = {
    "battles-without-steps": "at least one compared step",
    "blocks-without-a-sheet": "only a model with a sheet_hash",
    "class-above-all-steps": "none with more steps",
    "classes-unsorted": "classes must be sorted",
    "difference-of-an-unplayable-battle": "has no difference",
    "difference-outside-the-range": "in the index range",
    "differences-not-listed": "must list the differing battles",
    "differences-unsorted": "sorted by index",
    "differing-without-entities": "differing_entities must be sorted and unique",
    "entities-unsorted": "differing_entities must be sorted and unique",
    "entities-without-a-difference": "differing_entities must be sorted and unique",
    "entity-in-more-battles-than-are-left": "no more than there are",
    "entity-in-more-battles-than-differ": "names differing battles of the result",
    "entity-of-a-battle-that-does-not-differ": "names differing battles of the result",
    "extra-steps-in-the-declared-range": "above declared_last_index",
    "first-difference-without-an-entity": "the first differing battle has a differing entity",
    "more-blocks-refused-than-read": "refuses no more than it read",
    "open-battles-without-a-format": "open battles name open_format_id",
    "range-descends": "must not descend",
    "range-not-filled": "must fill the index range",
    "two-differences-of-one-battle": "sorted by index",
}


def load(kind: str, name: str) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((SAMPLES / DIR / kind / f"{name}.json").read_text())
    return found


def listed(kind: str) -> list[str]:
    return sorted(path.stem for path in (SAMPLES / DIR / kind).glob("*.json"))


@pytest.mark.parametrize("name", listed("valid"))
def test_valid_samples_read_and_hash_as_on_the_ts_side(name: str) -> None:
    result = read_native_check_result(load("valid", name))
    assert read_native_check_result_text(native_check_result_text(result)) == result
    assert sha256_hex(jcs(result)) == HASHES[f"{DIR}/valid/{name}.json"]


@pytest.mark.parametrize("name", listed("invalid"))
def test_invalid_samples_are_refused_by_the_schema(name: str) -> None:
    with pytest.raises(NativeCheckResultError, match="native-check-result v1"):
        read_native_check_result(load("invalid", name))


def test_every_reader_invalid_sample_is_listed() -> None:
    assert listed("reader-invalid") == sorted(READER_INVALID)


@pytest.mark.parametrize("name", sorted(READER_INVALID))
def test_reader_invalid_samples_are_refused(name: str) -> None:
    with pytest.raises(NativeCheckResultError, match=READER_INVALID[name]):
        read_native_check_result(load("reader-invalid", name))


def test_the_first_thousand_differences_are_listed_and_all_are_counted() -> None:
    battles = MAX_LISTED_DIFFERENCES + 200
    result = load("valid", "no-difference")
    result["corpus"] |= {
        "first_index": 0,
        "declared_last_index": battles - 1,
        "last_index": battles - 1,
    }
    result |= {
        "closed": {"battles": battles, "steps": battles},
        "open": {"battles": 0, "steps": 0},
        "classes": [{"id": "redirection", "steps": 3}],
        "unplayable": [],
        "differing_battles": battles,
        "differing_entities": [
            {"id": "ability:intimidate", "battles": 1, "first_index": battles - 1},
            {"id": "species:incineroar", "battles": battles, "first_index": 0},
        ],
        "differences": [
            {"index": index, "step": 0, "mode": "natural", "kind": "state", "seat": None}
            for index in range(MAX_LISTED_DIFFERENCES)
        ],
    }
    assert read_native_check_result(result)["differing_battles"] == battles
    result["differences"].pop()
    with pytest.raises(NativeCheckResultError, match="must list the differing battles"):
        read_native_check_result(result)


def test_a_cut_list_over_the_widest_range_there_is_reads_at_once() -> None:
    last = 2_147_483_647

    def huge(first_index: int, battles: int) -> dict[str, Any]:
        result = load("valid", "no-difference")
        result["corpus"] |= {"first_index": 1, "declared_last_index": last, "last_index": last}
        count = MAX_LISTED_DIFFERENCES + 5
        return result | {
            "closed": {"battles": last - 1, "steps": last},
            "open": {"battles": 0, "steps": 0},
            "classes": [{"id": "redirection", "steps": 3}],
            "unplayable": [{"index": last, "word": "pair-actor-forfeit"}],
            "differing_battles": count,
            "differing_entities": [
                {"id": "ability:intimidate", "battles": battles, "first_index": first_index},
                {"id": "species:incineroar", "battles": count, "first_index": 1},
            ],
            "differences": [
                {"index": index + 1, "step": 0, "mode": "natural", "kind": "state", "seat": None}
                for index in range(MAX_LISTED_DIFFERENCES)
            ],
        }

    for first_index, battles in ((last - 1, 5), (1_000, 6)):
        assert read_native_check_result(huge(first_index, battles))
    for first_index, battles in ((last - 1, 6), (last, 1), (1_000, 7)):
        with pytest.raises(NativeCheckResultError, match="no more than there are"):
            read_native_check_result(huge(first_index, battles))


def test_the_file_is_one_canonical_line() -> None:
    text = native_check_result_text(load("valid", "no-difference"))
    for other in (text.rstrip(), text + "\n", text.replace(",", ", ", 1)):
        with pytest.raises(NativeCheckResultError, match="not canonical"):
            read_native_check_result_text(other)
    with pytest.raises(NativeCheckResultError, match="not JSON"):
        read_native_check_result_text("no json")
