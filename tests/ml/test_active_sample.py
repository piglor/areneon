"""``active_format_sample``: a contract sample re-read for the active regulation (TS twin)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from areneon_ml.regulation import (
    ACTIVE_FORMAT,
    FORMAT_BOUND_KEYS,
    ActiveSampleError,
    active_format_sample,
)

REPO = Path(__file__).resolve().parents[2]
SAMPLE = {
    "schema_version": 1,
    "format_id": "gen9championsvgc2026regold",
    "seeds": {"run_key": "x"},
    "list": [{"a": 1}],
}


def test_it_returns_a_copy_for_the_active_format_and_leaves_the_sample_alone() -> None:
    copy = active_format_sample(SAMPLE)
    assert copy["format_id"] == ACTIVE_FORMAT
    assert {**copy, "format_id": SAMPLE["format_id"]} == SAMPLE
    copy["list"][0] = {"a": 2}
    assert SAMPLE["list"] == [{"a": 1}]
    assert SAMPLE["format_id"] == "gen9championsvgc2026regold"


@pytest.mark.parametrize("bad", [None, 3, {}, {"format_id": 4}])
def test_it_refuses_a_sample_with_no_format_id(bad: object) -> None:
    with pytest.raises(ActiveSampleError):
        active_format_sample(bad)


@pytest.mark.parametrize("key", FORMAT_BOUND_KEYS)
def test_it_refuses_a_format_bound_hash_naming_where(key: str) -> None:
    with pytest.raises(ActiveSampleError, match=re.escape(f"/model/options/{key}")):
        active_format_sample({**SAMPLE, "model": {"options": {key: "a" * 64}}})
    with pytest.raises(ActiveSampleError, match=re.escape(f"/list[0]/{key}")):
        active_format_sample({**SAMPLE, "list": [{key: "a"}]})


def test_the_two_twins_list_the_same_format_bound_keys() -> None:
    text = (REPO / "packages/showdown-bridge/src/active-sample.ts").read_text(encoding="utf-8")
    listed = re.search(r"FORMAT_BOUND_KEYS: readonly string\[\] = \[(.*?)\]", text)
    assert listed is not None
    assert tuple(re.findall(r'"([a-z_]+)"', listed.group(1))) == FORMAT_BOUND_KEYS
