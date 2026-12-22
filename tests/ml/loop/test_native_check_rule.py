"""The Python reader of the native check rule: the committed record, and what it refuses."""

from __future__ import annotations

import copy
from typing import Any

import pytest
from areneon_ml.loop.native_check_rule import (
    NativeCheckRuleError,
    load_native_check_rule,
    read_native_check_rule,
)


def test_the_committed_rule_is_read_as_it_is() -> None:
    rule = load_native_check_rule()
    assert rule["max_refused_block_ppm"] == 10_000
    assert rule["check_1"]["min_battles"] == 200_000
    assert rule["check_2"]["max_extra_steps"] == 100_000
    assert rule["pair_tests"]["t2_score_lower_bound_above_ppm"] == 600_000


def _with(path: str, value: Any) -> dict[str, Any]:
    rule = copy.deepcopy(load_native_check_rule())
    node: Any = rule
    *way, last = path.split(".")
    for key in way:
        node = node[key]
    node[last] = value
    return rule


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (None, "not a version 1 record"),
        (_with("schema_version", 2), "not a version 1 record"),
        (_with("more", 1), "the native check rule does not have exactly"),
        (_with("check_1.more", 1), "check_1 does not have exactly"),
        (_with("check_2", None), "check_2 does not have exactly"),
        (_with("max_refused_block_ppm", 1_000_001), "is not a whole number"),
        (_with("check_1.min_battles", 1.5), "check_1.min_battles is not a whole number"),
        (_with("check_1.audits", True), "check_1.audits is not a whole number"),
        (_with("pair_tests.t2_games", -1), "pair_tests.t2_games is not a whole number"),
    ],
)
def test_a_rule_of_another_shape_is_refused(raw: Any, message: str) -> None:
    with pytest.raises(NativeCheckRuleError, match=message):
        read_native_check_rule(raw)
