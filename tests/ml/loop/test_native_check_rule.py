"""The Python reader of the native check rule: the committed record, and what it refuses."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from areneon_ml.loop.native_check_rule import (
    RULE_FILE,
    NativeCheckRuleError,
    load_native_check_rule,
    read_native_check_rule,
)


def test_the_committed_rule_is_read_as_it_is() -> None:
    rule = load_native_check_rule()
    assert rule["max_refused_block_ppm"] == 10_000
    assert rule["check_1"]["min_battles"] == 200_000
    assert rule["check_2"]["max_extra_steps"] == 100_000
    assert rule["check_2"]["min_generation"] == 30
    assert rule["check_2"]["deadline_generation"] == 50
    assert rule["battle_ranges"]["pair_tests"] == {"first": 900_000, "last": 999_999}
    assert rule["pair_tests"]["t2_score_lower_bound_above_ppm"] == 600_000


def test_the_marks_are_those_of_the_version_before_and_the_exception_names_one_pair() -> None:
    rule = load_native_check_rule()
    before = json.loads(RULE_FILE.with_name("native-check-rule.v2.json").read_text())
    exception = rule.pop("pair_exception")
    assert {**rule, "schema_version": 2} == before
    assert exception == {
        "policy_id": "policy:e5eeeb7683e172af19946c1261138b668669674eeeb2a77d1cc24f7b77d631d8",
        "test": "t3_distance_ppm",
        "found_ppm": 193_164,
        "decision": "ADR-031 E31.6",
    }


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
        (None, "not a version 3 record"),
        (_with("schema_version", 2), "not a version 3 record"),
        (_with("more", 1), "the native check rule does not have exactly"),
        (_with("check_1.more", 1), "check_1 does not have exactly"),
        (_with("check_2", None), "check_2 does not have exactly"),
        (_with("max_refused_block_ppm", 1_000_001), "is not a whole number"),
        (_with("check_1.min_battles", 1.5), "check_1.min_battles is not a whole number"),
        (_with("check_1.audits", True), "check_1.audits is not a whole number"),
        (_with("pair_tests.t2_games", -1), "pair_tests.t2_games is not a whole number"),
        (_with("check_2.min_generation", 50), "not before its deadline_generation"),
        (_with("scripted_draws", 1), "scripted_draws is not a word"),
        (_with("scripted_draws", "Two words"), "scripted_draws is not a word"),
        (_with("battle_ranges", None), "battle_ranges does not have exactly"),
        (_with("battle_ranges.more", {"first": 1, "last": 2}), "battle_ranges does not have"),
        (_with("battle_ranges.check_1.more", 1), "battle_ranges.check_1 does not have exactly"),
        (_with("battle_ranges.pair_tests.first", 899_999), "not disjoint ranges"),
        (_with("battle_ranges.check_2.last", 399_999), "not disjoint ranges"),
        (_with("pair_exception", None), "pair_exception does not have exactly"),
        (_with("pair_exception", [{}]), "pair_exception does not have exactly"),
        (_with("pair_exception.more", 1), "pair_exception does not have exactly"),
        (_with("pair_exception.policy_id", "policy:*"), "does not name one pair"),
        (_with("pair_exception.policy_id", None), "does not name one pair"),
        (_with("pair_exception.test", "t2_games"), "does not name one pair"),
        (_with("pair_exception.decision", "yes"), "does not name one pair"),
        (_with("pair_exception.decision", 1), "does not name one pair"),
        (_with("pair_exception.found_ppm", 1.5), "pair_exception.found_ppm is not a whole"),
        (_with("pair_exception.found_ppm", 200_000), "is not below the mark"),
    ],
)
def test_a_rule_of_another_shape_is_refused(raw: Any, message: str) -> None:
    with pytest.raises(NativeCheckRuleError, match=message):
        read_native_check_rule(raw)
