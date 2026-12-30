"""The versioned rule a native campaign is held to (``config/differential``), read closed.

The twin of ``packages/team-dataset/src/native-check-rule.ts``: the same record, keys and ranges.
Its values live in the record, never in code.
"""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path
from typing import Any

RULE_FILE = (
    Path(__file__).resolve().parents[3] / "config" / "differential" / "native-check-rule.v3.json"
)
VERSION = 3
_PPM = 1_000_000
#: The one mark a pair may miss by exception, and what an exception must name.
EXCEPTED_TEST = "t3_distance_ppm"
_EXCEPTION = {
    "policy_id": re.compile(r"policy:[0-9a-f]{64}"),
    "test": re.compile(EXCEPTED_TEST),
    "decision": re.compile(r"ADR-[0-9]{3} E[0-9]+\.[0-9]+"),
}
_KEYS: dict[str, frozenset[str]] = {
    "check_1": frozenset(
        {
            "min_battles",
            "min_pair_battles",
            "min_pair_steps",
            "min_scripted_steps",
            "min_class_steps",
            "min_pair_class_steps",
            "audits",
            "max_differences",
        }
    ),
    "check_2": frozenset(
        {
            "min_steps",
            "min_class_steps",
            "max_extra_steps",
            "max_differences",
            "min_generation",
            "deadline_generation",
        }
    ),
    "pair_tests": frozenset(
        {
            "t2_games",
            "t2_score_lower_bound_above_ppm",
            "t3_steps_per_group",
            "t3_min_distance_ppm",
            "t3_scripted_distance_below_ppm",
        }
    ),
}


class NativeCheckRuleError(ValueError):
    """The record is not a version 3 rule of exactly its known keys and ranges."""


def _numbers(raw: Any, name: str, keys: frozenset[str]) -> None:
    if not isinstance(raw, dict) or raw.keys() != keys:
        raise NativeCheckRuleError(f"{name} does not have exactly its known keys")
    for key, value in raw.items():
        whole = isinstance(value, int) and not isinstance(value, bool) and value >= 0
        if not whole or (key.endswith("_ppm") and value > _PPM):
            raise NativeCheckRuleError(f"{name}.{key} is not a whole number in its range")


def _ranges(ranges: Any) -> None:
    """Three ranges of battles that do not overlap."""
    if not isinstance(ranges, dict) or ranges.keys() != {"check_1", "check_2", "pair_tests"}:
        raise NativeCheckRuleError("battle_ranges does not have exactly its known keys")
    for name, found in ranges.items():
        _numbers(found, f"battle_ranges.{name}", frozenset({"first", "last"}))
    ordered = sorted((r["first"], r["last"]) for r in ranges.values())
    if any(last < first for first, last in ordered) or any(
        after[0] <= before[1] for before, after in itertools.pairwise(ordered)
    ):
        raise NativeCheckRuleError("battle_ranges are not disjoint ranges")


def _exception(raw: Any, mark: int) -> None:
    """One pair by its policy id, the one test, its one measured figure (below the mark) and the
    decision that allows it: nothing that could fit another pair or another figure."""
    if not isinstance(raw, dict) or raw.keys() != {*_EXCEPTION, "found_ppm"}:
        raise NativeCheckRuleError("pair_exception does not have exactly its known keys")
    for key, shape in _EXCEPTION.items():
        if not isinstance(raw[key], str) or shape.fullmatch(raw[key]) is None:
            raise NativeCheckRuleError("pair_exception does not name one pair, test and decision")
    _numbers({"found_ppm": raw["found_ppm"]}, "pair_exception", frozenset({"found_ppm"}))
    if raw["found_ppm"] >= mark:
        raise NativeCheckRuleError("pair_exception.found_ppm is not below the mark it misses")


def read_native_check_rule(raw: Any) -> dict[str, Any]:
    """The record as it is, after its checks."""
    if not isinstance(raw, dict) or raw.get("schema_version") != VERSION:
        raise NativeCheckRuleError("the native check rule is not a version 3 record")
    named = {"schema_version", "scripted_draws", "battle_ranges", "pair_exception", *_KEYS}
    draws = raw.get("scripted_draws")
    if not isinstance(draws, str) or re.fullmatch(r"[a-z]+(-[a-z]+)*", draws) is None:
        raise NativeCheckRuleError("scripted_draws is not a word")
    own = {k: v for k, v in raw.items() if k not in named}
    _numbers(own, "the native check rule", frozenset({"max_refused_block_ppm"}))
    for part, keys in _KEYS.items():
        _numbers(raw.get(part), part, keys)
    if raw["check_2"]["min_generation"] >= raw["check_2"]["deadline_generation"]:
        raise NativeCheckRuleError("check_2.min_generation is not before its deadline_generation")
    _exception(raw.get("pair_exception"), raw["pair_tests"]["t3_min_distance_ppm"])
    _ranges(raw.get("battle_ranges"))
    return raw


def load_native_check_rule(path: Path = RULE_FILE) -> dict[str, Any]:
    return read_native_check_rule(json.loads(path.read_text(encoding="utf-8")))
