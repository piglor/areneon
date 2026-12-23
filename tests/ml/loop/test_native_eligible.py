"""The run-level native-eligible predicate of ``native-wave`` (ADR-032 section 7), Python side.

The TypeScript twin (``nativeWaveRefusals``) reads the same cases: both must give these refusals,
in this order.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop.native_eligible import NATIVE_FEATURE_SETS, native_wave_refusals

CASES = json.loads(
    (Path(__file__).parents[3] / "fixtures/native-loop/native-eligible.json").read_text()
)["cases"]


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_the_refusals_are_the_shared_cases(case: dict[str, Any]) -> None:
    got = native_wave_refusals(
        case["config"],
        search=case.get("search", False),
        preview_solve=case.get("preview_solve", False),
    )
    assert got == case["refusals"]


def test_the_native_feature_sets_are_those_of_the_typescript_twin() -> None:
    assert NATIVE_FEATURE_SETS == ("probe-damage/1", "probe-damage/4", "probe-damage-sheet/1")


def test_a_config_that_is_not_an_object_has_nothing_to_refuse() -> None:
    assert native_wave_refusals(None) == []
    assert native_wave_refusals(5) == []
