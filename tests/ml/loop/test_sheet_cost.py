"""The opponent sheet's cost of a generation, put together from what each part of the play timed."""

from __future__ import annotations

import json
from typing import Any

import pytest
from areneon_ml.loop.play import _sheet_cost_line
from areneon_ml.loop.sheet_cost import sheet_cost

PRINTED = {"blocks": 40, "play_ms": 900, "load_ms": 70, "episodes": 4, "rebuilt_episodes": 1}


def summary(**edits: Any) -> dict[str, Any]:
    return {
        "native": {"native_games": 3},
        "sheet_blocks": {"decisions": 60, "recomputed": 60, "ms": 400},
        "wave": {"host_stats": {"sheet_build_ns": 300_600_000}},
    } | edits


def test_a_generation_on_showdown_costs_what_its_play_and_its_stream_took() -> None:
    assert sheet_cost(PRINTED, None) == PRINTED | {"writer_ms": 0, "total_ms": 970}
    # a native run whose games all went to Showdown has nothing else to add
    routed = summary(native={"native_games": 0}, sheet_blocks=None, wave={})
    assert sheet_cost(PRINTED, routed) == sheet_cost(PRINTED, None)


def test_a_native_generation_adds_the_hosts_blocks_and_the_writers() -> None:
    found = sheet_cost(PRINTED, summary())
    assert found == {
        "blocks": 100,
        "play_ms": 1201,
        "writer_ms": 400,
        "load_ms": 70,
        "total_ms": 1671,
        "episodes": 4,
        "rebuilt_episodes": 1,
    }


@pytest.mark.parametrize(
    "missing",
    [{"sheet_blocks": None}, {"wave": {}}, {"wave": None}, {"wave": {"host_stats": {"x": 1}}}],
)
def test_a_native_part_nobody_timed_leaves_no_total(missing: dict[str, Any]) -> None:
    assert sheet_cost(PRINTED, summary(**missing)) is None


def test_a_voided_native_attempt_still_counts_when_showdown_played_the_committed_one() -> None:
    routed = summary(native={"native_games": 0}, sheet_blocks=None)
    assert sheet_cost(PRINTED, routed) == PRINTED | {
        "play_ms": 1201,
        "writer_ms": 0,
        "total_ms": 1271,
    }


@pytest.mark.parametrize("native_games", [0, 3])
def test_shares_of_several_units_leave_no_total(native_games: int) -> None:
    shared = summary(native={"native_games": native_games}, units=[])
    assert sheet_cost(PRINTED, shared) is None


def test_a_pair_that_reads_no_sheet_has_no_cost() -> None:
    assert sheet_cost({}, None) is None
    assert sheet_cost({}, summary()) is None


def test_the_line_is_read_from_the_play_scripts_output() -> None:
    out = "\n".join(
        ["not json", "[1]", json.dumps({"generation": 1}), json.dumps({"sheet_cost": PRINTED})]
    )
    assert _sheet_cost_line(out) == PRINTED
    assert _sheet_cost_line("") == {}
    assert _sheet_cost_line(json.dumps({"sheet_cost": 3})) == {}
