"""The damage rows without a number by cause: read from a game row, summed, shown in the report."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from areneon_ml.loop.state_rows import (
    StateRows,
    StateRowsError,
    older_set_words,
    read_state_rows,
    total,
)
from areneon_ml.regulation import ACTIVE_FORMAT
from areneon_ml.report.model import GenerationFacts, state_rows_of
from areneon_ml.report.render import _state_rows_section


def test_the_counts_are_read_in_one_order_and_summed_by_cause() -> None:
    a = read_state_rows({"rows": 40, "unpriced": {"changed_types": 3, "transformed": 1}})
    assert a == StateRows(40, (("transformed", 1), ("changed_types", 3)))
    assert a.without_number == 4
    b = read_state_rows({"rows": 10, "unpriced": {"no_sheet_entry": 2, "changed_types": 1}})
    assert total([a, b]) == StateRows(
        50, (("transformed", 1), ("changed_types", 4), ("no_sheet_entry", 2))
    )
    assert total([]) == StateRows(0, ())


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ([], "exactly"),
        ({"rows": 1}, "exactly"),
        ({"rows": True, "unpriced": {}}, "rows is not a non-negative integer"),
        ({"rows": 1, "unpriced": []}, "known causes"),
        ({"rows": 1, "unpriced": {"other": 1}}, "known causes"),
        ({"rows": 1, "unpriced": {"transformed": -1}}, "transformed is not"),
        ({"rows": 1, "unpriced": {"transformed": 2}}, "more rows without a number"),
    ],
)
def test_an_object_that_breaks_a_rule_is_refused(raw: Any, message: str) -> None:
    with pytest.raises(StateRowsError, match=message):
        read_state_rows(raw)


def test_a_generation_sums_the_games_that_count_them() -> None:
    games = [SimpleNamespace(state_rows=StateRows(5, ())), SimpleNamespace(state_rows=None)]
    assert state_rows_of(games) == StateRows(5, ())
    assert state_rows_of(games[1:]) is None


def generation(number: int, rows: StateRows | None) -> GenerationFacts:
    return GenerationFacts(
        number, "0" * 64, None, 1, 1, 0, 2, 3, None, {}, None, None, state_rows=rows
    )


def test_the_report_shows_every_cause_in_every_generation() -> None:
    model: Any = SimpleNamespace(
        generations=[
            generation(1, StateRows(200, (("transformed", 3), ("no_legal_set", 1)))),
            generation(2, StateRows(100, ())),
            generation(3, None),
        ]
    )
    html = _state_rows_section(model)
    assert "Damage rows without a number" in html
    for cause in ("Transformed", "Changed types", "No sheet entry", "No legal set", "Status"):
        assert cause in html
    assert "g1" in html
    assert "2.0%" in html  # 4 of 200
    assert "g2" in html  # a generation without one still has its row of zeros
    assert "g3" not in html
    none: Any = SimpleNamespace(generations=[generation(1, None)])
    assert _state_rows_section(none) == ""


def naming(feature_set: str | None, format_id: str = ACTIVE_FORMAT) -> dict[str, Any]:
    options = {} if feature_set is None else {"candidate_features": {"feature_set": feature_set}}
    return {"format_id": format_id, "model": {"encoder": {"options": options}}}


@pytest.mark.parametrize(
    "older",
    [
        "probe-damage/1",
        "probe-damage/2",
        "probe-damage/3",
        "probe-damage-belief/1",
        "probe-outcome/1",
    ],
)
def test_a_run_on_an_older_damage_set_is_told_its_fault_and_what_replaces_it(older: str) -> None:
    words = older_set_words(naming(older))
    assert words is not None
    assert older in words
    assert "terrain" in words
    assert "probe-damage/4" in words
    assert "probe-damage-sheet/1" in words
    # A run of another format keeps the set it was made with.
    assert older_set_words(naming(older, "gen9championsvgc2026regmc")) is None


def test_a_run_without_damage_rows_or_on_the_current_sets_is_told_nothing() -> None:
    for name in (None, "probe-damage/4", "probe-damage-sheet/1"):
        assert older_set_words(naming(name)) is None
    assert older_set_words({"format_id": ACTIVE_FORMAT, "model": {"encoder": {}}}) is None
