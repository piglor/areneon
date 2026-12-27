"""Closed-sheet refusals by the class of the opponent's team: counts only (invariant 3)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from areneon_ml.loop.private_refusals import (
    ClassStat,
    PrivateRefusalsError,
    by_opponent_class,
    read_by_opponent,
)
from areneon_ml.loop.sheet_counts import SheetCounts
from areneon_ml.report.model import GenerationFacts, by_opponent_of
from areneon_ml.report.render import _private_sheet_section


def counts(requests: int, refused: int, **codes: int) -> SheetCounts:
    return SheetCounts(requests, refused, tuple(sorted(codes.items())))


def test_a_game_row_splits_into_the_two_classes() -> None:
    raw = {
        "private": {
            "requests": 6,
            "refused": 2,
            "refusals": [{"code": "reader_flagged", "count": 2}],
        },
        "synthetic": {"requests": 5, "refused": 0, "refusals": []},
    }
    found = read_by_opponent(raw, "game 0")
    assert found == {"private": counts(6, 2, reader_flagged=2), "synthetic": counts(5, 0)}


def test_one_class_alone_is_fine_and_none_is_not() -> None:
    only = {"synthetic": {"requests": 5, "refused": 0, "refusals": []}}
    assert read_by_opponent(only, "game 0") == {"synthetic": counts(5, 0)}
    with pytest.raises(PrivateRefusalsError, match="at least one class"):
        read_by_opponent({}, "game 0")


@pytest.mark.parametrize(
    "raw",
    [
        [],
        {"private": 1},
        {"owner": {"requests": 1, "refused": 0, "refusals": []}},
        {"private": {"requests": 1, "refused": 2, "refusals": []}},
    ],
)
def test_a_malformed_split_is_refused_with_a_fixed_rule(raw: object) -> None:
    with pytest.raises(PrivateRefusalsError) as caught:
        read_by_opponent(raw, "game 3")
    assert "game 3" in str(caught.value)


def test_a_generation_counts_games_refused_games_and_codes_per_class() -> None:
    games = [
        {"private": counts(6, 2, a=2), "synthetic": counts(5, 0)},
        {"private": counts(4, 0)},
        {"synthetic": counts(3, 1, c=1)},
        {"private": counts(2, 1, a=1)},
    ]
    stat = by_opponent_class(games)
    assert stat.private == ClassStat(
        games=3, refused_games=2, blocks=12, refused_blocks=3, refusals=(("a", 3),)
    )
    assert stat.synthetic == ClassStat(
        games=2, refused_games=1, blocks=8, refused_blocks=1, refusals=(("c", 1),)
    )


def test_no_private_game_is_a_trustworthy_zero() -> None:
    stat = by_opponent_class([{"synthetic": counts(3, 0)}])
    assert stat.private == ClassStat(0, 0, 0, 0, ())
    assert by_opponent_class([]).private.games == 0


def test_the_dict_form_is_numbers_and_codes_only() -> None:
    stat = by_opponent_class([{"private": counts(2, 1, evidence_has_no_support=1)}])
    text = json.dumps(stat.as_dict(), sort_keys=True)
    assert json.loads(text) == {
        "private": {
            "games": 1,
            "refused_games": 1,
            "blocks": 2,
            "refused_blocks": 1,
            "refusals": [{"code": "evidence_has_no_support", "count": 1}],
        },
        "synthetic": {
            "games": 0,
            "refused_games": 0,
            "blocks": 0,
            "refused_blocks": 0,
            "refusals": [],
        },
    }


def row(by_opponent: dict[str, SheetCounts] | None) -> Any:
    return SimpleNamespace(sheet_by_opponent=by_opponent)


def test_the_report_model_sums_the_rows_that_carry_a_split_and_is_none_without_one() -> None:
    games = [row({"private": counts(2, 1, a=1)}), row(None), row({"synthetic": counts(3, 0)})]
    stat = by_opponent_of(games)
    assert stat is not None
    assert (stat.private.games, stat.private.refused_games, stat.synthetic.games) == (1, 1, 1)
    assert by_opponent_of([row(None)]) is None


def generation(number: int, stat: Any) -> GenerationFacts:
    return GenerationFacts(
        number, "0" * 64, None, 1, 1, 0, 2, 3, None, {}, None, None, sheet_by_opponent=stat
    )


def test_the_dashboard_shows_the_closed_sheet_counts_per_class_and_the_codes() -> None:
    stat = by_opponent_class(
        [{"private": counts(6, 2, evidence_has_no_support=2), "synthetic": counts(5, 1, x=1)}]
    )
    model: Any = SimpleNamespace(generations=[generation(1, stat), generation(2, None)])
    html = _private_sheet_section(model)
    assert "Closed-sheet refusals by opponent team class" in html
    assert "g1" in html
    assert "g2" not in html
    assert "evidence_has_no_support 2" in html
    assert "x 1" in html
    none: Any = SimpleNamespace(generations=[generation(1, None)])
    assert _private_sheet_section(none) == ""


def test_a_stored_run_reads_through_to_the_report(tmp_path: Any) -> None:
    """generation.json rows -> reader -> model -> page, with the file a loop writes."""
    import html as htmllib  # noqa: PLC0415

    from areneon_ml.report.model import read_report_model  # noqa: PLC0415
    from areneon_ml.report.render import build_report  # noqa: PLC0415

    from tests.ml.inspector.support import edit  # noqa: PLC0415
    from tests.ml.report.support import fixture_copy  # noqa: PLC0415

    run = fixture_copy(tmp_path)
    split = {
        "private": {
            "requests": 6,
            "refused": 2,
            "refusals": [{"code": "forme_not_in_prior", "count": 2}],
        },
        "synthetic": {"requests": 5, "refused": 0, "refusals": []},
    }

    def add(gen: Any) -> None:
        gen["games"][0]["sheet"] = {
            "requests": 11,
            "refused": 2,
            "refusals": [{"code": "forme_not_in_prior", "count": 2}],
        }
        gen["games"][0]["sheet_by_opponent"] = split

    edit(run, 1, "generation.json", add)
    model = read_report_model(run, None)
    by_number = {g.number: g for g in model.generations}
    stat = by_number[1].sheet_by_opponent
    assert stat is not None
    assert (stat.private.games, stat.private.refused_games) == (1, 1)
    assert by_number[2].sheet_by_opponent is None
    page = htmllib.unescape(build_report(model))
    assert "Closed-sheet refusals by opponent team class" in page
    assert "forme_not_in_prior 2" in page
