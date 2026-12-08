"""The option sets of the native encoder gate (ADR-033 step A3b)."""

from __future__ import annotations

from typing import Any

import pytest
from areneon_ml.model.options import read_options

from scripts import native_encoder_options as options
from scripts.native_encoder_options import HASH, OPTION_SETS, native_refusal, option_result


def features(name: str) -> dict[str, Any]:
    return {"candidate_features": {"feature_set": name, "feature_set_hash": HASH}}


def refusal(source: Any) -> str | None:
    return native_refusal(read_options("encoder", source))


def test_the_option_less_encoder_is_the_only_one_taken() -> None:
    assert refusal({}) is None
    assert option_result({}) == {"ok": True}
    for name, source in OPTION_SETS:
        if name != "default":
            assert "refusal" in option_result(source), name


def test_the_predicate_of_adr_032_section_7_refuses_the_sheet_and_the_belief_set() -> None:
    sheet = {"opponent_sheet": {"feature_set": "opponent-sheet/1", "feature_set_hash": HASH}}
    assert refusal(sheet) == options.SHEET_REFUSED
    assert refusal(features("probe-damage-belief/1")) == options.BELIEF_REFUSED
    assert refusal(features("probe-damage/3")) == options.NOT_SERVED
    assert "ADR-032 section 7" in options.SHEET_REFUSED
    assert "ADR-032 section 7" in options.BELIEF_REFUSED


@pytest.mark.parametrize(
    "source",
    [
        {"recent_history": True},
        {"candidate_matchup": True},
        {"candidate_target": True},
        {"history_facts": True},
        {"exact_volatiles": True},
        features("probe-damage/1"),
        features("probe-damage/2"),
        features("probe-outcome/1"),
    ],
)
def test_every_other_option_is_not_ported_yet(source: dict[str, Any]) -> None:
    (name,) = source
    assert refusal(source) == options.NOT_PORTED.format(name)


def test_the_first_option_by_name_decides() -> None:
    both = {"recent_history": True, "candidate_matchup": True}
    assert refusal(both) == options.NOT_PORTED.format("candidate_matchup")
    sheet = {"opponent_sheet": {"feature_set": "opponent-sheet/1", "feature_set_hash": HASH}}
    assert refusal({**sheet, "recent_history": True}) == options.SHEET_REFUSED
    assert refusal({**sheet, **features("probe-damage/3")}) == options.NOT_SERVED


def test_a_value_that_does_not_parse_is_the_references_own_error() -> None:
    assert option_result([]) == {
        "refusal": {"class": "OptionError", "message": "encoder options must be an object"}
    }
    unknown = option_result({"x": True})["refusal"]
    assert unknown == {"class": "OptionError", "message": "unknown encoder option 'x'"}


def test_a_repr_the_rust_side_does_not_make_is_outside_the_subset() -> None:
    odd: list[Any] = [[1], {"a": 1}, 1.5, 2**63]
    for name in odd:
        shown = {"feature_set": name, "feature_set_hash": HASH}
        for key in ("candidate_features", "opponent_sheet"):
            assert option_result({key: shown})["refusal"] == {
                "class": "Unsupported",
                "message": options.OUTSIDE,
            }
    plain: list[Any] = [None, True, -(2**63), 2**63 - 1, "it's"]
    for name in plain:
        shown = {"feature_set": name, "feature_set_hash": HASH}
        assert option_result({"candidate_features": shown})["refusal"]["class"] == "OptionError"


def test_a_bad_hash_names_the_option_not_the_value() -> None:
    bad = {"feature_set": "probe-damage/1", "feature_set_hash": "AB"}
    found = option_result({"candidate_features": bad})["refusal"]
    assert found["message"] == "candidate_features.feature_set_hash must be 64 lowercase hex digits"


@pytest.mark.parametrize("text", ["a\nb", "a\tb", "a\x00b", "a\xa0b", "a\u200bb", "a\U0001f600b"])
def test_text_outside_printable_ascii_is_outside_the_subset(text: str) -> None:
    unsupported = {"refusal": {"class": "Unsupported", "message": options.OUTSIDE}}
    assert option_result({text: True}) == unsupported
    shown = {"feature_set": text, "feature_set_hash": HASH}
    assert option_result({"candidate_features": shown}) == unsupported


def test_printable_ascii_keeps_the_references_message() -> None:
    found = option_result({"a b~": True})["refusal"]
    assert found == {"class": "OptionError", "message": "unknown encoder option 'a b~'"}
