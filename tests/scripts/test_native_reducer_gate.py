"""The reducer-view gate fixtures equal a fresh run of the Python reference (ADR-033 step A2e)."""

from __future__ import annotations

import json
import re

from areneon_ml.reducer import sheet

from scripts import native_reducer_gate as gate
from scripts.native_reducer_subset import (
    BODY_MESSAGE,
    CRASH_MESSAGE,
    DIGITS_MESSAGE,
    LISTED_CAPACITY,
    MOVES_CAPACITY,
    NONASCII_MESSAGE,
    PAIRS_CAPACITY,
    ROSTER_CAPACITY,
    SHAPE_MESSAGE,
    body_outside_subset,
    char_ok,
    line_outside_subset,
)


def test_the_committed_fixtures_are_what_the_reference_gives() -> None:
    data, expected, counts = gate.build()
    committed = json.loads((gate.GATE_DIR / "expected.json").read_text(encoding="utf-8"))
    assert committed == {"data_class": "synthetic", "records": expected}
    assert json.loads((gate.GATE_DIR / "data.json").read_text(encoding="utf-8")) == data
    assert counts["records"] > 3000


def test_the_hand_written_cases_cover_every_unsupported_reason() -> None:
    vocab, _ = gate.load_vocabulary()
    messages = set()
    for path in sorted((gate.GATE_DIR / "cases").glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        for seat in document["channels"]:
            last = gate._records(document, seat, vocab)[-1].get("refusal")
            if last is not None and last["class"] == "Unsupported":
                messages.add(last["message"])
    assert messages == {
        BODY_MESSAGE,
        CRASH_MESSAGE,
        DIGITS_MESSAGE,
        NONASCII_MESSAGE,
        SHAPE_MESSAGE,
    }


def test_the_line_check_is_the_character_check_on_every_code_point() -> None:
    """``line_outside_subset`` reads a line by one regex; it must say what ``char_ok`` says of each
    character, over the whole code space (and a line is ok only when every character is)."""
    for code in range(0x110000):
        assert (line_outside_subset(chr(code)) is None) == char_ok(chr(code)), hex(code)
    assert line_outside_subset("ab\u2018c") is None
    assert line_outside_subset("ab\u2020c") == NONASCII_MESSAGE
    assert line_outside_subset("") is None


def test_the_subset_rules_on_awkward_values() -> None:
    assert line_outside_subset("|turn|1") is None
    assert line_outside_subset("|turn|中") == NONASCII_MESSAGE
    assert line_outside_subset("|turn|" + "1" * 16) == DIGITS_MESSAGE
    assert line_outside_subset("|turn|" + "1" * 15) is None
    for body in ('{"a":1.5}', '{"a":1e5}', '{"a":-0}', '{"a":"\\u0041"}', '{"a":NaN}', "{"):
        assert body_outside_subset(body), body
    for body in ('{"a":-1}', '{"a":"-0"}', '{"a":10}', '{"a":true}'):
        assert not body_outside_subset(body), body
    assert body_outside_subset("[" * 129 + "]" * 129)
    assert not body_outside_subset("[" * 128 + "]" * 128)


def _rust_constant(path: str, name: str) -> int:
    text = (gate.ROOT / path).read_text(encoding="utf-8")
    found = re.search(rf"\bconst {name}: usize = (\d+);", text)
    assert found is not None, name
    return int(found.group(1))


def test_the_capacities_the_wrapper_refuses_at_are_the_rust_capacities() -> None:
    capacity = "crates/areneon-observe-core/src/capacity.rs"
    assert _rust_constant(capacity, "ROSTER") == ROSTER_CAPACITY
    assert _rust_constant(capacity, "MOVES") == MOVES_CAPACITY
    feed = "crates/areneon-observe-core/src/reducer/feed.rs"
    assert _rust_constant(feed, "PAIRS") == PAIRS_CAPACITY
    assert _rust_constant(feed, "LISTED") == LISTED_CAPACITY
    # The sheet's capacity is the reference's own bound (Rust: ``SHEET`` is ``sheet::MAX_POKEMON``).
    sheet_rs = "crates/areneon-observe-core/src/reducer/sheet.rs"
    assert _rust_constant(sheet_rs, "MAX_POKEMON") == sheet.MAX_POKEMON
    state_rs = (gate.ROOT / "crates/areneon-observe-core/src/reducer/state.rs").read_text()
    assert "pub const SHEET: usize = super::sheet::MAX_POKEMON;" in state_rs


def test_the_overflow_records_are_the_ones_rust_emits() -> None:
    vocab, _ = gate.load_vocabulary()
    cases = gate.GATE_DIR / "cases"
    for name, field in (
        ("sheet-entry-of-9-moves", "moves"),
        ("sheet-entry-of-9-moves-after-a-good-entry", "moves"),
        ("a-thirteenth-opponent-roster-entry", "roster"),
        ("an-own-set-of-9-moves", "moves"),
        ("an-own-team-of-13-pokemon", "roster"),
        # Rust refuses at the push; a later reference error on the same line must not replace it.
        ("a-phantom-past-12-opponent-roster-entries", "roster"),
        ("a-phantom-past-12-opponent-roster-entries-then-a-bad-hit-point-field", "roster"),
        ("a-dead-entry-past-12-opponent-roster-entries", "roster"),
        ("a-dead-entry-past-12-opponent-roster-entries-then-a-bad-hit-point-field", "roster"),
        ("a-bound-entry-past-12-opponent-roster-entries-then-a-bad-hit-point-field", "roster"),
        ("six-illusion-pairs-of-the-opponent-and-an-own-one-are-seven", "roster"),
        ("six-illusion-pairs-of-the-opponent-and-an-own-one-then-a-bad-hit-point-field", "roster"),
    ):
        document = json.loads((cases / f"{name}.json").read_text(encoding="utf-8"))
        refusal = gate._records(document, "p1", vocab)[-1]["refusal"]
        assert refusal["class"] == "CapacityOverflow"
        assert refusal["message"] == f"reducer: capacity {field} exceeded"
    for name in (
        "sheet-entry-of-8-moves",
        "a-twelfth-opponent-roster-entry",
        "an-own-set-of-8-moves",
        "an-own-team-of-12-pokemon",
        "five-illusion-pairs-of-the-opponent-and-an-own-one-are-six",
    ):
        document = json.loads((cases / f"{name}.json").read_text(encoding="utf-8"))
        assert "refusal" not in gate._records(document, "p1", vocab)[-1]
