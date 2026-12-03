"""The reducer-view gate fixtures equal a fresh run of the Python reference (ADR-033 step A2e-1)."""

from __future__ import annotations

import json

from scripts import native_reducer_gate as gate
from scripts.native_reducer_subset import (
    BODY_MESSAGE,
    CRASH_MESSAGE,
    DEFERRED_MESSAGE,
    DIGITS_MESSAGE,
    NONASCII_MESSAGE,
    SHAPE_MESSAGE,
    body_outside_subset,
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
        DEFERRED_MESSAGE,
        DIGITS_MESSAGE,
        NONASCII_MESSAGE,
        SHAPE_MESSAGE,
    }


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
