"""The encoder-view gate fixtures equal a fresh run of the Python reference (ADR-033 step A3)."""

from __future__ import annotations

import json
import re

from scripts import native_encoder_gate as gate
from scripts import native_encoder_subset as subset


def test_the_committed_fixtures_are_what_the_reference_gives() -> None:
    data, expected, counts = gate.build()
    committed = json.loads((gate.GATE_DIR / "expected.json").read_text(encoding="utf-8"))
    assert committed == {"data_class": "synthetic", "records": expected}
    assert json.loads((gate.GATE_DIR / "data.json").read_text(encoding="utf-8")) == data
    assert counts["records"] > 3000


def test_the_capacities_equal_the_rust_ones() -> None:
    source = (gate.ROOT / "crates/areneon-observe-core/src/encoder/mod.rs").read_text(
        encoding="utf-8"
    )
    for name in (
        "MAX_CANDIDATES",
        "MAX_REQUEST_POKEMON",
        "MAX_REQUEST_ACTIVES",
        "MAX_REQUEST_MOVES",
    ):
        found = re.search(rf"pub const {name}: usize = (\d+);", source)
        assert found is not None, name
        assert int(found.group(1)) == getattr(subset, name)


def test_the_case_count_is_the_rust_one() -> None:
    test = (gate.ROOT / "crates/areneon-observe/tests/encoder_tensors.rs").read_text(
        encoding="utf-8"
    )
    found = re.search(r"HAND_WRITTEN_CASES: usize = (\d+);", test)
    assert found is not None
    assert int(found.group(1)) == len(list((gate.GATE_DIR / "cases").glob("*.json")))


def test_decision_kind() -> None:
    assert subset.decision_kind('|request|{"wait":true}') is None
    assert subset.decision_kind('|request|{"teamPreview":true}') == "preview"
    assert subset.decision_kind("|request|{") == "battle"
    assert subset.decision_kind("|request|[1]") == "battle"
