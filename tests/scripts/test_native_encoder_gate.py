"""The encoder-view gate fixtures equal a fresh run of the Python reference (ADR-033 step A3)."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from areneon_ml.model.encoder import Encoder
from areneon_ml.model.gamedata import GameData

from scripts import native_encoder_gate as gate
from scripts import native_encoder_subset as subset
from scripts import native_reducer_gate as reducer_gate
from scripts.native_encoder_subset import HARNESS_CONFIG

# The SHA-256 of expected.json as step A3a wrote it: A3b leaves the option-less rows alone.
A3A_EXPECTED_SHA256 = "94c04cbba05bdd873be789f8ee0e9fb121008aa44f34a15cee58433dbf5f74b2"


def _committed(name: str) -> Any:
    return json.loads((gate.GATE_DIR / name).read_text(encoding="utf-8"))


def test_the_committed_fixtures_are_what_the_reference_gives() -> None:
    built = gate.build()
    committed = _committed("expected.json")
    assert committed == {"data_class": "synthetic", "records": built.expected}
    assert _committed("data.json") == built.data
    assert built.counts["records"] > 3000
    assert _committed("expected-query.json") == built.query
    assert _committed("option-sets.json") == built.options
    assert _committed("digest-vectors.json") == built.vectors
    # A whole-query digest for every record that holds a value, and none for a refusal.
    for key, records in built.expected.items():
        assert [i for i, _ in built.query["digests"][key]] == [i for i, _ in records]
    assert built.counts["query_digests"] == built.counts["values"]
    assert built.counts["value_only_records"] > 100


def test_the_option_less_expected_records_are_the_a3a_bytes() -> None:
    text = (gate.GATE_DIR / "expected.json").read_text(encoding="utf-8")
    assert "query_sha256" not in text
    digest = hashlib.sha256(text.encode()).hexdigest()
    assert digest == A3A_EXPECTED_SHA256


PLAIN = subset.Mode()


def _case_records(name: str, mode: subset.Mode = PLAIN) -> list[dict[str, Any]]:
    document = gate._read(gate.GATE_DIR / "cases" / name)
    encoder = Encoder(GameData.from_table(gate._read(reducer_gate.ENGINE_FILE)), HARNESS_CONFIG)
    return list(subset.query_records(encoder, gate.case_queries(document), mode))


def test_a_value_only_query_with_candidates_or_rows_is_refused() -> None:
    wanted = "a value-only query carries no candidates, candidate_features or opponent_sheet"
    for name in (
        "a-switch-and-a-pass.json",
        "candidate-features-on-an-option-less-encoder.json",
        "an-opponent-sheet-on-an-option-less-encoder.json",
    ):
        records = _case_records(name, subset.Mode(value_only=True))
        messages = {r["refusal"]["message"] for r in records if "refusal" in r}
        assert wanted in messages, name


def test_a_value_only_query_without_candidates_is_the_ordinary_encoding() -> None:
    plain = _case_records("a-log-with-no-request.json")
    only = _case_records("a-log-with-no-request.json", subset.Mode(value_only=True))
    assert only == plain
    built = gate.build()
    assert set(built.query["value_only"]) < set(built.expected)


def test_the_whole_query_digest_is_the_session_option() -> None:
    plain = _case_records("a-switch-and-a-pass.json")
    digested = _case_records("a-switch-and-a-pass.json", subset.Mode(digests=True))
    kept, _ = gate._split(digested)
    assert kept == plain
    assert any("query_sha256" in r.get("value", {}) for r in digested)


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
