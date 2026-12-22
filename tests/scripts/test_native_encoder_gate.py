"""The encoder-view gate fixtures equal a fresh run of the Python reference (ADR-033 step A3)."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import pytest
from areneon_ml.model.encoder import Encoder, encoder_version
from areneon_ml.model.features import FOE_SPREAD_TARGET_TYPES
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.options import read_options

from scripts import native_encoder_features as features
from scripts import native_encoder_gate as gate
from scripts import native_encoder_subset as subset
from scripts import native_reducer_gate as reducer_gate
from scripts.native_encoder_features import SET
from scripts.native_encoder_options import HASH, PORTED_SETS, config_with, widths_of
from scripts.native_encoder_subset import HARNESS_CONFIG, empty_features, feature_shape_ok

# The SHA-256 of expected.json for the active regulation (A3b leaves the option-less rows alone).
# Re-pinned with the regenerated gate fixtures (Grafaiai case, 191 search-fidelity battles).
A3A_EXPECTED_SHA256 = "f14b01c561066ed43ccfe14834f4f02420b2b30b057186cfa24676397b236ee4"


def _committed(name: str) -> Any:
    return json.loads((gate.GATE_DIR / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def built() -> gate.Gate:
    """One fresh run of the reference for the module: the run is the slowest step of the suite,
    and the tests only read what it returns."""
    return gate.build()


def test_the_committed_fixtures_are_what_the_reference_gives(built: gate.Gate) -> None:
    committed = _committed("expected.json")
    assert committed == {"data_class": "synthetic", "records": built.expected}
    assert _committed("data.json") == built.data
    assert built.counts["records"] > 3000
    assert _committed("expected-query.json") == built.query
    assert _committed("option-sets.json") == built.options
    assert _committed("digest-vectors.json") == built.vectors
    for stem, document in built.option_files.items():
        assert _committed(f"options/{stem}.json") == document, stem
    assert {p.stem for p in (gate.OPTIONS_DIR).glob("*.json")} == set(built.option_files)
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


def test_a_value_only_query_without_candidates_is_the_ordinary_encoding(built: gate.Gate) -> None:
    plain = _case_records("a-log-with-no-request.json")
    only = _case_records("a-log-with-no-request.json", subset.Mode(value_only=True))
    assert only == plain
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


def test_every_ported_option_set_is_a_whole_corpus_run() -> None:
    game = GameData.from_table(gate._read(reducer_gate.ENGINE_FILE))
    base = _committed("expected.json")["records"]
    for stem, source in PORTED_SETS:
        document = _committed(f"options/{stem}.json")
        assert document["options"] == source
        # The jobs of the option-less run, then the cases of the options' own columns.
        own = {key for key in document["records"] if "/option-cases/" in key}
        assert len(own) == 6, stem
        assert document["records"].keys() - own == base.keys(), stem
        for key, records in document["records"].items():
            if key in base:
                assert [i for i, _ in records][:1] == [i for i, _ in base[key]][:1], key
        assert set(document["value_only"]) < set(document["records"])
        assert own <= set(document["value_only"])
        config = config_with(HARNESS_CONFIG, read_options("encoder", source))
        assert document["layout"] == widths_of(Encoder(game, config).layout)
        assert document["encoder_version"] == encoder_version(game, config)


# ADR-033 step A6: the candidate_features gate (``features/``).


def test_the_feature_fixtures_are_what_the_reference_gives() -> None:
    document, files = features.build()
    committed = gate._read(features.FEATURES_DIR / "rows.json")
    assert committed == json.loads(json.dumps(document))
    for stem, body in files.items():
        assert gate._read(features.FEATURES_DIR / f"{stem}.json") == body, stem
    assert {p.stem for p in features.FEATURES_DIR.glob("*.json")} - {"rows"} == set(files)
    # Every query of the decision jobs has rows, and the rows are not an empty comparison.
    for found in document["rows"].values():
        assert all(item is not None for item in found)
    assert sum(len(item["outcomes"]) for v in document["rows"].values() for item in v) > 1000


def test_the_feature_case_count_is_the_rust_one() -> None:
    test = (gate.ROOT / "crates/areneon-observe/tests/encoder_features.rs").read_text("utf-8")
    found = re.search(r"FEATURE_CASES: usize = (\d+);", test)
    assert found is not None
    assert int(found.group(1)) == len(list(features.CASES_DIR.glob("*.json")))


def test_the_damage_case_count_is_the_rust_one() -> None:
    test = (gate.ROOT / "crates/areneon-observe/tests/encoder_features.rs").read_text("utf-8")
    found = re.search(r"DAMAGE_CASES: usize = (\d+);", test)
    assert found is not None
    assert int(found.group(1)) == len(list(features.DAMAGE_CASES_DIR.glob("*.json")))


def test_a_damage_set_reads_the_outcome_rows_of_the_query() -> None:
    document = gate._read(features.FEATURES_DIR / "rows.json")
    found: dict[str, Any] = next(
        item for v in document["rows"].values() for item in v if item["outcomes"]
    )
    assert features.for_set(found, features.SET) is found
    assert features.for_set(None, features.DAMAGE_1) is None
    one = features.for_set(found, features.DAMAGE_1)
    assert one is not None
    assert set(one) == {"feature_set", "feature_set_hash", "rows"}
    assert one["feature_set"] == features.DAMAGE_1
    two = features.for_set(found, features.DAMAGE_2)
    assert two is not None
    assert set(two) == {"feature_set", "feature_set_hash", "rows", *features.ARRAYS}
    assert two["rows"] == one["rows"]
    # The one reason the damage sets lack is never carried over.
    for name in ("rows", *features.ARRAYS):
        assert all(r.get("reason") != "history_unknown" for r in two[name])
    assert any(r.get("reason") == "history_unknown" for r in found["own_priorities"])


def test_a_channel_query_carries_the_arrays_its_set_reads() -> None:
    def empty(source: dict[str, Any]) -> set[str]:
        return set(empty_features(read_options("encoder", source)))

    base = {"feature_set", "feature_set_hash", "rows"}
    assert empty(features.DAMAGE_ONE) == base
    assert empty(features.DAMAGE_TWO) == base | set(features.ARRAYS)
    assert empty(features.OUTCOME) == base | set(features.ARRAYS) | {"outcomes"}


def test_the_foe_spread_target_types_are_the_rust_ones() -> None:
    source = (gate.ROOT / "crates/areneon-observe-core/src/encoder/features.rs").read_text("utf-8")
    block = re.search(r"FOE_SPREAD_TARGET_TYPES[^=]*=\s*\[(.*?)\];", source, re.S)
    assert block is not None
    assert set(re.findall(r'"([^"]+)"', block.group(1))) == set(FOE_SPREAD_TARGET_TYPES)


def test_the_feature_shape_guard_is_the_closed_contract_shape() -> None:
    ok = {"feature_set": SET, "feature_set_hash": HASH, "rows": []}
    assert feature_shape_ok(ok)
    assert not feature_shape_ok([])
    assert not feature_shape_ok({**ok, "belief_threats": []})
    assert not feature_shape_ok({**ok, "feature_set_hash": "AB"})
    assert not feature_shape_ok({"feature_set": SET, "feature_set_hash": HASH})
    assert not feature_shape_ok({**ok, "rows": [1]})
    assert not feature_shape_ok({**ok, "rows": [{"kind": "x"}]})
    assert not feature_shape_ok({**ok, "rows": [{}] * 129})
    assert not feature_shape_ok({**ok, "speeds": "no"})
