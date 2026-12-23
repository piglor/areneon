"""The rows reference (ADR-032 step L3c) states what the committed encoder gate states."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import native_encoder_features as features
from scripts import native_encoder_gate as gate
from scripts import native_encoder_options as options
from scripts import native_rows_reference as rows


def test_the_option_less_digests_are_the_committed_whole_query_digests() -> None:
    found = rows.reference(("harness",))["harness"]
    committed = json.loads((gate.GATE_DIR / "expected-query.json").read_text(encoding="utf-8"))
    assert found
    assert not any("/cases/" in key for key in found)
    for key, digests in found.items():
        assert digests == committed["digests"][key], key


def test_the_lineage_set_is_a_ported_set_and_main_writes_the_file(tmp_path: Path) -> None:
    assert rows.LINEAGE in dict(options.PORTED_SETS)
    assert rows._kept("fixtures/x/random/a.json|p1")
    assert not rows._kept("fixtures/native-observation/encoder-view/cases/a.json|q")
    assert not rows._kept("fixtures/native-observation/encoder-view/option-cases/a.json|q")
    out = tmp_path / "rows.json"
    assert rows.main(["--out", str(out), "--config", "harness"]) == 0
    body = json.loads(out.read_text(encoding="utf-8"))
    assert body["data_class"] == "synthetic"
    assert set(body["configs"]) == {"harness"}
    assert set(body["features"]) == {key for key, _, _ in features.decision_queries()}


def test_the_feature_digests_cover_queries_with_rows() -> None:
    found = [pair for job in rows.feature_reference().values() for pair in job]
    sent = [item for item, _ in found if item is not None]
    assert {item["feature_set"] for item in sent} == {"probe-damage/1"}
    assert sum(digest is not None for item, digest in found if item is not None) > 50
    assert any(item is not None and item["rows"] for item, _ in found)
