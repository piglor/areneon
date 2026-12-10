"""The audit of the encoder rebind across the cut of #1636 (the Showdown pin bump and
history-facts/3): the committed record is what a fresh verification gives, the declared
differences are the measured ones, every one lies in history-facts columns where the channel holds
a revive, and each negative control is caught. The history records the rebind lists are
byte-identical to what it names."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from scripts import verify_encoder_rebind as verify

ROOT = Path(__file__).resolve().parents[2]


def committed() -> dict[str, Any]:
    (path,) = sorted((ROOT / "config" / "identity").glob("encoder-rebind-*.json"))
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def one_byte(data: bytes, after: bytes, needle: bytes, replacement: bytes) -> bytes:
    """``data`` with the first ``needle`` after ``after`` changed in exactly one byte."""
    assert len(needle) == len(replacement)
    assert sum(a != b for a, b in zip(needle, replacement, strict=True)) == 1
    at = data.index(needle, data.index(after))
    changed = data[:at] + replacement + data[at + len(needle) :]
    assert len(changed) == len(data)
    assert sum(a != b for a, b in zip(data, changed, strict=True)) == 1
    return changed


def harness_only(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = verify.configs()[:1]
    monkeypatch.setattr(verify, "configs", lambda: harness)


def measured(old: bytes, monkeypatch: pytest.MonkeyPatch) -> verify.Measure:
    """The harness configuration over the corpus, the old table being ``old``."""
    harness_only(monkeypatch)
    new = json.loads(verify.table_file("engine-data-2", False).read_bytes())
    return verify.measure(json.loads(old), new, "engine-data-2")


def test_the_committed_record_is_what_a_fresh_verification_gives() -> None:
    assert verify.main([]) == 0


def test_the_committed_record_declares_a_measured_corpus_of_at_least_20000_records() -> None:
    shown = committed()["verification"]
    assert shown["records"] >= 20000
    assert shown["differing_records"] == len(shown["differences"]) > 0
    assert (
        shown["differing_share_ppm"] == shown["differing_records"] * 1_000_000 // shown["records"]
    )
    assert sorted(t["table"] for t in committed()["tables"]) == ["engine-data", "engine-data-2"]
    # The revival-attacked battle is in the corpus and exercises a real difference.
    assert any("revival-attacked" in d["record"] for d in shown["differences"])
    # Every declared column is a history-facts column; history-less option sets differ nowhere.
    for item in shown["differences"]:
        assert all(".hist" in column or ".history" in column for column in item["columns"])
        assert item["record"].split("|")[1] not in ("harness", "matchup-target-recent")


def test_the_history_records_are_byte_identical_and_replaced() -> None:
    record = committed()
    for entry in record["superseded"]:
        assert hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]
        assert (ROOT / entry["replaced_by"]).is_file()
        assert entry["path"] != entry["replaced_by"]
    for entry in record["history_files"]:
        assert hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]


def test_a_revive_is_read_from_the_record_s_own_lines() -> None:
    revive = ["|faint|p1b: Gengar", "|-heal|p1: Gengar|69/139|[from] move: Revival Blessing"]
    assert verify.has_revive(revive)
    assert not verify.has_revive(["|-heal|p1: Gengar|69/139|[from] move: Revival Blessing"])
    assert not verify.has_revive(["|faint|p1b: Gengar", "|-heal|p1a: Gengar|69/139|[from] item: x"])
    assert not verify.has_revive(["|faint|p2b: Gengar", "|-heal|p1: Gengar|69/139"])
    assert not verify.has_revive(["|move|p1a: X|Tackle|p2a: Y", "|-heal|?|x", "|faint"])


def test_an_unchanged_old_table_differs_in_the_commit_only_and_the_corpus_agrees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = verify.table_file("engine-data-2", True).read_bytes()
    result = measured(old, monkeypatch)  # the control group: no history_facts in this configuration
    assert result.table_fields_differing == ["showdown_commit"]
    assert result.problems() == []
    assert result.differences == []
    assert result.records > 1000


def test_an_undeclared_difference_fails() -> None:
    record = committed()
    fresh = copy.deepcopy(record)
    assert verify.undeclared(record, fresh) == []
    dropped = copy.deepcopy(record)
    gone = dropped["verification"]["differences"].pop()
    assert any(gone["record"] in why for why in verify.undeclared(dropped, fresh))
    extra = copy.deepcopy(record)
    extra["verification"]["differences"].append(
        {"record": "engine-data|history|nowhere|0", "tensors": ["mon_num"], "columns": ["x"]}
    )
    assert any("not measured" in why for why in verify.undeclared(extra, fresh))
    changed = copy.deepcopy(record)
    changed["verification"]["differences"][0]["columns"] = ["mon_num.hist_other"]
    assert any("differs in its tensors" in why for why in verify.undeclared(changed, fresh))


def test_a_difference_with_no_revive_or_outside_the_history_columns_is_not_a_declared_change() -> (
    None
):
    plain = verify.Difference("t|s|j|0", ["mon_num"], ["mon_num.hist_times_attacked"], revive=False)
    outside = verify.Difference(
        "t|s|j|1", ["mon_num"], ["mon_num.hp"], revive=True, outside=["column mon_num.hp"]
    )
    found = verify.Measure(
        table_fields_differing=["showdown_commit"], differences=[plain, outside]
    ).problems()
    assert any("no revive" in why for why in found)
    assert any("mon_num.hp" in why for why in found)
    assert verify.Measure(table_fields_differing=["showdown_commit", "species"]).problems()
    assert verify.Measure(
        table_fields_differing=["showdown_commit"], data_fields_differing=["moves"]
    ).problems()


def test_a_one_byte_change_in_a_species_id_fails_the_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative control: one byte of the engine data and the corpus' tensors, or the refusals,
    differ outside the history columns."""
    old = verify.table_file("engine-data-2", True).read_bytes()
    changed = one_byte(old, b'"id": "venusaur"', b'"id": "venusaur"', b'"id": "venusaus"')
    result = measured(changed, monkeypatch)
    assert result.problems()
    assert result.differences


def test_a_one_byte_change_in_a_stat_fails_the_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative control: one byte of an attribute the encoder's tables are built from."""
    old = verify.table_file("engine-data-2", True).read_bytes()
    changed = one_byte(old, b'"id": "garchomp"', b'"hp": 108', b'"hp": 109')
    result = measured(changed, monkeypatch)
    assert result.data_fields_differing == ["species_attributes"]
    assert result.problems()
