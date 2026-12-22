"""The audit of the encoder rebind across the cut of #1636 (the Showdown pin bump and
history-facts/3): the committed record is structurally sound (the quick gate; the corpus run itself
is split by table and configuration over ``test_rebind_corpus_*.py``), every declared difference
lies in history-facts columns of a revived Pokemon's token, and each negative control is caught
on the real corpus. The history records are byte-identical to what the history list names."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from areneon_contracts.contracts import jcs
from areneon_ml.checkpoint.rebind import config_text, differences_digest
from areneon_ml.model import history as history_of
from areneon_ml.model.encoder import Encoder
from areneon_ml.model.options import feature_set
from areneon_ml.reducer.history import HISTORY_FACTS_FORMAT

from scripts import native_encoder_gate
from scripts import verify_encoder_rebind as verify

ROOT = Path(__file__).resolve().parents[2]


# The audit measures the tree against the old cut: it holds while the tree runs the cut's format.
AUDITS_THE_TREE = pytest.mark.skipif(
    HISTORY_FACTS_FORMAT != verify.NEW_FORMAT,
    reason="the audit needs a tree running the cut's facts format; the record is historical now",
)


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


def test_the_committed_record_lists_exactly_the_configurations_the_verifier_reads() -> None:
    entries = committed()["verification"]["option_sets"]
    specs = verify.configs()
    assert [e["name"] for e in entries] == [spec.name for spec in specs]
    for entry, spec in zip(entries, specs, strict=True):
        assert entry["config"] == config_text(spec.config)
        chosen = feature_set(spec.config.options)
        assert entry.get("feature_set") == (None if chosen is None else chosen.feature_set)
        assert entry.get("feature_set_hash") == (
            None if chosen is None else chosen.feature_set_hash
        )
        assert sorted(v["table"] for v in entry["versions"]) == ["engine-data", "engine-data-2"]
    lineage = next(e for e in entries if e["name"] == "lineage")
    assert lineage["feature_set"] == "probe-outcome/1"
    assert lineage["feature_set_hash"] == verify.LINEAGE_HASH
    assert json.loads(lineage["config"])["stat_scale"] == 500


def test_the_committed_record_aggregates_its_parts_and_its_differences() -> None:
    shown = committed()["verification"]
    parts = [
        (v["table"], e["name"], v)
        for table in verify.TABLES
        for e in shown["option_sets"]
        for v in e["versions"]
        if v["table"] == table
    ]
    assert sum(v["jobs"] for *_, v in parts) == shown["jobs"]
    assert sum(v["records"] for *_, v in parts) == shown["records"]
    digest = hashlib.sha256(jcs([[t, n, v["corpus_digest"]] for t, n, v in parts])).hexdigest()
    assert digest == shown["corpus_digest"]
    assert shown["differences_digest"] == differences_digest(shown["differences"])
    assert committed()["new_history_facts_format"] == verify.NEW_FORMAT


def test_the_committed_record_and_the_history_list_are_what_the_verifier_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    record = verify.unapproved(committed())  # what a fresh verification gives: no approval
    monkeypatch.setattr(verify, "build", lambda: copy.deepcopy(record))
    assert verify.main([]) == 0
    stale = copy.deepcopy(record)
    stale["verification"]["differences"].pop()
    monkeypatch.setattr(verify, "build", lambda: stale)
    assert verify.main([]) == 1
    monkeypatch.setattr(verify, "IDENTITY_DIR", tmp_path)
    assert verify.main([]) == 1  # no record there
    monkeypatch.setattr(verify, "SUPERSEDED_FILE", tmp_path / "superseded-records.json")
    monkeypatch.setattr(verify, "build", lambda: copy.deepcopy(record))
    assert verify.main(["--write"]) == 0
    (written,) = sorted(tmp_path.glob("encoder-rebind-*.json"))
    assert json.loads(written.read_text(encoding="utf-8")) == record  # no approval to carry
    assert (
        json.loads((tmp_path / "superseded-records.json").read_text("utf-8")) == verify.superseded()
    )


def test_write_keeps_an_approval_only_for_unchanged_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = verify.unapproved(committed())
    approval = {"journal": 7, "record_sha256": "0" * 64}
    monkeypatch.setattr(verify, "IDENTITY_DIR", tmp_path)
    monkeypatch.setattr(verify, "SUPERSEDED_FILE", tmp_path / "superseded-records.json")
    monkeypatch.setattr(verify, "build", lambda: copy.deepcopy(record))
    assert verify.main(["--write"]) == 0
    (written,) = sorted(tmp_path.glob("encoder-rebind-*.json"))
    written.write_text(json.dumps({**record, "approval": approval}), encoding="utf-8")
    assert verify.main([]) == 0  # the approval is not compared
    assert verify.main(["--write"]) == 0
    assert json.loads(written.read_text("utf-8")) == {**record, "approval": approval}
    changed = copy.deepcopy(record)
    changed["verification"]["records"] += 1
    monkeypatch.setattr(verify, "build", lambda: changed)
    assert verify.main(["--write"]) == 0
    assert "approval" not in json.loads(written.read_text("utf-8"))


def test_a_quick_build_has_the_record_s_shape() -> None:
    built = verify.build(["harness"], limit=1)
    shown = built["verification"]
    (entry,) = shown["option_sets"]
    assert entry["name"] == "harness"
    assert {v["table"] for v in entry["versions"]} == set(verify.TABLES)
    assert shown["jobs"] == 2
    assert shown["differences_digest"] == differences_digest(shown["differences"])
    assert "approval" not in built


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
    listed = json.loads((ROOT / "config/identity/superseded-records.json").read_text("utf-8"))
    assert listed == verify.superseded()  # the verifier writes it; it needs no rebind record
    assert "superseded" not in committed()  # the list is independent of the record and its approval
    for entry in listed["records"]:
        assert hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]
        assert entry["path"] != entry["replaced_by"]
        if entry["replaced_by"] is not None:
            assert (ROOT / entry["replaced_by"]).is_file()
    # The version 1 usage prior stays as history with no replacement.
    (v1,) = [e for e in listed["records"] if e["path"].endswith("usage-prior.2026-09-1630.json")]
    assert v1["replaced_by"] is None
    for entry in committed()["history_files"]:
        assert hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]


def test_a_revive_is_read_from_the_record_s_own_lines() -> None:
    revive = ["|faint|p1b: Gengar", "|-heal|p1: Gengar|69/139|[from] move: Revival Blessing"]
    assert verify.has_revive(revive)
    assert not verify.has_revive(["|-heal|p1: Gengar|69/139|[from] move: Revival Blessing"])
    assert not verify.has_revive(["|faint|p1b: Gengar", "|-heal|p1a: Gengar|69/139|[from] item: x"])
    assert not verify.has_revive(["|faint|p2b: Gengar", "|-heal|p1: Gengar|69/139"])
    assert not verify.has_revive(["|move|p1a: X|Tackle|p2a: Y", "|-heal|?|x", "|faint"])
    assert verify.revived(revive) == {("p1", "Gengar")}
    other = ["|faint|p1b: Gengar", "|faint|p1a: Mew", "|-heal|p1: Mew|69/139"]
    assert verify.revived(other) == {("p1", "Mew")}  # the revived one, not just any fainted one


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


def only_in_the_new_cut(
    monkeypatch: pytest.MonkeyPatch, owner: Any, name: str, change: Any
) -> None:
    """Replace ``owner.name`` by ``change(original)(self, ...)`` for an encoder of the new cut."""
    original = getattr(owner, name)

    def patched(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(self, *args, **kwargs)
        return change(self, result) if self.game.showdown_commit == verify.NEW_COMMIT else result

    monkeypatch.setattr(owner, name, patched)


def corpus_control(monkeypatch: pytest.MonkeyPatch) -> verify.Measure:
    """The first jobs of the ``history`` configuration on the real corpus, both cuts."""
    old = json.loads(verify.table_file("engine-data-2", True).read_bytes())
    new = json.loads(verify.table_file("engine-data-2", False).read_bytes())
    return verify.measure(old, new, "engine-data-2", ["history"], limit=3)


@AUDITS_THE_TREE
def test_the_corpus_control_group_agrees_before_anything_is_corrupted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = corpus_control(monkeypatch)
    assert result.problems() == []
    assert result.differences == []
    assert result.records >= 50


def test_a_non_history_column_corrupted_in_the_new_encoder_fails_the_real_corpus_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative control: ``mon_num.hp_fraction`` differs in what the real ``explain`` reads."""

    def corrupt(encoder: Any, values: list[float]) -> list[float]:
        values[encoder.layout.mon_num.index("hp_fraction")] += 0.25
        return values

    only_in_the_new_cut(monkeypatch, Encoder, "_mon_num", corrupt)
    result = corpus_control(monkeypatch)
    assert result.differences
    assert any("mon_num.hp_fraction is no history-facts column" in why for why in result.problems())


@AUDITS_THE_TREE
def test_a_history_difference_in_a_battle_with_no_revive_fails_the_real_corpus_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative control: a history column differs where no Pokemon was revived."""

    def corrupt(view: Any, facts: tuple[list[int], list[float]]) -> tuple[list[int], list[float]]:
        column = list(history_of.mon_num_columns(view.max_moves)).index("hist_times_attacked")
        facts[1][column] += 1.0
        return facts

    only_in_the_new_cut(monkeypatch, history_of.HistoryView, "mon", corrupt)
    result = corpus_control(monkeypatch)
    assert result.differences
    assert all("hist_times_attacked" in c for d in result.differences for c in d.columns)
    assert any("no revive in its channel" in why for why in result.problems())


class _Query:
    def __init__(self, mon_num: torch.Tensor) -> None:
        self.mon_num = mon_num

    def tensors(self) -> dict[str, torch.Tensor]:
        return {"mon_num": self.mon_num}


class _Layout:
    def __init__(self) -> None:
        self.mon_cat: list[str] = []
        self.mon_num = ["hp_fraction", "hist_times_attacked"]
        self.field_cat: list[str] = []
        self.field_num: list[str] = []


@pytest.mark.parametrize(
    ("changed", "revive"),
    [((1,), True), ((0,), False), ((0, 1), False)],
    ids=["the revived one", "another one", "both"],
)
def test_the_differing_pokemon_itself_must_be_the_revived_one(
    changed: tuple[int, ...], revive: bool
) -> None:
    """A revive somewhere in the channel is not enough: the Pokemon whose token differs fainted
    and was healed itself."""
    before = torch.zeros(2, 2)
    after = before.clone()
    for row in changed:
        after[row, 1] = 1.0
    log = ["|faint|p1b: Mew", "|faint|p1a: Gengar", "|-heal|p1: Mew|69/139"]
    rows: list[tuple[str, str | None]] = [("p1", "Gengar"), ("p1", "Mew")]
    item = verify.explain(
        "t|s|j|0",
        ({}, cast("Any", _Query(before))),
        ({}, cast("Any", _Query(after))),
        _Layout(),
        log,
        rows,
    )
    assert item.outside == []
    assert item.columns == ["mon_num.hist_times_attacked"]
    assert item.revive is revive


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ({"a": True}, {"a": 1}),
        (1, 1.0),
        ({"x": [1, {"y": False}]}, {"x": [1, {"y": 0}]}),
    ],
)
def test_records_equal_only_by_python_equality_are_not_exactly_equal(a: Any, b: Any) -> None:
    assert a == b
    assert not verify.exactly_equal(a, b)
    assert not verify.exactly_equal(b, a)


def test_identical_records_are_exactly_equal() -> None:
    record = {"index": 3, "x": [1, {"y": True, "z": None}], "s": "t"}
    assert verify.exactly_equal(record, copy.deepcopy(record))
    assert not verify.exactly_equal({"a": 1}, {"a": 2})


def test_a_bool_int_disagreement_is_hashed_separately_and_identical_records_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hashed: list[Any] = []

    def counting_digest(record: Any) -> str:
        hashed.append(record)
        return str(len(hashed))

    monkeypatch.setattr(native_encoder_gate, "_digest", counting_digest)
    same = {"index": 0, "v": [1]}
    old: list[dict[str, Any]] = [same, {"index": 1, "v": True}]
    new: list[dict[str, Any]] = [copy.deepcopy(same), {"index": 1, "v": 1}]
    old_digests, new_digests = verify.record_digests(old, new)
    assert new_digests[0] == old_digests[0]
    assert new_digests[1] != old_digests[1]
    assert len(hashed) == 3
