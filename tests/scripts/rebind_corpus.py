"""One part of the rebind verification: a configuration read on one table (#1636).

The corpus run is split by table and configuration over several test files, so CI runs the parts
in parallel shards; each part is read fresh and equals what the committed record declares for it
(its versions, jobs, records, digest and differing records, every difference a history-facts one
in a revived Pokemon's token)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from areneon_ml.model.options import HISTORY_FACTS, is_set
from areneon_ml.reducer.history import HISTORY_FACTS_FORMAT

from scripts import verify_encoder_rebind as verify

ROOT = Path(__file__).resolve().parents[2]


def committed() -> dict[str, Any]:
    (path,) = sorted((ROOT / "config" / "identity").glob("encoder-rebind-*.json"))
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


#: The one column the Substitute rule moved: a Substitute that absorbs or breaks under a hit now
#: counts as a hit on its Pokemon, so "the last move failed" changes where a Substitute took one.
SUBSTITUTE_COLUMNS = ["mon_num.hist_last_move_failed_unknown"]
#: How many records of the corpus the Substitute rule changes beyond the record's declared revival
#: ones (a revival is the only change the record declares), per configuration with history facts.
#: Measured on the committed corpus; every table gives the same count for a configuration.
SUBSTITUTE_RECORDS = {
    "history": 100,
    "matchup-recent-history": 100,
    "matchup-target-recent-history": 100,
    "matchup-recent-history-outcome": 100,
    "matchup-target-recent-history-outcome": 100,
    "matchup-target-recent-history-damage-2": 100,
    "lineage": 104,
}


#: The columns the volatile rule moved: a volatile the engine does not keep (a type message, an
#: ability's count, a slot condition's start under its user's name) is no longer counted, and a
#: numbered one is one entry, so the number of volatiles started and the oldest age change.
VOLATILE_COLUMNS = ["mon_num.hist_volatile_count", "mon_num.hist_volatile_oldest_age"]
#: How many records of the corpus the volatile rule changes, per configuration (measured on the
#: committed corpus; every table gives the same count for a configuration). None is a revival
#: record, none overlaps a Substitute-rule one; one record moves only the count, not the age.
VOLATILE_RECORDS = {
    "history": 88,
    "matchup-recent-history": 88,
    "matchup-target-recent-history": 88,
    "matchup-recent-history-outcome": 84,
    "matchup-target-recent-history-outcome": 84,
    "matchup-target-recent-history-damage-2": 84,
    "lineage": 84,
}


def holds_history_facts(name: str) -> bool:
    (spec,) = [c for c in verify.configs() if c.name == name]
    return is_set(spec.config.options, HISTORY_FACTS)


def check(table: str, name: str) -> None:
    """A part equals the record when the tree runs the record's cut. The record is a historical
    cut now (the tree's facts format moved on), so for a configuration that holds history facts
    the part is the record's plus two declared changes: exactly ``SUBSTITUTE_RECORDS`` more
    records differ in ``SUBSTITUTE_COLUMNS`` and ``VOLATILE_RECORDS`` in ``VOLATILE_COLUMNS``,
    none of them a revival; the record's own
    differences, jobs, records and old version are measured as declared, and the tables and the
    game data are as before. A configuration without history facts equals the record exactly."""
    record = committed()
    if HISTORY_FACTS_FORMAT == verify.NEW_FORMAT or not holds_history_facts(name):
        assert verify.part_problems(record, table, name) == []
        return
    old_table = json.loads(verify.table_file(table, True).read_bytes())
    new_table = json.loads(verify.table_file(table, False).read_bytes())
    result = verify.measure(old_table, new_table, table, [name])
    assert result.table_fields_differing == ["showdown_commit"]
    assert result.data_fields_differing == []
    prefix = f"{table}|{name}|"
    declared = {
        d["record"]: d
        for d in record["verification"]["differences"]
        if d["record"].startswith(prefix)
    }
    measured = {d.record: d for d in result.differences}
    assert {k: measured[k].declared() for k in declared} == declared
    assert all(measured[k].revive and not measured[k].outside for k in declared)
    extra = [d for k, d in measured.items() if k not in declared]
    substitute = [d for d in extra if d.columns == SUBSTITUTE_COLUMNS]
    volatile = [d for d in extra if d.columns and set(d.columns) <= set(VOLATILE_COLUMNS)]
    assert len(substitute) == SUBSTITUTE_RECORDS[name]
    assert len(volatile) == VOLATILE_RECORDS[name]
    assert len(extra) == len(substitute) + len(volatile)
    for d in extra:
        assert not d.revive, d.record
        assert not d.outside, d.record
        assert d.tensors == ["mon_num"], d.record
    (entry,) = [e for e in record["verification"]["option_sets"] if e["name"] == name]
    (cut,) = [e for e in entry["versions"] if e["table"] == table]
    part = result.parts[name]
    assert (part["jobs"], part["records"]) == (cut["jobs"], cut["records"])
    assert result.versions[name][0] == cut["old_encoder_version"]
