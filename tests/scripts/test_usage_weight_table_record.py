"""The committed usage weight table of 2026-09, cutoff 1630 (#976).

It is reviewed aggregate data. These tests pin it: it is the JCS bytes of a table that passes the
reader against the golden team vocabulary, its hash is the stated one, its sources are the input
record's, and every list kind passed the ADR-020 P1 gate (the report is journaled on the ticket).
"""

from __future__ import annotations

import json
from pathlib import Path

from areneon_contracts.contracts import jcs
from areneon_contracts.usage_weight_table import read_usage_weight_table, usage_table_hash

ROOT = Path(__file__).resolve().parents[2]
FORMAT = "gen9championsvgc2026regmc"  # M-C history: the usage tables are the frozen regulation's
TABLE = ROOT / "config" / "teams" / FORMAT / "usage" / "2026-09-1630.27c735b6.json"
INPUTS = ROOT / "config" / "opponent-model" / FORMAT / "smogon-chaos.2026-09-1630.inputs.json"
LATER = ROOT / "config" / "teams" / FORMAT / "usage" / "2026-10-1630.27c735b6.json"
LATER_INPUTS = ROOT / "config" / "opponent-model" / FORMAT / "smogon-chaos.2026-10-1630.inputs.json"
LATER_HASH = "65ff5e2cc0c947c55ab258b6c8647580f99796c7d5e707031ec90aa091b7eed5"
# The tables are bound to the frozen pin's vocabulary, kept under history/ byte for byte.
VOCABULARY = json.loads(
    (
        ROOT / "fixtures" / "showdown" / FORMAT / "history" / "team-vocabulary.27c735b6.json"
    ).read_text(encoding="utf-8")
)
TABLE_HASH = "bb6d858cbcd275acb09a1131269d54a7c0d5b818a9d85609eb1a41cf1175535a"


def test_the_table_is_its_jcs_bytes_with_the_pinned_hash_and_passes_the_reader() -> None:
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    assert TABLE.read_bytes() == jcs(table) + b"\n"
    assert usage_table_hash(table) == TABLE_HASH
    read_usage_weight_table(table, VOCABULARY)


def test_the_sources_are_the_input_records_files() -> None:
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    record = json.loads(INPUTS.read_text(encoding="utf-8"))
    wanted = {
        f["source_id"]: (f["url"], f["retrieved_at"], f["size"], f["sha256"])
        for f in record["files"]
    }
    got = {
        s["source_id"]: (s["url"], s["retrieved_at"], s["size"], s["sha256"])
        for s in table["sources"]
    }
    assert got == wanted
    assert (table["month"], table["cutoff"]) == (record["month"], record["cutoff"])
    assert (TABLE.parent / "2026-09-1630.NOTICE.txt").is_file()


def test_the_later_month_table_is_pinned_and_sourced_from_its_own_input_record() -> None:
    """The 2026-10 table (#1134): the later month of the usage-shaped held-out set."""
    table = json.loads(LATER.read_text(encoding="utf-8"))
    assert LATER.read_bytes() == jcs(table) + b"\n"
    assert usage_table_hash(table) == LATER_HASH
    read_usage_weight_table(table, VOCABULARY)
    record = json.loads(LATER_INPUTS.read_text(encoding="utf-8"))
    got = {s["source_id"]: (s["url"], s["size"], s["sha256"]) for s in table["sources"]}
    wanted = {f["source_id"]: (f["url"], f["size"], f["sha256"]) for f in record["files"]}
    assert got == wanted
    assert (table["month"], table["cutoff"]) == ("2026-10", 1630)
    assert all(u.startswith("https://www.smogon.com/stats/2026-10/") for u, _, _ in got.values())
    assert (LATER.parent / "2026-10-1630.NOTICE.txt").is_file()
