"""The opponent_sheet gate fixtures equal a fresh run of the Python reference (the sheet columns of
ADR-033), and the guards of the driver's block reader hold."""

from __future__ import annotations

import copy
import json
import re
from typing import Any

from areneon_ml.model import sheet as sheet_of
from areneon_ml.model.encoder import Encoder
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.options import read_options

from scripts import native_encoder_gate as gate
from scripts import native_encoder_sheet as sheet
from scripts import native_encoder_subset as subset
from scripts import native_reducer_gate as reducer_gate
from scripts.native_encoder_options import HASH, config_with
from scripts.native_encoder_subset import HARNESS_CONFIG, sheet_shape_ok

CORE = gate.ROOT / "crates/areneon-observe-core/src/encoder"


def _rust(name: str) -> str:
    return (CORE / name).read_text(encoding="utf-8")


def test_the_sheet_fixtures_are_what_the_reference_gives() -> None:
    document, files = sheet.build()
    assert gate._read(sheet.SHEET_DIR / "blocks.json") == json.loads(json.dumps(document))
    for stem, body in files.items():
        assert gate._read(sheet.SHEET_DIR / f"{stem}.json") == body, stem
    assert {p.stem for p in sheet.SHEET_DIR.glob("*.json")} - {"blocks"} == set(files)
    # Every query of the decision jobs has a block, and the comparison is not an empty one.
    blocks = [b for found in document["blocks"].values() for b in found]
    assert all(b is not None for b in blocks)
    assert len(blocks) > 100
    assert any("refusal" in b["source"] for b in blocks)
    slots = [s for b in blocks for s in b["slots"]]
    assert {s["brought_source"] for s in slots} == {"revealed", "predicted", "unknown"}
    for name in ("item", "ability", "nature", "moves"):
        assert {s[name]["source"] for s in slots} == set(sheet_of.SOURCES), name
        assert {len(s[name]["entries"]) for s in slots} >= {0, 1}, name
    assert any(e["id"] is None for s in slots for e in s["item"]["entries"])


def test_the_sheet_case_count_is_the_rust_one() -> None:
    test = (gate.ROOT / "crates/areneon-observe/tests/encoder_sheet.rs").read_text("utf-8")
    found = re.search(r"SHEET_CASES: usize = (\d+);", test)
    assert found is not None
    assert int(found.group(1)) == len(list(sheet.CASES_DIR.glob("*.json")))


def test_every_sheet_case_reads_a_value_or_a_reasoned_refusal() -> None:
    game = GameData.from_table(gate._read(reducer_gate.ENGINE_FILE))
    encoder = Encoder(game, config_with(HARNESS_CONFIG, read_options("encoder", sheet.SHEET)))
    messages = set()
    values = 0
    for path in sorted(sheet.CASES_DIR.glob("*.json")):
        queries = gate.case_queries(gate._read(path))
        for record in subset.query_records(encoder, queries, subset.Mode()):
            if "value" in record:
                values += 1
            else:
                messages.add(record["refusal"]["message"])
    assert values > 10
    assert messages >= {
        "the query has no opponent_sheet, which this encoder needs",
        "the query's opponent_sheet is of another feature set",
        "the opponent_sheet has not one slot per previewed opponent",
        "an opponent_sheet slot is of another species than its entry",
        "the opponent_sheet item field has more entries than k",
        "the opponent_sheet ability field has more entries than k",
        "the opponent_sheet nature field has more entries than k",
        "the opponent_sheet names a item the engine data lacks",
        "the opponent_sheet names a ability the engine data lacks",
        "the opponent_sheet names a move the engine data lacks",
        subset.CRASH,
    }


def test_an_illusion_phantom_has_no_slot_and_a_long_species_is_the_encoders_refusal() -> None:
    game = GameData.from_table(gate._read(reducer_gate.ENGINE_FILE))
    encoder = Encoder(game, config_with(HARNESS_CONFIG, read_options("encoder", sheet.SHEET)))
    illusion = gate.case_queries(
        gate._read(sheet.CASES_DIR / "an-illusion-phantom-has-no-slot.json")
    )
    [record] = subset.query_records(encoder, illusion, subset.Mode())
    # Seven opponent entries (the phantom last), six slots: a value, not a refusal.
    assert "value" in record, record
    assert record["value"]["n_own"] == 6
    assert record["value"]["tensors"]["mon_cat"]["shape"][0] == 6 + 7
    assert len(illusion[0]["opponent_sheet"]["slots"]) == 6
    long_species = gate.case_queries(gate._read(sheet.CASES_DIR / "a-species-of-56-bytes.json"))
    [record] = subset.query_records(encoder, long_species, subset.Mode())
    assert record["refusal"]["message"] == (
        "an opponent_sheet slot is of another species than its entry"
    )


def test_the_constants_equal_the_rust_ones() -> None:
    source = _rust("sheet.rs")

    def words(name: str) -> list[str]:
        block = re.search(rf"pub const {name}: \[&str; \d+\] = \[(.*?)\];", source, re.S)
        assert block is not None, name
        return re.findall(r'"([^"]+)"', block.group(1))

    def number(name: str) -> int:
        found = re.search(rf"pub const {name}: \w+ = ([\d_]+);", source)
        assert found is not None, name
        return int(found.group(1).replace("_", ""))

    assert words("SOURCES") == list(sheet_of.SOURCES)
    assert words("REFUSALS") == list(sheet_of.REFUSALS)
    assert words("FIELDS") == list(sheet_of.FIELDS)
    assert number("K_ITEM") == sheet_of.K_ITEM
    assert number("K_ABILITY") == sheet_of.K_ABILITY
    assert number("K_NATURE") == sheet_of.K_NATURE
    assert number("K_MOVES") == sheet_of.K_MOVES
    assert number("NATURE_BUCKETS") == sheet_of.NATURE_BUCKETS
    assert number("SHEET_CAT") == len(sheet_of.CAT_COLUMNS)
    assert number("SHEET_NUM") == len(sheet_of.NUM_COLUMNS)
    assert number("PPM") == sheet_of.PPM


def test_the_block_shape_guard_is_the_closed_contract_shape() -> None:
    block: dict[str, Any] = {
        "source": {"kind": "belief", "hash": HASH},
        "slots": [
            {
                "species": "altaria",
                "brought_ppm": 1,
                "brought_source": "unknown",
                "item": {"source": "unknown", "entries": [], "other_ppm": 0},
                "ability": {"source": "unknown", "entries": [], "other_ppm": 0},
                "nature": {"source": "unknown", "entries": [], "other_ppm": 0},
                "moves": {"source": "unknown", "entries": [], "slots_known": 0},
            }
        ],
    }
    assert sheet_shape_ok(block)
    assert sheet_shape_ok({**block, "slots": []})
    broken_blocks: tuple[Any, ...] = (
        [],
        {**block, "x": 1},
        {"source": block["source"]},
        {**block, "slots": {}},
        {**block, "slots": block["slots"] * 9},
    )
    for broken in broken_blocks:
        assert not sheet_shape_ok(broken)

    def changed(path: list[Any], value: Any) -> dict[str, Any]:
        copied = copy.deepcopy(block)
        target: Any = copied
        for step in path[:-1]:
            target = target[step]
        target[path[-1]] = value
        return copied

    assert not sheet_shape_ok(changed(["source", "kind"], "x"))
    assert not sheet_shape_ok(changed(["source", "hash"], "AB"))
    assert sheet_shape_ok(changed(["slots", 0, "nature", "entries"], [{"id": "n" * 55, "ppm": 1}]))
    assert not sheet_shape_ok(
        changed(["slots", 0, "nature", "entries"], [{"id": "n" * 56, "ppm": 1}])
    )
    assert not sheet_shape_ok(changed(["source", "refusal"], "x"))
    assert sheet_shape_ok(changed(["source", "refusal"], "team_size"))
    assert not sheet_shape_ok(changed(["source"], {"kind": "belief"}))
    assert not sheet_shape_ok(changed(["slots", 0, "species"], "Altaria"))
    assert not sheet_shape_ok(changed(["slots", 0, "brought_ppm"], True))
    assert not sheet_shape_ok(changed(["slots", 0, "brought_source"], "sheet"))
    assert not sheet_shape_ok(changed(["slots", 0, "nature"], None))
    assert not sheet_shape_ok(changed(["slots", 0, "item", "source"], "x"))
    assert not sheet_shape_ok(changed(["slots", 0, "item", "entries"], "x"))
    assert not sheet_shape_ok(changed(["slots", 0, "item", "entries"], [{"id": None}]))
    assert sheet_shape_ok(changed(["slots", 0, "item", "entries"], [{"id": None, "ppm": 5}]))
    assert not sheet_shape_ok(changed(["slots", 0, "ability", "entries"], [{"id": None, "ppm": 5}]))
    assert not sheet_shape_ok(changed(["slots", 0, "moves", "slots_known"], 5))
    assert not sheet_shape_ok(changed(["slots", 0, "moves", "entries"], [{"id": "a", "ppm": 5}]))
    assert sheet_shape_ok(
        changed(["slots", 0, "moves", "entries"], [{"id": "a", "inclusion_ppm": 5}])
    )
    assert not sheet_shape_ok(changed(["slots", 0, "item", "entries"], [{"id": "a", "ppm": 5}] * 9))
