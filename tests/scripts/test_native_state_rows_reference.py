"""The Python reference of the rows of the state on the field: which files it reads, what a query
of each set carries, and that a digest hangs on the rows."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from scripts import native_encoder_sheet as sheet
from scripts import native_reducer_gate as reducer_gate
from scripts import native_state_rows_reference as state

HASH = "a" * 64


def _file(team_sheets: str = "closed", hashes: str = HASH) -> dict[str, Any]:
    """A reference file of one committed battle: its first move request, one damage row."""
    path = sorted((reducer_gate.FORMAT_DIR / "random").glob("*.json"))[0]
    battle = json.loads(path.read_text(encoding="utf-8"))
    lines = battle["channels"]["p1"]["lines"]
    index = next(
        i for i, line in enumerate(lines) if line.startswith("|request|{") and '"active":[' in line
    )
    request = json.loads(lines[index].removeprefix("|request|"))
    move = next(
        i
        for i, one in enumerate(request["active"][0]["moves"], 1)
        if one.get("target") in ("normal", "any", "adjacentFoe")
    )
    row: dict[str, Any] = {"slot": 0, "move": move, "target": 1, "mega": False}
    row |= {"kind": "computed", "min_ppm": 10, "mean_ppm": 20, "max_ppm": 30, "ohko_rolls": 0}
    value = {
        name: {"feature_set": name, "feature_set_hash": hashes, "rows": [row]}
        for name in (state.STATE, state.SHEET)
    }
    return {
        "file": path.relative_to(state.ROOT).as_posix(),
        "seat": "p1",
        "team_sheets": team_sheets,
        "hashes": {state.STATE: hashes, state.SHEET: hashes},
        "requests": [{"index": index, "candidates": [f"move {move} 1, pass"]}],
        "records": [
            {"index": index, "value": value},
            {"index": index + 1, "refusal": {"class": "E", "message": "m", "line": None}},
        ],
    }


def _write(directory: Path, files: dict[str, dict[str, Any]]) -> Path:
    directory.mkdir()
    for name, file in files.items():
        (directory / name).write_text(json.dumps(file), encoding="utf-8")
    return directory


def test_every_open_game_and_every_fourth_closed_one_is_read(tmp_path: Path) -> None:
    files = {f"c{i}.json": {"team_sheets": "closed"} for i in range(6)}
    files |= {f"o{i}.json": {"team_sheets": "open"} for i in range(3)}
    read = [name for name, _ in state.chosen(_write(tmp_path / "rows", files))]
    assert read == ["c0.json", "c4.json", "o0.json", "o1.json", "o2.json"]


def test_an_added_game_is_read_and_moves_no_other_choice(tmp_path: Path) -> None:
    files = {f"{name}.json": {"team_sheets": "closed"} for name in ("b", "c", "j", "k", "m", "z")}
    added = [f"{game}__battle.json.p1.json" for game in ("asleep-in-terrain", "held-berry")]
    files |= {name: {"team_sheets": "closed"} for name in added}
    read = [name for name, _ in state.chosen(_write(tmp_path / "rows", files))]
    assert read == ["b.json", "m.json", *added]


def test_the_sheet_set_goes_with_the_opponent_sheet_option() -> None:
    assert set(state.options_of(state.STATE, HASH)) == {"candidate_features"}
    assert state.options_of(state.SHEET, HASH)["opponent_sheet"] == sheet.SHEET["opponent_sheet"]


def test_a_digest_hangs_on_the_rows_and_only_the_sheet_set_has_a_block(tmp_path: Path) -> None:
    file = _file()
    other = copy.deepcopy(file)
    for one in other["records"][0]["value"].values():
        one["rows"][0]["max_ppm"] = 999_999
    found = []
    for name, body in (("one", file), ("other", other)):
        rows, out = _write(tmp_path / name, {"a.json": body}), tmp_path / f"{name}.json"
        assert state.main(["--rows", str(rows), "--out", str(out)]) == 0
        found.append(json.loads(out.read_text(encoding="utf-8")))
    assert found[0]["data_class"] == "synthetic"
    for name in (state.STATE, state.SHEET):
        (index, digest, block), (_, changed, same) = (
            one["sets"][name]["jobs"]["a.json"][0] for one in found
        )
        assert len(found[0]["sets"][name]["jobs"]["a.json"]) == 1
        assert index == file["records"][0]["index"]
        assert digest is not None
        assert changed is not None
        assert digest != changed
        assert block == same
        assert (block is not None) == (name == state.SHEET)


def test_files_of_two_builders_are_refused(tmp_path: Path) -> None:
    rows = _write(tmp_path / "rows", {"a.json": _file("open"), "b.json": _file("open", "b" * 64)})
    with pytest.raises(ValueError, match="2 feature set hashes"):
        state.reference(rows)
