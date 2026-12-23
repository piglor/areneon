"""The active regulation record: one reader per language, one file."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest
from areneon_ml import regulation
from areneon_ml.model.gamedata import GameData, GameDataError
from areneon_ml.regulation import (
    ACTIVE_FORMAT,
    ACTIVE_OPEN_FORMAT,
    ACTIVE_REGULATION,
    ActiveRegulationError,
    EngineDataVersionError,
    active_regulation,
    engine_data_path,
    engine_data_versions,
    parse_active_regulation,
    parse_engine_data_versions,
)

REPO = Path(__file__).resolve().parents[2]
RECORD = REPO / "config" / "regulation" / "active.json"
TEXT = RECORD.read_text(encoding="utf-8")


def doctored(**changes: object) -> str:
    record = json.loads(TEXT)
    for key, value in changes.items():
        if value is None:
            del record[key]
        else:
            record[key] = value
    return json.dumps(record)


def test_python_reads_the_record() -> None:
    record = json.loads(TEXT)
    assert active_regulation() == {
        "format_id": record["format_id"],
        "open_format_id": record["open_format_id"],
        "regulation": record["regulation"],
    }
    assert (
        record["format_id"],
        record["open_format_id"],
        record["regulation"],
    ) == (ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT, ACTIVE_REGULATION)
    assert regulation.active_regulation(RECORD) == active_regulation()


def test_the_format_records_exist_for_the_active_formats() -> None:
    for name in (ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT):
        format_record = json.loads((REPO / "rules" / "formats" / f"{name}.json").read_text())
        assert format_record["format_id"] == name
        assert format_record["regulation"] == ACTIVE_REGULATION


def test_typescript_reads_the_same_record() -> None:
    script = (
        "import {readActiveRegulation as r} "
        "from './packages/showdown-bridge/src/active-regulation.ts';"
        "console.log(JSON.stringify(r()))"
    )
    out = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout
    assert json.loads(out) == active_regulation()


def test_rust_embeds_the_same_record_and_checks_it() -> None:
    source = (REPO / "crates" / "areneon-loop" / "src" / "active.rs").read_text()
    match = re.search(r'include_str!\("([^"]+)"\)', source)
    assert match is not None
    embedded = (REPO / "crates" / "areneon-loop" / "src" / match.group(1)).resolve()
    assert embedded == RECORD.resolve()


@pytest.mark.parametrize(
    "text",
    [
        "{",
        "[]",
        doctored(schema_version=2),
        doctored(schema_version=True),
        doctored(extra="x"),
        doctored(open_format_id=None),
        doctored(format_id=7),
        doctored(format_id="../x"),
        doctored(regulation=""),
        doctored(format_id="abc\n"),
        doctored(open_format_id="abc\n"),
        doctored(regulation="M-C\n"),
        TEXT.replace('"schema_version": 1', '"schema_version": 1.0'),
        TEXT.replace('"schema_version": 1', '"schema_version": 1e0'),
        doctored(open_format_id=json.loads(TEXT)["format_id"]),
    ],
)
def test_a_doctored_record_is_refused(text: str) -> None:
    assert parse_active_regulation(TEXT)["format_id"] == ACTIVE_FORMAT
    with pytest.raises(ActiveRegulationError):
        parse_active_regulation(text)


@pytest.mark.parametrize(
    "text", ["{", "[]", doctored(schema_version=2), doctored(format_id="../x")]
)
def test_an_error_names_the_record_path(text: str) -> None:
    with pytest.raises(ActiveRegulationError, match=r"config/regulation/active\.json"):
        parse_active_regulation(text)


# ---- which engine-data table a format plays with ----

VERSION_CASES = json.loads(
    (REPO / "fixtures" / "regulation" / "engine-data-version-cases.json").read_text()
)


def test_every_format_of_the_record_has_its_table() -> None:
    assert engine_data_versions()[ACTIVE_FORMAT] == 2
    for name, version in engine_data_versions().items():
        table = json.loads(engine_data_path(name).read_text())
        assert (table["format_id"], table["schema_version"]) == (name, version)
        GameData.from_table(table)
    with pytest.raises(EngineDataVersionError, match="names no engine-data version"):
        engine_data_path("gen9unlisted")


def test_a_table_older_than_its_formats_version_is_refused() -> None:
    old = json.loads((engine_data_path(ACTIVE_FORMAT).parent / "engine-data.json").read_text())
    with pytest.raises(GameDataError, match=r"needs version 2 \(engine-data-2.json\)"):
        GameData.from_table(old)
    # A run of the frozen regulation may use either, so its checkpoints keep their table.
    frozen = engine_data_path("gen9championsvgc2026regmc").parent
    for name in ("engine-data.json", "engine-data-2.json"):
        GameData.from_table(json.loads((frozen / name).read_text()))


@pytest.mark.parametrize("text", VERSION_CASES["accepted"])
def test_a_record_of_versions_is_read(text: str) -> None:
    assert parse_engine_data_versions(text) == json.loads(text)["versions"]


@pytest.mark.parametrize("text", VERSION_CASES["refused"])
def test_a_record_of_versions_of_another_shape_is_refused(text: str) -> None:
    with pytest.raises(EngineDataVersionError):
        parse_engine_data_versions(text)
