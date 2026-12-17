"""The active regulation record: one reader per language, one file."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest
from areneon_ml import regulation
from areneon_ml.regulation import (
    ACTIVE_FORMAT,
    ACTIVE_OPEN_FORMAT,
    ACTIVE_REGULATION,
    ActiveRegulationError,
    active_regulation,
    parse_active_regulation,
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
