"""The active regulation: the one reviewed record that names the live format.

``config/regulation/active.json`` holds the format id, its open-sheet variant and the
regulation label. TypeScript (``@areneon/showdown-bridge``) and the Rust loop crate
read the same file, so a regulation switch changes one record and no source file. A record
that is not exactly this shape raises :class:`ActiveRegulationError`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, TypedDict

REPO = Path(__file__).resolve().parents[2]
ACTIVE_REGULATION_FILE = REPO / "config" / "regulation" / "active.json"
SCHEMA_VERSION = 1
_RECORD_PATH = "config/regulation/active.json"
_FORMAT_ID = re.compile(r"[a-z0-9]{1,64}")
_REGULATION = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,15}")
_KEYS = ("format_id", "open_format_id", "regulation", "schema_version")


class ActiveRegulationError(ValueError):
    """The active regulation record is missing or is not the expected shape."""


class ActiveRegulation(TypedDict):
    format_id: str
    open_format_id: str
    regulation: str


def parse_active_regulation(text: str) -> ActiveRegulation:
    """Parse and check the record text; any other shape raises, naming the record's repo path."""
    try:
        return _parse(text)
    except ActiveRegulationError as exc:
        raise ActiveRegulationError(f"{_RECORD_PATH}: {exc}") from None


def _parse(text: str) -> ActiveRegulation:
    try:
        value: Any = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ActiveRegulationError("the active regulation record is not JSON") from exc
    if not isinstance(value, dict):
        raise ActiveRegulationError("the active regulation record is not an object")
    if tuple(sorted(value)) != _KEYS:
        raise ActiveRegulationError("the active regulation record does not have exactly its fields")
    version = value["schema_version"]
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ActiveRegulationError("the active regulation record has an unknown schema_version")
    for field, pattern in (
        ("format_id", _FORMAT_ID),
        ("open_format_id", _FORMAT_ID),
        ("regulation", _REGULATION),
    ):
        item = value[field]
        if not isinstance(item, str) or not pattern.fullmatch(item):
            raise ActiveRegulationError(f"the active regulation record has a malformed {field}")
    if value["format_id"] == value["open_format_id"]:
        raise ActiveRegulationError("the active regulation record names one format for both sheets")
    return {
        "format_id": value["format_id"],
        "open_format_id": value["open_format_id"],
        "regulation": value["regulation"],
    }


def active_regulation(path: Path = ACTIVE_REGULATION_FILE) -> ActiveRegulation:
    """Read the active regulation record."""
    return parse_active_regulation(path.read_text(encoding="utf-8"))


_ACTIVE = active_regulation()
ACTIVE_FORMAT = _ACTIVE["format_id"]
ACTIVE_OPEN_FORMAT = _ACTIVE["open_format_id"]
ACTIVE_REGULATION = _ACTIVE["regulation"]
