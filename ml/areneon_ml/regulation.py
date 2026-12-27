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


class ActiveSampleError(ValueError):
    """A contract sample cannot be re-read for the active regulation."""


# The sample fields holding a hash of something bound to the sample's format (same list in TS).
FORMAT_BOUND_KEYS = (
    "admission_hash",
    "backend_commit",
    "dataset_hash",
    "feature_set_hash",
    "search_config_hash",
    "training_set_hash",
)


def _find_bound(value: Any, path: str) -> str | None:
    if isinstance(value, list):
        for index, item in enumerate(value):
            found = _find_bound(item, f"{path}[{index}]")
            if found is not None:
                return found
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in FORMAT_BOUND_KEYS:
                return f"{path}/{key}"
            found = _find_bound(item, f"{path}/{key}")
            if found is not None:
                return found
    return None


def active_format_sample(sample: Any) -> Any:
    """A deep copy of a contract sample for the active format (the twin of ``activeFormatSample``).

    The samples under ``fixtures/contracts/`` are frozen at the sample engine and its format, so a
    test that runs one against the live engine must not play the frozen format. A sample holding
    a hash bound to its own format has no active-format equivalent: it is refused by name and
    never passed through. Tests of the samples themselves read them as they are.
    """
    if not isinstance(sample, dict) or not isinstance(sample.get("format_id"), str):
        raise ActiveSampleError("the sample has no format_id to rebind")
    bound = _find_bound(sample, "")
    if bound is not None:
        raise ActiveSampleError(
            f"the sample holds {bound}, a hash bound to its own format: "
            f"there is no {ACTIVE_FORMAT} equivalent"
        )
    return {**json.loads(json.dumps(sample)), "format_id": ACTIVE_FORMAT}


#: Which version of the engine-data table each format plays, trains and evaluates with.
ENGINE_DATA_RECORD = REPO / "config" / "regulation" / "engine-data.json"
ENGINE_DATA_FILES = {1: "engine-data.json", 2: "engine-data-2.json"}


class EngineDataVersionError(ValueError):
    """The engine-data versions cannot be read, or a table is older than its format's."""


def parse_engine_data_versions(text: str) -> dict[str, int]:
    """The version of each format, from the record's text (TypeScript and Rust read the same)."""
    try:
        value: Any = json.loads(text)
    except json.JSONDecodeError as exc:
        raise EngineDataVersionError("the engine-data versions are not JSON") from exc
    fields = isinstance(value, dict) and set(value) == {"schema_version", "versions"}
    if not fields or type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise EngineDataVersionError("the engine-data versions are not the record's shape")
    versions = value["versions"]
    if not isinstance(versions, dict) or not all(
        _FORMAT_ID.fullmatch(name) and type(version) is int and version in ENGINE_DATA_FILES
        for name, version in versions.items()
    ):
        raise EngineDataVersionError("the engine-data versions name a format or a version wrongly")
    return dict(versions)


def engine_data_versions() -> dict[str, int]:
    return parse_engine_data_versions(ENGINE_DATA_RECORD.read_text(encoding="utf-8"))


def engine_data_file(format_id: str) -> str:
    """The name of a format's engine-data table: the one place that decides it."""
    version = engine_data_versions().get(format_id)
    if version is None:
        raise EngineDataVersionError("the record names no engine-data version for this format")
    return ENGINE_DATA_FILES[version]


def engine_data_path(format_id: str, repo: Path = REPO) -> Path:
    return repo / "fixtures" / "showdown" / format_id / engine_data_file(format_id)


def check_engine_data_version(format_id: object, version: object) -> None:
    """Refuse a table older than its format's version: it would lose what the newer one adds
    without a word. A newer table than the record's is accepted (a Reg M-C run may use either),
    and so is a format the record does not name (a test's)."""
    wanted = engine_data_versions().get(format_id) if isinstance(format_id, str) else None
    if wanted is not None and type(version) is int and version < wanted:
        raise EngineDataVersionError(
            f"the engine-data table is version {version}, and {format_id} needs version {wanted} "
            f"({ENGINE_DATA_FILES[wanted]})"
        )
