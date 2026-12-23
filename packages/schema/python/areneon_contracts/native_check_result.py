"""Reader for the result of the check of a run's native engine with the run's own model (ADR-031
erratum E31.2, Check 2; ``NativeCheckResult``).

The campaign writes the file, the training loop reads it. This module holds the shape and the
rules a schema cannot say. Whether a result is a pass is asked of the reviewed rule record, not of
the file. The TS reader of ``@areneon/differential`` refuses the same files.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Iterable
from typing import Any

from areneon_contracts.contracts import ContractError, jcs, validate

#: The most differences a result lists; ``differing_battles`` counts them all.
MAX_LISTED_DIFFERENCES = 1_000


class NativeCheckResultError(ValueError):
    """A result the reader refuses: it then counts as no result."""


def _rule(holds: bool, message: str) -> None:
    if not holds:
        raise NativeCheckResultError(f"native-check-result: {message}")


def _ascending(values: Iterable[Any]) -> bool:
    return all(a < b for a, b in itertools.pairwise(values))


def read_native_check_result(value: object) -> dict[str, Any]:
    try:
        validate("native-check-result", value)
    except ContractError as exc:
        raise NativeCheckResultError(str(exc)) from exc
    assert isinstance(value, dict)  # validate() accepted an object
    corpus, blocks = value["corpus"], value["sheet_blocks"]
    first, declared, last = (
        corpus[key] for key in ("first_index", "declared_last_index", "last_index")
    )
    battles = value["closed"]["battles"] + value["open"]["battles"]
    steps = value["closed"]["steps"] + value["open"]["steps"]
    _rule(
        first <= declared <= last,
        "first_index, declared_last_index and last_index must not descend",
    )
    _rule(
        battles + len(value["unplayable"]) == last - first + 1,
        "the compared and the unplayable battles must fill the index range",
    )
    _rule(
        corpus["extra_steps"] <= steps and (corpus["extra_steps"] == 0 or last > declared),
        "extra_steps are compared steps above declared_last_index",
    )
    for part in (value["closed"], value["open"]):
        _rule(
            part["steps"] >= part["battles"],
            "a compared battle has at least one compared step",
        )
    _rule(
        value["open"]["steps"] == 0
        if value["open"]["battles"] == 0
        else "open_format_id" in corpus,
        "open battles name open_format_id, and no battle has no step",
    )
    _rule(
        blocks["refused"] <= blocks["read"]
        and (blocks["read"] == 0 or "sheet_hash" in value["checkpoint"]),
        "only a model with a sheet_hash reads sheet blocks, and it refuses no more than it read",
    )
    _rule(
        _ascending(entry["id"] for entry in value["classes"])
        and all(entry["steps"] <= steps for entry in value["classes"]),
        "classes must be sorted and unique, none with more steps than were compared",
    )
    _check_lists(value, battles)
    return value


def _check_lists(value: dict[str, Any], battles: int) -> None:
    without = [entry["index"] for entry in value["unplayable"]]
    differing = [entry["index"] for entry in value["differences"]]
    _rule(
        _ascending(without) and _ascending(differing),
        "unplayable and differences must be sorted by index, one entry each",
    )
    first, last = value["corpus"]["first_index"], value["corpus"]["last_index"]
    _rule(
        all(first <= index <= last for index in [*without, *differing]),
        "every index must be in the index range",
    )
    _rule(set(without).isdisjoint(differing), "an unplayable battle has no difference")
    count = value["differing_battles"]
    _rule(
        count <= battles and len(differing) == min(count, MAX_LISTED_DIFFERENCES),
        "differences must list the differing battles, at most 1000 of them",
    )
    entities = value["differing_entities"]
    _rule(
        _ascending(entity["id"] for entity in entities) and (entities == []) == (count == 0),
        "differing_entities must be sorted and unique, and empty exactly when no battle differs",
    )
    position = {index: at for at, index in enumerate(differing)}
    cut = count > len(differing)
    out = set(without)

    def differs_from(index: int) -> int:
        """How many differing battles lie at or above this one; 0 when it is none itself. One
        above the listed ones can differ only when the list was cut."""
        if index in position:
            return int(count) - position[index]
        above = cut and differing[-1] < index <= last and index not in out
        return int(count) - len(differing) if above else 0

    named = {entity["first_index"] for entity in entities}
    _rule(
        all(entity["battles"] <= differs_from(entity["first_index"]) for entity in entities),
        "a differing entity names differing battles of the result, no more than there are",
    )
    _rule(
        entities == [] or differing[0] in named,
        "the first differing battle has a differing entity",
    )


def native_check_result_text(result: dict[str, Any]) -> str:
    return jcs(result).decode("utf-8") + "\n"


def read_native_check_result_text(text: str) -> dict[str, Any]:
    """Read the file's text: one canonical line with its newline."""
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise NativeCheckResultError("native-check-result: the file is not JSON") from exc
    result = read_native_check_result(value)
    if native_check_result_text(result) != text:
        raise NativeCheckResultError(
            "native-check-result: the file is not canonical (RFC 8785, one newline)"
        )
    return result
