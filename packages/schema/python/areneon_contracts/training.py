"""Check a TrainingExample stream against its TrainingSet (ADR-009 §4).

The TS training loader writes the stream and its manifest. Python training
reads only that stream: ``read_stream`` validates the manifest, refuses a
stream whose digest or line count differs from it, then validates and parses
every line as a ``training-example``. What the contract profile cannot say
(it has no if/then) is checked here: a ``learner_ready`` set names its
``behaviour_policy_id`` and every one of its examples carries ``candidates``
and ``outcome`` (ADR-010 section 5), and an example's ``choice`` is among its
candidates. When examples carry ``candidate_features`` (ADR-022 §3) their rows are sorted and
unique and the whole stream carries one feature set, or none. A label stream (ADR-026 erratum E2)
has ``search_target`` on every line and ``search_labels`` in its manifest; a PPO stream has neither.
A stream with no matching manifest is
not readable at all: there is no function that reads one alone.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import BaseModel

from areneon_contracts.contracts import ContractError, _model, parse, schema, sha256_hex, validate
from areneon_contracts.opponent_sheet import engine_sheet_hash, sheet_problem
from areneon_contracts.surely_valid import Check, quick_check


class TrainingStreamError(ValueError):
    """A stream does not match its TrainingSet manifest."""


def _strictly_ascending(hashes: Sequence[Any]) -> bool:
    return all(a < b for a, b in itertools.pairwise(hashes))


def _check_candidates(number: int, raw: dict[str, Any], ready: bool) -> None:
    """The cross-field rules of one example that the profile cannot say."""
    if ready:
        for field in ("candidates", "outcome"):
            if field not in raw:
                raise TrainingStreamError(
                    f"line {number}: the set is learner_ready, its example has no {field}"
                )
    candidates = raw.get("candidates")
    if candidates is not None and raw["choice"] not in [c["choice"] for c in candidates]:
        raise TrainingStreamError(f"line {number}: its choice is not among its candidates")


#: The arrays of the `probe-damage/2` feature set and the sort key of each array's rows.
_FEATURE_SET_WITH_ARRAYS = "probe-damage/2"
#: ``probe-damage/3`` also carries ``belief_threats`` (a move the belief says a foe may hold).
_FEATURE_SET_WITH_BELIEF = "probe-damage/3"
#: ``probe-outcome/1`` carries the four arrays and ``outcomes`` (ADR-022 erratum E-22.5.3); the
#: reason ``history_unknown`` of an unsupported row is that set's alone.
_FEATURE_SET_WITH_OUTCOMES = "probe-outcome/1"
_HISTORY_UNKNOWN = "history_unknown"
_MAX_BRANCHES = 5
_MILLION = 1_000_000
_ARRAY_KEYS: dict[str, Callable[[dict[str, Any]], tuple[Any, ...]]] = {
    "threats": lambda r: (r["own"], int(r["mega"]), r["foe"], r["move"]),
    "speeds": lambda r: (r["own"], int(r["mega"]), r["foe"]),
    "own_priorities": lambda r: (r["slot"], r["move"], int(r["mega"])),
    "foe_priorities": lambda r: (r["foe"], r["move"]),
    "belief_threats": lambda r: (r["own"], int(r["mega"]), r["foe"], r["move"]),
    "outcomes": lambda r: (
        r["slot"],
        r["move"],
        r["target"],
        int(r["mega"]),
        int(r["action"] != "switch"),
        r["foe_move"] or "",
    ),
}
_BASE = ("threats", "speeds", "own_priorities", "foe_priorities")  # the arrays of ``/2``


def _wanted_arrays(feature_set: Any) -> list[str]:
    """The arrays a feature set carries (none for any set but the three that do)."""
    extra = {
        _FEATURE_SET_WITH_ARRAYS: (),
        _FEATURE_SET_WITH_BELIEF: ("belief_threats",),
        _FEATURE_SET_WITH_OUTCOMES: ("outcomes",),
    }.get(feature_set)
    return [] if extra is None else [*_BASE, *extra]


def _row_problem(r: dict[str, Any]) -> str | None:
    """The rule of one outcome row alone: branch shape, precondition against its ppm, success."""
    if r["action"] == "switch":
        if r["foe_move"] is not None or r["assumed"]:
            return "a switch branch has no foe move and is not assumed"
    elif r["foe_move"] is None:
        return "a move branch names its foe move"
    if r["kind"] != "computed":
        return None
    pre = r["precondition_ppm"]
    if r["precondition"] == "passes":
        fits = pre == _MILLION
    elif r["precondition"] == "fails":
        fits = pre == 0
    else:
        fits = 0 < pre < _MILLION
    if not fits:
        return "the precondition does not fit its ppm"
    if r["success_ppm"] != pre * r["hit_ppm"] // _MILLION:
        return "success_ppm must be floor(precondition_ppm x hit_ppm / 10^6)"
    return None


def _branches_problem(group: list[dict[str, Any]]) -> str | None:
    """The branches of one own move part: its switch branch, then one to four move branches."""
    moves = group[1:]
    if group[0]["action"] != "switch":
        return "each own move part starts with its switch branch"
    if not 1 <= len(moves) <= _MAX_BRANCHES - 1 or any(r["action"] != "move" for r in moves):
        return "each own move part has a switch branch and one to four move branches"
    if any(r["assumed"] for r in moves) and (len(moves) != 1 or not moves[0]["assumed"]):
        return "an assumed branch is the only move branch of its part"
    return None


def _outcomes_problem(rows: list[dict[str, Any]]) -> str | None:
    """The ``outcomes`` rules that need no request (``outcomesProblem`` in feature-rows.ts)."""
    for r in rows:
        problem = _row_problem(r)
        if problem is not None:
            return problem
    parts = itertools.groupby(rows, key=lambda r: (r["slot"], r["move"], r["target"], r["mega"]))
    for _, group in parts:
        problem = _branches_problem(list(group))
        if problem is not None:
            return problem
    return None


def _check_features(number: int, raw: dict[str, Any]) -> None:
    """The reader rules of ``candidate_features`` the profile cannot say.

    Rows sorted and unique; under ``probe-damage/2`` the four arrays present, under any other set
    absent, and each sorted and unique by its key (ADR-022 erratum E-22.3.2). What needs the request
    (positions, Mega flags, coverage of the candidates) is the worker's, as for the rows.
    """
    features = raw.get("candidate_features")
    if features is None:
        return
    keys = [(r["slot"], r["move"], r["target"], int(r["mega"])) for r in features["rows"]]
    if not _strictly_ascending(keys):
        raise TrainingStreamError(
            f"line {number}: the candidate_features rows must be sorted and unique"
            " by (slot, move, target, mega)"
        )
    present = [name for name in _ARRAY_KEYS if name in features]
    if sorted(present) != sorted(_wanted_arrays(features["feature_set"])):
        raise TrainingStreamError(
            f"line {number}: the candidate_features arrays are present exactly under"
            f" {_FEATURE_SET_WITH_ARRAYS} (and with belief_threats under"
            f" {_FEATURE_SET_WITH_BELIEF}, and with outcomes under"
            f" {_FEATURE_SET_WITH_OUTCOMES})"
        )
    for name in present:
        if not _strictly_ascending([_ARRAY_KEYS[name](r) for r in features[name]]):
            raise TrainingStreamError(
                f"line {number}: the candidate_features {name} must be sorted and unique"
                " by their key"
            )
    if "belief_threats_refused" in features and (
        features["feature_set"] != _FEATURE_SET_WITH_BELIEF or features.get("belief_threats")
    ):
        raise TrainingStreamError(
            f"line {number}: a candidate_features belief_threats_refused is a probe-damage/3"
            " field and means the belief_threats are empty"
        )
    revealed = {(r["foe"], r["move"]) for r in features.get("threats", [])}
    if any((r["foe"], r["move"]) in revealed for r in features.get("belief_threats", [])):
        raise TrainingStreamError(
            f"line {number}: a candidate_features belief_threats row repeats a move already in"
            " threats for that foe"
        )
    if features["feature_set"] != _FEATURE_SET_WITH_OUTCOMES and any(
        r.get("reason") == _HISTORY_UNKNOWN
        for rows in (features["rows"], *(features.get(name, []) for name in _BASE))
        for r in rows
    ):
        raise TrainingStreamError(
            f"line {number}: a candidate_features reason {_HISTORY_UNKNOWN} is a"
            f" {_FEATURE_SET_WITH_OUTCOMES} value"
        )
    problem = _outcomes_problem(features.get("outcomes", []))
    if problem is not None:
        raise TrainingStreamError(f"line {number}: the candidate_features outcomes: {problem}")


# The feature set of an example (or none) is recorded in `StreamChecker.classes` under this
# prefix, so the pieces of a stream checked apart (learner/parallel.py) bring it together with
# the data classes.
_FEATURES = "features:"
#: Likewise for the opponent sheet block's source: its kind and hash (ADR-027, ADR-025 erratum E4).
_SHEET = "sheet:"


def _check_sheet(number: int, raw: dict[str, Any]) -> None:
    """The reader rules of ``opponent_sheet`` the profile cannot say (``sheet_problem``)."""
    block = raw.get("opponent_sheet")
    if block is None:
        return
    problem = sheet_problem(block)
    if problem is not None:
        raise TrainingStreamError(f"line {number}: opponent_sheet: {problem}")


def _one_sheet_source(found: set[str]) -> bool:
    """Whether the sheet classes of a stream name one source: one class, or the two of a run that
    plays both sheet regimes, a belief's (closed games) and the ``engine-sheet`` source derived
    from that same belief (open games)."""
    beliefs = [
        c.removeprefix(f"{_SHEET}belief:") for c in found if c.startswith(f"{_SHEET}belief:")
    ]
    pairs = [
        {f"{_SHEET}belief:{b}", f"{_SHEET}engine-sheet:{engine_sheet_hash(b)}"} for b in beliefs
    ]
    return len(found) <= 1 or found in pairs


#: Recorded in ``StreamChecker.classes`` as ``labels:`` plus ``y`` or nothing, so the pieces of a
#: stream checked apart bring "every line has a search_target, or none does" together (ADR-026 E2).
_LABELS = "labels:"
#: The most searched candidates a label covers (``k_max``).
SEARCH_K_MAX = 16


def _check_search_target(number: int, raw: dict[str, Any]) -> None:
    """The reader rules of ``search_target`` the profile cannot say (TS ``searchTargetProblem``)."""
    target = raw.get("search_target")
    if target is None:
        return
    candidates = raw.get("candidates")
    if candidates is None:
        raise TrainingStreamError(f"line {number}: a search_target needs the example's candidates")
    if len(target["prior_ppm"]) != len(candidates):
        raise TrainingStreamError(
            f"line {number}: the search_target prior_ppm must have one entry per candidate"
        )
    entries = target["entries"]
    if len(entries) > SEARCH_K_MAX:
        raise TrainingStreamError(
            f"line {number}: the search_target holds more than {SEARCH_K_MAX} entries"
        )
    if not _strictly_ascending([e["candidate"] for e in entries]):
        raise TrainingStreamError(
            f"line {number}: the search_target entries must be ascending by candidate index"
            " and unique"
        )
    for entry in entries:
        if entry["candidate"] >= len(candidates):
            raise TrainingStreamError(
                f"line {number}: a search_target entry names a candidate the example does not have"
            )
        if candidates[entry["candidate"]]["pending"]:
            raise TrainingStreamError(
                f"line {number}: a search_target entry names a pending candidate"
            )
    if sum(target["prior_ppm"][e["candidate"]] for e in entries) < 1:
        raise TrainingStreamError(
            f"line {number}: the search_target prior_ppm of the searched entries must sum to"
            " at least 1"
        )


def _check_manifest(manifest: object, private_pool: bool = False) -> bool:
    """The manifest's own rules; True when the set is learner_ready.

    ``private_pool`` says whether the run config being read for has a private pool (ADR-015
    erratum E1 item 6; the config field comes with the private run driver, so the caller states
    it): a public run refuses a private set and a private-pool run refuses a synthetic one.
    The words are fixed and name no value of the set. Only the pool kind is checked: the
    manifest has no run key, so this side cannot yet tell a set of another run (the private
    run driver adds that).
    """
    parse("training-set", manifest)
    if not isinstance(manifest, dict):  # parse() has validated an object; this narrows it
        raise TrainingStreamError("training-set: not an object")
    if private_pool and manifest["data_class"] != "private":
        raise TrainingStreamError(
            "a run config with a private pool reads private TrainingSets only"
        )
    if not private_pool and manifest["data_class"] == "private":
        raise TrainingStreamError(
            "a run config without a private pool refuses a private TrainingSet"
        )
    for field in ("episode_hashes", "evaluation_manifest_hashes"):
        if not _strictly_ascending(manifest[field]):
            raise TrainingStreamError(f"training-set: {field} must be sorted and unique")
    labels = manifest.get("search_labels")
    if labels is not None:
        if labels["labelled"] != manifest["examples"]:
            raise TrainingStreamError("training-set: search_labels.labelled must equal examples")
        if not _strictly_ascending([r["reason"] for r in labels["refused"]]):
            raise TrainingStreamError(
                "training-set: search_labels.refused must be sorted by reason and unique"
            )
    ready = manifest.get("learner_ready") is True
    if ready and "behaviour_policy_id" not in manifest:
        raise TrainingStreamError("a learner_ready TrainingSet must name its behaviour_policy_id")
    if "routed_behaviour_policy_id" in manifest:
        if not ready or "behaviour_policy_id" not in manifest:
            raise TrainingStreamError(
                "training-set: routed_behaviour_policy_id needs learner_ready and"
                " behaviour_policy_id"
            )
        if manifest["routed_behaviour_policy_id"] == manifest["behaviour_policy_id"]:
            raise TrainingStreamError(
                "training-set: routed_behaviour_policy_id must differ from behaviour_policy_id"
            )
    return ready


#: What the only array in an example that grows from one example to the next must be for the
#: prefix shortcut below to be sound: strings, at least one, and nothing else said about the array.
_LOG_SHAPE = {"type": "array", "items": {"type": "string"}, "minItems": 1}


def _log_shortcut_sound() -> bool:
    """True when the schema says nothing about an observation's ``log`` but ``_LOG_SHAPE``."""
    definitions = schema("training-example").get("$defs", {})
    for name in ("PreviewObservation", "BattleObservation"):
        log = definitions.get(name, {}).get("properties", {}).get("log")
        if not isinstance(log, dict):
            return False
        if {k: v for k, v in log.items() if k != "description"} != _LOG_SHAPE:
            return False
    return True


#: The two observation shapes of the contract and the properties of one that an Episode repeats
#: unchanged on every example: the version manifest and the player's team (about two thirds of a
#: line's validation time, #1193).
_OBSERVATIONS = ("PreviewObservation", "BattleObservation")
_STATIC = {"manifest": "VersionManifest", "team": "PrivateTeamSpec"}
_TOP_KEYS = {
    "$schema",
    "$id",
    "title",
    "description",
    "type",
    "additionalProperties",
    "required",
    "properties",
    "$defs",
}
_OBSERVATION_KEYS = {"description", "type", "additionalProperties", "required", "properties"}
#: The most distinct values of one static property remembered as valid.
_STATIC_MEMORY = 1024
#: The most distinct candidate pairs remembered as valid, and the keys of a candidate.
_PAIR_MEMORY = 1 << 16
_CANDIDATE_KEYS = {"choice", "pending"}
#: The most distinct candidate-feature rows remembered as valid.
_ROW_MEMORY = 1 << 16
#: The keys a ``candidate_features`` definition and an array's ``items`` may have for the row
#: shortcut (a description aside).
_FEATURES_KEYS = {"type", "additionalProperties", "required", "properties"}
_ROWS_ITEMS_KEYS = {"type", "oneOf", "discriminator"}


def _ref_only(entry: object, target: str) -> bool:
    """True when ``entry`` is a ``$ref`` to the definition ``target`` and a description at most."""
    return isinstance(entry, dict) and {k: v for k, v in entry.items() if k != "description"} == {
        "$ref": f"#/$defs/{target}"
    }


def _observation_sound(found: object) -> bool:
    """True when a definition is a closed object that requires the static properties by ``$ref``."""
    if not isinstance(found, dict) or not set(found) <= _OBSERVATION_KEYS:
        return False
    if found.get("additionalProperties") is not False:
        return False
    properties = found.get("properties", {})
    required = found.get("required", [])
    return all(
        key in required and _ref_only(properties.get(key), target)
        for key, target in _STATIC.items()
    )


def _candidates_sound(whole: dict[str, Any]) -> bool:
    """True when ``candidates`` is an optional array of ``Candidate`` and nothing else."""
    properties, required = whole.get("properties", {}), whole.get("required", [])
    if not isinstance(properties, dict) or not isinstance(required, list):
        return False
    entry = properties.get("candidates")
    if not isinstance(entry, dict) or "candidates" in required:
        return False
    if not set(entry) <= {"description", "type", "minItems", "maxItems", "items"}:
        return False
    return entry.get("type") == "array" and _ref_only(entry.get("items"), "Candidate")


def _static_sound(whole: dict[str, Any]) -> bool:
    """True when the schema is exactly what the static shortcut needs (see ``_static_shortcut``)."""
    if not set(whole) <= _TOP_KEYS or not _candidates_sound(whole):
        return False
    observation = whole.get("properties", {}).get("observation")
    wanted = {
        "type": "object",
        "oneOf": [{"$ref": f"#/$defs/{name}"} for name in _OBSERVATIONS],
        "discriminator": {"propertyName": "kind"},
    }
    if not isinstance(observation, dict):
        return False
    if {k: v for k, v in observation.items() if k != "description"} != wanted:
        return False
    return all(_observation_sound(whole.get("$defs", {}).get(name)) for name in _OBSERVATIONS)


def _branch_kind(definitions: dict[str, Any], entry: object) -> tuple[str, str] | None:
    """The (``kind`` constant, definition name) of one ``$ref`` branch, or None if unsound."""
    ref = entry.get("$ref") if isinstance(entry, dict) and len(entry) == 1 else None
    prefix = "#/$defs/"
    if not isinstance(ref, str) or not ref.startswith(prefix):
        return None
    name = ref[len(prefix) :]
    found = definitions.get(name)
    if not isinstance(found, dict) or found.get("type") != "object":
        return None
    properties, required = found.get("properties", {}), found.get("required", [])
    if not isinstance(properties, dict) or not isinstance(required, list):
        return None
    kind = properties.get("kind")
    const = kind.get("const") if isinstance(kind, dict) else None
    if "kind" not in required or type(const) is not str:
        return None
    return const, name


def _feature_branches(definitions: dict[str, Any], items: object) -> dict[str, str] | None:
    """The ``kind`` of each branch of a row array's ``items`` mapped to its definition's name.

    None unless ``items`` is an object-typed ``oneOf`` of ``$ref``s and nothing else, each to a
    definition that requires a ``kind`` of its own constant, so that a row can match no branch
    but the one its ``kind`` names.
    """
    if not isinstance(items, dict) or not set(items) <= _ROWS_ITEMS_KEYS | {"description"}:
        return None
    if items.get("type") != "object" or not isinstance(items.get("oneOf"), list):
        return None
    branches: dict[str, str] = {}
    for entry in items["oneOf"]:
        found = _branch_kind(definitions, entry)
        if found is None or found[0] in branches:
            return None
        branches[found[0]] = found[1]
    return branches or None


@dataclass(frozen=True)
class _Features:
    """What the row shortcut for ``candidate_features`` needs (see ``_features_plan``)."""

    #: ``CandidateFeatures`` without its row arrays' items.
    shell: Any
    #: Per row array, a validator for each branch by its ``kind``.
    branches: dict[str, dict[str, Any]]


def _features_definition(
    whole: dict[str, Any], definitions: dict[str, Any]
) -> dict[str, Any] | None:
    """``CandidateFeatures`` if the example holds it as an optional, plain ``$ref`` to a closed
    object with dict-shaped properties, else None."""
    entry = whole.get("properties", {}).get("candidate_features")
    required = whole.get("required", [])
    if not _ref_only(entry, "CandidateFeatures") or not isinstance(required, list):
        return None
    found = definitions.get("CandidateFeatures")
    if "candidate_features" in required or not isinstance(found, dict):
        return None
    if not set(found) <= _FEATURES_KEYS | {"description"}:
        return None
    if found.get("additionalProperties") is not False or found.get("type") != "object":
        return None
    return found if isinstance(found.get("properties", {}), dict) else None


def _features_plan(
    whole: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, str]]] | None:
    """The shell of ``CandidateFeatures`` and each row array's branches, or None if unsound.

    Sound when the example's ``candidate_features`` is an optional, plain ``$ref`` to a closed
    object whose every array property has rows of the kind-tagged ``oneOf`` shape
    ``_feature_branches`` checks.
    """
    definitions = whole.get("$defs", {})
    found = _features_definition(whole, definitions)
    if found is None:
        return None
    shell = copy.deepcopy(found)
    arrays: dict[str, dict[str, str]] = {}
    for name, rule in shell.get("properties", {}).items():
        if not isinstance(rule, dict):  # a boolean rule: leave the whole block to the full check
            return None
        if "items" not in rule:
            if rule.get("type") == "array":
                return None
            continue
        branches = _feature_branches(definitions, rule["items"])
        if branches is None:
            return None
        arrays[name] = branches
        del rule["items"]
    return (shell, arrays) if arrays else None


@dataclass(frozen=True)
class _Shortcut:
    """The validators of the split ``_static_shortcut`` makes."""

    #: The contract without the static properties and without ``candidates``.
    reduced: Any
    #: The definitions the static properties refer to, by property name.
    static: dict[str, Any]
    #: ``candidates`` without its items: the array's own rules.
    array: Any
    #: One ``Candidate``.
    candidate: Any
    #: The row shortcut for ``candidate_features``, or None if the schema does not allow it.
    features: _Features | None = None
    #: The quick check of ``opponent_sheet``, or None if the schema does not allow it.
    sheet: Check | None = None


def _sheet_check(whole: dict[str, Any]) -> Check | None:
    """The quick check of ``opponent_sheet`` if the example holds it as an optional, plain
    ``$ref``, so that it can be judged apart from the rest, else None."""
    entry = whole["properties"].get("opponent_sheet")
    if not _ref_only(entry, "TrainingOpponentSheet") or "opponent_sheet" in whole["required"]:
        return None
    return quick_check(whole["$defs"], entry)


def _static_shortcut() -> _Shortcut | None:
    """The validators of the shortcut, or None if the schema is not what it needs.

    The shortcut validates an observation's ``manifest`` and ``team`` on their own, once per
    distinct value, each ``candidates`` item once per distinct (choice, pending), and the rest of
    the example against the contract without those. That equals the whole check only if the
    schema constrains each of them by its own ``$ref`` and nothing couples them to the rest:
    ``_static_sound`` checks the schema says exactly that (the top level, the observation's
    ``oneOf`` of two closed objects, the properties), and this returns None, so that the whole
    example is checked as before, when it says anything else.
    """
    whole = schema("training-example")
    try:
        Draft202012Validator.check_schema(whole)  # a schema the validator cannot read: no shortcut
    except SchemaError:
        return None
    if not _static_sound(whole):
        return None
    definitions = whole["$defs"]
    reduced = copy.deepcopy(whole)
    reduced["properties"].pop("candidates")
    for name in _OBSERVATIONS:
        for key in _STATIC:
            reduced["$defs"][name]["properties"].pop(key)
        reduced["$defs"][name]["required"] = [
            k for k in reduced["$defs"][name]["required"] if k not in _STATIC
        ]
    dialect = {k: whole[k] for k in ("$schema",) if k in whole}

    def alone(rule: dict[str, Any]) -> Any:
        return Draft202012Validator({**dialect, "$defs": definitions, **rule})

    plan = _features_plan(whole)
    features = None
    if plan is not None:
        reduced["properties"].pop("candidate_features")
        shell, arrays = plan
        features = _Features(
            alone(shell),
            {
                array: {kind: alone({"$ref": f"#/$defs/{name}"}) for kind, name in branches.items()}
                for array, branches in arrays.items()
            },
        )

    sheet = _sheet_check(whole)
    if sheet is not None:
        reduced["properties"].pop("opponent_sheet")
    array = {
        k: v
        for k, v in whole["properties"]["candidates"].items()
        if k not in ("description", "items")
    }
    return _Shortcut(
        Draft202012Validator(reduced),
        {key: alone({"$ref": f"#/$defs/{target}"}) for key, target in _STATIC.items()},
        alone(array),
        alone({"$ref": "#/$defs/Candidate"}),
        features,
        sheet,
    )


class ExampleReader:
    """``parse("training-example", raw)`` for one stream's lines, with cheaper checks.

    These make a stream's lines cheap to check without checking less (#964, #1193):

    * An Episode's examples list each log as a prefix of the next, so a generation's stream
      repeats the same strings about a hundred times over. The schema says of the log that it is
      an array of at least one string and nothing more (``_log_shortcut_sound`` checks that it
      still says exactly that), so if an example's log begins with the strings of the previous
      valid example's log, the example is valid exactly when the same example with only the new
      strings (or the last one, if there are none) as its log is valid.
    * The observation's version manifest and team are the same value on every example of an
      Episode (and of every Episode of the same team). Each distinct value is checked once
      against its own definition, and the rest of the example against the contract without those
      two properties (``_static_shortcut`` checks the schema allows exactly that split).
    * A candidate is a (choice, pending) pair and the same pairs come up on line after line
      (every Team Preview lists the same 360). The array is checked for its own rules and each
      distinct pair once against ``Candidate``.
    * A ``candidate_features`` row is a union of two kinds and the schema evaluates both for
      every row, while only a few rows are distinct. When the schema says each row array is
      exactly that union of ``$ref``s with a distinct ``kind`` constant each
      (``_features_plan``), the block is checked without its rows, and each row only against
      the branch its ``kind`` names, once per distinct row.
    * The ``opponent_sheet`` block is about a hundred small objects that change from line to line,
      so there is little to remember. It gets a check made from its definition
      (``surely_valid.quick_check``) that reads the whole block, only faster.

    A pass of all is the verdict; anything else, a failure included, is decided by the full
    check of the whole example, so every refusal keeps its message. The typed model is always
    built from the whole example.
    """

    def __init__(self) -> None:
        self._shortcut = _log_shortcut_sound()
        self._split = _static_shortcut()
        self._good: dict[str, set[str]] = {key: set() for key in _STATIC}
        self._pairs: set[tuple[str, bool]] = set()
        self._rows: set[tuple[str, str]] = set()
        self._previous: list[str] | None = None

    def parse(self, raw: object) -> BaseModel:
        log = _log_of(raw)
        previous = self._previous
        tail: list[str] | None = None
        if (
            self._shortcut
            and isinstance(raw, dict)
            and previous is not None
            and log is not None
            and log[: len(previous)] == previous
        ):
            tail = log[len(previous) :] or log[-1:]
        if self._passes(raw, tail):
            return self._build(raw, log)
        validate("training-example", raw)  # raises with the whole example's message
        return self._build(raw, log)

    def _passes(self, raw: object, tail: list[str] | None) -> bool:
        """True when the shortcuts, which are sound only as a pass, say the example is valid."""
        observation = raw.get("observation") if isinstance(raw, dict) else None
        if not isinstance(raw, dict) or not isinstance(observation, dict):
            return False
        split = self._split
        if split is not None and all(key in observation for key in _STATIC):
            view = {k: v for k, v in observation.items() if k not in _STATIC}
            if tail is not None:
                view["log"] = tail
            skipped = {
                "candidates",
                *(("candidate_features",) if split.features else ()),
                *(("opponent_sheet",) if split.sheet else ()),
            }
            reduced = {k: v for k, v in raw.items() if k not in skipped}
            reduced["observation"] = view
            return (
                split.reduced.is_valid(reduced)
                and all(self._static_valid(k, observation[k], split.static[k]) for k in _STATIC)
                and ("candidates" not in raw or self._candidates_valid(raw["candidates"], split))
                and (
                    split.features is None
                    or "candidate_features" not in raw
                    or self._features_valid(raw["candidate_features"], split.features)
                )
                and (
                    split.sheet is None
                    or "opponent_sheet" not in raw
                    or split.sheet(raw["opponent_sheet"])
                )
            )
        if tail is None:
            return False
        try:
            validate("training-example", {**raw, "observation": {**observation, "log": tail}})
        except ContractError:
            return False
        return True

    def _candidates_valid(self, candidates: object, split: _Shortcut) -> bool:
        if not split.array.is_valid(candidates) or not isinstance(candidates, list):
            return False
        pairs = self._pairs
        for item in candidates:
            if (
                type(item) is dict
                and len(item) == len(_CANDIDATE_KEYS)
                and item.keys() == _CANDIDATE_KEYS
                and type(item["choice"]) is str
                and type(item["pending"]) is bool
            ):
                pair = (item["choice"], item["pending"])
                if pair in pairs:
                    continue
                if not split.candidate.is_valid(item):
                    return False
                if len(pairs) >= _PAIR_MEMORY:
                    pairs.clear()
                pairs.add(pair)
            elif not split.candidate.is_valid(item):
                return False
        return True

    def _features_valid(self, block: object, features: _Features) -> bool:
        """True when the block is valid by the shell and its rows by their branches.

        False means "ask the full check", not "invalid": it also covers a block or row this
        shortcut cannot judge on its own (an unknown kind, a non-JSON value).

        The block must come from ``json.loads``: the remembered key is the row's JSON text, which
        a tuple (as a list) or a non-string key (as a string) would share with another value.
        """
        if not features.shell.is_valid(block) or not isinstance(block, dict):
            return False
        rows = self._rows
        for array, branches in features.branches.items():
            found = block.get(array, ())
            if not isinstance(found, list | tuple):
                return False
            for row in found:
                kind = row.get("kind") if type(row) is dict else None
                validator = branches.get(kind) if type(kind) is str else None
                if validator is None:
                    return False
                try:
                    key = (array, json.dumps(row, sort_keys=True))
                except (TypeError, ValueError):
                    return False
                if key in rows:
                    continue
                if not validator.is_valid(row):
                    return False
                if len(rows) >= _ROW_MEMORY:
                    rows.clear()
                rows.add(key)
        return True

    def _static_valid(self, key: str, value: object, validator: Any) -> bool:
        try:
            text = json.dumps(value, sort_keys=True)
        except (TypeError, ValueError):  # not a JSON value: the validator judges it, unremembered
            return bool(validator.is_valid(value))
        good = self._good[key]
        if text in good:
            return True
        if not validator.is_valid(value):
            return False
        if len(good) >= _STATIC_MEMORY:
            good.clear()
        good.add(text)
        return True

    def _build(self, raw: object, log: list[str] | None) -> BaseModel:
        model = _model("training-example").model_validate(raw, strict=True)
        # Only a validated example is remembered, and its log is then an array of strings.
        self._previous = log
        return model


def _log_of(raw: object) -> list[str] | None:
    """The example's log if it is where the schema puts it and is a list, else None."""
    observation = raw.get("observation") if isinstance(raw, dict) else None
    log = observation.get("log") if isinstance(observation, dict) else None
    return log if isinstance(log, list) else None


class StreamChecker:
    """The per-line rules of ``read_stream``, one line at a time.

    A stream can be checked in pieces (each piece with its own checker, from the line number its
    first line has in the stream) and the pieces' ``seen`` and ``classes`` brought together before
    ``finish`` runs the rules that need the whole stream. The loader's workers do that.
    """

    def __init__(self, manifest: object, private_pool: bool = False) -> None:
        self.ready = _check_manifest(manifest, private_pool)
        assert isinstance(manifest, dict)
        self.manifest: dict[str, Any] = manifest
        self.known = set(manifest["episode_hashes"])
        self.seen: set[str] = set()
        self.classes: set[str] = set()
        self._reader = ExampleReader()

    @classmethod
    def of_episode(cls, episode: str, before: StreamChecker | None = None) -> StreamChecker:
        """The per-line rules for one Episode of a learner-ready set that has no manifest yet.

        The rules over the whole stream (``finish``) need that manifest: a reader that has it
        takes this checker's ``seen`` and ``classes``. ``before`` is the checker of an earlier
        Episode, whose reader is taken over with what it remembers.
        """
        checker = cls.__new__(cls)
        checker.ready = True
        checker.manifest = {}
        checker.known = {episode}
        checker.seen = set()
        checker.classes = set()
        checker._reader = ExampleReader() if before is None else before._reader
        return checker

    def line(self, number: int, text: str) -> tuple[dict[str, Any], BaseModel]:
        """Check one line (numbered from 1 in the whole stream); its raw value and typed model."""
        try:
            raw = json.loads(text)
            example = self._reader.parse(raw)
        except (json.JSONDecodeError, ContractError) as error:
            raise TrainingStreamError(f"line {number}: {error}") from error
        _check_candidates(number, raw, self.ready)
        _check_features(number, raw)
        _check_sheet(number, raw)
        _check_search_target(number, raw)
        if raw["episode_hash"] not in self.known:
            raise TrainingStreamError(f"line {number}: its Episode is not in the TrainingSet")
        self.seen.add(raw["episode_hash"])
        self.classes.add(raw["observation"]["data_class"])
        features = raw.get("candidate_features")
        self.classes.add(_FEATURES + ("" if features is None else features["feature_set_hash"]))
        sheet = raw.get("opponent_sheet")
        self.classes.add(
            _SHEET + ("" if sheet is None else "{kind}:{hash}".format_map(sheet["source"]))
        )
        self.classes.add(_LABELS + ("" if raw.get("search_target") is None else "y"))
        return raw, example

    def finish(self) -> None:
        """The rules that need every line: each Episode is there, and the data class is right."""
        if self.seen != self.known:
            missing = sorted(self.known - self.seen)
            raise TrainingStreamError(f"the stream holds no example of Episode {missing[0]}")
        if sum(1 for c in self.classes if c.startswith(_LABELS)) > 1:
            raise TrainingStreamError(
                "a label stream carries search_target on every line; a PPO stream on none"
            )
        labelled = _LABELS + "y" in self.classes
        if labelled != ("search_labels" in self.manifest):
            raise TrainingStreamError(
                "a TrainingSet has search_labels exactly when its examples carry search_target"
            )
        if not _one_sheet_source({c for c in self.classes if c.startswith(_SHEET)}):
            raise TrainingStreamError(
                "the stream's examples must all carry the same opponent sheet source, or none"
            )
        if sum(1 for c in self.classes if c.startswith(_FEATURES)) > 1:
            raise TrainingStreamError(
                "the stream's examples must all carry the same candidate feature set, or none"
            )
        highest = "private" if "private" in self.classes else "synthetic"
        if self.manifest["data_class"] != highest:
            raise TrainingStreamError(
                f"the TrainingSet says {self.manifest['data_class']}, its examples are {highest}"
            )


def _check_lines(
    lines: Iterable[str], manifest: dict[str, Any], keep: bool, private_pool: bool = False
) -> list[BaseModel]:
    """Validate every line against the manifest; the examples are kept only when asked."""
    checker = StreamChecker(manifest, private_pool)
    examples: list[BaseModel] = []
    for number, line in enumerate(lines, start=1):
        _, example = checker.line(number, line)
        if keep:
            examples.append(example)
    checker.finish()
    return examples


def read_stream(stream: str, manifest: object, private_pool: bool = False) -> list[BaseModel]:
    """The stream's examples, once the manifest and every line check out.

    ``private_pool`` is False for a public run config (a private set is refused) and True for
    one with a private pool (a synthetic set is refused); see ``_check_manifest``.
    """
    _check_manifest(manifest, private_pool)
    assert isinstance(manifest, dict)
    if sha256_hex(stream.encode("utf-8")) != manifest["stream_sha256"]:
        raise TrainingStreamError("the stream does not hash to its TrainingSet's stream_sha256")
    if not stream.endswith("\n"):
        raise TrainingStreamError("the stream's last line must end with a newline")
    lines = stream.split("\n")[:-1]
    if len(lines) != manifest["examples"]:
        raise TrainingStreamError(
            f"the stream has {len(lines)} lines, its TrainingSet says {manifest['examples']}"
        )
    return _check_lines(lines, manifest, keep=True, private_pool=private_pool)


CHUNK_BYTES = 1 << 20


def stream_lines(path: Path) -> Iterator[str]:
    """The lines of a file, each with its newline, split on newline only."""
    with path.open("rb") as handle:
        for raw in handle:
            try:
                yield raw.decode("utf-8")
            except UnicodeDecodeError as error:
                raise TrainingStreamError("the stream is not UTF-8") from error


def _check_file(manifest: dict[str, Any], digest: str, ended: bool, lines: int) -> None:
    """The file-level refusals, in their order: the digest, the last newline, the line count."""
    if digest != manifest["stream_sha256"]:
        raise TrainingStreamError("the stream does not hash to its TrainingSet's stream_sha256")
    if not ended:
        raise TrainingStreamError("the stream's last line must end with a newline")
    if lines != manifest["examples"]:
        raise TrainingStreamError(
            f"the stream has {lines} lines, its TrainingSet says {manifest['examples']}"
        )


def check_stream_digest(
    path: Path, manifest: object, marks: Sequence[int] = (), private_pool: bool = False
) -> list[int]:
    """The file-level checks of ``read_stream``: the digest, the last newline and the line count.

    The file is read once in chunks. For each byte offset in ``marks`` (ascending) the result
    holds the number of newlines before it, which is the number of lines that end before the
    offset: a line that starts at a mark is numbered one more than that.
    """
    _check_manifest(manifest, private_pool)
    assert isinstance(manifest, dict)
    digest = hashlib.sha256()
    newlines = 0
    last = b""
    before: list[int] = []
    position = 0
    pending = list(marks)
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
            while pending and pending[0] < position + len(chunk):
                before.append(newlines + chunk.count(b"\n", 0, pending.pop(0) - position))
            newlines += chunk.count(b"\n")
            position += len(chunk)
            last = chunk[-1:]
    before.extend(newlines for _ in pending)  # a mark at or past the end
    _check_file(manifest, digest.hexdigest(), last == b"\n", newlines)
    return before


def check_stream_file(path: Path, manifest: object, private_pool: bool = False) -> None:
    """The checks of ``read_stream`` on a stream file, read in chunks and line by line.

    A generation's stream can be larger than a gigabyte, so no string holds it and no
    example is kept: the file is hashed and its newlines counted in one pass, then each
    line is validated in a second. The refusals and their order are ``read_stream``'s.
    """
    check_stream_digest(path, manifest, private_pool=private_pool)
    assert isinstance(manifest, dict)
    _check_lines(stream_lines(path), manifest, keep=False, private_pool=private_pool)


_EPISODE_KEY = re.compile(rb'"episode_hash":"([0-9a-f]{64})"')


def _episode_of(line: bytes) -> bytes | None:
    """The Episode hash a stream line names, read without parsing the line (None if it names none).

    Quotes inside a JSON string are escaped, so the text ``"episode_hash":"`` can only be the
    example's own key.
    """
    found = _EPISODE_KEY.search(line)
    return None if found is None else found.group(1)


@dataclass(frozen=True)
class EpisodeSpan:
    """Consecutive lines of a stream file that name one Episode (None: a line that names none)."""

    episode: str | None
    #: The bytes ``[start, end)`` of the file.
    start: int
    end: int
    #: The number, from 1, of the first line.
    first: int


def stream_episodes(path: Path, manifest: object, private_pool: bool = False) -> list[EpisodeSpan]:
    """The checks of ``check_stream_digest`` and, from the same read, where each Episode lies.

    The spans cover the file in its order. An Episode in two spans is a stream that does not
    list its Episodes together.
    """
    _check_manifest(manifest, private_pool)
    assert isinstance(manifest, dict)
    digest = hashlib.sha256()
    spans: list[EpisodeSpan] = []
    episode: bytes | None = None
    start = position = number = 0
    first = 1
    raw = b""

    def close() -> None:
        name = None if episode is None else episode.decode("ascii")
        spans.append(EpisodeSpan(name, start, position, first))

    with path.open("rb") as handle:
        for raw in handle:
            digest.update(raw)
            named = _episode_of(raw)
            number += 1
            if number > 1 and named != episode:
                close()
                start, first = position, number
            episode = named
            position += len(raw)
    if number:
        close()
    ended = raw.endswith(b"\n")
    _check_file(manifest, digest.hexdigest(), ended, number if ended else number - 1)
    return spans


def stream_split_points(path: Path, parts: int) -> list[int]:
    """Byte offsets that cut a stream file into about ``parts`` pieces between two Episodes.

    Every offset is the start of a line whose Episode differs from the line before it, so no
    Episode's examples are split (as a stream lists them, together). Fewer pieces come back when
    the file is small, and none when it cannot be cut: the result is always strictly ascending,
    starts with 0 and ends with the file size. A reader of the pieces still checks the claim
    (an Episode in two pieces is a stream that does not list its Episodes together).
    """
    size = path.stat().st_size
    points = [0]
    with path.open("rb") as handle:
        for index in range(1, parts):
            target = size * index // parts
            if target <= points[-1]:
                continue
            handle.seek(target)
            handle.readline()  # to the next line start
            before = None
            while True:
                start = handle.tell()
                line = handle.readline()
                if not line:
                    start = size
                    break
                episode = _episode_of(line)
                if before is not None and episode != before:
                    break
                before = episode
            if points[-1] < start < size:
                points.append(start)
    points.append(size)
    return points
