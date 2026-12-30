"""Reader for the BackendAdmission ledger (ADR-030 common rules 2, 4, 6 and 7; ADR-028 section 5).

The schema is closed and integer-only; this reader recomputes what the profile cannot say, as
the TS reader of ``@areneon/differential`` does: the ledger's pin, sorted and unique corpora,
entities, revocations and pairs, at most one fresh corpus whose seed is the backend version's fresh
seed (SHA-256 over the JCS of ``{backend_commit, backend_format, purpose}``), nested counts, the
recomputed admission of every entity (at least 20 exercising fresh items, all equal, no difference
anywhere, no revocation, and only with a fresh corpus of the level's minimum size and no count
mismatch in any corpus; regression and shadow counts never admit), each revocation at the first
corpus that found a difference, and the listed pairs (both admitted, present together in at least
1 in 10^4 fresh items, admitted with at least 5 co-exercised items, all equal).
``admission_hash`` is SHA-256 of the JCS bytes.
"""

from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass
from functools import cache
from typing import Any

from jsonschema import Draft202012Validator

from areneon_contracts.contracts import ContractError, jcs, schema, sha256_hex, validate

N_EXERCISED = 20
N_PAIR = 5
PAIR_ODDS = 10_000
FRESH_PURPOSE = "differential-fresh/1"
MIN_FRESH_ITEMS = {"mechanics-query": 200_000, "battle-step": 200_000}
# A battle-step ledger's tier (ADR-031 section 2) needs this many fresh battles and three audits.
FRESH_BATTLES = {"provisional": 20_000, "full": 200_000}
AUDITS_REQUIRED = 3
# routing_format 2 routes on entity admission only (ADR-031 erratum E31.1).
ENTITY_ROUTING = 2


class AdmissionError(ValueError):
    """A ledger the reader refuses."""


def fresh_seed(backend_commit: str, backend_format: int) -> str:
    """The seed of a backend version's fresh admission corpus."""
    return sha256_hex(
        jcs(
            {
                "backend_commit": backend_commit,
                "backend_format": backend_format,
                "purpose": FRESH_PURPOSE,
            }
        )
    )


def admission_hash(ledger: dict[str, Any]) -> str:
    """SHA-256 of the ledger's JCS bytes (the hash ``generation.backends`` names)."""
    return sha256_hex(jcs(ledger))


def _admits(fresh: dict[str, Any] | None, differing: int, revoked: bool, evidence: bool) -> bool:
    return (
        evidence
        and fresh is not None
        and fresh["exercised"] >= N_EXERCISED
        and fresh["equal"] == fresh["exercised"]
        and differing == 0
        and not revoked
    )


def _sorted_unique(values: list[Any]) -> bool:
    return all(a < b for a, b in itertools.pairwise(values))


@dataclass(frozen=True)
class _Context:
    """What every entity row is checked against."""

    kinds: dict[str, str]
    items: dict[str, int]
    order: dict[str, int]
    revoked: dict[str, dict[str, Any]]
    known: set[str]
    evidence: bool


def _check_entity(entity: dict[str, Any], ctx: _Context) -> None:
    ranks = [ctx.order.get(c["corpus"], -1) for c in entity["counts"]]
    if any(r < 0 for r in ranks) or not _sorted_unique(ranks):
        raise AdmissionError(
            "an entity's counts must name known corpora, in corpus order, once each"
        )
    first_differing: str | None = None
    fresh: dict[str, Any] | None = None
    differing = 0
    for c in entity["counts"]:
        if c["present"] < 1 or c["present"] > ctx.items[c["corpus"]]:
            raise AdmissionError(
                "an entity is present in at least one and at most every item of a corpus"
            )
        if (
            c["exercised"] > c["present"]
            or c["equal"] > c["exercised"]
            or c["differing"] > c["present"]
        ):
            raise AdmissionError(
                "an entity's counts must nest: equal <= exercised <= present, differing <= present"
            )
        if c["exercised"] - c["equal"] > c["differing"]:
            raise AdmissionError("an unequal exercising item is a differing item")
        if c["differing"] > 0 and first_differing is None:
            first_differing = c["corpus"]
        differing += c["differing"]
        if ctx.kinds[c["corpus"]] == "fresh":
            fresh = c
    r = ctx.revoked.get(entity["id"])
    if (r["corpus"] if r is not None else None) != first_differing:
        raise AdmissionError(
            "an entity is revoked exactly when a difference named it,"
            " at the first corpus that found one"
        )
    _check_kinds(entity, fresh, ctx.known)
    ok = _admits(fresh, differing, r is not None, ctx.evidence)
    if entity["admitted"] != ok:
        if entity["admitted"] and _admits(fresh, differing, r is not None, True):
            raise AdmissionError(
                "nothing is admitted without a fresh corpus of the level's minimum size"
                " (at the battle-step level also the tier's battles and three audits)"
                " and with any count mismatch"
            )
        as_if_fresh = any(
            c["exercised"] >= N_EXERCISED and c["equal"] == c["exercised"]
            for c in entity["counts"]
            if ctx.kinds[c["corpus"]] != "fresh"
        )
        if entity["admitted"] and as_if_fresh and differing == 0 and r is None:
            raise AdmissionError(
                "admission evidence must come from the fresh corpus:"
                " regression and shadow counts never admit"
            )
        raise AdmissionError("an entity's admitted flag must equal the recomputed admission")


def _check_kinds(entity: dict[str, Any], fresh: dict[str, Any] | None, known: set[str]) -> None:
    rows = entity["kinds"]
    names = [k["kind"] for k in rows]
    if not _sorted_unique(names) or any(not n.startswith("kind:") or n not in known for n in names):
        raise AdmissionError(
            "an entity's kinds name query-kind entities of the ledger, sorted and unique"
        )
    if (entity["id"].startswith("kind:") or fresh is None) and rows:
        raise AdmissionError(
            "only an entity the fresh corpus holds, and no query kind, lists kinds"
        )
    limit = fresh["exercised"] if fresh is not None else 0
    if any(k["co_equal"] > k["co_exercised"] or k["co_exercised"] > limit for k in rows):
        raise AdmissionError("an entity's kind counts must nest within its fresh exercising items")


def _evidence_holds(ledger: dict[str, Any]) -> bool:
    fresh = [c for c in ledger["corpora"] if c["kind"] == "fresh"]
    if (
        not fresh
        or fresh[0]["distinct_items"] < MIN_FRESH_ITEMS[ledger["level"]]
        or any(c["count_mismatches"] != 0 for c in ledger["corpora"])
    ):
        return False
    if ledger["level"] != "battle-step":
        return True
    tier = ledger.get("tier")
    return (
        tier is not None
        and fresh[0].get("battles", 0) >= FRESH_BATTLES[tier]
        and len(ledger.get("audits", [])) == AUDITS_REQUIRED
    )


def _check_exception(ledger: dict[str, Any]) -> None:
    """The exception by which the learned pair played although it missed a mark of its tests."""
    one = ledger.get("pair_exception")
    if one is None:
        return
    if ledger["level"] != "battle-step" or ledger.get("tier") != "full":
        raise AdmissionError("only a full battle-step ledger carries a pair_exception")
    played = [c.get("actor_mix", []) for c in ledger["corpora"] if c["kind"] == "fresh"]
    if not any(one["policy_id"] in mix for mix in played):
        raise AdmissionError("a pair_exception names the pair that played the fresh corpus")
    if one["found_ppm"] >= one["needed_ppm"]:
        raise AdmissionError("a pair_exception's figure is below the mark it missed")


def _check_made_with(ledger: dict[str, Any]) -> None:
    """The comparing sources and the engine builds a new battle-step ledger was made with."""
    made = ledger.get("made_with")
    if made is None:
        return
    if ledger["level"] != "battle-step":
        raise AdmissionError("only a battle-step ledger names what it was made with")
    if made["builds"] != sorted(set(made["builds"])):
        raise AdmissionError("made_with: builds must be sorted and unique")


def _check_tier(ledger: dict[str, Any]) -> None:
    _check_exception(ledger)
    _check_made_with(ledger)
    corpora = ledger["corpora"]
    if ledger["level"] == "mechanics-query":
        if (
            "tier" in ledger
            or "audits" in ledger
            or any("battles" in c or "actor_mix" in c or "unplayable" in c for c in corpora)
        ):
            raise AdmissionError(
                "only a battle-step ledger carries a tier, audits, battles, an actor mix"
                " and unplayable battles"
            )
        return
    if "tier" not in ledger:
        raise AdmissionError("a battle-step ledger names its tier")
    if any("battles" not in c for c in corpora):
        raise AdmissionError("every corpus of a battle-step ledger counts its battles")
    if any(c["battles"] > c["items"] or (c["items"] > 0 and c["battles"] < 1) for c in corpora):
        raise AdmissionError("a corpus holds at least one battle and at most one battle per item")
    if not _sorted_unique(ledger.get("audits", [])):
        raise AdmissionError("audits must be sorted by hash and unique")
    if any(not _sorted_unique(c.get("actor_mix", [])) for c in corpora):
        raise AdmissionError("actor_mix must be sorted and unique")
    if any("unplayable" in c and c["kind"] != "fresh" for c in corpora):
        raise AdmissionError("only the fresh corpus lists unplayable battles")
    if any(not _sorted_unique(c.get("unplayable", [])) for c in corpora):
        raise AdmissionError("unplayable must be sorted and unique")


def check_routing(
    ledger: dict[str, Any], *, routing_format: int, tier: str, experiment_arm: bool
) -> None:
    """The loop driver's check of a run's declared routing against its root ledger (ADR-031
    erratum E31.1); the TS ``checkRouting`` refuses the same runs."""
    if ledger["level"] != "battle-step":
        raise AdmissionError("native routing needs a battle-step ledger")
    if ledger.get("tier") != tier:
        raise AdmissionError(f"the run declares tier {tier} and its ledger is {ledger.get('tier')}")
    if routing_format != ENTITY_ROUTING or experiment_arm:
        return
    if tier == "provisional":
        raise AdmissionError("routing_format 2 on a provisional ledger needs an experiment arm")
    fresh = next((c for c in ledger["corpora"] if c["kind"] == "fresh"), None)
    mix = [] if fresh is None else fresh.get("actor_mix", [])
    if not any(m.startswith("policy:") for m in mix):
        raise AdmissionError(
            "routing_format 2 outside an experiment arm needs a fresh corpus whose actor_mix"
            " names a learned pair (a policy: id)"
        )


def _check_pairs(pairs: list[dict[str, Any]], admitted: set[str], fresh_items: int) -> None:
    keys = [(p["a"], p["b"]) for p in pairs]
    if any(not a < b for a, b in keys) or not _sorted_unique(keys):
        raise AdmissionError("pairs must have a below b and be sorted and unique")
    for p in pairs:
        if p["a"] not in admitted or p["b"] not in admitted:
            raise AdmissionError("a pair lists two admitted entities")
        if (
            p["co_exercised"] > p["co_present"]
            or p["co_equal"] > p["co_exercised"]
            or p["co_present"] > fresh_items
        ):
            raise AdmissionError("a pair's counts must nest within the fresh corpus")
        if p["co_present"] == 0 or p["co_present"] * PAIR_ODDS < fresh_items:
            raise AdmissionError("a listed pair is present in at least 1 in 10^4 fresh items")
        if p["admitted"] != (p["co_exercised"] >= N_PAIR and p["co_equal"] == p["co_exercised"]):
            raise AdmissionError("a pair's admitted flag must equal the recomputed admission")


_PAIR_KEYS = frozenset({"a", "b", "co_present", "co_exercised", "co_equal", "admitted"})
_PAIR_COUNTS = ("co_present", "co_exercised", "co_equal")


@cache
def _pair_validator() -> Draft202012Validator:
    return Draft202012Validator(
        {"$defs": schema("backend-admission")["$defs"], "$ref": "#/$defs/Pair"}
    )


def _validate_pairs(pairs: list[Any]) -> None:
    """The schema's verdict on ``pairs`` at the size of a real ledger (575k rows).

    jsonschema takes about 200 microseconds a row, so the rows go through a check that accepts
    only what the schema's ``Pair`` definition certainly accepts (read from the schema, not
    copied); any row it does not accept is given to the schema itself, which names the fault.
    """
    defs = schema("backend-admission")["$defs"]
    entity = defs["EntityId"]
    pattern = re.compile(entity["pattern"])
    low, high = entity["minLength"], entity["maxLength"]
    top = defs["Count"]["maximum"]
    for row in pairs:
        if (
            type(row) is dict
            and row.keys() == _PAIR_KEYS
            and type(row["admitted"]) is bool
            and all(type(row[k]) is int and 0 <= row[k] <= top for k in _PAIR_COUNTS)
            and all(
                type(row[k]) is str and low <= len(row[k]) <= high and pattern.fullmatch(row[k])
                for k in ("a", "b")
            )
        ):
            continue
        errors = sorted(_pair_validator().iter_errors(row), key=lambda e: e.message)
        found = "; ".join(e.message for e in errors) or "a pair is malformed"
        raise ContractError(f"backend-admission v1: /pairs {found}")


def _validate_ledger(value: object) -> None:
    """The schema, with the pairs (most of a real ledger) checked by ``_validate_pairs``."""
    if isinstance(value, dict) and isinstance(value.get("pairs"), list):
        pairs = value["pairs"]
        if len(pairs) > schema("backend-admission")["properties"]["pairs"]["maxItems"]:
            raise ContractError("backend-admission v1: /pairs has too many items")
        validate("backend-admission", {**value, "pairs": []})
        _validate_pairs(pairs)
        return
    validate("backend-admission", value)


def read_backend_admission(value: object, showdown_commit: str) -> dict[str, Any]:
    """Read a ledger at the pin ``showdown_commit``: the schema, then every recomputed rule."""
    try:
        _validate_ledger(value)
    except ContractError as exc:
        raise AdmissionError(str(exc)) from exc
    ledger: dict[str, Any] = value  # type: ignore[assignment]
    if ledger["showdown_commit"] != showdown_commit:
        raise AdmissionError(
            "the ledger is for another pinned engine: every query routes to the engine"
        )
    corpora = ledger["corpora"]
    if not _sorted_unique([c["id"] for c in corpora]):
        raise AdmissionError("corpora must be sorted by id and unique")
    fresh = [c for c in corpora if c["kind"] == "fresh"]
    if len(fresh) > 1:
        raise AdmissionError("a ledger holds at most one fresh corpus")
    backend = ledger["backend"]
    if fresh and fresh[0]["seed"] != fresh_seed(
        backend["backend_commit"], backend["backend_format"]
    ):
        raise AdmissionError("the fresh corpus's seed is not the backend version's fresh seed")
    if any(
        c["distinct_items"] > c["items"]
        or (c["kind"] == "fresh" and c["distinct_items"] != c["items"])
        for c in corpora
    ):
        raise AdmissionError(
            "a corpus holds at most its items distinct, and a fresh corpus each item once"
        )
    _check_tier(ledger)
    entities = ledger["entities"]
    if not _sorted_unique([e["id"] for e in entities]):
        raise AdmissionError("entities must be sorted by id and unique")
    if not _sorted_unique([r["id"] for r in ledger["revoked"]]):
        raise AdmissionError("revocations must be sorted by id and unique")
    kinds = {c["id"]: c["kind"] for c in corpora}
    items = {c["id"]: c["items"] for c in corpora}
    order = {c["id"]: i for i, c in enumerate(corpora)}
    revoked = {r["id"]: r for r in ledger["revoked"]}
    known = {e["id"] for e in entities}
    evidence = _evidence_holds(ledger)
    for entity in entities:
        _check_entity(entity, _Context(kinds, items, order, revoked, known, evidence))
    for r in ledger["revoked"]:
        if r["id"] not in known or r["corpus"] not in order:
            raise AdmissionError("a revocation names a known entity and corpus")
        if r["position"] >= items[r["corpus"]]:
            raise AdmissionError("a revocation's position lies within its corpus")
    admitted = {e["id"] for e in entities if e["admitted"]}
    _check_pairs(ledger["pairs"], admitted, fresh[0]["items"] if fresh else 0)
    return ledger


# ---------------------------------------------------------------- the committed lines form (#1457)

_SECTIONS = ("entity", "pair", "revoked")
_FIELD = {"entity": "entities", "pair": "pairs", "revoked": "revoked"}


def backend_admission_lines(ledger: dict[str, Any]) -> str:
    """The committed form of a ledger, as ``admissionLines`` of ``@areneon/differential`` writes it.

    A header line (the ledger without its entities, pairs and revocations), then one JCS line
    ``{"<kind>": value}`` per entity, pair and revocation in the ledger's order; each line ends
    with a newline. It reads back to the very ledger, so ``admission_hash`` is unchanged.
    """
    header = {k: v for k, v in ledger.items() if k not in ("entities", "pairs", "revoked")}
    lines = [jcs({"header": header}).decode("utf-8")]
    for kind in _SECTIONS:
        lines.extend(jcs({kind: value}).decode("utf-8") for value in ledger[_FIELD[kind]])
    return "".join(f"{line}\n" for line in lines)


class _NotSimple(Exception):
    """A value the fast canonical check does not cover (a float or a constant)."""


def _no_number(_: str) -> float:
    raise _NotSimple


def _short_int(text: str) -> int:
    """An integer of at most fifteen digits; longer may lie beyond +-(2^53-1), which JCS refuses."""
    if len(text) > 15 + text.startswith("-"):
        raise _NotSimple
    return int(text)


def _parse_line(line: str) -> tuple[Any, bool]:
    """The value of a line and whether its canonical form is the one ``json.dumps`` writes.

    It is, for a line of ASCII only with no float, no constant and no integer of sixteen digits:
    the keys then sort alike (code point and UTF-16 order agree below U+0080), strings escape
    alike (the short forms of RFC 8785 and ``\\u00xx`` in lower case), and integers print alike.
    Anything else takes the full ``jcs`` check.
    """
    if line.isascii():
        try:
            value = json.loads(
                line, parse_float=_no_number, parse_constant=_no_number, parse_int=_short_int
            )
            return value, True
        except _NotSimple:
            pass
    return json.loads(line), False


def _simple_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# a number of sixteen digits or more where a canonical line can hold a number: after a colon, a
# comma or an opening bracket (the digits spelt out: faster to search than a counted repeat)
_LONG_NUMBER = re.compile("[:,\\[]-?" + "[0-9]" * 16)


def _parse_whole(lines: list[str], text: str) -> list[dict[str, Any]] | None:
    """Every line's value when every line is of the simple kind and canonical, checked over the
    whole file at once; None for anything else, which the per-line check then reads.

    With no non-ASCII character and no number of sixteen digits where a canonical line holds a
    number, no canonical line has a long integer, so each parses as ``_parse_line`` parses it (a
    float or a constant still leaves); a line that is not canonical fails the comparison below.
    Each line is parsed on its own, so value and line correspond; each value is an object, which
    delimits itself, so the values dumped and joined equal the lines joined exactly when each
    value dumped equals its line.
    """
    if not text.isascii() or _LONG_NUMBER.search(text) is not None:
        return None
    try:
        values = [
            json.loads(line, parse_float=_no_number, parse_constant=_no_number) for line in lines
        ]
    except (ValueError, _NotSimple):
        return None
    if not all(isinstance(v, dict) and len(v) == 1 for v in values):
        return None
    if _simple_json(values) != f"[{','.join(lines)}]":
        return None
    return values


def _parse_each(lines: list[str]) -> tuple[list[dict[str, Any]], bool]:
    """Every line's value, each checked on its own, and whether all were of the simple kind."""
    parsed: list[dict[str, Any]] = []
    simple = True
    for line in lines:
        try:
            value, plain = _parse_line(line)
        except ValueError as exc:
            raise AdmissionError("an admission line is not JSON") from exc
        if not isinstance(value, dict) or len(value) != 1:
            raise AdmissionError("an admission line holds one kind of value")
        canonical = _simple_json(value) if plain else jcs(value).decode("utf-8")
        if canonical != line:
            raise AdmissionError("an admission line is not canonical (RFC 8785)")
        simple = simple and plain
        parsed.append(value)
    return parsed, simple


def _read_lines(text: str, showdown_commit: str) -> tuple[dict[str, Any], bool]:
    """The ledger of the lines form, and whether every line was of the simple kind."""
    if not text.endswith("\n"):
        raise AdmissionError("the admission lines end with a newline")
    lines = text[:-1].split("\n")
    whole = _parse_whole(lines, text)
    parsed, simple = (whole, True) if whole is not None else _parse_each(lines)
    if not parsed or "header" not in parsed[0]:
        raise AdmissionError("the admission lines start with the header")
    ledger: dict[str, Any] = {**parsed[0]["header"], "entities": [], "pairs": [], "revoked": []}
    section = 0
    for value in parsed[1:]:
        kind = next(iter(value))
        if kind not in _SECTIONS:
            raise AdmissionError(
                "an admission line holds one kind of value: entity, pair or revoked"
                " after the header"
            )
        at = _SECTIONS.index(kind)
        if at < section:
            raise AdmissionError(
                "the admission lines hold entities, then pairs, then revocations, in that order"
            )
        section = at
        ledger[_FIELD[kind]].append(value[kind])
    return read_backend_admission(ledger, showdown_commit), simple


def read_backend_admission_lines(text: str, showdown_commit: str) -> dict[str, Any]:
    """Read the lines form back (the same rules as the TS reader), then the ledger's reader."""
    return _read_lines(text, showdown_commit)[0]


def read_backend_admission_lines_hashed(
    text: str, showdown_commit: str
) -> tuple[dict[str, Any], str]:
    """The ledger of the lines form and its ``admission_hash``, the same as
    ``admission_hash(read_backend_admission_lines(...))``.

    When every line passed the simple check, the ledger's canonical bytes are those of
    ``json.dumps`` too (the same argument as for a line, over its parts), so the hash does not
    re-run the JCS of the whole ledger.
    """
    ledger, simple = _read_lines(text, showdown_commit)
    if simple:
        return ledger, sha256_hex(_simple_json(ledger).encode("utf-8"))
    return ledger, admission_hash(ledger)
