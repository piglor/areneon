"""The encoder option sets of the native encoder gate (ADR-033 step A3b), as the Python reference
states them.

The native encoder reads the option-less configuration and, since steps A3c and A3d, the options
``candidate_matchup``, ``candidate_target``, ``recent_history`` and ``history_facts``, the
``opponent_sheet`` columns (step B1), and since step A6 ``candidate_features`` with
``probe-outcome/1`` and, since step A5b, with ``probe-damage/1`` and ``/2``. Every other option set
is refused when the encoder is built, never when a query is read, with a
``BadConfig`` record ``{"class", "message"}`` that Rust and this module give the same. The reasons:

* ADR-032 section 7's predicate refuses the ``probe-damage-belief/1`` feature set for
  ``native-wave`` runs, and the plan of record refuses ``probe-damage/3`` (it needs the belief's
  threats); neither is ported (the run-level predicate refuses ``opponent_sheet`` until the sheet
  blocks are built natively too);
* every other option (``exact_volatiles``) changes the layout, and its columns arrive in a later
  slice: it is refused as not ported yet. The first refused option by name decides the message; a
  ported option never refuses.

A value that does not parse is the reference's own ``OptionError`` (``ml/areneon_ml/model/
options.py``), with its message. Where that message prints a Python ``repr`` of a JSON value that is
not null, a boolean, an integer or a string, both sides refuse as ``Unsupported`` instead.
"""

from __future__ import annotations

from typing import Any

from areneon_ml.model.encoder import Encoder, EncoderConfig, Layout, encoder_version
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.options import (
    CANDIDATE_FEATURES,
    OPPONENT_SHEET,
    OptionError,
    Options,
    feature_set,
    read_options,
)

HASH = "c0ba6961" + "0" * 56
OTHER_HASH = "5" * 64
NOT_PORTED = "encoder option {} is not ported by the native encoder yet"
BELIEF_REFUSED = (
    "feature set probe-damage-belief/1 is refused for native-wave runs (ADR-032 section 7)"
)
NOT_SERVED = "feature set probe-damage/3 is not served natively"
# The options whose columns the native encoder writes (steps A3c and A3d, and opponent_sheet).
PORTED = (
    "candidate_matchup",
    "candidate_target",
    "history_facts",
    "opponent_sheet",
    "recent_history",
)
# The feature sets ``candidate_features`` may name (steps A5b and A6).
PORTED_FEATURE_SETS = ("probe-damage/1", "probe-damage/2", "probe-outcome/1")
OUTSIDE = "an option value outside the native subset"
INT_LIMIT = 2**63
PRINTABLE = frozenset(map(chr, range(0x20, 0x7F)))


def _features(name: str, digest: str = HASH) -> dict[str, Any]:
    return {"candidate_features": {"feature_set": name, "feature_set_hash": digest}}


# (name, the JSON value of ``model.encoder.options``). The first group parses and is refused by
# the predicate; the second does not parse.
OPTION_SETS: tuple[tuple[str, Any], ...] = (
    ("default", {}),
    ("recent_history", {"recent_history": True}),
    ("candidate_matchup", {"candidate_matchup": True}),
    ("candidate_target", {"candidate_target": True}),
    ("history_facts", {"history_facts": True}),
    ("exact_volatiles", {"exact_volatiles": True}),
    ("probe-damage/1", _features("probe-damage/1")),
    ("probe-damage/2", _features("probe-damage/2")),
    ("probe-outcome/1", _features("probe-outcome/1")),
    ("probe-damage/3", _features("probe-damage/3")),
    ("probe-damage-belief/1", _features("probe-damage-belief/1")),
    (
        "opponent_sheet",
        {"opponent_sheet": {"feature_set": "opponent-sheet/1", "feature_set_hash": HASH}},
    ),
    (
        "lineage-combination",
        {
            "candidate_matchup": True,
            "history_facts": True,
            "recent_history": True,
            **_features("probe-outcome/1"),
        },
    ),
    (
        "lineage-combination-damage-2",
        {
            "candidate_matchup": True,
            "candidate_target": True,
            "history_facts": True,
            "recent_history": True,
            **_features("probe-damage/2"),
        },
    ),
    (
        "lineage-combination-damage-2-sheet",
        {
            "candidate_matchup": True,
            "candidate_target": True,
            "history_facts": True,
            "recent_history": True,
            **_features("probe-damage/2"),
            "opponent_sheet": {"feature_set": "opponent-sheet/1", "feature_set_hash": HASH},
        },
    ),
    (
        "lineage-combination-sheet",
        {
            "candidate_matchup": True,
            "history_facts": True,
            "recent_history": True,
            "opponent_sheet": {"feature_set": "opponent-sheet/1", "feature_set_hash": HASH},
        },
    ),
    (
        "sheet-with-the-outcome-set",
        {
            **_features("probe-outcome/1"),
            "opponent_sheet": {"feature_set": "opponent-sheet/1", "feature_set_hash": HASH},
        },
    ),
    (
        "sheet-with-a-refused-option",
        {
            "exact_volatiles": True,
            "opponent_sheet": {"feature_set": "opponent-sheet/1", "feature_set_hash": HASH},
        },
    ),
    (
        "candidate_matchup+candidate_target",
        {"candidate_matchup": True, "candidate_target": True},
    ),
    ("candidate_matchup+recent_history", {"candidate_matchup": True, "recent_history": True}),
    ("candidate_target+recent_history", {"candidate_target": True, "recent_history": True}),
    (
        "candidate_matchup+candidate_target+recent_history",
        {"candidate_matchup": True, "candidate_target": True, "recent_history": True},
    ),
    ("history_facts+recent_history", {"history_facts": True, "recent_history": True}),
    (
        "candidate_matchup+recent_history+history_facts",
        {"candidate_matchup": True, "recent_history": True, "history_facts": True},
    ),
    (
        "candidate_matchup+candidate_target+recent_history+history_facts",
        {
            "candidate_matchup": True,
            "candidate_target": True,
            "recent_history": True,
            "history_facts": True,
        },
    ),
    (
        "a-ported-and-a-refused-the-refused-decides",
        {"recent_history": True, "exact_volatiles": True},
    ),
    (
        "a-refused-before-a-ported-by-name",
        {**_features("probe-damage/3"), "candidate_matchup": True},
    ),
    (
        "a-ported-before-a-refused-by-name",
        {"candidate_target": True, "exact_volatiles": True, "history_facts": True},
    ),
    ("not-an-object", []),
    ("null", None),
    ("an-unknown-name", {"recent_histry": True}),
    ("false-is-not-a-value", {"recent_history": False}),
    ("one-is-not-true", {"candidate_target": 1}),
    ("a-string-is-not-a-value", {"candidate_matchup": "yes"}),
    ("a-float-is-not-a-value", {"candidate_matchup": 1.5}),
    ("a-list-is-not-a-value", {"history_facts": [True]}),
    ("a-null-is-not-a-value", {"exact_volatiles": None}),
    (
        "the-first-bad-name-decides",
        {"recent_history": False, "candidate_matchup": "x", "zzz": True},
    ),
    ("a-name-with-a-newline", {"a\nb": True}),
    ("a-name-with-a-tab", {"a\tb": True}),
    ("a-name-with-a-nul", {"a\x00b": True}),
    ("a-name-with-a-no-break-space", {"a\xa0b": True}),
    ("a-name-with-a-zero-width-space", {"a\u200bb": True}),
    ("a-name-outside-the-bmp", {"a\U0001f600b": True}),
    ("a-name-with-del", {"a\x7fb": True}),
    ("a-feature-set-with-a-tab", _features("x\ty")),
    ("a-feature-set-with-a-newline-and-a-valid-set-first", _features("probe-damage/1\n")),
    ("features-must-be-an-object", {"candidate_features": True}),
    ("features-need-both-keys", {"candidate_features": {"feature_set": "probe-damage/1"}}),
    (
        "features-take-no-other-key",
        {"candidate_features": {"feature_set": "a", "feature_set_hash": HASH, "x": 1}},
    ),
    ("an-unknown-feature-set", _features("probe-damage/9")),
    ("a-feature-set-that-is-an-integer", _features(5)),  # type: ignore[arg-type]
    ("a-feature-set-that-is-null", _features(None)),  # type: ignore[arg-type]
    ("a-feature-set-that-is-true", _features(True)),  # type: ignore[arg-type]
    ("a-feature-set-that-is-a-list", _features([1])),  # type: ignore[arg-type]
    ("a-feature-set-with-a-quote", _features("it's")),
    ("a-feature-hash-in-capitals", _features("probe-damage/1", HASH.upper())),
    ("a-feature-hash-too-short", _features("probe-damage/1", "ab")),
    ("a-feature-hash-that-is-an-integer", _features("probe-damage/1", 5)),  # type: ignore[arg-type]
    ("the-sheet-must-be-an-object", {"opponent_sheet": "opponent-sheet/1"}),
    ("the-sheet-needs-both-keys", {"opponent_sheet": {"feature_set": "opponent-sheet/1"}}),
    (
        "an-unknown-sheet-set",
        {"opponent_sheet": {"feature_set": "opponent-sheet/2", "feature_set_hash": HASH}},
    ),
    (
        "a-bad-sheet-hash",
        {"opponent_sheet": {"feature_set": "opponent-sheet/1", "feature_set_hash": OTHER_HASH[:3]}},
    ),
)


# The option sets the native encoder takes besides the option-less one: (file stem, source). The
# gate runs the whole corpus under each, plain and as value-only queries.
PORTED_SETS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("matchup", {"candidate_matchup": True}),
    ("target", {"candidate_target": True}),
    ("recent", {"recent_history": True}),
    ("matchup-target", {"candidate_matchup": True, "candidate_target": True}),
    ("matchup-recent", {"candidate_matchup": True, "recent_history": True}),
    ("target-recent", {"candidate_target": True, "recent_history": True}),
    (
        "matchup-target-recent",
        {"candidate_matchup": True, "candidate_target": True, "recent_history": True},
    ),
    # Step A3d: ``history_facts`` alone, with all three ported options, and the lineage's
    # combination (the other pairs are not needed by a branch).
    ("history", {"history_facts": True}),
    (
        "matchup-recent-history",
        {"candidate_matchup": True, "recent_history": True, "history_facts": True},
    ),
    (
        "matchup-target-recent-history",
        {
            "candidate_matchup": True,
            "candidate_target": True,
            "recent_history": True,
            "history_facts": True,
        },
    ),
)


def native_refusal(options: Options) -> str | None:
    """Why the native encoder refuses ``options``, or None. The first refused option by name
    decides; a ported option never refuses."""
    for name, _ in options:
        if name == CANDIDATE_FEATURES:
            named = feature_set(options)
            assert named is not None
            if named.feature_set == "probe-damage-belief/1":
                return BELIEF_REFUSED
            if named.feature_set == "probe-damage/3":
                return NOT_SERVED
            if named.feature_set in PORTED_FEATURE_SETS:
                continue
        if name in PORTED:
            continue
        return NOT_PORTED.format(name)
    return None


def _printable(text: str) -> bool:
    """Printable ASCII (0x20 to 0x7E): the only text whose ``repr`` Rust reproduces."""
    return all(c in PRINTABLE for c in text)


def _plain(value: Any) -> bool:
    """A JSON value whose Python ``repr`` the Rust side reproduces."""
    if isinstance(value, str):
        return _printable(value)
    if value is None or isinstance(value, bool):
        return True
    return isinstance(value, int) and -INT_LIMIT <= value < INT_LIMIT


def _prints_a_value(source: Any, message: str) -> bool:
    """Whether the ``OptionError`` message of ``source`` prints a ``repr`` Rust does not make."""
    for key in (CANDIDATE_FEATURES, OPPONENT_SHEET):
        if message.startswith(f"{key} names a feature set the encoder cannot read: "):
            return not _plain(source[key]["feature_set"])
    return False


def option_result(source: Any) -> dict[str, Any]:
    """``{"ok": true}`` or ``{"refusal": {"class", "message"}}`` of one option set."""
    if isinstance(source, dict) and not all(_printable(name) for name in source):
        return {"refusal": {"class": "Unsupported", "message": OUTSIDE}}
    try:
        options = read_options("encoder", source)
    except OptionError as error:
        message = str(error)
        if _prints_a_value(source, message):
            return {"refusal": {"class": "Unsupported", "message": OUTSIDE}}
        return {"refusal": {"class": "OptionError", "message": message}}
    why = native_refusal(options)
    if why is not None:
        return {"refusal": {"class": "BadConfig", "message": why}}
    return {"ok": True}


def widths_of(layout: Layout) -> list[int]:
    return [
        len(layout.mon_cat),
        len(layout.mon_num),
        len(layout.field_cat),
        len(layout.field_num),
        len(layout.cand_cat),
        len(layout.cand_num),
        len(layout.cand_tok),
    ]


def config_with(base: EncoderConfig, options: Options) -> EncoderConfig:
    """``base`` with ``options``."""
    return EncoderConfig(
        base.volatile_buckets,
        base.condition_buckets,
        base.max_moves,
        base.max_team,
        base.max_picks,
        base.stat_scale,
        base.turn_scale,
        options=options,
    )


def option_rows(game: GameData, base: EncoderConfig) -> list[dict[str, Any]]:
    """The rows of the option-set list: the options, the result of the native subset and, for a
    set the reference can build, its ``encoder_version`` and the widths of its seven column
    tables (mon_cat, mon_num, field_cat, field_num, cand_cat, cand_num, cand_tok)."""
    rows = []
    for name, source in OPTION_SETS:
        row: dict[str, Any] = {"name": name, "options": source, **option_result(source)}
        try:
            options = read_options("encoder", source)
        except OptionError:
            rows.append(row)
            continue
        config = config_with(base, options)
        row["encoder_version"] = encoder_version(game, config)
        row["layout"] = widths_of(Encoder(game, config).layout)
        rows.append(row)
    return rows
