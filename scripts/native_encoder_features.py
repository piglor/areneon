"""The ``candidate_features`` gate of the native encoder (ADR-033 steps A6 and A5b).

The feature sets are ``probe-outcome/1`` (A6) and ``probe-damage/1`` and ``/2`` (A5b).

``uv run python -m scripts.native_encoder_features`` writes ``fixtures/native-observation/
encoder-view/features/``:

* ``rows.json``: the ``candidate_features`` of every query of the gate's decision jobs (the A1
  and A2 forms of ``a2-pairs.json`` and the golden choice corpus), as ``synthesize`` builds them
  from the query's own channel and candidates;
* ``cases-damage/``: the hand-written cases of the two damage sets (the arrays a set does not read,
  the arrays it lacks, a reason the set lacks, a query of another set), run under the damage sets
  only; ``cases/`` is run under the ``probe-outcome/1`` sets only;
* ``<set>.json`` for each set of ``FEATURE_SETS``: the set's options, ``encoder_version`` and
  column widths, and the SHA-256 of the JCS record of each query of each job (the per-tensor
  SHA-256 and the whole-query digest in one record) and of the same jobs read as ``value_only``
  queries (which an encoder that reads rows refuses).

The jobs: every channel of every channel corpus, both seats (each decision as a query with no
candidates and empty rows), the pairs and choice jobs with the rows of ``rows.json``, and the
hand-written cases of ``features/cases/`` (rows written out in the file, for the reader's every
branch).

**The damage sets read the outcome set's rows.** ``rows.json`` holds the ``probe-outcome/1`` object
of each query; ``for_set`` turns it into the ``probe-damage/1`` object (the rows alone) or the
``probe-damage/2`` object (the rows and the four arrays), with the one reason those sets lack,
``history_unknown``, replaced by ``random_effect``: the rule that decides *which* rows exist is the
same for the three sets (the reference's), and the two sides read the same transformation.

**The rows are synthetic.** The real rows are the TS probe service's answers on assumed opponent
sets; the gate needs the encoder's reading of rows, not the probe, so ``synthesize`` places the rows
the reference encoder asks for and gives each a deterministic value derived from its key: damage
rows, threats, speeds, priorities and outcome branches, a share of each unsupported with a closed
reason (the contract's enums). The values only have to be varied, in range and the same for both
sides; the rule that decides *which* rows exist is the reference encoder's own (a Status move needs
no row, a spread move one per living foe, a switch-in a speed row), so a query it would refuse for a
missing row is refused here too and the two sides agree on the refusal.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from areneon_ml.model.candidates import SLOTS, parse_choice
from areneon_ml.model.encoder import Encoder, encoder_version
from areneon_ml.model.features import FOE_SPREAD_TARGET_TYPES
from areneon_ml.model.gamedata import RESERVED, GameData
from areneon_ml.model.options import read_options
from areneon_ml.reducer.reducer import ChannelReducer

from scripts import native_encoder_gate as gate
from scripts import native_reducer_gate as reducer_gate
from scripts.native_encoder_options import HASH, config_with, widths_of
from scripts.native_encoder_subset import HARNESS_CONFIG, Mode

FEATURES_DIR = gate.GATE_DIR / "features"
CASES_DIR = FEATURES_DIR / "cases"
DAMAGE_CASES_DIR = FEATURES_DIR / "cases-damage"
SET = "probe-outcome/1"
DAMAGE_1 = "probe-damage/1"
DAMAGE_2 = "probe-damage/2"
OUTCOME = {"candidate_features": {"feature_set": SET, "feature_set_hash": HASH}}
DAMAGE_ONE = {"candidate_features": {"feature_set": DAMAGE_1, "feature_set_hash": HASH}}
DAMAGE_TWO = {"candidate_features": {"feature_set": DAMAGE_2, "feature_set_hash": HASH}}
ARRAYS = ("threats", "speeds", "own_priorities", "foe_priorities")
# The sets of the gate: file stem, options. The lineage's combination is the second.
FEATURE_SETS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("outcome", OUTCOME),
    (
        "matchup-recent-history-outcome",
        {
            "candidate_matchup": True,
            "recent_history": True,
            "history_facts": True,
            **OUTCOME,
        },
    ),
    (
        "matchup-target-recent-history-outcome",
        {
            "candidate_matchup": True,
            "candidate_target": True,
            "recent_history": True,
            "history_facts": True,
            **OUTCOME,
        },
    ),
    ("damage-1", DAMAGE_ONE),
    ("damage-2", DAMAGE_TWO),
    (
        "matchup-target-recent-history-damage-2",
        {
            "candidate_matchup": True,
            "candidate_target": True,
            "recent_history": True,
            "history_facts": True,
            **DAMAGE_TWO,
        },
    ),
)
DAMAGE_REASONS = ("query_kind", "random_effect", "scenario_rule_table", "history_unknown")
ALL_REASONS = (
    "query_kind",
    "random_effect",
    "scenario_rule_table",
    "unqueueable",
    "fractional_priority",
    "history_unknown",
)
PPM = 1_000_000
# The move an unrevealed foe is assumed to use in the one assumed branch of a part.
ASSUMED = "protect"


def _hash(*key: object) -> int:
    return int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], "big")


def _unsupported(h: int, reasons: tuple[str, ...]) -> str | None:
    """A closed reason for about one row in nine, else None."""
    return reasons[(h >> 8) % len(reasons)] if h % 9 == 0 else None


def _damage(key: tuple[object, ...]) -> dict[str, Any]:
    h = _hash("damage", *key)
    low, mid, high = sorted(((h >> shift) % (PPM + 1)) for shift in (8, 24, 40))
    reason = _unsupported(h, DAMAGE_REASONS)
    if reason is not None:
        return {"kind": "unsupported", "reason": reason}
    rolls = None if (h >> 3) % 3 == 0 else (h >> 12) % 17
    return {
        "kind": "computed",
        "mean_ppm": mid,
        "max_ppm": high,
        "min_ppm": low,
        "ohko_rolls": rolls,
    }


def _priority(key: tuple[object, ...]) -> dict[str, Any]:
    h = _hash("priority", *key)
    reason = _unsupported(h, ALL_REASONS)
    if reason is not None:
        return {"kind": "unsupported", "reason": reason}
    return {"kind": "computed", "priority": (h >> 8) % 13 - 7}


def _speed(key: tuple[object, ...]) -> dict[str, Any]:
    h = _hash("speed", *key)
    reason = _unsupported(h, ALL_REASONS)
    if reason is not None:
        return {"kind": "unsupported", "reason": reason}
    return {"kind": "computed", "relation": ("own_first", "tie", "foe_first")[(h >> 8) % 3]}


def _outcome(key: tuple[object, ...]) -> dict[str, Any]:
    h = _hash("outcome", *key)
    reason = _unsupported(h, DAMAGE_REASONS)
    if reason is not None:
        return {"kind": "unsupported", "reason": reason}
    kind = ("passes", "fails", "chance")[(h >> 8) % 3]
    pre = {"passes": PPM, "fails": 0}.get(kind, (h >> 16) % (PPM - 1) + 1)
    hit = PPM if (h >> 4) % 2 == 0 else (h >> 28) % (PPM + 1)
    return {
        "kind": "computed",
        "precondition": kind,
        "precondition_ppm": pre,
        "hit_ppm": hit,
        "success_ppm": pre * hit // PPM,
    }


def _state(encoder: Encoder, query: dict[str, Any]) -> Any:
    """The reduced state and the request of a query, or None when the reference cannot read them."""
    observation = query["observation"]
    try:
        reducer = ChannelReducer(
            observation["player"], observation["team"]["team"], encoder.game.vocabulary
        )
        for line in observation["log"]:
            reducer.feed(line)
        last = next((x for x in reversed(observation["log"]) if x.startswith("|request|")), None)
        return reducer.state, encoder._request(reducer.state, last)
    except Exception:
        return None


def synthesize(  # noqa: PLR0912, PLR0915
    encoder: Encoder, query: dict[str, Any]
) -> dict[str, Any] | None:
    """The ``candidate_features`` a ``probe-outcome/1`` query of ``query``'s channel and candidates
    carries, or None when the channel is not one the reference reads."""
    read = _state(encoder, query)
    features: dict[str, Any] = {
        "feature_set": SET,
        "feature_set_hash": HASH,
        "rows": [],
        "threats": [],
        "speeds": [],
        "own_priorities": [],
        "foe_priorities": [],
        "outcomes": [],
    }
    if read is None:
        return None
    state, request = read
    if query["observation"]["kind"] == "preview" or not query["candidates"]:
        return features
    game = encoder.game
    alive = [loc for loc in range(1, SLOTS + 1) if encoder._foe_alive(state, loc)]
    parts: set[tuple[int, int, int | None, bool]] = set()
    variants: set[tuple[int, bool]] = set()
    for candidate in query["candidates"]:
        parsed = parse_choice(candidate["choice"])
        for slot, action in enumerate(parsed.slots):
            if action.index is None:
                continue
            if action.kind == "move":
                mega = action.event == "mega"
                parts.add((slot, action.index, action.target, mega))
                variants.add((slot, mega))
            elif action.kind == "switch":
                variants.add((action.index - 1, False))
    spread = FOE_SPREAD_TARGET_TYPES
    rows: dict[tuple[int, int, int, bool], dict[str, Any]] = {}
    own_priorities: dict[tuple[int, int, bool], dict[str, Any]] = {}
    for slot, index, target, mega in sorted(parts, key=lambda p: (p[0], p[1], p[2] or 0, p[3])):
        moves = request.moves[slot] if slot < len(request.moves) else []
        if index > len(moves):
            continue
        move = moves[index - 1]
        own_priorities[(slot, index, mega)] = {
            "slot": slot,
            "move": index,
            "mega": mega,
            **_priority(("own", slot, index, mega)),
        }
        if move >= RESERVED and game.move_status[move]:
            continue
        if target is not None:
            places = [target] if target in alive else []
        else:
            kind = request.targets[slot][index - 1] if slot < len(request.targets) else None
            places = alive if kind in spread else []
        for loc in places:
            rows[(slot, index, loc, mega)] = {
                "slot": slot,
                "move": index,
                "target": loc,
                "mega": mega,
                **_damage(("row", slot, index, loc, mega)),
            }
    speeds = [
        {"own": own, "mega": mega, "foe": loc, **_speed((own, mega, loc))}
        for own, mega in sorted({*variants, *((p, False) for p in range(len(request.order)))})
        for loc in alive
    ]
    foe_moves: dict[int, list[str]] = {}
    for loc in alive:
        letters = sorted(state.opponent.slots)
        mon = state.opponent.roster[state.opponent.slots[letters[loc - 1]]]
        foe_moves[loc] = sorted(m for m in set(mon.moves_revealed) if m in game.moves.index)
    foe_priorities = [
        {"foe": loc, "move": name, **_priority(("foe", loc, name))}
        for loc in alive
        for name in foe_moves[loc]
    ]
    threats = []
    for own, mega in sorted(variants):
        for loc in alive:
            for name in foe_moves[loc]:
                if game.move_status[game.moves.index[name]]:
                    continue
                threats.append(
                    {
                        "own": own,
                        "mega": mega,
                        "foe": loc,
                        "move": name,
                        **_damage(("threat", own, mega, loc, name)),
                    }
                )
    outcomes = []
    for slot, index, target, mega in sorted(parts, key=lambda p: (p[0], p[1], p[2] or 0, p[3])):
        if not alive or (target is not None and target > 0 and target not in alive):
            continue
        actor = request.order[slot] if slot < len(request.order) else None
        if actor is None or state.own.roster[actor].fainted:
            continue
        location = target if target is not None and target > 0 else alive[0]
        names = foe_moves[location][:4] or [ASSUMED]
        key = (slot, index, target or 0, mega)
        for kind, foe_move in [("switch", None), *(("move", name) for name in names)]:
            outcomes.append(
                {
                    "slot": slot,
                    "move": index,
                    "target": target or 0,
                    "mega": mega,
                    "action": kind,
                    "foe_move": foe_move,
                    "assumed": not foe_moves[location] and foe_move is not None,
                    **_outcome((*key, kind, foe_move)),
                }
            )
    features["rows"] = [rows[k] for k in sorted(rows, key=lambda k: (k[0], k[1], k[2], k[3]))]
    features["threats"] = threats
    features["speeds"] = speeds
    features["own_priorities"] = [own_priorities[k] for k in sorted(own_priorities)]
    features["foe_priorities"] = foe_priorities
    features["outcomes"] = outcomes
    return features


def set_of(source: dict[str, Any]) -> str:
    """The feature set a set of the gate names."""
    return str(source["candidate_features"]["feature_set"])


def _without_history_unknown(row: dict[str, Any]) -> dict[str, Any]:
    return {**row, "reason": "random_effect"} if row.get("reason") == "history_unknown" else row


def for_set(features: dict[str, Any] | None, name: str) -> dict[str, Any] | None:
    """The ``candidate_features`` of a query under the feature set ``name``, from its
    ``probe-outcome/1`` object: the same rows (and arrays) of the set, no outcomes, and no reason
    the damage sets lack."""
    if features is None or name == SET:
        return features
    names = ARRAYS if name == DAMAGE_2 else ()
    out: dict[str, Any] = {
        "feature_set": name,
        "feature_set_hash": features["feature_set_hash"],
        "rows": [_without_history_unknown(r) for r in features["rows"]],
    }
    for array in names:
        out[array] = [_without_history_unknown(r) for r in features[array]]
    return out


def decision_queries(
    format_dir: Path | None = None,
) -> Iterator[tuple[str, str, list[dict[str, Any]]]]:
    """The decision jobs: (job key, rows key, queries): the A1 and A2 forms of the pairs
    file and each golden choice case, of ``format_dir``'s captures (default: the active one)."""
    pairs_file, choices_dir, choice_channels = (
        (gate.PAIRS_FILE, gate.CHOICES_DIR, gate.CHOICE_CHANNELS)
        if format_dir is None
        else gate.decision_files(format_dir)
    )
    pairs = gate._read(pairs_file)
    for side in ("a1", "a2"):
        yield (
            f"{gate.relative(pairs_file)}|{side}",
            f"pairs-{side}",
            gate.pair_queries(pairs, side),
        )
    channels = gate._read(choice_channels)
    for path in sorted(choices_dir.glob("*.json")):
        case = gate._read(path)
        query = gate.choice_query(case, channels[path.name]["lines"])
        yield f"{gate.relative(path)}|{case['player']}", f"choice-{path.stem}", [query]


def synthesized(
    encoder: Encoder, format_dir: Path | None = None
) -> dict[str, list[dict[str, Any] | None]]:
    """The rows of every query of the decision jobs, by rows key."""
    return {
        rows_key: [synthesize(encoder, q) for q in queries]
        for _, rows_key, queries in decision_queries(format_dir)
    }


def with_rows(
    queries: list[dict[str, Any]], rows: list[dict[str, Any] | None]
) -> list[dict[str, Any]]:
    out = []
    for query, found in zip(queries, rows, strict=True):
        row = dict(query)
        if found is not None:
            row["candidate_features"] = found
        out.append(row)
    return out


def jobs(
    rows: dict[str, list[dict[str, Any] | None]],
    name: str = SET,
    format_dir: Path | None = None,
) -> Iterator[gate.Job]:
    """Every job of the feature gate under the feature set ``name``: the channel corpora, the
    decision jobs with their rows and the hand-written cases of the set."""
    for key, channel, run in gate.jobs(format_dir=format_dir):
        if channel:
            yield key, channel, run
    for key, rows_key, queries in decision_queries(format_dir):
        found = [for_set(item, name) for item in rows[rows_key]]
        yield key, False, gate._queries_run(with_rows(queries, found))
    for path in sorted((CASES_DIR if name == SET else DAMAGE_CASES_DIR).glob("*.json")):
        yield (
            f"{gate.relative(path)}|q",
            False,
            gate._queries_run(gate.case_queries(gate._read(path))),
        )


def feature_expected(
    stem: str, source: dict[str, Any], game: GameData, rows: dict[str, Any]
) -> dict[str, Any]:
    """The file of one feature set: its identity and the digest of each record of every job, plain
    and (for a job with queries of its own) as ``value_only`` queries."""
    config = config_with(HARNESS_CONFIG, read_options("encoder", source))
    encoder = Encoder(game, config)
    records: dict[str, Any] = {}
    value_only: dict[str, Any] = {}
    for key, channel, run in jobs(rows, set_of(source)):
        records[key] = [[r["index"], gate._digest(r)] for r in run(encoder, Mode(digests=True))]
        if not channel:
            only = run(encoder, Mode(value_only=True, digests=True))
            value_only[key] = [[r["index"], gate._digest(r)] for r in only]
    return {
        "data_class": "synthetic",
        "name": stem,
        "options": source,
        "encoder_version": encoder_version(game, config),
        "layout": widths_of(encoder.layout),
        "records": records,
        "value_only": value_only,
    }


def build() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """``rows.json`` and the file of each feature set."""
    game = GameData.from_table(gate._read(reducer_gate.ENGINE_FILE))
    encoder = Encoder(game, config_with(HARNESS_CONFIG, read_options("encoder", OUTCOME)))
    rows = synthesized(encoder)
    document = {"data_class": "synthetic", "rows": rows}
    files = {stem: feature_expected(stem, source, game, rows) for stem, source in FEATURE_SETS}
    return document, files


def write() -> dict[str, int]:
    document, files = build()
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    (FEATURES_DIR / "rows.json").write_text(
        json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    for stem, body in files.items():
        (FEATURES_DIR / f"{stem}.json").write_text(
            json.dumps(body, separators=(",", ":")) + "\n", encoding="utf-8"
        )
    return {
        "sets": len(files),
        "records": sum(len(v) for body in files.values() for v in body["records"].values()),
    }


if __name__ == "__main__":
    print(json.dumps(write()), file=sys.stderr)
