"""Committed and fresh queries for the R-inv check and the gate benchmarks (ADR-032 §4, §8).

Everything is read from the committed fixtures of the repository (the policy-query samples and
the seeded random-play channels) and encoded by the real encoder; the candidates of the corpus
points are syntactic joint choices (a test input, not a legality oracle) and Team Preview gets
its real 360 orders. "Fresh" queries are seeded random sub-selections of a point's candidates,
so candidate counts, and the padding they need, vary without leaving the corpus.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from areneon_ml.model.encoder import EncodedQuery, Encoder
from areneon_ml.model.features import reads_arrays
from areneon_ml.model.options import feature_set, sheet_set
from areneon_ml.model.sheet import K_ABILITY, K_ITEM, K_MOVES, K_NATURE, PPM
from areneon_ml.reducer.reducer import reduce_channel
from areneon_ml.reducer.state import BattleState
from areneon_ml.regulation import ACTIVE_FORMAT
from areneon_ml.worker.view import encoder_input

REPO = Path(__file__).resolve().parents[3]
FORMAT_DIR = REPO / "fixtures" / "showdown" / ACTIVE_FORMAT
SAMPLE_DIR = REPO / "fixtures" / "contracts" / "v1" / "policy-query" / "valid"
PREVIEW_ORDERS = [
    "team " + "".join(str(n) for n in order) for order in itertools.permutations(range(1, 7), 4)
]

#: Names for the nature columns of ``sheet_probe``: the encoder hashes a nature's name, so any do.
NATURE_PROBES = [f"probe{n}" for n in range(7)]


def _slot_options(body: dict[str, Any], slot: int) -> list[str]:
    force = body.get("forceSwitch")
    active = body.get("active")
    options = ["pass"] if force and not force[slot] else []
    if force and force[slot]:
        options += [f"switch {n}" for n in range(3, len(body["side"]["pokemon"]) + 1)]
    elif active:
        for n in range(1, len(active[slot]["moves"]) + 1):
            options += [f"move {n}", *(f"move {n} {t}" for t in (1, 2, -1, -2))]
        options += [f"move 1 {t} mega" for t in (1, -1)]
        options += [f"switch {n}" for n in range(3, len(body["side"]["pokemon"]) + 1)]
    return options or ["pass"]


def candidates_of(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Syntactic joint choices of a request (360 orders at Team Preview)."""
    if body.get("teamPreview"):
        orders = PREVIEW_ORDERS
    else:
        orders = [
            f"{a}, {b}"
            for a, b in itertools.product(_slot_options(body, 0)[:9], _slot_options(body, 1)[:9])
        ]
    return [{"choice": order, "pending": number % 7 == 0} for number, order in enumerate(orders)]


def all_candidates_of(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Every distinct syntactic candidate of a request, without the cut of ``candidates_of``.

    A battle request gives the whole product of its slots' options. Team Preview gives its 360
    orders with and without the ``pending`` mark (which the encoder reads), so that its widest
    graph, wider than any real Team Preview, can be filled as well.
    """
    if body.get("teamPreview"):
        return [{"choice": o, "pending": mark} for mark in (False, True) for o in PREVIEW_ORDERS]
    pairs = itertools.product(_slot_options(body, 0), _slot_options(body, 1))
    return [{"choice": f"{a}, {b}", "pending": n % 7 == 0} for n, (a, b) in enumerate(pairs)]


def request_points(lines: list[str]) -> Iterator[tuple[int, dict[str, Any]]]:
    for index, line in enumerate(lines):
        if line.startswith("|request|"):
            body = json.loads(line[len("|request|") :])
            if not body.get("wait"):
                yield index, body


def sample_views() -> list[dict[str, Any]]:
    """The committed policy-query samples, as the encoder reads them (no features or sheets)."""
    views = []
    for name in ("preview", "battle", "battle-tempered", "battle-threshold", "battle-a2"):
        query = json.loads((SAMPLE_DIR / f"{name}.json").read_text(encoding="utf-8"))
        views.append(encoder_input(query))
    return views


def _corpus_files() -> list[Path]:
    return sorted((FORMAT_DIR / "random").glob("b*.json"))


def corpus_digest() -> str:
    """The SHA-256 of the corpus files' names and bytes: what ``graph_queries`` draws from."""
    digest = hashlib.sha256()
    for path in _corpus_files():
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _corpus_points() -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Every request of the corpus, both seats: the player's own observation and the request."""
    for path in _corpus_files():
        battle = json.loads(path.read_text(encoding="utf-8"))
        for player in ("p1", "p2"):
            lines = battle["channels"][player]["lines"]
            for index, body in request_points(lines):
                kind = "preview" if body.get("teamPreview") else "battle"
                observation = {
                    "kind": kind,
                    "player": player,
                    "log": lines[: index + 1],
                    "team": {"team": battle["teams"][player]},
                }
                yield observation, body


def corpus_views(limit: int | None = None) -> list[dict[str, Any]]:
    """One view per request of the seeded random-play corpus, both seats."""
    return [
        {"observation": observation, "candidates": candidates_of(body)}
        for observation, body in itertools.islice(_corpus_points(), limit)
    ]


def sheet_probe(encoder: Encoder, state: BattleState) -> dict[str, Any]:
    """An ``opponent_sheet`` block for a committed query, for an encoder that reads one.

    The committed queries carry no block, and what the start-up checks ask of the network is a
    property of its numbers (a row's answer does not depend on its neighbours), so any block of
    the encoder's shape serves: this one fills every entry column with ids of the engine data that
    differ from slot to slot. It says nothing of any team and never reaches a game's row.
    """
    named = sheet_set(encoder.config.options)
    if named is None:
        raise ValueError("the encoder reads no opponent_sheet")
    game = encoder.game
    items, abilities, moves = (sorted(v.ids) for v in (game.items, game.abilities, game.moves))

    def spread(values: list[str], at: int, k: int) -> list[str]:
        return [values[(at * k + j) % len(values)] for j in range(k)]

    def field(values: list[str], at: int, k: int) -> dict[str, Any]:
        share = PPM // (k + 1)
        entries = [{"id": i, "ppm": share} for i in sorted(spread(values, at, k))]
        return {"source": "predicted", "entries": entries, "other_ppm": PPM - share * k}

    slots = [
        {
            "species": mon.base_species,
            "brought_ppm": PPM * (at + 1) // 7,
            "brought_source": "predicted",
            "item": field(items, at, K_ITEM),
            "ability": field(abilities, at, K_ABILITY),
            "nature": field(NATURE_PROBES, at, K_NATURE),
            "moves": {
                "source": "predicted",
                "entries": [
                    {"id": i, "inclusion_ppm": PPM // 2} for i in sorted(spread(moves, at, K_MOVES))
                ],
                "slots_known": 0,
            },
        }
        for at, mon in enumerate(m for m in state.opponent.roster if not m.phantom)
    ]
    return {"source": {"kind": "belief", "hash": named.feature_set_hash}, "slots": slots}


def rows_probe(encoder: Encoder, view: dict[str, Any]) -> dict[str, Any]:
    """The ``candidate_features`` of a committed query, for an encoder that reads damage rows.

    As ``sheet_probe``: the start-up checks ask whether a row's answer depends on its neighbours, so
    any rows of the encoder's shape serve. Each move of the view's candidates has one for either
    opposing slot, with numbers that differ from row to row, every fifth without a number. They say
    nothing of a real move and never reach a game's row.
    """
    wanted = feature_set(encoder.config.options)
    if wanted is None or reads_arrays(wanted.feature_set):
        raise ValueError("the encoder reads no set of damage rows alone")
    keys = set()
    for candidate in view["candidates"]:
        for slot, part in enumerate(candidate["choice"].split(", ")):
            words = part.split()
            if words[0] == "move":
                keys |= {(slot, int(words[1]), foe, "mega" in words) for foe in (1, 2)}
    rows = []
    for at, (slot, move, target, mega) in enumerate(sorted(keys)):
        key = {"slot": slot, "move": move, "target": target, "mega": mega}
        if at % 5 == 4:  # noqa: PLR2004 (every fifth)
            rows.append({"kind": "unsupported", **key, "reason": "random_effect"})
            continue
        mean = PPM * (at + 1) // (len(keys) + 1)
        spread = {"mean_ppm": mean, "max_ppm": mean + mean // 10, "min_ppm": mean - mean // 10}
        rows.append({"kind": "computed", **key, **spread, "ohko_rolls": at % 17})
    return {
        "feature_set": wanted.feature_set,
        "feature_set_hash": wanted.feature_set_hash,
        "rows": rows,
    }


def _probed(encoder: Encoder) -> bool:
    """Whether the encoder reads something the committed queries do not carry."""
    options = encoder.config.options
    return sheet_set(options) is not None or feature_set(options) is not None


def _reduced(encoder: Encoder, view: dict[str, Any]) -> tuple[dict[str, Any], BattleState]:
    """A committed view as ``encoder`` reads it (with ``sheet_probe`` when it reads an opponent
    sheet and ``rows_probe`` when it reads damage rows, else the very view) and the reduced state of
    its log."""
    observation = view["observation"]
    state = reduce_channel(
        observation["player"],
        observation["log"],
        observation["team"]["team"],
        encoder.game.vocabulary,
    )
    read = view
    if sheet_set(encoder.config.options) is not None:
        read = {**read, "opponent_sheet": sheet_probe(encoder, state)}
    if feature_set(encoder.config.options) is not None:
        read = {**read, "candidate_features": rows_probe(encoder, view)}
    return read, state


def encode_view(encoder: Encoder, view: dict[str, Any]) -> EncodedQuery:
    """One committed view encoded, with the probe blocks of an encoder that reads any."""
    if not _probed(encoder):
        return encoder.encode(view)
    return encoder.encode_reduced(*_reduced(encoder, view))


def encode_pool(
    encoder: Encoder, views: list[dict[str, Any]], seed: int, fresh_per_view: int = 1
) -> list[EncodedQuery]:
    """The views encoded, plus ``fresh_per_view`` seeded random candidate sub-selections of each."""
    rng = random.Random(seed)
    pool: list[EncodedQuery] = []
    for view in views:
        # the log reduces once per view: a sub-selection shares its view's observation, so its
        # reduced state is the same one (``encode_reduced`` is ``encode`` for exactly that)
        read, state = _reduced(encoder, view)
        pool.append(encoder.encode_reduced(read, state))
        candidates = view["candidates"]
        for _ in range(fresh_per_view):
            size = rng.randint(1, len(candidates))
            chosen = sorted(rng.sample(range(len(candidates)), size))
            pool.append(
                encoder.encode_reduced(
                    {**read, "candidates": [candidates[i] for i in chosen]}, state
                )
            )
    return pool


GRAPH_QUERIES = 32  # how many ``graph_queries`` the checks make for each graph


def graph_queries(
    encoders: dict[str, Encoder], widths: Sequence[int], per_graph: int, seed: int
) -> list[EncodedQuery]:
    """``per_graph`` queries for every (role, width) graph, so that a check reaches all of them.

    The corpus' own requests hold at most 81 battle candidates and 360 Team Preview orders, so
    some graphs get no query from ``encode_pool``. Here each query is a request of the corpus with
    a seeded selection of ``all_candidates_of`` whose size belongs to the graph: more than the
    next narrower width, at most its own. Only the player's own view is read, as everywhere in
    this module, and the candidates are a test input, not a legality claim. A request with more
    Pokémon rows than both teams (an Illusion phantom) fits no graph and is passed over.
    """
    points: dict[str, list[tuple[dict[str, Any], list[dict[str, Any]]]]] = {}
    for observation, body in _corpus_points():
        if observation["kind"] in encoders:
            points.setdefault(observation["kind"], []).append(
                (observation, all_candidates_of(body))
            )
    rng = random.Random(seed)
    found: list[EncodedQuery] = []
    for role, encoder in sorted(encoders.items()):
        for low, high in itertools.pairwise((0, *widths)):
            able = [p for p in points.get(role, []) if len(p[1]) > low]
            rng.shuffle(able)
            made = 0
            for observation, candidates in itertools.chain.from_iterable(
                itertools.repeat(able, per_graph)
            ):
                size = rng.randint(low + 1, min(high, len(candidates)))
                chosen = sorted(rng.sample(range(len(candidates)), size))
                query = encode_view(
                    encoder,
                    {
                        "observation": observation,
                        "candidates": [candidates[n] for n in chosen],
                    },
                )
                if query.mon_cat.shape[0] > 2 * encoder.config.max_team:
                    continue
                found.append(query)
                made += 1
                if made == per_graph:
                    break
            if made < per_graph:
                raise ValueError(f"the corpus fills no {role} graph of {high} candidates")
    return found
