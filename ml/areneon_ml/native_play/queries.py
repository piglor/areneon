"""Committed and fresh queries for the R-inv check and the gate benchmarks (ADR-032 §4, §8).

Everything is read from the committed fixtures of the repository (the policy-query samples and
the seeded random-play channels) and encoded by the real encoder; the candidates of the corpus
points are syntactic joint choices (a test input, not a legality oracle) and Team Preview gets
its real 360 orders. "Fresh" queries are seeded random sub-selections of a point's candidates,
so candidate counts, and the padding they need, vary without leaving the corpus.
"""

from __future__ import annotations

import itertools
import json
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from areneon_ml.model.encoder import EncodedQuery, Encoder
from areneon_ml.reducer.reducer import reduce_channel
from areneon_ml.regulation import ACTIVE_FORMAT
from areneon_ml.worker.view import encoder_input

REPO = Path(__file__).resolve().parents[3]
FORMAT_DIR = REPO / "fixtures" / "showdown" / ACTIVE_FORMAT
SAMPLE_DIR = REPO / "fixtures" / "contracts" / "v1" / "policy-query" / "valid"
PREVIEW_ORDERS = [
    "team " + "".join(str(n) for n in order) for order in itertools.permutations(range(1, 7), 4)
]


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


def corpus_views(limit: int | None = None) -> list[dict[str, Any]]:
    """One view per request of the seeded random-play corpus, both seats."""
    views: list[dict[str, Any]] = []
    for path in sorted((FORMAT_DIR / "random").glob("b*.json")):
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
                views.append({"observation": observation, "candidates": candidates_of(body)})
                if limit is not None and len(views) >= limit:
                    return views
    return views


def encode_pool(
    encoder: Encoder, views: list[dict[str, Any]], seed: int, fresh_per_view: int = 1
) -> list[EncodedQuery]:
    """The views encoded, plus ``fresh_per_view`` seeded random candidate sub-selections of each."""
    rng = random.Random(seed)
    pool: list[EncodedQuery] = []
    for view in views:
        # the log reduces once per view: a sub-selection shares its view's observation, so its
        # reduced state is the same one (``encode_reduced`` is ``encode`` for exactly that)
        observation = view["observation"]
        state = reduce_channel(
            observation["player"],
            observation["log"],
            observation["team"]["team"],
            encoder.game.vocabulary,
        )
        pool.append(encoder.encode_reduced(view, state))
        candidates = view["candidates"]
        for _ in range(fresh_per_view):
            size = rng.randint(1, len(candidates))
            chosen = sorted(rng.sample(range(len(candidates)), size))
            pool.append(
                encoder.encode_reduced(
                    {**view, "candidates": [candidates[i] for i in chosen]}, state
                )
            )
    return pool
