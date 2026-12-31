"""The equal pictures of a board: a mirrored batch is, tensor for tensor, what the encoder makes of
the mirrored position, and nothing a layout does not name is guessed."""

from __future__ import annotations

import json
import random
from dataclasses import fields, replace
from functools import cache
from typing import Any

import pytest
import torch
from areneon_ml.model.batch import Batch, collate
from areneon_ml.model.encoder import Encoder, EncoderConfig, Layout
from areneon_ml.model.mirror import PICTURES, Mirror, MirrorError
from areneon_ml.model.options import read_options

from tests.ml.learner.support import episode_lines
from tests.ml.model.mirrored import mirrored_example
from tests.ml.model.support import SAMPLES, TINY_ENCODER, game

FEATURES = json.loads((SAMPLES / "training-example/valid/battle-features.json").read_text())
FACTS = {
    "candidate_matchup": True,
    "candidate_target": True,
    "history_facts": True,
    "recent_history": True,
}
SET = {k: FEATURES["candidate_features"][k] for k in ("feature_set", "feature_set_hash")}


def config(options: dict[str, Any]) -> EncoderConfig:
    return replace(TINY_ENCODER, options=read_options("encoder", options))


@cache
def positions() -> tuple[dict[str, Any], ...]:
    """Every decision of three stored random games, both seats; game 24 has an Ally Switch."""
    picker = random.Random(3)
    return tuple(
        e for i in (0, 1, 24) for seat in ("p1", "p2") for e in episode_lines(i, seat, picker)
    )


def battles() -> list[dict[str, Any]]:
    return [e for e in positions() if e["observation"]["kind"] == "battle"]


def encoded(encoder: Encoder, examples: list[dict[str, Any]]) -> Batch:
    keys = ("observation", "candidates", "candidate_features")
    return collate([encoder.encode({k: e[k] for k in keys if k in e}) for e in examples])


def differing(a: Batch, b: Batch) -> list[str]:
    found = []
    for field in fields(Batch):
        x, y = getattr(a, field.name), getattr(b, field.name)
        same = torch.equal(x, y) if isinstance(x, torch.Tensor) else x == y
        if not same:
            found.append(field.name)
    return found


@pytest.mark.parametrize("picture", [1, 2, 3])
@pytest.mark.parametrize("options", [{}, FACTS], ids=["plain", "facts"])
def test_a_mirrored_batch_is_the_encoding_of_the_mirrored_position(
    options: dict[str, Any], picture: int
) -> None:
    encoder = Encoder(game(), config(options))
    played = encoded(encoder, battles())
    told = encoded(encoder, [mirrored_example(e, *PICTURES[picture]) for e in battles()])
    assert differing(played, told)  # the control: the pictures are not encoded alike
    mirror = Mirror(encoder.layout)
    assert differing(mirror.mirrored(played, picture), told) == []
    assert differing(mirror.mirrored(told, picture), played) == []


@pytest.mark.parametrize("picture", [1, 2, 3])
def test_the_damage_rows_go_with_the_pokemon_they_are_about(picture: int) -> None:
    encoder = Encoder(game(), config({**FACTS, "candidate_features": SET}))
    played = encoded(encoder, [FEATURES])
    told = encoded(encoder, [mirrored_example(FEATURES, *PICTURES[picture])])
    assert played.cand_num is not None
    assert "cand_num" in differing(played, told)
    assert differing(Mirror(encoder.layout).mirrored(played, picture), told) == []


def test_the_positions_hold_every_kind_of_target_and_place() -> None:
    encoder = Encoder(game(), config(FACTS))
    batch = encoded(encoder, battles())
    target = batch.cand_cat[..., 3]
    assert {8, 9, 11, 12} <= set(target.flatten().tolist())  # both own places and both foes
    names = encoder.layout.mon_num
    used = {n for i, n in enumerate(names) if bool((batch.mon_num[..., i] != 0).any())}
    assert {f"last_target_{side}_{p}" for side in ("own", "opponent") for p in "ab"} <= used


def test_a_position_with_an_ally_switch_is_among_them() -> None:
    lines = {line for e in battles() for line in e["observation"]["log"]}
    assert any(line.startswith("|swap|") for line in lines)


def test_picture_0_is_the_batch_itself() -> None:
    encoder = Encoder(game(), config({}))
    batch = encoded(encoder, battles()[:2])
    assert Mirror(encoder.layout).mirrored(batch, 0) is batch


def test_a_team_preview_order_has_four_equal_orders() -> None:
    encoder = Encoder(game(), config({}))
    batch = encoded(encoder, [e for e in positions() if e["observation"]["kind"] == "preview"])
    mirror = Mirror(encoder.layout)
    assert mirror.mirrored(batch, 0) is batch
    seen = [mirror.mirrored(batch, picture) for picture in range(4)]
    a, b, c, d = batch.team_tok[0, 0].tolist()
    orders = [s.team_tok[0, 0].tolist() for s in seen]
    assert orders == [[a, b, c, d], [b, a, c, d], [a, b, d, c], [b, a, d, c]]
    assert all(differing(batch, s) == ["team_tok"] for s in seen[1:])
    short = replace(batch, team_tok=batch.team_tok[..., :3])
    with pytest.raises(MirrorError, match="two leads and two others"):
        mirror.mirrored(short, 1)


def test_a_layout_with_an_unknown_place_or_with_threat_rows_is_refused() -> None:
    layout = Layout.of(config({}), game())
    with pytest.raises(MirrorError, match="column new_fact_2 may depend on a place"):
        Mirror(replace(layout, mon_num=(*layout.mon_num, "new_fact_2")))
    with pytest.raises(MirrorError, match="column seen_from_b may depend on a place"):
        Mirror(replace(layout, field_num=(*layout.field_num, "seen_from_b")))
    with pytest.raises(MirrorError, match="threat and foe priority rows"):
        Mirror(replace(layout, foe_num=("priority",)))
