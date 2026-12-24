"""Working out each slot part once per query changes no tensor and no refusal.

The comparison is with the same encoder told to find no part again, so that every candidate is
worked out in full, and with each candidate encoded in a query of its own.
"""

from __future__ import annotations

import copy
import json
import random
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.model import encoder as encoder_module
from areneon_ml.model.encoder import Encoder, EncoderConfig
from areneon_ml.model.options import read_options

from tests.ml.learner.support import episode_lines
from tests.ml.model.support import SAMPLES, TINY_ENCODER, game
from tests.ml.model.test_sheet import HASH, block

SHEET = {"feature_set": "opponent-sheet/1", "feature_set_hash": HASH}
FACTS = {"candidate_matchup": True, "recent_history": True, "history_facts": True}


def on(**options: Any) -> Encoder:
    config: EncoderConfig = replace(TINY_ENCODER, options=read_options("encoder", options))
    return Encoder(game(), config)


def sample(name: str) -> dict[str, Any]:
    raw = json.loads((Path(SAMPLES) / f"training-example/valid/{name}.json").read_text())
    names = ("observation", "candidates", "candidate_features", "opponent_sheet")
    return {name: raw[name] for name in names if name in raw}


def with_rows(name: str, **more: Any) -> tuple[Encoder, dict[str, Any]]:
    query = sample(name)
    sent = query["candidate_features"]
    wanted = {key: sent[key] for key in ("feature_set", "feature_set_hash")}
    return on(candidate_features=wanted, **more), query


def games(**options: Any) -> list[tuple[Encoder, dict[str, Any]]]:
    encoder = on(**options)
    lines = [line for seat in ("p1", "p2") for line in episode_lines(0, seat, random.Random(1))]
    return [
        (encoder, {**line, "opponent_sheet": block(line)} if "opponent_sheet" in options else line)
        for line in lines
    ]


CASES: dict[str, Callable[[], list[tuple[Encoder, dict[str, Any]]]]] = {
    "plain": games,
    "facts and sheet": lambda: games(**FACTS, opponent_sheet=SHEET),
    "damage rows": lambda: [with_rows("battle-features")],
    "damage rows 2": lambda: [with_rows("battle-features-2", **FACTS)],
    "damage rows 3": lambda: [with_rows("battle-features-3")],
    "outcomes": lambda: [with_rows("battle-features-outcome", **FACTS)],
}


def outcome(encoder: Encoder, query: dict[str, Any]) -> tuple[str, Any]:
    try:
        encoded = encoder.encode(query)
    except Exception as error:
        return (type(error).__name__, str(error))
    return (
        "encoded",
        {
            name: (str(t.dtype), tuple(t.shape), t.contiguous().view(torch.uint8).tolist())
            if t.numel() and t.dim()
            else (str(t.dtype), tuple(t.shape), [])
            for name, t in encoded.tensors().items()
        },
    )


class Alone(encoder_module._Candidates):
    """Finds a part only for the candidate that has just added it: nothing is shared."""

    def find(self, slot: int, text: str | None) -> int | None:
        found = super().find(slot, text)
        return found if found is not None and found >= len(self.rows) else None


class WrongSlot(encoder_module._Candidates):
    """The planted fault: a part is found again in the other slot."""

    def find(self, slot: int, text: str | None) -> int | None:
        found = super().find(slot, text)
        return super().find(1 - slot, text) if found is None else found


def whole(monkeypatch: pytest.MonkeyPatch, kind: type[Any], case: Any) -> tuple[str, Any]:
    with monkeypatch.context() as patch:
        patch.setattr(encoder_module, "_Candidates", kind)
        return outcome(*case)


@pytest.mark.parametrize("name", CASES)
def test_sharing_parts_changes_no_tensor(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for encoder, query in CASES[name]():
        found = outcome(encoder, query)
        assert found[0] == "encoded", found
        assert found == whole(monkeypatch, Alone, (encoder, query))


def test_a_candidate_is_encoded_as_in_a_query_of_its_own() -> None:
    for encoder, query in CASES["facts and sheet"]():
        together = encoder.encode(query)
        for at, candidate in enumerate(query["candidates"]):
            alone = encoder.encode({**query, "candidates": [candidate]})
            for name in ("cand_cat", "cand_tok", "team_tok", "pending"):
                assert torch.equal(getattr(together, name)[at], getattr(alone, name)[0]), name


def test_the_comparison_finds_a_part_taken_from_the_other_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = CASES["facts and sheet"]()
    assert any(outcome(*case) != whole(monkeypatch, WrongSlot, case) for case in cases)


def test_each_part_is_worked_out_once(monkeypatch: pytest.MonkeyPatch) -> None:
    encoder, query = max(CASES["plain"](), key=lambda case: len(case[1]["candidates"]))
    seen: list[tuple[int, Any]] = []
    real = Encoder._part

    def spy(self: Encoder, slot: int, action: Any, *rest: Any) -> Any:
        seen.append((slot, action))
        return real(self, slot, action, *rest)

    monkeypatch.setattr(Encoder, "_part", spy)
    for _ in range(2):  # and again for the next query
        seen.clear()
        encoder.encode(query)
        assert len(seen) == len(set(seen)) < len(query["candidates"])


BAD = (
    "", ", ", "pass", "pass, pass", "pass, pass, pass", "team 1234", "team 1123", "team 12345",
    "team", "move 9, pass", "pass, move 9", "move 1, move 9 1", "switch 9, pass", "pass, switch 9",
    "move 1 9, pass", "move 1 -9, pass", "move 1 1 mega, pass", "Move 1, pass", "move 1,pass",
    "None, None", "pass, x", "x, pass",
)  # fmt: skip


@pytest.mark.parametrize("name", CASES)
def test_a_refusal_is_the_one_of_candidates_worked_out_in_full(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = random.Random(name)
    cases = CASES[name]()
    refused = 0
    for encoder, query in [cases[0], *rng.sample(cases, min(len(cases), 4))]:
        for bad in BAD:
            damaged = copy.deepcopy(query)
            # First, last and in between; and two at once, of which the first is refused.
            for _ in range(rng.choice((1, 2))):
                damaged["candidates"].insert(
                    rng.randint(0, len(damaged["candidates"])),
                    {"choice": rng.choice((bad, bad, rng.choice(BAD))), "pending": False},
                )
            found = outcome(encoder, damaged)
            assert found == whole(monkeypatch, Alone, (encoder, damaged)), bad
            refused += found[0] != "encoded"
    assert refused > len(BAD) // 2


def test_a_turn_choice_after_a_team_order_is_still_of_the_wrong_kind() -> None:
    encoder, query = next(c for c in CASES["plain"]() if c[1]["observation"]["kind"] == "preview")
    for choice in ("pass, pass", "None, None", ", "):
        candidates = [*query["candidates"], {"choice": choice, "pending": False}]
        assert outcome(encoder, {**query, "candidates": candidates})[0] != "encoded"
