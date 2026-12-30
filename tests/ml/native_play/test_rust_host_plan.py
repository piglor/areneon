"""The binding's plan seat codes and stats on the Python side (MC-5, #1538); no module needed."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.native_play.host import DriverError
from areneon_ml.native_play.rust_host import (
    RETIRED_ADVANCE,
    SEAT_ACTOR_RULE,
    SEAT_DAMAGE_AWARE,
    SEAT_POLICY,
    SEAT_RANDOM_LEGAL,
    STATS_FIELDS,
    BindingHostError,
    BindingShapeError,
    PlanEntry,
    PlanError,
    RustHostPort,
    plan_row,
)

REPO = Path(__file__).resolve().parents[3]


def row(seats: tuple[int, int], baseline_seed: int | None) -> Any:
    return plan_row(
        PlanEntry(
            index=3,
            seed="sodium,00",
            attempt=0,
            ledger_hash="ledger",
            team_indices=(0, 1),
            team_hashes=("a", "b"),
            seats=seats,
            baseline_seed=baseline_seed,
        )
    )


def test_seat_codes_are_the_bindings() -> None:
    assert (SEAT_POLICY, SEAT_ACTOR_RULE, SEAT_RANDOM_LEGAL, SEAT_DAMAGE_AWARE) == (0, 1, 2, 3)


def test_a_plan_row_is_the_bindings_eight_tuple() -> None:
    assert row((0, 2), 77) == (3, "sodium,00", 0, "ledger", [0, 1], ["a", "b"], [0, 2], 77)
    assert row((0, 1), None)[7] is None
    assert row((2, 2), 0)[7] == 0  # a zero seed is a seed


def test_an_unknown_seat_code_is_refused_stating_the_rule() -> None:
    with pytest.raises(PlanError, match="0, 1, 2 or 3") as caught:
        row((0, 4), None)
    assert isinstance(caught.value, DriverError)
    with pytest.raises(PlanError, match="0, 1, 2 or 3"):
        row((-1, 0), None)


def test_a_baseline_seed_is_given_exactly_when_a_seat_is_random_legal() -> None:
    for seats, seed in [((0, 2), None), ((0, 1), 5), ((0, 0), 5), ((2, 2), None)]:
        with pytest.raises(PlanError, match="exactly when a seat is 2"):
            row(seats, seed)


def test_a_baseline_seed_is_an_unsigned_32_bit_integer() -> None:
    for bad in (-1, 2**32, True, 1.5):
        with pytest.raises(PlanError, match="32-bit"):
            row((0, 2), bad)  # type: ignore[arg-type]
    assert row((0, 2), 2**32 - 1)[7] == 2**32 - 1


class Stub:
    def __init__(self, pairs: list[tuple[str, Any]]) -> None:
        self.pairs = pairs

    def stats(self) -> list[tuple[str, Any]]:
        return self.pairs


def test_stats_come_back_as_the_documented_integer_fields() -> None:
    pairs = [(name, i) for i, name in enumerate(STATS_FIELDS)]
    got = RustHostPort(Stub(pairs)).stats()
    assert list(got) == list(STATS_FIELDS)
    assert {"engine_ns", "reducer_encoder_ns", "sampler_ns", "sheet_build_ns"} <= set(STATS_FIELDS)
    assert len(STATS_FIELDS) == 13


def test_stats_of_another_shape_are_refused() -> None:
    full = [(name, 1) for name in STATS_FIELDS]
    for bad in (
        full[:-1],
        [*full, ("extra", 1)],
        [*full[:-1], ("engine_ns", 1)],
        [*full[:-1], (full[-1][0], 1.5)],
        [*full[:-1], (full[-1][0], -1)],
        [*full[:-1], (full[-1][0], True)],
    ):
        with pytest.raises(BindingShapeError):
            RustHostPort(Stub(bad)).stats()


def test_the_field_list_is_the_rust_one_and_the_docs() -> None:
    core = (REPO / "crates" / "areneon-loop-py" / "src" / "core.rs").read_text(encoding="utf-8")
    body = core[core.index("pub fn stats_pairs") :]
    body = body[: body.index("\n}\n")]
    assert tuple(re.findall(r'\("(\w+)", stats\.', body)) == STATS_FIELDS
    docs = (REPO / "docs" / "architecture" / "native-loop.md").read_text(encoding="utf-8")
    for name in STATS_FIELDS:
        assert f"`{name}`" in docs


class HostError(Exception):
    """Named as the binding's exception is (``_stated`` goes by the class name)."""


class Halves:
    """A host whose half 1 has no games (one slot in all): its ``advance`` is refused as retired."""

    def __init__(self) -> None:
        self.calls: list[int] = []

    def advance(self, half: int) -> bool:
        self.calls.append(half)
        if half == 1:
            raise HostError("half 1: advance while retired")
        return True


def test_a_half_wave_with_no_games_is_retired_from_the_start_not_an_error() -> None:
    # a wave of 1 or 2 games has one slot: the host builds half 1 retired and refuses calls on it
    port = RustHostPort(Halves())
    assert port.advance(0) is True
    assert port.advance(1) is False


def test_only_the_first_advance_of_a_half_wave_may_find_it_retired() -> None:
    port = RustHostPort(Halves())
    assert port.advance(1) is False
    with pytest.raises(BindingHostError, match="advance while retired"):
        # a second advance of a retired half-wave is a driver defect, not a start-up retirement
        port.advance(1)


def test_another_refusal_of_the_first_advance_is_still_an_error() -> None:
    class Refusing:
        def advance(self, half: int) -> bool:
            raise HostError(f"half {half}: advance while parked")

    with pytest.raises(BindingHostError, match="advance while parked"):
        RustHostPort(Refusing()).advance(1)


def test_the_retired_advance_message_is_the_rust_one() -> None:
    # the binding has no typed error for this: a wording change in host.rs must fail here, loudly
    source = (REPO / "crates" / "areneon-loop" / "src" / "host.rs").read_text(encoding="utf-8")
    assert 'write!(f, "half {half}: {call} while {state}")' in source
    assert 'Self::Retired => "retired"' in source
    assert 'other => return Err(self.refuse(half, other, "advance"))' in source
    assert RETIRED_ADVANCE.format(half=1) == "half 1: advance while retired"
