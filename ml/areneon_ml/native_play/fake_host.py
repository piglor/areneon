"""A Python stand-in of the native play host, for the driver's tests and its GPU smoke (L3d).

It has the shape of ``Host::EXPORTS`` in ``crates/areneon-loop/src/host.rs`` (``advance``, ``wait``,
``rows``, ``answers``, ``buffer``, ``apply``, ``take_records``, ``stats``) and the same state
machine per half-wave (idle, running, parked, retired), with the same refusals. Games are scripted:
a plan entry is the list of ``(role, candidate count)`` of its decisions, and the "engine" is the
choice of the largest probability, so a game's record depends on the answers the driver writes into
the half-wave's buffer and on nothing else. No engine, no observation, no hidden information.
"""

from __future__ import annotations

import math
import random
from array import array
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Self

from areneon_ml.model.encoder import EncodedQuery
from areneon_ml.native_play.host import BufferHandle, RowInfo, Waited

HALVES = 2
SUM_TOLERANCE = 1e-3


class FakeHostError(RuntimeError):
    """A call the fake host refuses (the analogue of ``HostError``)."""


@dataclass
class _Game:
    plan_index: int
    decisions: tuple[tuple[str, int], ...]
    cursor: int = 0
    choices: list[int] = field(default_factory=list)


@dataclass
class _Half:
    size: int
    buffer: array[float]
    state: str = "idle"
    slots: list[_Game | None] = field(default_factory=list)
    rows: list[RowInfo] = field(default_factory=list)
    job: tuple[str, Any] | None = None


class FakeHost:
    """Two half-waves over one scripted plan; ``fail_at=(call, n)`` fails the n-th such call."""

    def __init__(
        self,
        plan: Sequence[Sequence[tuple[str, int]]],
        slots: int,
        buckets: Sequence[int],
        fail_at: tuple[str, int] | None = None,
    ) -> None:
        if any(not game for game in plan):
            raise FakeHostError("a game needs at least one decision")
        self.plan = [tuple(game) for game in plan]
        self.buckets = tuple(sorted(buckets))
        self.calls: list[tuple[str, int]] = []
        self.applied_values = 0
        self.last_row_sums: list[float] = []
        self._fail_at = fail_at
        self._counts: dict[str, int] = {}
        self._cursor = 0
        self._records: list[dict[str, Any]] = []
        self._games = 0
        total = min(slots, len(self.plan))
        sizes = [-(-total // HALVES), total // HALVES]
        widest = self.buckets[-1]
        self._halves = [
            _Half(size, array("f", [0.0]) * (size * 2 * widest), "idle" if size else "retired")
            for size in sizes
        ]
        for half in self._halves:
            half.slots = [None] * half.size

    @classmethod
    def from_pool(  # noqa: PLR0913, PLR0917
        cls,
        pool: Sequence[EncodedQuery],
        games: int,
        decisions: int,
        slots: int,
        seed: int,
        buckets: Sequence[int],
        fail_at: tuple[str, int] | None = None,
    ) -> Self:
        """A plan whose decisions are the (role, candidate count) of seeded draws from ``pool``."""
        rng = random.Random(seed)
        shapes = [(q.kind, int(q.pending.shape[0])) for q in pool]
        plan = [
            [shapes[rng.randrange(len(shapes))] for _ in range(decisions)] for _ in range(games)
        ]
        return cls(plan, slots, buckets, fail_at)

    # -- the state machine -----------------------------------------------------------------

    def _enter(self, call: str, half: int, *states: str) -> _Half:
        if not 0 <= half < HALVES:
            raise FakeHostError(f"no half-wave {half}")
        self.calls.append((call, half))
        self._counts[call] = self._counts.get(call, 0) + 1
        if self._fail_at == (call, self._counts[call]):
            raise FakeHostError(f"injected failure in {call}")
        current = self._halves[half]
        if states and current.state not in states:
            raise FakeHostError(f"half {half}: {call} while {current.state}")
        return current

    def states(self) -> tuple[str, str]:
        return (self._halves[0].state, self._halves[1].state)

    def advance(self, half: int) -> bool:
        current = self._enter("advance", half, "idle")
        starts: list[tuple[int, _Game]] = []
        for slot, game in enumerate(current.slots):
            if game is None and self._cursor < len(self.plan):
                starts.append((slot, _Game(self._cursor, self.plan[self._cursor])))
                self._cursor += 1
        if not starts and all(game is None for game in current.slots):
            current.state = "retired"
            return False
        current.job = ("advance", starts)
        current.state = "running"
        return True

    def wait(self, half: int) -> Waited:
        current = self._enter("wait", half, "running")
        assert current.job is not None
        kind, payload = current.job
        current.job = None
        if kind == "advance":
            for slot, game in payload:
                current.slots[slot] = game
        else:
            self._apply(current, payload)
        current.rows = self._describe(current)
        live = sum(game is not None for game in current.slots)
        current.state = "parked" if current.rows else "idle"
        return Waited(
            rows=len(current.rows), answer_len=sum(r.candidates for r in current.rows), live=live
        )

    def _describe(self, current: _Half) -> list[RowInfo]:
        rows: list[RowInfo] = []
        offset = 0
        for slot, game in enumerate(current.slots):
            if game is None:
                continue
            role, candidates = game.decisions[game.cursor]
            fitting = [b for b in self.buckets if candidates <= b]
            if not fitting:
                raise FakeHostError(f"{candidates} candidates out of range of the buckets")
            rows.append(
                RowInfo(role, fitting[0], slot, slot % HALVES, game.cursor, candidates, offset)
            )
            offset += candidates
        return rows

    def _apply(self, current: _Half, answers: list[float]) -> None:
        for row in current.rows:
            game = current.slots[row.slot]
            assert game is not None
            values = answers[row.offset : row.offset + row.candidates]
            game.choices.append(values.index(max(values)))
            game.cursor += 1
            if game.cursor == len(game.decisions):
                self._records.append({"plan_index": game.plan_index, "choices": game.choices})
                self._games += 1
                current.slots[row.slot] = None

    def rows(self, half: int) -> list[RowInfo]:
        return list(self._enter("rows", half, "parked").rows)

    def answers(self, half: int) -> memoryview:
        current = self._enter("answers", half, "parked")
        return memoryview(current.buffer)[: sum(r.candidates for r in current.rows)]

    def buffer(self, half: int) -> BufferHandle:
        if not 0 <= half < HALVES:
            raise FakeHostError(f"no half-wave {half}")
        self.calls.append(("buffer", half))
        address, length = self._halves[half].buffer.buffer_info()
        return BufferHandle(address=address, capacity=length)

    def apply(self, half: int) -> None:
        current = self._enter("apply", half, "parked")
        answers = list(current.buffer[: sum(r.candidates for r in current.rows)])
        sums = [sum(answers[r.offset : r.offset + r.candidates]) for r in current.rows]
        if not all(math.isfinite(a) for a in answers) or any(
            abs(s - 1.0) > SUM_TOLERANCE for s in sums
        ):
            raise FakeHostError("invalid probabilities")
        self.last_row_sums = sums
        self.applied_values += len(answers)
        current.job = ("apply", answers)
        current.state = "running"

    def take_records(self) -> list[dict[str, Any]]:
        taken, self._records = self._records, []
        return taken

    def stats(self) -> dict[str, int]:
        return {"games": self._games}


class PoolQuerySource:
    """Encoded queries by (role, candidate count): what a real observation crate would supply."""

    def __init__(self, pool: Sequence[EncodedQuery]) -> None:
        self._by: dict[tuple[str, int], list[EncodedQuery]] = {}
        for query in pool:
            self._by.setdefault((query.kind, int(query.pending.shape[0])), []).append(query)

    def queries(self, half: int, rows: Sequence[RowInfo]) -> list[EncodedQuery]:
        found = []
        for row in rows:
            candidates = self._by[(row.role, row.candidates)]
            found.append(candidates[row.request_seq % len(candidates)])
        return found
