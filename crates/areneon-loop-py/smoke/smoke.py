"""Import smoke of the areneon_loop_py extension (ADR-032 L3b).

    python3 smoke.py <dex.json> <teams.txt>

Plays a small plan on the real engine through the exported calls in the order the Python host
uses (`advance`, `wait`, `rows`, `answers`, `apply`), with a uniform policy written into the
pinned answer buffer, and checks the surface, the buffer's address, the records and the
determinism of the run.
"""

import ctypes
import json
import sys
from pathlib import Path

import areneon_loop_py as native

GAMES = 6
SLOTS = 4
THREADS = 2
SCRIPTED_EVERY = 3
SURFACE = {
    "advance",
    "wait",
    "rows",
    "answers",
    "buffer",
    "row_tensors",
    "apply",
    "take_records",
    "stats",
}


def make_plan(pool: int) -> list[tuple[int, str, int, str, list[int], list[str], list[int]]]:
    plan = []
    for i in range(GAMES):
        a, b = i % pool, (i + 1) % pool
        seats = [0, 1] if i % SCRIPTED_EVERY == SCRIPTED_EVERY - 1 else [0, 0]
        seed = f"sodium,{i * 0x9E3779B97F4A7C15 + 1:032x}"
        plan.append((i, seed, 0, f"ledger-{i}", [a, b], [f"team-{a}", f"team-{b}"], seats))
    return plan


def fill(host: native.Host, half: int) -> None:
    """Write the uniform policy's probabilities into the half-wave's pinned buffer, in place."""
    address, length = host.answers(half)
    assert address == host.buffer(half)[0], "answers and buffer name one address"
    out = (ctypes.c_float * length).from_address(address)
    for _role, _bucket, _slot, _seat, _seq, candidates, offset, _row in host.rows(half):
        for i in range(candidates):
            out[offset + i] = 1.0 / candidates


def play(dex: str, teams: list[str], record: str) -> list[str]:
    host = native.Host(dex, teams, make_plan(len(teams)), SLOTS, THREADS, "policy:smoke", record)
    addresses = [host.buffer(half)[0] for half in (0, 1)]
    retired = [False, False]
    for half in (0, 1):
        assert host.advance(half)
    records: list[str] = []
    turn = 0
    while not all(retired):
        half = turn % 2
        turn += 1
        if retired[half]:
            continue
        rows, _answer_len, _live = host.wait(half)
        records += host.take_records()
        if rows:
            fill(host, half)
            host.apply(half)
        else:
            retired[half] = not host.advance(half)
    records += host.take_records()
    assert addresses == [host.buffer(half)[0] for half in (0, 1)], "the buffers never move"
    assert dict(host.stats())["games_finished"] == GAMES
    return sorted(records, key=lambda r: json.loads(r)["plan_index"])


def check_surface(dex: str, teams: list[str]) -> None:
    assert set(native.EXPORTS) == SURFACE | {"new"}
    assert {name for name in dir(native.Host) if not name.startswith("_")} == SURFACE
    host = native.Host(dex, teams, make_plan(len(teams)), SLOTS, THREADS, "policy:smoke", "closed")
    try:
        host.rows(0)
    except native.HostError:
        pass
    else:
        raise AssertionError("rows on an idle half-wave must be refused")
    try:
        host.row_tensors(0)
    except native.HostError:
        pass
    else:
        raise AssertionError("a null observation encodes no rows")
    try:
        native.Host(dex, [], make_plan(1), SLOTS, THREADS, "policy:smoke")
    except ValueError:
        pass
    else:
        raise AssertionError("an empty team pool must be refused")


def main() -> None:
    dex = sys.argv[1]
    teams = [t for t in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines() if t]
    check_surface(dex, teams)
    first = play(dex, teams, "closed")
    assert len(first) == GAMES
    for i, text in enumerate(first):
        record = json.loads(text)
        assert record["plan_index"] == i
        assert record["channels"]["p1"], "branded channels recorded"
        assert record["channels"]["p2"], "branded channels recorded"
        assert record["request_hashes"]["p1"], "the validator's request hashes recorded"
    assert first == play(dex, teams, "closed"), "same plan, same bytes"
    print(f"areneon_loop_py smoke: {GAMES} games, {len(first[0])} bytes in the first record")


if __name__ == "__main__":
    main()
