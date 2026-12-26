"""The statistical tests of the explained classes (``scripts/sweep_explained.py``).

A sweep of a class at its pooled rate must pass, and a class whose rate has doubled must be caught
within a stated number of sweeps. Both are shown with simulated Poisson counts from a seeded
generator (the numbers below are exact for these seeds), at the size of a real sweep (30 shards of
34 battles) and at the pooled rate of the class with the least evidence in the committed file.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path

import pytest

from scripts import sweep_explained as sx

SWEEP = 1020
POOLED_RATE = 2 / 3060  # (1 + 1) / 3,060: choice-lock-after-magic-room
RATES = {"x": POOLED_RATE}
POOLED_RANGES = [(13000, 14020)]


def sweep(number: int, count: int, first: int | None = None) -> dict[str, object]:
    """The record of the ``number``-th sweep of a series, which plays battles of its own."""
    start = 20000 + SWEEP * number if first is None else first
    return {"first": start, "battles": SWEEP, "counts": {"x": count}}


def poisson(rng: random.Random, mean: float) -> int:
    """A Poisson draw (Knuth's product of uniforms: exact for the small means of a sweep)."""
    limit = math.exp(-mean)
    count, product = 0, 1.0
    while True:
        product *= rng.random()
        if product <= limit:
            return count
        count += 1


def sweeps_until_flagged(true_rate: float, seed: int, limit: int) -> int | None:
    """The number of the first sweep of a series that either test flags, or None within limit."""
    rng = random.Random(seed)
    history: list[dict[str, object]] = []
    for number in range(1, limit + 1):
        count = poisson(rng, SWEEP * true_rate)
        record = sweep(number, count)
        flagged = sx.rate_above_pooled(Counter({"x": count}), SWEEP, RATES) or sx.drift(
            history, record, RATES, POOLED_RANGES
        )
        if flagged:
            return number
        history.append(record)
    return None


def test_the_tail_is_the_exact_poisson_tail() -> None:
    assert sx.poisson_upper_tail(0, 3.0) == 1.0
    assert sx.poisson_upper_tail(-2, 3.0) == 1.0
    assert sx.poisson_upper_tail(1, 1.0) == pytest.approx(1 - math.exp(-1))
    assert sx.poisson_upper_tail(3, 2.0) == pytest.approx(1 - math.exp(-2) * (1 + 2 + 2))
    assert sx.poisson_upper_tail(40, 2.0) < 1e-30


def test_a_sweep_at_the_pooled_rate_passes_one_check_in_a_thousand_fails() -> None:
    rng = random.Random(7)
    sweeps = 6000
    failed = sum(
        bool(sx.rate_above_pooled(Counter({"x": poisson(rng, SWEEP * POOLED_RATE)}), SWEEP, RATES))
        for _ in range(sweeps)
    )
    assert failed / sweeps <= 0.002  # the level is 0.001; the seeded run has 1 in 6,000


def test_a_class_whose_rate_doubled_is_caught_within_32_sweeps() -> None:
    series = 400
    flagged = [sweeps_until_flagged(2 * POOLED_RATE, seed, 32) for seed in range(series)]
    assert sum(f is not None for f in flagged) / series >= 0.8  # 332 of 400 with these seeds
    # and a rate at the pooled one is not flagged in most series of that length
    quiet = [sweeps_until_flagged(POOLED_RATE, seed, 32) for seed in range(series)]
    assert sum(f is not None for f in quiet) / series <= 0.05


def test_the_drift_test_sees_a_rate_that_rose_a_little_in_every_sweep() -> None:
    # 15 sweeps of 1,020 battles of their own with 3 each: no sweep is rare on its own, the pool is
    history = [sweep(n, 3) for n in range(14)]
    current = sweep(14, 3)
    assert not sx.rate_above_pooled(Counter({"x": 3}), SWEEP, RATES)
    assert sx.drift(history, current, RATES, POOLED_RANGES)
    # fewer past sweeps pool the ones there are
    assert not sx.drift(history[:1], current, RATES, POOLED_RANGES)
    assert sx.drift([], sweep(0, 0), RATES) == []


def test_a_range_played_again_counts_once() -> None:
    # sixteen runs of the same range, each with the 2 battles a harmless class leaves in a sweep:
    # one sweep gives p = 0.21 and sixteen independent copies of it would give p = 2e-5
    same = [sweep(0, 2, first=30000) for _ in range(15)]
    current = sweep(0, 2, first=30000)
    assert not sx.rate_above_pooled(Counter({"x": 2}), SWEEP, RATES)
    assert sx.drift(same, current, RATES) == []
    # the newest run of a range is the one that counts
    assert sx.distinct_sweeps([sweep(0, 9, first=30000), sweep(0, 1, first=30000)], [])[0][
        "counts"
    ] == {"x": 1}
    # and clean repeats of one range do not hide the growth in the others
    grown = [sweep(n, 3) for n in range(10)]
    clean = [sweep(99, 0, first=40000) for _ in range(10)]
    assert sx.drift([*clean, *grown], sweep(10, 3), RATES)


def test_a_sweep_over_the_pooled_battles_is_left_out() -> None:
    # the pooled evidence read 13000 to 14019: a run of the default range (a pull request) adds
    # nothing, however many battles it shows, and a partial overlap counts as an overlap
    inside = [sweep(0, 3, first=13000) for _ in range(14)]
    partial = sweep(0, 3, first=14019)
    assert sx.drift([*inside, partial], sweep(0, 3, first=13000), RATES, POOLED_RANGES) == []
    # the same records of fresh battles are the drift
    assert sx.drift([sweep(n, 3) for n in range(14)], sweep(14, 3), RATES, POOLED_RANGES)
    # a record that says nothing of its battles cannot be placed and is left out
    legacy = {"battles": SWEEP, "counts": {"x": 3}}
    assert sx.distinct_sweeps([legacy], []) == []


def test_the_committed_evidence_loads_and_a_class_without_it_is_left_out(tmp_path: Path) -> None:
    rates = sx.load_pooled(sx.DEFAULT_CLASSES)
    assert rates
    assert all(0 < r < 0.01 for r in rates.values())
    # every class's evidence is the battles of the listed ranges, nothing else
    ranges = sx.load_pooled_ranges(sx.DEFAULT_CLASSES)
    document = json.loads(sx.DEFAULT_CLASSES.read_text(encoding="utf-8"))
    total = sum(end - first for first, end in ranges)
    assert {c["pooled_battles"] for c in document["classes"]} == {total}
    assert len(ranges) == len({first for first, _ in ranges})
    assert set(rates) <= {name for name, _ in sx.load_classes(sx.DEFAULT_CLASSES)}
    path = tmp_path / "c.json"
    path.write_text(
        json.dumps({"classes": [{"id": "a", "pooled_battles": 10, "pooled_count": 1}, {"id": "b"}]})
    )
    assert sx.load_pooled(path) == {"a": 0.2}
    assert sx.load_pooled_ranges(path) == []
    path.write_text(json.dumps({"classes": [], "pooled_ranges": [[5, 9], [20, 30]]}))
    assert sx.load_pooled_ranges(path) == [(5, 9), (20, 30)]
    path.write_text(json.dumps({"classes": [], "pooled_ranges": [[9, 9]]}))
    with pytest.raises(ValueError, match="pooled_ranges"):
        sx.load_pooled_ranges(path)
    path.write_text(
        json.dumps({"classes": [{"id": "a", "pooled_battles": 10, "pooled_count": 1}, {"id": "b"}]})
    )
    for bad in (
        {"pooled_battles": 10},
        {"pooled_battles": 0, "pooled_count": 0},
        {"pooled_battles": 5, "pooled_count": -1},
    ):
        path.write_text(json.dumps({"classes": [{"id": "a", **bad}]}))
        with pytest.raises(ValueError, match="pooled_battles and pooled_count"):
            sx.load_pooled(path)


def test_main_fails_a_class_above_its_pooled_rate_and_records_the_sweep(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    classes = tmp_path / "classes.json"
    classes.write_text(
        json.dumps(
            {
                "classes": [
                    {
                        "id": "x",
                        "pattern": r"^facts \S+ \d+: x$",
                        "reason": "r",
                        "pooled_battles": 4000,
                        "pooled_count": 3,
                    }
                ]
            }
        )
    )
    quiet, loud, history = tmp_path / "q.txt", tmp_path / "l.txt", tmp_path / "h.jsonl"
    quiet.write_text("facts s000001 1: x\n")
    loud.write_text("".join(f"facts s{n:06d} 1: x\n" for n in range(1, 11)))
    here = ["--battles", "1000", "--first", "50000", "--commit", "abc"]
    assert sx.main([*here, str(quiet), str(classes)]) == 0
    record = 'sweep-record {"first": 50000, "battles": 1000, "commit": "abc", "counts": {"x": 1}}'
    assert record in capsys.readouterr().out
    assert sx.main([*here, str(loud), str(classes)]) == 1
    assert "above the pooled rate: x: 10 in 1000 battles" in capsys.readouterr().out
    # a drift: fourteen earlier sweeps of 1,000 battles with 3 each, and this one with 3 more
    history.write_text(
        "".join(
            f'sweep-record {{"first": {n * 1000}, "battles": 1000, "counts": {{"x": 3}}}}\n'
            for n in range(14)
        )
    )
    two = tmp_path / "t.txt"
    two.write_text("".join(f"facts s{n:06d} 1: x\n" for n in range(1, 4)))
    assert sx.main([*here, str(two), str(classes)]) == 0
    assert sx.main([*here, str(two), str(classes), "--history", str(history)]) == 1
    assert "above the pooled rate: drift x:" in capsys.readouterr().out
