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
POOLED_RATE = 4 / 4020  # (3 + 1) / 4,020: unknown-still-then-fail
RATES = {"x": POOLED_RATE}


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
        counts = Counter({"x": count})
        flagged = sx.rate_above_pooled(counts, SWEEP, RATES) or sx.drift(
            history, counts, SWEEP, RATES
        )
        if flagged:
            return number
        history.append({"battles": SWEEP, "counts": {"x": count}})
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
    assert sum(f is not None for f in flagged) / series >= 0.95
    # and a rate at the pooled one is not flagged in most series of that length
    quiet = [sweeps_until_flagged(POOLED_RATE, seed, 32) for seed in range(series)]
    assert sum(f is not None for f in quiet) / series <= 0.05


def test_the_drift_test_sees_a_rate_that_rose_a_little_in_every_sweep() -> None:
    # 4 sweeps of 1,020 battles with the count the pooled rate gives once, and then 3 each: no sweep
    # is rare on its own, the pool of 16 is
    history = [{"battles": SWEEP, "counts": {"x": 3}} for _ in range(14)]
    counts = Counter({"x": 3})
    assert not sx.rate_above_pooled(counts, SWEEP, RATES)
    assert sx.drift(history, counts, SWEEP, RATES)
    # fewer past sweeps pool the ones there are
    assert not sx.drift(history[:1], counts, SWEEP, RATES)
    assert sx.drift([], Counter(), SWEEP, RATES) == []


def test_the_committed_evidence_loads_and_a_class_without_it_is_left_out(tmp_path: Path) -> None:
    rates = sx.load_pooled(sx.DEFAULT_CLASSES)
    assert rates
    assert all(0 < r < 0.01 for r in rates.values())
    assert set(rates) <= {name for name, _ in sx.load_classes(sx.DEFAULT_CLASSES)}
    path = tmp_path / "c.json"
    path.write_text(
        json.dumps({"classes": [{"id": "a", "pooled_battles": 10, "pooled_count": 1}, {"id": "b"}]})
    )
    assert sx.load_pooled(path) == {"a": 0.2}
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
                        "max_battles_per_1000": 50,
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
    assert sx.main(["--battles", "1000", str(quiet), str(classes)]) == 0
    assert 'sweep-record {"battles": 1000, "counts": {"x": 1}}' in capsys.readouterr().out
    assert sx.main(["--battles", "1000", str(loud), str(classes)]) == 1
    assert "above the pooled rate: x: 10 in 1000 battles" in capsys.readouterr().out
    # a drift: fourteen earlier sweeps of 1,000 battles with 3 each, and this one with 3 more
    history.write_text(
        "".join('sweep-record {"battles": 1000, "counts": {"x": 3}}\n' for _ in range(14))
    )
    two = tmp_path / "t.txt"
    two.write_text("".join(f"facts s{n:06d} 1: x\n" for n in range(1, 4)))
    assert sx.main(["--battles", "1000", str(two), str(classes)]) == 0
    assert sx.main(["--battles", "1000", str(two), str(classes), "--history", str(history)]) == 1
    assert "above the pooled rate: drift x:" in capsys.readouterr().out
