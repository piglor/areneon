"""``python -m areneon_ml.loop.pair_tests``: may this learned pair play a full-tier campaign?

Three tests of one committed pair, on what other commands have already played; no game is played
here (``docs/native-pair-tests.md`` gives the commands):

* **T1**, the network health check of the pair's generation raises no alarm for either network;
* **T2**, the pair beats its own generation 0 in sampled play: the one-sided 95% lower bound of its
  score, over the pairs of an evaluation's ``anchor-g0-sample`` match, is above the mark;
* **T3**, it does not play at random: how often each move is used differs from random-legal play by
  at least the mark (total variation distance over campaign battles), while the scripted players
  stay below theirs among themselves.

The marks are the versioned rule's (``config/differential``); they are not options. The figures go
to ``--out`` as a ``pair-tests/1`` document, which the campaign's ledger step reads and judges
again. Each test names what it was computed from by SHA-256: the health report (written beside
``--out`` as ``*.health.json``), the evaluation record and every shard. The ledger step checks
these when it is given the files. A test that cannot be measured is left out of the document,
named on stderr, and not passed.

The rule may name one pair, with its one measured figure, that may play although it misses T3's
distance (``pair_exception``). T3 is then still reported as missed, and also as allowed.

Exit status: 0 all passed, 1 at least one not passed, 2 the request itself is wrong, 3 not passed
but every test missed is allowed by the rule for this pair.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs

from areneon_ml.inspector.checkpoint_health import HealthError, check_run
from areneon_ml.loop.native_check_rule import NativeCheckRuleError, load_native_check_rule
from areneon_ml.loop.pair_identity import PairIdentityError, pair_identity
from areneon_ml.progress.records import ProgressRecordError, read_progress_record
from areneon_ml.progress.stats import bootstrap_stream_key, match_pair_scores, pair_interval
from areneon_ml.reducer.errors import ReducerError

FORMAT = "pair-tests/1"
PPM = 1_000_000
#: The one-sided 95% bound: the 5% order statistic of the resamples.
ONE_SIDED_TAIL_PERMILLE = 50
START_MATCH = "anchor-g0-sample"
RANDOM_PLAY = "random-legal"
PAIR = "pair"
#: The exit status of a pair that did not pass and that the rule allows by name.
ALLOWED = 3


class PairTestsError(ValueError):
    """One test cannot be measured from what was given. The message states the rule."""


# ---- T1 ----


def health(
    run_dir: Path, generation: int, engine_data: Path | None, report_file: Path
) -> dict[str, Any]:
    """The check's alarms; its report goes to ``report_file``, as its own command prints it but
    with each alarm as its fixed word alone, so that the file holds no free text."""
    try:
        report = check_run(run_dir, generation, engine_data=engine_data)
    except HealthError as error:
        raise PairTestsError(f"T1: {error}") from error
    except ReducerError as error:  # its message holds a line of a stored game: not repeated
        raise PairTestsError("T1: a stored decision cannot be read by the check") from error
    alarms = {role.role: bool(role.alarms) for role in report.roles}
    shown = report.as_dict()
    for role in shown["roles"].values():
        role["alarms"] = [alarm["check"] for alarm in role["alarms"]]
    written = json.dumps(shown, sort_keys=True).encode() + b"\n"
    report_file.write_bytes(written)
    return {
        "preview_alarm": alarms["preview"],
        "battle_alarm": alarms["battle"],
        "report_sha256": hashlib.sha256(written).hexdigest(),
    }


# ---- T2 ----


def strength(record_file: Path, identity: Mapping[str, Any]) -> dict[str, Any]:
    """The lower bound of this very pair's sampled score against its run's generation 0."""
    try:
        raw = record_file.read_bytes()
        record = read_progress_record(json.loads(raw))
    except (OSError, ValueError, ProgressRecordError) as error:
        raise PairTestsError("T2: the evaluation record cannot be read") from error
    own = (record["run_config_hash"], record["generation"], record["checkpoints"])
    if own != (identity["run_config_hash"], identity["generation"], identity["checkpoints"]):
        raise PairTestsError("T2: the evaluation is of another run, generation or pair")
    match = next((m for m in record["matches"] if m["match_id"] == START_MATCH), None)
    if match is None or match["policy_id"] != identity["policy_id"]:
        raise PairTestsError(f"T2: the evaluation has no {START_MATCH} match of this pair")
    key = bootstrap_stream_key(record["run_id"], record["generation"], f"match:{START_MATCH}")
    scores = match_pair_scores(record, START_MATCH)
    bound = pair_interval(scores, key, tail_permille=ONE_SIDED_TAIL_PERMILLE)
    return {
        "games": match["games"],
        "score_lower_bound_ppm": bound.low_ppm,
        "record_sha256": hashlib.sha256(raw).hexdigest(),
    }


# ---- T3 ----


def _lines(shards: Iterable[Path], hashes: list[str]) -> Iterable[dict[str, Any]]:
    """Every line; ``hashes`` gets each shard's SHA-256, of the very bytes the lines came from."""
    for shard in shards:
        digest = hashlib.sha256()
        try:
            with shard.open("rb") as handle:
                for line in handle:
                    digest.update(line)
                    if line.strip():
                        yield json.loads(line)
        except (OSError, ValueError) as error:
            raise PairTestsError("T3: a campaign shard cannot be read") from error
        hashes.append(digest.hexdigest())


def distance_ppm(first: Counter[str], second: Counter[str], *, up: bool) -> int:
    """Total variation distance of two move-use distributions in parts per million, in integers;
    rounded up or down, always against the pair."""
    a, b = first.total(), second.total()
    if a == 0 or b == 0:
        raise PairTestsError("T3: a group of players used no move")
    gap = sum(abs(first[m] * b - second[m] * a) for m in first.keys() | second.keys())
    whole = 2 * a * b
    return -(-gap * PPM // whole) if up else gap * PPM // whole


def move_use(
    shards: Sequence[Path],
    identity: Mapping[str, Any],
    steps_per_group: int,
    battles_of: Mapping[str, int],
) -> dict[str, Any]:
    """How far the pair's move use is from random play, and the furthest two scripted players are
    from each other. Of each group the battles with the lowest indices are taken until they hold
    ``steps_per_group`` steps, so every group is about as large; a group with fewer says so. Every
    battle lies in ``battles_of``, the range the rule keeps for these tests: none is one of the
    campaign's."""
    battles: dict[str, list[tuple[int, int, Counter[str]]]] = {}
    source: bytes | None = None
    seen: set[int] = set()
    hashes: list[str] = []
    for line in _lines(shards, hashes):
        own = jcs(line["source"])
        source = source or own
        pair = line["source"].get("actor_mix", {}).get("pair", {})
        if own != source or pair.get("policy_id") != identity["policy_id"]:
            raise PairTestsError("T3: the shards are not of one campaign with this pair")
        if not battles_of["first"] <= line["index"] <= battles_of["last"]:
            raise PairTestsError("T3: a battle is not of the range the rule keeps for these tests")
        if line["index"] in seen:
            raise PairTestsError("T3: a battle is in the shards twice")
        seen.add(line["index"])
        if "unplayable" in line:
            continue
        stop = None if line["difference"] is None else line["difference"]["step"] + 1
        steps = line["exercised"][:stop]
        used = Counter(e for step in steps for e in step if e.startswith("move:"))
        group = line["battle_id"].split("/")[1]
        battles.setdefault(group, []).append((line["index"], len(steps), used))
    scripted = sorted(battles.keys() - {PAIR})
    if PAIR not in battles or RANDOM_PLAY not in scripted or len(scripted) < 2:  # noqa: PLR2004
        raise PairTestsError("T3: the shards lack the pair's battles or the scripted players'")
    moves: dict[str, Counter[str]] = {}
    held: list[int] = []
    for group, played in battles.items():
        total, count = Counter[str](), 0
        for _, steps_of, used in sorted(played, key=lambda b: b[0]):
            if count >= steps_per_group:
                break
            total.update(used)
            count += steps_of
        moves[group] = total
        held.append(count)
    return {
        "steps_per_group": min(held),
        "distance_ppm": distance_ppm(moves[PAIR], moves[RANDOM_PLAY], up=False),
        "scripted_distance_ppm": max(
            distance_ppm(moves[a], moves[b], up=True)
            for a, b in itertools.combinations(scripted, 2)
        ),
        "shards_sha256": sorted(hashes),
    }


# ---- the verdict ----


def missed(found: Mapping[str, Any], rule: Mapping[str, Any]) -> list[str]:
    """The tests not passed, by name; one that is missing from ``found`` is not passed."""
    marks = rule["pair_tests"]
    t1, t2, t3 = (found.get(part) for part in ("t1", "t2", "t3"))
    passed = {
        "T1": t1 is not None and not t1["preview_alarm"] and not t1["battle_alarm"],
        "T2": t2 is not None
        and t2["games"] >= marks["t2_games"]
        and t2["score_lower_bound_ppm"] > marks["t2_score_lower_bound_above_ppm"],
        "T3": t3 is not None
        and t3["steps_per_group"] >= marks["t3_steps_per_group"]
        and t3["distance_ppm"] >= marks["t3_min_distance_ppm"]
        and t3["scripted_distance_ppm"] < marks["t3_scripted_distance_below_ppm"],
    }
    return [name for name, ok in passed.items() if not ok]


def allowed(found: Mapping[str, Any], rule: Mapping[str, Any]) -> list[str]:
    """The tests missed that the rule's exception allows: T3, when ``found`` is of the very pair
    and holds the very distance it names, and T3 misses nothing but that mark."""
    one, t3 = rule["pair_exception"], found.get("t3")
    if t3 is None or found.get("policy_id") != one["policy_id"]:
        return []
    if t3["distance_ppm"] != one["found_ppm"]:
        return []
    at_the_mark = {**t3, "distance_ppm": rule["pair_tests"]["t3_min_distance_ppm"]}
    only_the_distance = "T3" not in missed({"t3": at_the_mark}, rule)
    return ["T3"] if only_the_distance and "T3" in missed(found, rule) else []


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m areneon_ml.loop.pair_tests")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--member", default=None, help="of a population run")
    parser.add_argument("--engine-data", type=Path, default=None)
    parser.add_argument("--progress-record", type=Path, help="T2: the evaluation's progress.json")
    parser.add_argument(
        "--shards", type=Path, nargs="+", default=[], help="T3: shards of the test range"
    )
    parser.add_argument("--out", type=Path, required=True, help="where the figures are written")
    args = parser.parse_args(argv)
    try:
        rule = load_native_check_rule()
        identity = pair_identity(args.run_dir, args.generation, args.member, args.engine_data)
    except (NativeCheckRuleError, PairIdentityError) as error:
        print(f"pair_tests: {error}", file=sys.stderr)
        return 2
    steps = rule["pair_tests"]["t3_steps_per_group"]
    found: dict[str, Any] = {"format": FORMAT, "policy_id": identity["policy_id"]}
    measures: dict[str, Callable[[], dict[str, Any]]] = {
        "t1": lambda: health(
            args.run_dir, args.generation, args.engine_data, args.out.with_suffix(".health.json")
        ),
        "t2": lambda: strength(args.progress_record or Path(), identity),
        "t3": lambda: move_use(args.shards, identity, steps, rule["battle_ranges"]["pair_tests"]),
    }
    for part, measure in measures.items():
        try:
            found[part] = measure()
        except PairTestsError as error:
            print(f"pair_tests: not measured: {error}", file=sys.stderr)
    args.out.write_bytes(jcs(found) + b"\n")
    failed, excepted = missed(found, rule), allowed(found, rule)
    print(jcs({**found, "missed": failed, "allowed": excepted, "passed": not failed}).decode())
    if not failed:
        return 0
    return ALLOWED if failed == excepted else 1


if __name__ == "__main__":
    sys.exit(main())
