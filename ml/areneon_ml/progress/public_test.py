"""A frozen pair on whole public teams: ``python -m areneon_ml.loop public-test``.

The generated teams a run is measured on look like its training teams. This asks the other question:
how it plays the teams people really brought. The Node child plays (``public-team-test.ts``); this
module verifies the run directories, turns the pairs into a score with an interval, and writes one
record. Nothing here holds or shows a team.

**The interval.** One pair of games is one result, but two results that share a group of alike teams
are not independent. So the variance adds the products of the deviations of every two pairs that
share a group (a dyadic cluster-robust variance), and is never taken below that of independent
pairs. It is a normal approximation: with few groups it is too narrow, so ``groups`` is given.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from areneon_contracts.contracts import jcs, sha256_hex

from areneon_ml.learner.config import RunConfig, read_run_config
from areneon_ml.loop import layout
from areneon_ml.loop.records import features_hash, policy_id
from areneon_ml.model.encoder import encoder_version
from areneon_ml.model.gamedata import GameData
from areneon_ml.node_flags import NODE_FLAGS
from areneon_ml.progress.run import ProgressError, _source

FORMAT: Final = "public-team-test/1"
SCRIPT: Final = "packages/team-dataset/scripts/public-team-test.ts"
SIDES: Final = ("all", "holdout")
SPREADS: Final = ("published", "completed")
MODES: Final = ("argmax", "sample")
#: 1.96 standard errors, in millionths.
_Z_PPM: Final = 1_960_000
_PPM: Final = 1_000_000

Pair = tuple[int, int, int]


@dataclass(frozen=True)
class PublicTestRequest:
    run_dir: Path
    generation: int
    engine_data: Path
    snapshots_root: Path
    snapshot_hash: str
    out: Path
    side: str = "all"
    max_pairs: int | None = None
    opponent_run_dir: Path | None = None
    opponent_generation: int | None = None
    node: str = "node"
    worker_python: str = "python"
    repo: Path = Path(".")


#: The Node child: the request in, its answer out.
Child = Callable[[PublicTestRequest, dict[str, Any]], dict[str, Any]]


def score(pairs: Sequence[Pair]) -> dict[str, int]:
    """The mean score of the candidate over ``pairs``, with its 95 % interval, in millionths."""
    n = len(pairs)
    total = sum(halves for _, _, halves in pairs)
    by_group: dict[int, int] = defaultdict(int)
    by_both: dict[tuple[int, int], int] = defaultdict(int)
    alone = 0
    for a, b, halves in pairs:
        off = n * halves - total  # n times the deviation from the mean, in half-games
        alone += off * off
        for group in {a, b}:
            by_group[group] += off
        if a != b:
            by_both[min(a, b), max(a, b)] += off
    # Two pairs with the same two groups are in both groups' sums: counted once, not twice.
    shared = sum(x * x for x in by_group.values()) - sum(x * x for x in by_both.values())
    groups = len(by_group)
    mean = total * _PPM // (4 * n)
    low, high = 0, _PPM
    if groups > 1:
        variance = max(shared, alone) * groups
        half = math.isqrt(_Z_PPM**2 * variance // ((groups - 1) * 16 * n**4)) + 1
        low, high = max(0, mean - half), min(_PPM, mean + half)
    return {
        "pairs": n,
        "groups": groups,
        "score_ppm": mean,
        "low_ppm": low,
        "high_ppm": high,
    }


def _frozen(
    run_dir: Path, generation: int, request: PublicTestRequest, format_id: str | None
) -> tuple[RunConfig, dict[str, Any], str]:
    """A committed pair, as the child takes it, and its manifest's hash.

    A network that trained on public teams is tested on the held-out ones of that same snapshot: it
    has seen the others, and another snapshot may hold out teams it trained on.
    """
    config = read_run_config(layout.read_json(run_dir / layout.CONFIG))
    if "private_pool" in config.raw:
        raise ProgressError("a network of a run on the owner's teams is tested by private-test")
    trained = config.raw.get("public_teams", {}).get("snapshot_hash")
    if trained is not None and (request.side, request.snapshot_hash) != ("holdout", trained):
        raise ProgressError(
            "this network trained on public teams: test it with --side holdout and the snapshot "
            "its run config names"
        )
    if format_id is not None and config.format_id != format_id:
        raise ProgressError("the two runs are of different formats")
    source = _source(
        run_dir, config, generation, needs_dataset=False, allow_private=trained is not None
    )
    table = json.loads(request.engine_data.read_text(encoding="utf-8"))
    game = GameData.from_table(table)
    features = features_hash(config)
    pair = {
        "run_dir": str(run_dir),
        "checkpoints": {"preview": source.preview, "battle": source.battle},
        "encoder_version": encoder_version(game, config.model.encoder),
        "policy_ids": {
            mode: policy_id(source.preview, source.battle, mode, features=features)
            for mode in MODES
        },
    }
    return config, pair, source.manifest_sha256


def node_child(request: PublicTestRequest, asked: dict[str, Any]) -> dict[str, Any]:
    done = subprocess.run(
        [request.node, *NODE_FLAGS, str(request.repo / SCRIPT)],
        input=json.dumps(asked),
        capture_output=True,
        text=True,
        check=False,
        env=dict(os.environ),
    )
    if done.returncode != 0:
        # The child's last line is a refusal in fixed words; what a library printed is not shown.
        last = (done.stderr.strip().splitlines() or [""])[-1]
        known = last.startswith(("public-teams: ", "private-test: ", "public-test: "))
        raise ProgressError(last if known else "public-test: failed")
    answer: dict[str, Any] = json.loads(done.stdout)
    return answer


def _checked(answer: dict[str, Any], request: PublicTestRequest, opponent: bool) -> None:
    """The answer is about what was asked, and its counts agree with its pairs."""
    names = ["actor-rule", *(["pair"] if opponent else []), "random-legal"]
    ids = [f"{name}-{mode}" for name in names for mode in MODES]
    seen: dict[str, list[str]] = {spreads: [] for spreads in SPREADS}
    ok = (answer["snapshot_hash"], answer["side"]) == (request.snapshot_hash, request.side)
    for match in answer["matches"]:
        seen[match["spreads"]].append(match["match_id"])
        wins, ties, losses = match["wins"], match["ties"], match["losses"]
        ok = ok and wins + ties + losses == 2 * len(match["pairs"])
        ok = ok and 2 * wins + ties == sum(halves for _, _, halves in match["pairs"])
    ok = ok and bool(answer["matches"]) and all(found in ([], ids) for found in seen.values())
    if not ok:
        raise ProgressError("public-test: the games are not the ones that were asked for")


def run_public_test(request: PublicTestRequest, *, child: Child = node_child) -> dict[str, Any]:
    """Verify, play, score, write the record; returns what the command prints."""
    if request.side not in SIDES:
        raise ProgressError("--side is all or holdout")
    if (request.opponent_run_dir is None) != (request.opponent_generation is None):
        raise ProgressError("--opponent-run-dir and --opponent-generation go together")
    run_dir = request.run_dir.resolve()
    config, pair, manifest = _frozen(run_dir, request.generation, request, None)
    other: dict[str, Any] | None = None
    if request.opponent_run_dir is not None and request.opponent_generation is not None:
        other_dir = request.opponent_run_dir.resolve()
        _, other, _ = _frozen(other_dir, request.opponent_generation, request, config.format_id)
        if other["checkpoints"] == pair["checkpoints"]:
            raise ProgressError("the opponent is the same network")
    asked = {
        "config": str(run_dir / layout.CONFIG),
        "engine_data": str(request.engine_data.resolve()),
        "worker_python": request.worker_python,
        "snapshots_root": str(request.snapshots_root.resolve()),
        "snapshot_hash": request.snapshot_hash,
        "side": request.side,
        "max_pairs": request.max_pairs,
        "generation": request.generation,
        "manifest_sha256": manifest,
        "pair": pair,
        "opponent": other,
    }
    answer = child(request, asked)
    _checked(answer, request, other is not None)
    record = {
        "format": FORMAT,
        "data_class": "private",
        "run_id": config.run_key,
        "run_config_hash": config.hash,
        "generation": request.generation,
        "checkpoints": pair["checkpoints"],
        "opponent_checkpoints": None if other is None else other["checkpoints"],
        "max_pairs": request.max_pairs,
        **answer,
    }
    data = jcs(record) + b"\n"
    digest = sha256_hex(data)
    path = request.out / f"public-test-{digest[:16]}.json"
    request.out.mkdir(parents=True, exist_ok=True)
    layout.write_atomic(path, data)
    return {
        "record": str(path),
        "record_hash": digest,
        "snapshot_hash": request.snapshot_hash,
        "side": request.side,
        "teams": answer["teams"],
        "not_covered_by_holdout": answer["not_covered_by_holdout"],
        "results": results(answer["matches"]),
    }


def results(matches: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per opponent and mode: the score on every team, and on published spreads alone."""
    by_id: dict[str, dict[str, list[Pair]]] = {}
    for match in matches:
        by_id.setdefault(match["match_id"], {})[match["spreads"]] = match["pairs"]
    return [
        {
            "match_id": match_id,
            "all_teams": score([pair for pairs in parts.values() for pair in pairs]),
            "published_only": score(parts["published"]) if "published" in parts else None,
        }
        for match_id, parts in sorted(by_id.items())
    ]
