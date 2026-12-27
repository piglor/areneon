"""Shared pieces of the progress tests: a run with a team dataset and a stand-in simulator side.

``FakeProgressPlayer`` plays no battle. It writes what the real simulator side writes
(``progress.json`` and the stored games), built from the contract corpus's samples, for the
frozen pair and the games the request names, so the command, the checks on the files and the
commit protocol run for real while the engine does not.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs
from areneon_ml.learner.config import RunConfig
from areneon_ml.loop import layout
from areneon_ml.loop.records import features_hash, policy_id
from areneon_ml.progress.records import (
    RANDOM_PREVIEW_POLICY,
    log_hash,
    record_hash,
    sum_baseline_counts,
    sum_search_counts,
    sum_solve_counts,
)
from areneon_ml.progress.run import ProgressRequest
from areneon_ml.progress.seeds import progress_game_seed
from areneon_ml.regulation import ACTIVE_FORMAT

from tests.ml.learner.support import edited_config
from tests.ml.loop.support import FakePlayer, make_loop, reseal

DATASET = (
    Path(__file__).resolve().parents[3] / f"fixtures/teams/{ACTIVE_FORMAT}/datasets/fixtures-v1"
)
SAMPLES = Path(__file__).resolve().parents[3] / "fixtures" / "contracts" / "v1"
BASELINES = (("actor-rule", "actor-rule@v1"), ("random-legal", "random-legal@v1"))
MODES = ("argmax", "sample")
DAMAGE = ("damage-aware", "damage-aware@v1")
#: The stand-in baseline identity hash of the damage-aware matches.
IDENTITY = "9" * 64


def baseline_counts(stored: dict[str, Any], seat: str, game: int) -> dict[str, int]:
    """The stand-in per-game counts of a damage-aware seat: its decisions are the stored game's."""
    answered = sum(1 for d in stored["decisions"] if d["player"] == seat)
    preview = min(1, answered)
    return {
        "decisions": answered,
        "preview_decisions": preview,
        "scored_decisions": answered - preview,
        "queries": 3 + game,
        "probe_runs": 2,
        "unsupported_queries": game % 2,
        "reader_fallbacks": 0,
        "assumed_set_fallbacks": 0,
        "epsilon_plays": 0,
    }


#: The stand-in search identity hash of the search matches.
SEARCH_IDENTITY = "e" * 64


#: The stand-in solver identity hash of the psolve matches.
SOLVE_IDENTITY = "c" * 64


def solve_counts(decisions: int, *, control: bool = False) -> dict[str, Any]:
    """Stand-in per-game solver counts for a seat that answered ``decisions`` requests (one of
    them the Team Preview); the control solves nothing, so only decisions and previews count."""
    payoff = dict.fromkeys(
        (
            "back_draws",
            "clamped",
            "clamped_high",
            "clamped_low",
            "engine_refusals",
            "entries",
            "entry_attempts",
            "game_end_entries",
            "missing_entries",
            "not_move_request",
            "preview_queries",
            "rollout_capped",
            "rollout_choices",
            "value_queries",
            "worlds_asked",
            "worlds_dropped",
            "worlds_used",
        ),
        0,
    )
    fallbacks = dict.fromkeys(
        ("belief_refusal", "clock_floor", "engine_failure", "too_few_worlds", "worker_failure"), 0
    )
    base: dict[str, Any] = {
        "decisions": decisions,
        "previews": 1,
        "solved": 0,
        "fallbacks": fallbacks,
        "belief_refusals": [],
        "worlds_asked": 0,
        "worlds_refused": 0,
        "worlds_unstarted": 0,
        "payoff": payoff,
        "exploitability_ppm": 0,
        "support_size": 0,
    }
    if control:
        return base
    return base | {
        "solved": 1,
        "worlds_asked": 8,
        "worlds_refused": 1,
        "payoff": payoff | {"entries": 40, "value_queries": 40, "worlds_used": 7},
        "exploitability_ppm": 3000,
        "support_size": 2,
    }


def search_counts(decisions: int, *, control: bool = False) -> dict[str, Any]:
    """Stand-in per-game search counts for a seat that answered ``decisions`` requests; the
    control's searches nothing (all but decisions and the Team Preview fallback are 0)."""
    zero = {
        k: 0
        for k in [
            "worlds_asked",
            "worlds_built",
            "worlds_refused",
            "redraws",
            "legality_redraws",
            "worlds_scored",
            "turns",
            "wait_continuations",
            "leaf_queries",
            "leaf_memo_hits",
            "leaf_game_end",
            "leaf_hp_ko",
            "replies_max_damage",
            "replies_all_zero",
            "replies_uniform",
        ]
    }
    fallbacks = dict.fromkeys(
        (
            "team_preview",
            "forced_switch",
            "too_few_candidates",
            "clock_floor",
            "belief_refused",
            "below_min_valid",
        ),
        0,
    )
    fallbacks["team_preview"] = 1
    base: dict[str, Any] = {
        "decisions": decisions,
        "searched_decisions": 0 if control else decisions - 1,
        "fallbacks": fallbacks,
        "worlds_dropped": {"reply_model": 0, "choice_refused": 0},
        "refusals": [],
        "refusal_check_class": [],
        "belief_refusals": [],
        "resampled": [],
        **zero,
    }
    if control:
        return base
    return base | {
        "worlds_asked": 16,
        "worlds_built": 14,
        "worlds_refused": 2,
        "worlds_scored": 13,
        "turns": 100,
        "leaf_queries": 80,
        "refusals": [{"key": "state_unwritten", "count": 2}],
    }


def dataset_config(
    run_key: str | None = None,
    seeds: tuple[int, int] | None = None,
    dataset_hash: str = "5" * 64,
    learner_seed: int | None = None,
) -> RunConfig:
    """The tiny config, naming a team dataset (the Node side reads it; Python only checks it).

    ``run_key`` and ``seeds`` (the two initialisation seeds) make another run's config."""

    def edit(raw: dict[str, Any]) -> None:
        raw["team_dataset"] = {"path": str(DATASET), "dataset_hash": dataset_hash}
        if run_key is not None:
            raw["seeds"]["run_key"] = run_key
        if seeds is not None:
            raw["seeds"]["init_preview"], raw["seeds"]["init_battle"] = seeds
        if learner_seed is not None:
            raw["seeds"]["learner"] = learner_seed

    return edited_config(edit)


def sample(name: str) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((SAMPLES / f"{name}.json").read_text())
    return found


def make_run(run_dir: Path, generations: int = 2, config: RunConfig | None = None) -> RunConfig:
    """A committed run (the loop with its fake simulator side) whose config names a team dataset."""
    config = config or dataset_config()
    make_loop(run_dir, config, FakePlayer(config=config)).run(generations)
    return config


def game_file(  # noqa: PLR0913, PLR0917
    config: RunConfig, request: ProgressRequest, match_id: str, game: int, pair: str, opponent: str
) -> dict[str, Any]:
    """A stored game: the corpus's played game under this run, match and game index."""
    stored = copy.deepcopy(sample("progress-game-record/valid/played"))
    stored["data_class"] = config.data_class
    if config.data_class == "private":
        stored["schema_version"] = 2
    stored["run_id"] = config.run_key
    stored["generation"] = request.generation
    stored["match_id"] = match_id
    stored["game"] = game
    stored["pair"] = game // 2  # every pair is played from both seats (version 2)
    stored["seed"] = progress_game_seed(request.evaluation_key or config.run_key, game // 2)
    if request.evaluation_key is not None:
        stored["evaluation_key"] = request.evaluation_key
    stored["policies"] = {"p1": pair, "p2": opponent}
    return stored


ABLATION_RESULTS: dict[str, Callable[[int], str]] = {
    # The stand-in's outcome of game ``g`` per Preview variant: learned splits every pair, a
    # random Preview loses every game and generation 0's wins every game.
    "learned": lambda g: "candidate" if g % 2 == 0 else "opponent",
    "random": lambda g: "opponent",
    "g0": lambda g: "candidate",
}


def add_ablation(  # noqa: PLR0913, PLR0917
    config: RunConfig,
    request: ProgressRequest,
    games: int,
    matches: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    stored: dict[str, dict[str, Any]],
) -> None:
    """The six matches of a Preview ablation: three Previews against the two baselines, argmax."""
    spec = request.ablation
    assert spec is not None
    previews: dict[str, tuple[str, dict[str, Any]]] = {
        "learned": (request.preview, {"kind": "learned"}),
        "random": (RANDOM_PREVIEW_POLICY, {"kind": "random"}),
        "g0": (
            spec.preview,
            {"kind": "generation", "generation": spec.generation, "checkpoint": spec.preview},
        ),
    }
    for variant, (preview_id, candidate_preview) in previews.items():
        mine = policy_id(preview_id, request.battle, "argmax", features=features_hash(config))
        for actor, baseline in BASELINES:
            match_id = f"preview-{variant}-{actor}-argmax"
            hashes = []
            for game in range(min(request.record_games, games)):
                found = game_file(config, request, match_id, game, mine, baseline)
                found["omniscient_log_sha256"] = log_hash(found["omniscient_log"])
                stored[f"{match_id}-{game}.json"] = found
                hashes.append(record_hash(found))
            wins = 0
            for game in range(games):
                winner = ABLATION_RESULTS[variant](game)
                wins += winner == "candidate"
                rows.append(
                    {
                        "match_id": match_id,
                        "game": game,
                        "pair": game // 2,
                        "candidate_seat": "p1" if game % 2 == 0 else "p2",
                        "outcome": {"kind": "played", "winner": winner, "turns": 4},
                    }
                )
            matches.append(
                {
                    "match_id": match_id,
                    "policy_id": mine,
                    "opponent": {"kind": "baseline", "policy_id": baseline},
                    "mode": "argmax",
                    "candidate_preview": candidate_preview,
                    "games": games,
                    "wins": wins,
                    "ties": 0,
                    "losses": games - wins,
                    "turn_cap_ties": 0,
                    "turns_total": 4 * games,
                    "forfeits": [],
                    "game_record_hashes": sorted(hashes),
                }
            )


def progress_files(  # noqa: PLR0912, PLR0915
    config: RunConfig,
    request: ProgressRequest,
    manifest: dict[str, Any],
    games: int | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """The record and the stored games the simulator side would write for ``request``."""
    games = request.games if games is None else games
    stored: dict[str, dict[str, Any]] = {}
    matches: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    opponents: list[tuple[str, str, dict[str, Any] | None]] = [
        (actor, baseline, None) for actor, baseline in BASELINES
    ]
    if request.damage_aware_budget_ms is not None:
        version = request.damage_aware_version
        opponents.append(
            (
                "damage-aware" if version == "v1" else f"damage-aware-{version}",
                f"damage-aware@{version}",
                None,
            )
        )
    if request.previous is not None:
        opponents.append(("previous", "", {}))
    anchors = {a.generation: a for a in request.anchors}
    for generation in sorted(anchors):
        opponents.append((f"anchor-g{generation}", "", {"anchor": generation}))
    if request.versus is not None:
        opponents.append(("run", "", {"run": True}))
    if request.ablation is not None:
        opponents = []
        add_ablation(config, request, games, matches, rows, stored)
    searching = request.search_mode is not None
    solving = request.preview_solve_mode is not None
    wrapped = searching or solving
    candidate_mode = request.search_mode or request.preview_solve_mode
    prefix = "search-" if searching else "psolve-" if solving else ""
    if wrapped:
        opponents.append((f"self-no-{'search' if searching else 'solve'}", "", {"control": True}))
    for _actor, baseline, previous in opponents:
        plain_modes = [(m, None) for m in (candidate_mode,) if m is not None] or [
            (m, None) for m in MODES
        ]
        # The extra play modes (#1044) go against the baselines and the other run's pair only.
        takes_extra = previous is None or "run" in previous
        extras = [("sample", e) for e in request.extra_modes] if takes_extra else []
        for mode, extra in [*plain_modes, *extras]:
            suffix = "" if extra is None else extra.mode.suffix
            match_id = f"{prefix}{_actor}-{mode}{suffix}"
            if request.only_match not in (None, match_id):
                continue
            play = (
                {}
                if extra is None
                else {
                    "temperature_ppm": extra.mode.temperature_ppm,
                    "truncation": extra.mode.truncation,
                }
            )
            plain = policy_id(
                request.preview,
                request.battle,
                mode,
                None if extra is None else extra.mode.temperature_ppm,
                None if extra is None else extra.mode.truncation,
                features_hash(config),
            )
            pair = (
                policy_id(
                    request.preview,
                    request.battle,
                    mode,
                    features=features_hash(config),
                    search=SEARCH_IDENTITY if searching else None,
                    preview_solve=SOLVE_IDENTITY if solving else None,
                )
                if wrapped
                else plain
            )
            other = baseline
            opponent: dict[str, Any] = {"kind": "baseline", "policy_id": baseline}
            count = request.anchor_games if previous and "anchor" in previous else games
            if previous is not None and "run" in previous and request.versus is not None:
                count = request.versus.games
                versus = request.versus
                other = versus.policy_id_sample if mode == "sample" else versus.policy_id_argmax
                if extra is not None:
                    other = str(extra.versus_policy_id)
                opponent = {
                    "kind": "run",
                    "run_id": versus.run_id,
                    "run_config_hash": versus.run_config_hash,
                    "generation": versus.generation,
                    "policy_id": other,
                    "checkpoints": {"preview": versus.preview, "battle": versus.battle},
                } | ({} if versus.member is None else {"member": versus.member})
            elif previous is not None and "control" in previous:
                other = plain
                opponent = {
                    "kind": "self-no-search" if searching else "self-no-solve",
                    "policy_id": plain,
                    "checkpoints": {"preview": request.preview, "battle": request.battle},
                    "mode": mode,
                }
            elif previous is not None and "anchor" in previous:
                found_anchor = anchors[previous["anchor"]]
                other = policy_id(
                    found_anchor.preview, found_anchor.battle, mode, features=features_hash(config)
                )
                opponent = {
                    "kind": "anchor",
                    "generation": found_anchor.generation,
                    "policy_id": other,
                    "checkpoints": {"preview": found_anchor.preview, "battle": found_anchor.battle},
                }
            elif previous is not None and request.previous is not None:
                other = policy_id(
                    request.previous.preview,
                    request.previous.battle,
                    mode,
                    features=features_hash(config),
                )
                opponent = {
                    "kind": "previous",
                    "policy_id": other,
                    "checkpoints": {
                        "preview": request.previous.preview,
                        "battle": request.previous.battle,
                    },
                }
            hashes = []
            damage = baseline.startswith("damage-aware@")
            control = previous is not None and "control" in previous
            per_game: list[dict[str, int]] = []
            searched: list[dict[str, Any]] = []
            controlled: list[dict[str, Any]] = []
            counts_of = search_counts if searching else solve_counts
            sum_of = sum_search_counts if searching else sum_solve_counts
            key = "search" if searching else "solve"
            identity = SEARCH_IDENTITY if searching else SOLVE_IDENTITY
            for game in range(count):
                seat = "p2" if game % 2 == 0 else "p1"
                if damage:
                    sampled = game_file(config, request, match_id, game, pair, other)
                    per_game.append(baseline_counts(sampled, seat, game))
                if wrapped:
                    sampled = game_file(config, request, match_id, game, pair, other)
                    mine = "p1" if game % 2 == 0 else "p2"
                    answered = sum(1 for d in sampled["decisions"] if d["player"] == mine)
                    searched.append(counts_of(answered))
                    if control:
                        theirs = sum(1 for d in sampled["decisions"] if d["player"] == seat)
                        controlled.append(counts_of(theirs, control=True))
                if game >= min(request.record_games, count):
                    continue
                found = game_file(config, request, match_id, game, pair, other)
                if wrapped:
                    mine = "p1" if game % 2 == 0 else "p2"
                    found["policies"] = {mine: pair, seat: other}
                    found[key] = {
                        "seat": mine,
                        "identity_hash": identity,
                        "counts": searched[game],
                    }
                    if control:
                        # the control plays the pair's own id on the other seat
                        found[f"opponent_{key}"] = {
                            "seat": seat,
                            "identity_hash": identity,
                            "counts": controlled[game],
                        }
                if damage:
                    # The baseline holds the seat the candidate does not.
                    found["policies"] = (
                        {"p1": other, "p2": pair} if seat == "p1" else found["policies"]
                    )
                    found["baseline"] = {
                        "seat": seat,
                        "identity_hash": IDENTITY,
                        "counts": baseline_counts(found, seat, game),
                    }
                found["omniscient_log_sha256"] = log_hash(found["omniscient_log"])
                stored[f"{match_id}-{game}.json"] = found
                hashes.append(record_hash(found))
            # An extra mode wins one game in four (so its gap to argmax is not zero).
            period = 2 if extra is None else 4
            won = [game % period == 0 for game in range(count)]
            for game in range(count):
                outcome = (
                    {"kind": "played", "winner": "candidate", "turns": 5}
                    if won[game]
                    else {"kind": "played", "winner": "opponent", "turns": 3}
                )
                rows.append(
                    {
                        "match_id": match_id,
                        "game": game,
                        "pair": game // 2,
                        "candidate_seat": "p1" if game % 2 == 0 else "p2",
                        "outcome": outcome,
                        **({"baseline_counts": per_game[game]} if damage else {}),
                        **({key: searched[game]} if wrapped else {}),
                        **({f"opponent_{key}": controlled[game]} if control else {}),
                    }
                )
            wins = sum(won)
            matches.append(
                {
                    "match_id": match_id,
                    "policy_id": pair,
                    "opponent": opponent,
                    "mode": mode,
                    **({} if extra is None else {k: v for k, v in play.items() if v is not None}),
                    "games": count,
                    "wins": wins,
                    "ties": 0,
                    "losses": count - wins,
                    "turn_cap_ties": 0,
                    "turns_total": 5 * wins + 3 * (count - wins),
                    "forfeits": [],
                    "game_record_hashes": sorted(hashes),
                    **(
                        {
                            "baseline": {
                                "identity_hash": IDENTITY,
                                "counts": sum_baseline_counts(per_game),
                            }
                        }
                        if damage
                        else {}
                    ),
                    **(
                        {key: {"identity_hash": identity, "counts": sum_of(searched)}}
                        if wrapped
                        else {}
                    ),
                    **(
                        {
                            f"opponent_{key}": {
                                "identity_hash": identity,
                                "counts": sum_of(controlled),
                            }
                        }
                        if control
                        else {}
                    ),
                }
            )
    run_games = 0 if request.versus is None else request.versus.games
    record = {
        "schema_version": 3 if config.data_class == "private" else 2,
        "data_class": config.data_class,
        "run_id": config.run_key,
        "run_config_hash": config.hash,
        "generation": request.generation,
        "generation_manifest_sha256": request.manifest_sha256,
        "checkpoints": {"preview": request.preview, "battle": request.battle},
        "version_manifest": manifest,
        "teams": {
            "dataset_hash": "5" * 64,
            **(
                {"evaluation_dataset_hash": request.eval_dataset.dataset_hash}
                if request.eval_dataset is not None
                else {}
            ),
            "split": "validation",
            "pairs_used": max(games, request.anchor_games, run_games) // 2,
        },
        "plan": {
            "seed_derivation": "progress-seed/1",
            "pairing": "progress-pairing/1",
            "games_per_match": games,
            "recorded_games_per_match": request.record_games,
            **({"anchor_games_per_match": request.anchor_games} if anchors else {}),
            **({"run_games_per_match": run_games} if request.versus is not None else {}),
            **(
                {"evaluation_key": request.evaluation_key}
                if request.evaluation_key is not None
                else {}
            ),
            **(
                {"preview_solve_budget_ms": max(30000, config.generation.preview_ms)}
                if solving
                else {}
            ),
            "max_turns": config.generation.max_turns,
            "latency_budget_ms": {
                "preview_ms": config.generation.preview_ms,
                "battle_ms": config.generation.battle_ms,
            },
        },
        "matches": sorted(matches, key=lambda m: str(m["match_id"])),
        "games": sorted(rows, key=lambda r: (str(r["match_id"]), int(str(r["game"])))),
    }
    return record, stored


Change = Callable[[Path, ProgressRequest], None]


class FakeProgressPlayer:
    """The simulator side of the progress evaluation, without a simulator."""

    def __init__(
        self,
        config: RunConfig,
        manifest: dict[str, Any],
        change: Change | None = None,
        *,
        previous: bool = True,
    ) -> None:
        self.previous = previous  # False plays like slice 4: baselines only
        self.config = config
        self.manifest = manifest
        self.change = change
        self.requests: list[ProgressRequest] = []

    def progress(self, request: ProgressRequest) -> dict[str, Any]:
        self.requests.append(request)
        files = request if self.previous else dataclasses.replace(request, previous=None)
        record, stored = progress_files(self.config, files, self.manifest)
        out = request.out_dir
        layout.write_json(out / "progress.json", record)
        for name, found in stored.items():
            layout.write_json(out / "games" / name, found)
        if self.change is not None:
            self.change(out, request)
        return {"wall_ms": {"fake": 1}}


def committed_manifest(run_dir: Path, generation: int) -> dict[str, Any]:
    found: dict[str, Any] = layout.read_json(
        layout.generation_dir(run_dir, generation) / "records" / "battle.json"
    )["manifest"]
    return found


def downgrade_to_v1(generation_dir: Path) -> None:
    """Rewrite a committed baseline-only version 2 generation as a version 1 record (one game per
    pair, one seed per game) and reseal its manifest: the shape a record written before ADR-017
    erratum E2 has. Every game keeps its stand-in outcome; ``pair`` is the game index."""
    record = layout.read_json(generation_dir / "progress.json")
    assert record["schema_version"] == 2
    record["schema_version"] = 1
    record["teams"]["pairs_used"] = record["plan"]["games_per_match"]
    for row in record["games"]:
        row["pair"] = row["game"]
    keep: dict[str, str] = {}
    for path in sorted((generation_dir / "games").glob("*.json")):
        stored = layout.read_json(path)
        before = record_hash(stored)
        stored.pop("pair", None)
        stored["seed"] = progress_game_seed(stored["run_id"], stored["game"])
        layout.write_json(path, stored)
        keep[before] = record_hash(stored)
    for match in record["matches"]:
        match["game_record_hashes"] = sorted(keep[h] for h in match["game_record_hashes"])
    layout.write_json(generation_dir / "progress.json", record)
    manifest = layout.read_json(generation_dir / layout.MANIFEST)
    manifest["files"] = layout.hash_tree(generation_dir)
    layout.write_json(generation_dir / layout.MANIFEST, manifest)


__all__ = [
    "FakeProgressPlayer",
    "committed_manifest",
    "downgrade_to_v1",
    "jcs",
    "make_run",
    "reseal",
]
