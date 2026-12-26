"""``python -m areneon_ml.native_play.wave_host``: the wave host process (ADR-032, MC-8).

The generation's wave backend (``packages/team-dataset/src/native-wave-process.ts``) starts this
process once per attempt, writes one ``wave-request/1`` line on stdin and reads JSON lines on
stdout: one ``record`` event per finished game, then a ``done`` event with the host's counters and
the nanoseconds of its four stages. The request carries what the host plays (teams, seats,
sampling, the environment path) and nothing else; the program reads its own arguments for the
rest: the networks (``--run-dir`` with ``--preview`` and ``--battle`` checkpoint ids, or
``--seeded-config`` for an untrained pair, a measurement and test aid), the format export
(``--dex``) and the engine data root (``--root``).

The process builds the Rust ``Host`` through ``areneon_loop_py`` (encoder on, so every parked
policy row is encoded into the host's row arena; the answer buffers are registered once with CUDA
on a GPU) and plays the whole plan with the issuing driver (``host.py``): ``advance``, then the
policy inference over the parked rows written in place into the half-wave's answer buffer, then
``apply``, half-wave by half-wave. The rows are read through ``ArenaQuerySource`` from the host's
own buffers, which hold each policy seat's own channel's rows only: nothing of the opponent's
team, the battle seed or any log reaches the networks.

Fail closed. A malformed request exits with code 2, any other failure (host, shape, inference,
environment) with code 1, the message a rule sentence or the type of an unexpected error (never a
value from the request); nothing is written to stdout in either case. The records are written only
after the whole attempt finished and every record was checked against the plan, then the ``done``
line last, so a stream without ``done`` is never a complete wave."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import itertools
import json
import os
import re
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import torch
from areneon_contracts.contracts import jcs

from areneon_ml.model.encoder import EncodedQuery, Encoder, Layout, encoder_version
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import PolicyNetwork
from areneon_ml.native_play import cuda_sync, rinv, rust_host, setup
from areneon_ml.native_play import fingerprint as fp
from areneon_ml.native_play import queries as corpus
from areneon_ml.native_play import startup_cache as cache
from areneon_ml.native_play.arena import ArenaQuerySource
from areneon_ml.native_play.buckets import DEFAULT_CANDIDATE_BUCKETS, DEFAULT_ROWS, Bucket
from areneon_ml.native_play.host import (
    NO_REPORT,
    DriverError,
    HostPort,
    NativeDriver,
    QuerySource,
)
from areneon_ml.native_play.inference import BucketedInference, token_rows_of
from areneon_ml.native_play.rust_host import PlanRow, RustHostPort

REQUEST_FORMAT = "wave-request/1"
SEAT_POLICY, SEAT_ACTOR_RULE, SEAT_RANDOM_LEGAL, SEAT_DAMAGE_AWARE = 0, 1, 2, 3
STAGE_KEYS = ("engine_ns", "reducer_encoder_ns", "policy_ns", "sampler_ns")
HOST_STAGE_KEYS = ("engine_ns", "reducer_encoder_ns", "sampler_ns")
MAX_STATS = 64
EXTRA_STATS = 2  # policy_rows and replays, added by play
STAT_NAME = re.compile(r"[a-z][a-z0-9_]*")
DEFAULT_SLOTS = 64
EXIT_REQUEST = 2
EXIT_FAILURE = 1
HALVES = 2
SEATS = ("p1", "p2")
MAX_BASELINE_SEED = 0xFFFFFFFF
# What a request without ``max_turns`` plays: the limit of requests written before the field.
DEFAULT_MAX_TURNS = 100
MAX_TEMPERATURE_PPM = 1_000_000
MAX_TRUNCATION_PPM = 999_999


class WaveHostError(DriverError):
    """The wave host cannot play the request (a host, shape, environment or record contract)."""


class WaveRequestError(WaveHostError):
    """The request is not a ``wave-request/1`` this host serves; the message states the rule."""


# -- the request ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Sampling:
    mode: str
    temperature_ppm: int
    truncation_min_ppm: int


@dataclass(frozen=True)
class Team:
    index: int
    hash: str
    packed: str
    sets: list[Any]


@dataclass(frozen=True)
class Entry:
    game: int
    seed: str
    teams: tuple[int, int]
    seats: tuple[int, int]
    baseline_seed: int
    open: bool = False


@dataclass(frozen=True)
class WaveRequest:
    generation: int
    attempt: int
    ledger_hash: str
    policy_id: str
    threads: int
    sampling: Sampling
    max_turns: int
    inference_env_path: str
    teams: tuple[Team, ...]
    entries: tuple[Entry, ...]


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _text(value: Any) -> bool:
    return isinstance(value, str) and value != ""


def _closed(what: str, value: Any, keys: Sequence[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise WaveRequestError(f"{what} is an object")
    if set(value) != set(keys):
        raise WaveRequestError(f"{what} has exactly the fields {', '.join(keys)}")
    return value


def _sampling(value: Any) -> Sampling:
    found = _closed("the sampling", value, ("mode", "temperature_ppm", "truncation_min_ppm"))
    mode, temperature, truncation = (
        found[k] for k in ("mode", "temperature_ppm", "truncation_min_ppm")
    )
    if (
        mode not in ("sample", "argmax")
        or not _count(temperature)
        or not 1 <= temperature <= MAX_TEMPERATURE_PPM
        or not _count(truncation)
        or truncation > MAX_TRUNCATION_PPM
    ):
        raise WaveRequestError(
            "the sampling is a mode, a temperature_ppm of 1 to 1000000 "
            "and a truncation_min_ppm of 0 to 999999"
        )
    if mode == "argmax" and (temperature != MAX_TEMPERATURE_PPM or truncation != 0):
        raise WaveRequestError("the sampling in argmax mode has no temperature or truncation")
    return Sampling(mode, temperature, truncation)


def _team(value: Any) -> Team:
    found = _closed("a team", value, ("index", "hash", "packed", "sets"))
    sets = found["sets"]
    if not (
        _count(found["index"])
        and _text(found["hash"])
        and _text(found["packed"])
        and isinstance(sets, list)
        and sets
        and all(isinstance(s, dict) for s in sets)
    ):
        raise WaveRequestError("a team has an index, a hash, its packed form and its sets")
    return Team(found["index"], found["hash"], found["packed"], sets)


def _entry(value: Any, held: set[int]) -> Entry:
    keys = ["game", "seed", "teams", "seats", "baseline_seed"]
    if isinstance(value, dict) and "regime" in value:
        keys.append("regime")  # optional: absent, the entry is what it was before the field
    found = _closed("an entry", value, keys)
    if found.get("regime", "open") != "open":
        raise WaveRequestError("an entry's regime is open (a closed entry names none)")
    seed, baseline = found["seed"], found["baseline_seed"]
    if not (
        _count(found["game"]) and _text(seed) and _count(baseline) and baseline <= MAX_BASELINE_SEED
    ):
        raise WaveRequestError("an entry has a game, a seed and a 32-bit baseline_seed")
    teams = _closed("an entry's teams", found["teams"], SEATS)
    seats = _closed("an entry's seats", found["seats"], SEATS)
    if not all(_count(teams[s]) and teams[s] in held for s in SEATS):
        raise WaveRequestError("an entry names a team the request does not carry")
    codes = (SEAT_POLICY, SEAT_ACTOR_RULE, SEAT_RANDOM_LEGAL, SEAT_DAMAGE_AWARE)
    if not all(_count(seats[s]) and seats[s] in codes for s in SEATS):
        raise WaveRequestError(
            "a seat code is 0 (policy), 1 (actor-rule), 2 (random-legal) or 3 (damage-aware)"
        )
    return Entry(
        found["game"],
        seed,
        (teams["p1"], teams["p2"]),
        (seats["p1"], seats["p2"]),
        baseline,
        "regime" in found,
    )


def parse_request(text: str) -> WaveRequest:
    """The checked request of one stdin line, or a ``WaveRequestError`` naming the rule."""
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise WaveRequestError("the wave request is one JSON object on one line") from exc
    keys = [
        "request_format",
        "generation",
        "attempt",
        "ledger_hash",
        "policy_id",
        "threads",
        "sampling",
        "inference_env_path",
        "teams",
        "entries",
    ]
    if isinstance(value, dict) and "max_turns" in value:
        keys.append("max_turns")  # optional: absent, the request is what it was before the field
    if isinstance(value, dict) and value.get("request_format") != REQUEST_FORMAT:
        raise WaveRequestError(f"the request_format of a wave request is {REQUEST_FORMAT}")
    found = _closed("a wave request", value, keys)
    if not (_count(found["generation"]) and _count(found["attempt"])):
        raise WaveRequestError("the generation and the attempt are whole numbers")
    if not (
        _text(found["ledger_hash"])
        and _text(found["policy_id"])
        and _text(found["inference_env_path"])
    ):
        raise WaveRequestError("the ledger_hash, the policy_id and the inference_env_path are text")
    if not _count(found["threads"]) or found["threads"] < 1:
        raise WaveRequestError("the threads are a whole number of at least 1")
    max_turns = found.get("max_turns", DEFAULT_MAX_TURNS)
    if not _count(max_turns) or not 1 <= max_turns <= MAX_BASELINE_SEED:
        raise WaveRequestError("the max_turns are a 32-bit whole number of at least 1")
    if not isinstance(found["teams"], list) or not isinstance(found["entries"], list):
        raise WaveRequestError("a wave request carries its teams and its entries as lists")
    teams = tuple(_team(t) for t in found["teams"])
    if any(b.index <= a.index for a, b in itertools.pairwise(teams)):
        raise WaveRequestError("the teams are sorted by index and unique")
    held = {t.index for t in teams}
    entries = tuple(_entry(e, held) for e in found["entries"])
    if any(e.open for e in entries):
        raise WaveRequestError("the Python wave host plays closed-sheet entries only")
    if len({e.game for e in entries}) != len(entries):
        raise WaveRequestError("the entries name each game once")
    if held != {i for e in entries for i in e.teams}:
        raise WaveRequestError("the request carries exactly the teams its entries use")
    return WaveRequest(
        found["generation"],
        found["attempt"],
        found["ledger_hash"],
        found["policy_id"],
        found["threads"],
        _sampling(found["sampling"]),
        max_turns,
        found["inference_env_path"],
        teams,
        entries,
    )


# -- the host ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PortContext:
    """What a port factory is given besides the request: the settings and the networks' shape."""

    dex: Path
    root: Path
    regime: str
    slots: int
    buckets: tuple[Bucket, ...]
    encoder_config: dict[str, Any]
    layout: Layout
    max_picks: int
    damage_aware: str | None = None
    """The damage-aware seat's configuration (JSON text) from ``--damage-aware-config``, or None."""


PortFactory = Callable[[WaveRequest, PortContext], tuple[HostPort, QuerySource]]


def slots_for(games: int, limit: int) -> int:
    """The games in flight: at most ``limit``, and no more than the two half-waves can use."""
    return max(1, min(limit, -(-games // HALVES)))


def plan_row(request: WaveRequest, entry: Entry, dense: Mapping[int, int]) -> PlanRow:
    """One plan entry as the binding's ``PlanRow``: the one place seat codes meet the binding.

    The entry's ``baseline_seed`` goes to the binding exactly when a seat is 2 (random-legal),
    which is what the binding requires.
    """
    p1, p2 = (dense[i] for i in entry.teams)
    hashes = {t.index: t.hash for t in request.teams}
    return rust_host.plan_row(
        rust_host.PlanEntry(
            index=entry.game,
            seed=entry.seed,
            attempt=request.attempt,
            ledger_hash=request.ledger_hash,
            team_indices=[p1, p2],
            team_hashes=[hashes[entry.teams[0]], hashes[entry.teams[1]]],
            seats=entry.seats,
            baseline_seed=entry.baseline_seed if SEAT_RANDOM_LEGAL in entry.seats else None,
        )
    )


def split_stats(stats: Mapping[str, int], policy_ns: int) -> tuple[dict[str, int], dict[str, int]]:
    """The host's counters and the four stages in nanoseconds (``policy_ns`` is measured here).

    The host's phase timers are the ``*_ns`` entries of its stats (MC-4, MC-5); a port without
    them (a test double) leaves those stages at 0.
    """
    counters = {k: v for k, v in stats.items() if k not in HOST_STAGE_KEYS}
    if len(counters) > MAX_STATS - EXTRA_STATS or not all(
        STAT_NAME.fullmatch(k) and _count(v) for k, v in counters.items()
    ):
        raise WaveHostError("the host's stats are whole numbers under lowercase names, at most 64")
    host = {k: stats.get(k, 0) for k in HOST_STAGE_KEYS}
    if not all(_count(v) for v in host.values()):
        raise WaveHostError("the host's stage timers are whole nanoseconds")
    stages = {**host, "policy_ns": policy_ns}
    return counters, {k: stages[k] for k in STAGE_KEYS}


def priors_dir(request: WaveRequest) -> Path:
    """The attempt's ``rescore-priors/<attempt>/`` directory beside ``inference-env.json``.

    The TypeScript reader (``priorsDir``) looks in the same place.
    """
    return Path(request.inference_env_path).parent / "rescore-priors" / str(request.attempt)


def native_port(request: WaveRequest, context: PortContext) -> tuple[HostPort, QuerySource]:
    """The real ``areneon_loop_py.Host`` over the request's plan, as a port and a query source."""
    native = importlib.import_module("areneon_loop_py")
    dense = {team.index: i for i, team in enumerate(request.teams)}
    plan = [plan_row(request, entry, dense) for entry in request.entries]
    widest = context.buckets[-1].max_candidates
    encoder = (
        str(context.root),
        json.dumps(context.encoder_config, sort_keys=True),
        json.dumps([team.sets for team in request.teams]),
        HALVES * context.slots * widest,
    )
    extra: dict[str, str] = {
        # the host leaves the probabilities its policy played with, for the re-score
        "priors_dir": str(priors_dir(request)),
    }
    if context.damage_aware is not None:
        # the pool's teams as sets are the request's; a seat reads its own team's by index
        config = json.loads(context.damage_aware)
        config["team_sets"] = [team.sets for team in request.teams]
        extra["damage_aware"] = json.dumps(config, sort_keys=True)
    sampling = request.sampling
    try:
        host = native.Host(
            str(context.dex),
            [team.packed for team in request.teams],
            plan,
            context.slots,
            request.threads,
            request.max_turns,
            request.policy_id,
            context.regime,
            sampling.mode == "argmax",
            sampling.truncation_min_ppm or None,
            [(b.max_candidates, b.rows) for b in context.buckets],
            encoder,
            **extra,
        )
    except ValueError as exc:
        # the binding's refusals state a rule (the missing admission among them), never a value
        raise WaveHostError(f"the host cannot be set up: {exc}") from exc
    port = RustHostPort(host)
    source = ArenaQuerySource(port.row_tensors, context.layout, context.max_picks)
    return port, source


# -- one attempt ---------------------------------------------------------------------------------


class _TimedInference(BucketedInference):
    """The inference with the nanoseconds its forwards took (the policy stage)."""

    policy_ns = 0

    def forward_rows(
        self, role: str, index: int, queries: Sequence[EncodedQuery]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        start = time.perf_counter_ns()
        try:
            return super().forward_rows(role, index, queries)
        finally:
            self.policy_ns += time.perf_counter_ns() - start


class _Source:
    """The query source of the attempt's host, set when the driver builds it."""

    current: QuerySource | None = None

    def queries(self, half: int, rows: Sequence[Any]) -> Sequence[EncodedQuery]:
        if self.current is None:
            raise WaveHostError("rows were asked for before the host was built")
        return self.current.queries(half, rows)


def _record_object(raw: Any) -> dict[str, Any]:
    value = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(value, dict):
        raise WaveHostError("a host record is an object")
    return value


def checked_records(request: WaveRequest, raw: Sequence[Any]) -> list[dict[str, Any]]:
    """The attempt's records, held to the plan (every game once, none it did not ask for).

    Each record's dense team numbers (the host's pool is the request's teams in order) are mapped
    back to the request's pool indices.
    """
    pool_index = {i: team.index for i, team in enumerate(request.teams)}
    games = {entry.game for entry in request.entries}
    records = []
    seen: set[int] = set()
    for item in raw:
        record = _record_object(item)
        game = record.get("plan_index")
        placed = record.get("team_indices")
        if game not in games or game in seen:
            raise WaveHostError("the host returned a record the plan did not ask for, or twice")
        if (
            not isinstance(placed, dict)
            or set(placed) != set(SEATS)
            or any(placed[s] not in pool_index for s in SEATS)
        ):
            raise WaveHostError("a record names a team the request does not carry")
        seen.add(game)
        records.append({**record, "team_indices": {s: pool_index[placed[s]] for s in SEATS}})
    if seen != games:
        raise WaveHostError("the host did not return a record for every game of the plan")
    return sorted(records, key=lambda r: r["plan_index"])


def write_environment(path: str, document: Mapping[str, Any]) -> None:
    """``inference-env.json`` at the request's path; an attempt rerun must find it the same."""
    target = Path(path)
    if target.name != fp.FINGERPRINT_FILE:
        raise WaveRequestError(f"the inference_env_path names {fp.FINGERPRINT_FILE}")
    if target.exists():
        try:
            same = fp.same_environment(dict(document), fp.read_fingerprint(target))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise WaveHostError("the generation's inference environment cannot be read") from exc
        if not same:
            raise WaveHostError("the inference environment differs from the generation's own")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    fp.write_fingerprint(target.parent, document)


@dataclass(frozen=True)
class Ports:
    """The seams of the process: where the networks come from, the R-inv pool and the host.

    ``pool_identity`` names the pool without encoding it (a hash of everything the pool is made
    from); without it, or without ``probe_of``, the R-inv result cache is not used.
    """

    networks_of: Callable[[argparse.Namespace], tuple[dict[str, PolicyNetwork], GameData]]
    pool_of: Callable[[argparse.Namespace, dict[str, PolicyNetwork], GameData], list[EncodedQuery]]
    make_port: PortFactory
    pool_identity: (
        Callable[[argparse.Namespace, dict[str, PolicyNetwork], GameData], str] | None
    ) = None
    probe_of: (
        Callable[[argparse.Namespace, dict[str, PolicyNetwork], GameData], list[EncodedQuery]]
        | None
    ) = None
    """The few queries a cache hit re-checks on this process's device; with ``pool_identity``,
    what the R-inv result cache needs."""
    graph_queries_of: (
        Callable[[argparse.Namespace, dict[str, PolicyNetwork], GameData], list[EncodedQuery]]
        | None
    ) = None
    """Queries for every (role, bucket) graph. R-inv takes the graphs that the ``pool_of`` queries
    do not reach from them, and the full check across workers those that the ``probe_of`` queries
    do not reach. Without it, each checks the graphs of its own queries only."""


def load_networks(args: argparse.Namespace) -> tuple[dict[str, PolicyNetwork], GameData]:
    game = setup.load_game(Path(args.engine_data)) if args.engine_data else setup.load_game()
    if args.seeded_config and not args.run_dir:
        return setup.seeded_pair(Path(args.seeded_config), game), game
    if args.run_dir and args.preview and args.battle and not args.seeded_config:
        return setup.load_pair(Path(args.run_dir), args.preview, args.battle, game), game
    raise WaveHostError("give --run-dir with --preview and --battle, or --seeded-config")


def rinv_pool(
    args: argparse.Namespace, nets: dict[str, PolicyNetwork], game: GameData
) -> list[EncodedQuery]:
    """The committed and fresh queries of both roles, encoded for the networks' own encoders.

    With ``--rinv-cache`` the encoded pool is kept in that directory under ``pool_key`` of its
    identity, so a later process with the same views, seed, encoders, code and torch reads it
    back, tensor for tensor, instead of encoding it again.
    """
    views = _rinv_views(args)
    store = cache.RinvCache(Path(args.rinv_cache)) if args.rinv_cache else None
    key = cache.pool_key(_pool_identity(views, args.seed, nets, game)) if store else None
    if store is not None and key is not None and (found := store.lookup_pool(key)) is not None:
        return found
    pool: list[EncodedQuery] = []
    for role, net in nets.items():
        encoder = Encoder(game, net.config.encoder)
        pool += corpus.encode_pool(
            encoder, [v for v in views if v["observation"]["kind"] == role], args.seed
        )
    pool = fitting(pool, nets)
    if store is not None and key is not None:
        store.store_pool(key, pool)
    return pool


def rinv_graph_queries(
    args: argparse.Namespace, nets: dict[str, PolicyNetwork], game: GameData
) -> list[EncodedQuery]:
    """``corpus.GRAPH_QUERIES`` queries for every graph of the default buckets: what the start
    checks take the graphs from that their own queries do not reach."""
    encoders = {role: Encoder(game, net.config.encoder) for role, net in nets.items()}
    return corpus.graph_queries(
        encoders, DEFAULT_CANDIDATE_BUCKETS, corpus.GRAPH_QUERIES, args.seed
    )


def _rinv_views(args: argparse.Namespace) -> list[dict[str, Any]]:
    return corpus.sample_views() + corpus.corpus_views(args.rinv_views)


def _pool_identity(
    views: list[dict[str, Any]], seed: int, nets: dict[str, PolicyNetwork], game: GameData
) -> str:
    # an identity, not a hashed record: plain sorted-key JSON is enough (and faster than JCS)
    document = json.dumps(
        {
            "views": views,
            "graphs": {
                "widths": DEFAULT_CANDIDATE_BUCKETS,
                "queries": corpus.GRAPH_QUERIES,
                "corpus": corpus.corpus_digest(),
            },
            "seed": seed,
            "encoders": {
                role: encoder_version(game, nets[role].config.encoder) for role in sorted(nets)
            },
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(document.encode()).hexdigest()


def rinv_pool_identity(
    args: argparse.Namespace, nets: dict[str, PolicyNetwork], game: GameData
) -> str:
    """What ``rinv_pool`` and ``rinv_graph_queries`` are made from, hashed: the views, what every
    graph is given, the seed and each role's encoder.

    The queries are a pure function of these (and of the encoder's code, which the cache key's code
    digest covers), so equal identities mean equal queries.
    """
    return _pool_identity(_rinv_views(args), args.seed, nets, game)


def rinv_probe(
    args: argparse.Namespace, nets: dict[str, PolicyNetwork], game: GameData
) -> list[EncodedQuery]:
    """The probe queries of a cache hit: per role, ``PROBE_PER_ROLE`` of the pool's views at even
    steps of their candidate counts (so the probe reaches every bucket the pool does), encoded
    for the role's own encoder. A pure function of what ``rinv_pool_identity`` hashes."""
    views = corpus.sample_views() + corpus.corpus_views(args.rinv_views)
    probe: list[EncodedQuery] = []
    for role, net in sorted(nets.items()):
        mine = sorted(
            (v for v in views if v["observation"]["kind"] == role),
            key=lambda v: len(v["candidates"]),
        )
        step = max(1, len(mine) // cache.PROBE_PER_ROLE)
        encoder = Encoder(game, net.config.encoder)
        probe += [corpus.encode_view(encoder, v) for v in mine[::step][: cache.PROBE_PER_ROLE]]
    return fitting(probe, nets)


def fitting(queries: list[EncodedQuery], nets: dict[str, PolicyNetwork]) -> list[EncodedQuery]:
    """The queries that fit the graphs' fixed token rows (``token_rows_of``).

    A corpus view with an Illusion phantom entry has more Pokémon rows than both teams; the
    service can never serve such a query (a run's teams leave Illusion out), so the R-inv pool
    and the cache probe leave it out instead of failing the whole environment check on it.
    """
    rows = token_rows_of(nets)
    return [q for q in queries if q.mon_cat.shape[0] <= rows]


DEFAULT_PORTS = Ports(
    load_networks, rinv_pool, native_port, rinv_pool_identity, rinv_probe, rinv_graph_queries
)


EVIDENCE_PREFIX = "areneon wave host: evidence "
AUTO_ROWS = "auto"
SEATS_PER_GAME = len(SEATS)


def rows_argument(text: str) -> int | str:
    """``--rows``: a positive number of rows, or ``auto``."""
    if text == AUTO_ROWS:
        return text
    try:
        rows = int(text)
    except ValueError:
        rows = 0
    if rows < 1:
        raise argparse.ArgumentTypeError(f"rows is a positive whole number or {AUTO_ROWS}")
    return rows


def auto_rows(slots: int) -> int:
    """Rows that fit the wave: a half-wave parks at most one row per (slot, seat) (the driver
    refuses two for one), so no forward holds more than ``2 * slots`` queries; capped at the
    default row count (a longer group is cut into replays by the driver anyway)."""
    return min(DEFAULT_ROWS, SEATS_PER_GAME * slots)


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="areneon_ml.native_play.wave_host")
    parser.add_argument("--dex", required=True, help="the format export (dex.json) the host reads")
    parser.add_argument("--root", default=str(corpus.REPO), help="the root of the engine data")
    parser.add_argument("--run-dir")
    parser.add_argument("--preview")
    parser.add_argument("--battle")
    parser.add_argument("--seeded-config", help="an untrained pair of this run config (tests)")
    parser.add_argument("--engine-data")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--rows",
        type=rows_argument,
        default=None,
        help="rows of every bucket (default: 512, 128 for the widest); 'auto' sizes them to the "
        "wave: two rows per game slot, the most one half-wave parks for one network. The row "
        "counts are part of the inference identity, so a run keeps one setting throughout",
    )
    parser.add_argument("--slots", type=int, default=DEFAULT_SLOTS)
    parser.add_argument(
        "--damage-aware-config",
        help="the damage-aware seat's configuration (JSON): its admission record and its services",
    )
    parser.add_argument("--regime", choices=["closed", "open"], default="closed")
    parser.add_argument("--rinv-checks", type=int, default=2_000)
    parser.add_argument("--rinv-views", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--rinv-cache",
        default=os.environ.get(cache.CACHE_ENV),
        help="a directory of passed R-inv results shared by host processes (a result is adopted "
        f"only under its exact key); default ${cache.CACHE_ENV}, none without it",
    )
    return parser.parse_args(list(argv))


def play(
    request: WaveRequest,
    args: argparse.Namespace,
    ports: Ports,
    evidence: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, int], list[Any]]:
    """One attempt: the checked records, the host's counters, the stages, the damage-aware seats.

    The last is each damage-aware seat's report (counts, routing, shadow check) by plan index and
    seat, empty when the plan seats none.
    """
    sync = cuda_sync.set_blocking_sync(torch.device(args.device))  # before any CUDA context
    if sync is not None and evidence is not None:
        evidence(sync)
    nets, game = ports.networks_of(args)
    slots = slots_for(len(request.entries), args.slots)
    inference = _TimedInference(
        nets,
        setup.fillers(nets, game),
        torch.device(args.device),
        rows=auto_rows(slots) if args.rows == AUTO_ROWS else args.rows,
        temperature_ppm=request.sampling.temperature_ppm,
    )
    encoder = nets["battle"].config.encoder
    if nets["preview"].config.encoder != encoder:
        raise WaveHostError("the two networks share one encoder configuration")
    context = PortContext(
        dex=Path(args.dex),
        root=Path(args.root),
        regime=args.regime,
        slots=slots,
        buckets=inference.buckets,
        encoder_config=encoder.as_dict(),
        layout=Encoder(game, encoder).layout,
        max_picks=encoder.max_picks,
        damage_aware=damage_aware_config(request, args),
    )
    delegate = _Source()
    driver = NativeDriver(inference, delegate)

    made: list[HostPort] = []

    def make_host() -> HostPort:
        port, delegate.current = ports.make_port(request, context)
        made.append(port)
        return port

    environment = ensure_environment(driver, inference, nets, game, args, ports, evidence)
    write_environment(request.inference_env_path, environment)
    result = driver.run_attempt(make_host)
    records = checked_records(request, result.records)
    counters, stages = split_stats(_stats_dict(result.stats), inference.policy_ns)
    reports: list[Any] = []
    if context.damage_aware is not None:
        reader = getattr(made[-1], "seat_reports", None)
        if reader is None:
            raise WaveHostError("the host reports no damage-aware seats")
        reports = list(reader())
    stats = {**counters, "policy_rows": result.rows, "replays": result.replays}
    return records, stats, stages, reports


def ensure_environment(  # noqa: PLR0913, PLR0917
    driver: NativeDriver,
    inference: BucketedInference,
    nets: dict[str, PolicyNetwork],
    game: GameData,
    args: argparse.Namespace,
    ports: Ports,
    evidence: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """R-inv and the fingerprint, from the result cache when its exact key is there.

    With ``--rinv-cache`` and a pool identity and probe, the key covers every input of the
    measurement (``startup_cache.rinv_key``). A hit is taken only when the self-referential probe
    (``startup_cache.gate_probe``, on the ``probe_of`` queries) passes on this process's device
    now, whatever the weights are: it then neither encodes the pool nor
    measures. Anything else (no entry, a refused directory, a probe that differs) runs R-inv in
    full and stores the passed result. A failed R-inv raises and stores nothing. Every outcome is
    reported to ``evidence`` (and appended to the cache directory's events file), never put into
    the fingerprint.
    """
    say = evidence or (lambda _event: None)
    store = None
    key = None
    probe = None
    if args.rinv_cache and ports.pool_identity is not None and ports.probe_of is not None:
        store = cache.RinvCache(
            Path(args.rinv_cache), lambda m: say({"kind": "rinv_cache_note", "note": m})
        )
        base = fp.fingerprint(inference.config_hash, fp.r_inv_entry(False, 0, NO_REPORT))
        key = cache.rinv_key(
            base=base,
            runtime=cache.runtime_inputs(inference.device),
            game=game,
            fillers=setup.fillers(nets, game),
            pool_identity=ports.pool_identity(args, nets, game),
            checks=args.rinv_checks,
            seed=args.seed,
        )
    found = store.lookup(key) if store is not None and key is not None else None
    event: dict[str, Any] = {"kind": "rinv_cache", "outcome": "bypass", "key": key}
    hit = None
    if store is not None and ports.probe_of is not None:
        probe = ports.probe_of(args, nets, game)
        event["outcome"] = "miss"
        event["reason"] = "no usable entry" if found is None else "probe failed"
        if found is not None:
            enough = _probe_is_enough(inference, nets, probe)
            plan = cache.gate_plan(inference, {}, probe, sorted(nets))
            got = cache.gate_probe(inference, plan, args.seed) if enough else None
            event["probe"] = {"queries": len(probe), "passed": got is not None}
            if got is not None:
                hit = found
                event["outcome"], event["reason"] = "hit", "probe matched"
            elif not enough:
                event["reason"] = "probe too small"
    with tempfile.TemporaryDirectory() as scratch:
        pool = [] if hit is not None else ports.pool_of(args, nets, game)
        more: list[EncodedQuery] = []
        if hit is None and ports.graph_queries_of is not None:
            more = ports.graph_queries_of(args, nets, game)
        environment = driver.ensure_environment(
            Path(scratch),
            pool,
            args.rinv_checks,
            args.seed,
            cached=None if hit is None else hit.r_inv,
            graph_queries=more,
        )
    if store is not None and key is not None and hit is None and driver.report is not None:
        store.store(key, environment["r_inv"], driver.report.as_dict())
    if store is not None:
        event["report_sha256"] = environment["r_inv"]["report_sha256"]
        event["pid"] = os.getpid()
        say(event)
        store.record(event)
    return environment


def _probe_is_enough(
    inference: BucketedInference, nets: Mapping[str, PolicyNetwork], probe: Sequence[EncodedQuery]
) -> bool:
    """Whether the probe holds ``GATE_MIN_PER_ROLE`` distinct queries of every role besides the
    filler: a probe of nothing passes trivially, and a hit rests on it."""
    for role in nets:
        filler = rinv.query_key(inference.filler(role))
        keys = {rinv.query_key(q) for q in probe if q.kind == role}
        if len(keys - {filler}) < cache.GATE_MIN_PER_ROLE:
            return False
    return True


def damage_aware_config(request: WaveRequest, args: argparse.Namespace) -> str | None:
    """The damage-aware seat's configuration text, required exactly when the plan seats it.

    Fail closed: a plan that seats the native damage-aware without a configuration naming its
    admission record is refused here, before a host is built or an engine started. The binding
    then checks the record itself (``MissingAdmission``, a refused record).
    """
    seated = any(SEAT_DAMAGE_AWARE in entry.seats for entry in request.entries)
    if not seated:
        return None
    if not args.damage_aware_config:
        raise WaveHostError(
            "a damage-aware seat needs --damage-aware-config naming its admission record: "
            "no admitted record, no seat"
        )
    try:
        text = Path(args.damage_aware_config).read_text(encoding="utf-8")
        config = json.loads(text)
    except FileNotFoundError as exc:
        raise WaveHostError(
            "the damage-aware configuration does not exist: no admitted record, no seat"
        ) from exc
    except (OSError, ValueError) as exc:
        raise WaveHostError("the damage-aware configuration is a readable JSON object") from exc
    if not isinstance(config, dict) or "team_sets" in config:
        raise WaveHostError(
            "the damage-aware configuration is a JSON object; the request carries the team sets"
        )
    return text


def _stats_dict(stats: Any) -> dict[str, int]:
    if not isinstance(stats, Mapping):
        raise WaveHostError("the host's stats are a mapping of names to whole numbers")
    return dict(stats)


def events_of(
    records: Sequence[dict[str, Any]],
    stats: Mapping[str, int],
    stages: Mapping[str, int],
    seats: Sequence[Any] = (),
) -> list[bytes]:
    """The stdout lines of a finished attempt: each record, then ``done`` last.

    ``seat_reports`` is in ``done`` only when a damage-aware seat played, so every other wave
    keeps its bytes.
    """
    lines = [jcs({"kind": "record", "record": r}) for r in records]
    done: dict[str, Any] = {"kind": "done", "games": len(records)}
    if stats or any(stages.values()):
        done["stats"] = dict(stats)
        done["stages"] = dict(stages)
    if seats:
        done["seat_reports"] = list(seats)
    lines.append(jcs(done))
    return lines


def run(
    argv: Sequence[str],
    stdin: TextIO,
    stdout: TextIO,
    stderr: TextIO,
    ports: Ports = DEFAULT_PORTS,
) -> int:
    """Read one request line, play it, write the events; exit 0, 1 (failed) or 2 (bad request)."""
    try:
        args = parse_args(argv)
        request = parse_request(stdin.readline())
        if stdin.readline().strip():
            raise WaveRequestError("the wave request is one line: nothing follows it")
        if not request.entries:
            lines = events_of([], {}, {})
        else:

            def evidence(event: dict[str, Any]) -> None:
                stderr.write(EVIDENCE_PREFIX + jcs(event).decode() + "\n")

            records, stats, stages, seats = play(request, args, ports, evidence)
            lines = events_of(records, stats, stages, seats)
    except WaveRequestError as exc:
        stderr.write(f"areneon wave host: {exc}\n")
        return EXIT_REQUEST
    except DriverError as exc:
        stderr.write(f"areneon wave host: {exc}\n")
        return EXIT_FAILURE
    except Exception as exc:  # the entry point: anything unexpected fails the attempt, by type
        stderr.write(f"areneon wave host: unexpected {type(exc).__name__}\n")
        return EXIT_FAILURE
    stdout.write("".join(line.decode("utf-8") + "\n" for line in lines))
    stdout.flush()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run(sys.argv[1:] if argv is None else argv, sys.stdin, sys.stdout, sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
