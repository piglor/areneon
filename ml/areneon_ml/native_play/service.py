"""The per-GPU inference service of ADR-034 (§1, §3; #1682).

One service lives for a run. It owns the ``BucketedInference`` (graphs captured once per
(role, bucket)), one ``ServiceRing`` per Rust game worker, and the checkpoints it serves. Workers
publish half-waves into their rings; ``serve_step`` gathers every published section of every ring,
groups them by (role, bucket) and runs them in replays of the bucket's fixed shape, rows of
different workers side by side. Under a passing R-inv a row's answer does not depend on which rows
share its replay, so a game is a function of its inputs for any worker count and arrival order;
the replay plan itself is a pure function of the published sections (ring order, then section
order), never of timing.

Weights are replaced by ``reload``: a copy into the parameters the captured graphs read in place,
no re-capture. R-inv is a property of the device, drivers, shapes and kernel configuration, not of
the weights' values: it runs in full at start (``ensure_environment``, with the R-inv result cache)
and again only if the environment fingerprint or the graph configuration changes, which a reload
cannot do. Instead every reload is followed by ``reload_gate`` before any half-wave is served: a
probe of every (role, bucket) graph on rows the service served in the previous generation (the
row's own answer alone in row 0 equals its answer at other rows, and is finite), the sampled
cross-worker check the first time a checkpoint pair is served, and the full R-inv with the full
cross-worker check on the first reload after start and on every 25th reload, or at once when the
probe fails. The first reload is exempt from the full checks when the start's own still stand
(``_why_start_checks_fall``): this process measured both itself and both passed, the weights now
served are the measured ones and the environment is unchanged. A failing full R-inv raises (the
run stops); a failing cross-worker check falls back to ``per_worker`` batching as at start.

A half-wave is never served between a reload and its gate: ``serve_step`` refuses while a reload
is ungated, and a gate that fails leaves the service refusing.

After a gate, ``inference-env.json`` keeps its fields and its fingerprint; its R-inv entry's
``report_sha256`` becomes the SHA-256 of the JCS document ``{"prev": <the previous
report_sha256>, "gate": <the gate's report>}``, where the previous one is the start report's for
the first gate and the file's current one after that, so the hashes form a chain from the start
report. The gate's report holds the generation, the kind of gate that ran, the checkpoint ids and
weight digests served, the number of probe queries and their answer digests, the batching in
force and the cross-worker placements run (and the full R-inv report's own hash when it ran, or
``"full_checks": "start"`` for a first reload that the start's own checks stand for). It
is the same for the same inputs and differs for every generation; timings are reported as
evidence only, never hashed. ``r_inv.queries`` stays the query count of the last full R-inv, and
``batching`` in the file stays what the start wrote (a later fall back to ``per_worker`` is in
the gate report), so a rerun that writes the same environment finds the file as it expects.

Spawn contract (the Rust worker, ``areneon-wave-worker``): ``spawn_workers`` starts worker ``i``
with ``--policy ring --ring-fd <fd> --ring-req-fd <fd> --ring-done-fd <fd> --service-pid <pid>
--encoder-version enc<N>:<hex> --environment <inference-env.json>`` and ``pass_fds`` the
ring's memfd and the eventfd pair; its stdin and stdout are the descriptors the driver gave the
service (``3 + 2i`` and ``4 + 2i``), see ``docs/architecture/native-inference-ring.md``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import select
import signal
import subprocess
import sys
import time
from collections import Counter, deque
from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from areneon_contracts.contracts import jcs, sha256_hex

from areneon_ml.model.encoder import EncodedQuery, Encoder, encoder_version
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import PolicyNetwork
from areneon_ml.native_play import cuda_sync, rinv, setup
from areneon_ml.native_play import fingerprint as fp
from areneon_ml.native_play import ring_layout as rl
from areneon_ml.native_play import startup_cache as cache
from areneon_ml.native_play.buckets import DEFAULT_CANDIDATE_BUCKETS
from areneon_ml.native_play.host import NO_REPORT, NativeDriver, RinvFailed
from areneon_ml.native_play.inference import POLL_SECONDS, BucketedInference, Issued
from areneon_ml.native_play.ring import ServiceRing, ring_name
from areneon_ml.native_play.softmax import FULL_TEMPERATURE_PPM
from areneon_ml.native_play.startup_cache import CROSS_PROBE_CHECKS
from areneon_ml.parent_death import set_pdeathsig as _set_pdeathsig
from areneon_ml.phase_log import phase, started

WORKER_STDIO_BASE = 3  # the driver's pipes for worker i are the service's fds 3 + 2i and 4 + 2i
IDLE_SECONDS = 1.0
STOP_GRACE_SECONDS = 5.0  # terminate, wait this long, then kill
#: How every worker plays a generation with open and closed team sheets: one regime after the other
#: (``apart``, also when it is unset) or both at the same time. The games are the same either way.
REGIMES_ENV = "ARENEON_NATIVE_REGIMES"
LARGEST_FIRST_ENV = "ARENEON_LARGEST_FIRST"
#: Names a file that gets, for each generation, how many decisions the graph calls held.
CALL_LOG_ENV = "ARENEON_CALL_LOG"
REGIMES = ("apart", "together")
ENCODER_CONFIG_FILE = "encoder-config.json"
CALLS_AHEAD = (1, 2)  # calls on the way to the device at once; two keep it busy, and use one thread
CROSS_CHECKS = 200  # placements of the cross-worker R-inv variant at start
#: Placements in each graph that those do not reach. Games play Team Preview in one graph only (a
#: full team has 360 orders), so its others get fewer.
CROSS_GRAPH_CHECKS = {"battle": 25, "preview": 12}
RELOAD_FULL_EVERY = 25  # the reload gate runs the full R-inv at the first reload and every 25th
CONTROL_PROTOCOL = "service-control/1"
CONTROL_POLL_SECONDS = 0.05  # how often an ``until_idle`` loop looks at the clock
CONTROL_MAX_LINE = 1 << 20  # a request line longer than this ends the service


SERVICE_EVIDENCE_PREFIX = "areneon inference service: evidence "
PHASE_PROCESS = "service"  # the process name of the service's start-up phase marks (phase_log)


class ServiceError(RuntimeError):
    """The service cannot serve (a reload that would need a re-capture, a spawn that failed)."""


@dataclass(frozen=True)
class _Pending:
    ring: int
    section: int
    queries: list[EncodedQuery]


#: One call: its role, its bucket and the sections it answers.
type _Batch = tuple[str, int, list[_Pending]]


@dataclass(frozen=True)
class _Started:
    """What ``ensure_environment`` left for the reload gate: the arguments and ports of the
    start, where ``inference-env.json`` is, what it holds, whether this process measured and
    passed both full checks (a stored result does not count), and on which weights."""

    args: argparse.Namespace
    ports: Any
    directory: Path
    document: dict[str, Any]
    measured: bool
    digests: dict[str, str]  # role -> weights digest


@dataclass(frozen=True)
class _Reloaded:
    """The reload the next gate checks: its number, what it served and the weights' digests."""

    number: int
    checkpoints: dict[str, str]  # role -> checkpoint id (or weights digest for a plain reload)
    digests: dict[str, str]


def _generation_seed(seed: int, generation: int) -> int:
    """The gate's PRNG seed: a pure function of the run's seed and the generation index."""
    return int.from_bytes(hashlib.sha256(f"{seed}:{generation}".encode()).digest()[:8], "big")


def _replace_environment(directory: Path, document: Mapping[str, Any]) -> None:
    """Replace ``inference-env.json`` in ``directory`` with ``document`` in one step, so a reader
    sees the old file or the new one, never part of either."""
    scratch = directory / f".{fp.FINGERPRINT_FILE}.{os.getpid()}.tmp"
    try:
        scratch.write_bytes(jcs(dict(document)) + b"\n")
        os.replace(scratch, directory / fp.FINGERPRINT_FILE)
    finally:
        scratch.unlink(missing_ok=True)


def _same_config(a: Mapping[str, PolicyNetwork], b: Mapping[str, PolicyNetwork]) -> bool:
    return set(a) == set(b) and all(a[r].config.as_dict() == b[r].config.as_dict() for r in a)


def _same_tables(a: PolicyNetwork, b: PolicyNetwork) -> bool:
    """Whether two networks carry equal game-derived tables (the buffers a checkpoint does not
    hold): networks built from different game data must not be served by one capture."""
    have, want = dict(a.named_buffers()), dict(b.named_buffers())
    kept = set(a.state_dict())
    tables = {n for n in have if n not in kept} | {n for n in want if n not in kept}
    return all(
        n in have
        and n in want
        and have[n].dtype == want[n].dtype
        and have[n].shape == want[n].shape
        and torch.equal(have[n].cpu(), want[n].cpu())
        for n in tables
    )


class InferenceService:
    """The service of one GPU: graphs, rings, serving loop, reload.

    ``mix_workers=False`` is ADR-034 §3's fallback when R-inv fails across workers but holds
    within one: every published section is served in its own replay, so an answer never depends
    on another worker's rows (it costs batch fill, not correctness).
    """

    def __init__(  # noqa: PLR0913
        self,
        networks: dict[str, PolicyNetwork],
        fillers: dict[str, EncodedQuery],
        game: GameData,
        *,
        run_id: str,
        workers: int,
        device: torch.device,
        halves: int = 2,
        rows: int | None = None,
        widths: Sequence[int] = DEFAULT_CANDIDATE_BUCKETS,
        temperature_ppm: int = FULL_TEMPERATURE_PPM,
        timeout: float = 30.0,
        mix_workers: bool = True,
        gpus: int = 1,
        stdio_base: int | None = None,
        largest_first: bool = False,
        calls_ahead: int = 1,
    ) -> None:
        if workers < 1:
            raise ServiceError("a service needs at least one worker")
        if calls_ahead not in CALLS_AHEAD:
            raise ServiceError("the calls on the way to the device are 1 or 2")
        self.calls_ahead = calls_ahead
        self.stdio_base = stdio_base
        self.stopping = False  # stop() has begun: a later signal or stop() leaves it alone
        self._stdio_open: set[int] = set()
        if (
            stdio_base is not None
        ):  # before any eventfd: a new descriptor must not take their numbers
            for fd in range(stdio_base, stdio_base + 2 * workers):
                try:
                    os.fstat(fd)
                except OSError as exc:
                    raise ServiceError("a driver pipe descriptor is not open") from exc
                self._stdio_open.add(fd)
        encoder = networks["battle"].config.encoder
        if networks["preview"].config.encoder != encoder:
            raise ServiceError("the two networks share one encoder configuration")
        self.inference = BucketedInference(
            networks,
            fillers,
            device,
            candidate_widths=widths,
            rows=rows,
            temperature_ppm=temperature_ppm,
            largest_first=largest_first,
        )
        self.game = game
        self.networks = networks
        self.encoder_version = encoder_version(game, encoder)
        self.layout = Encoder(game, encoder).layout
        self.params = rl.RingParams.for_layout(
            self.layout,
            self.encoder_version,
            halves,
            tuple((b.max_candidates, b.rows) for b in self.inference.buckets),
            rl.MAX_ROWS,  # the arena's rows (the worker's), not the networks' token rows
            encoder.max_picks,
        )
        self.run_id = run_id
        self.mix_workers = mix_workers
        self.gpus = gpus
        # the service copies each section into its own buffers; zero-copy (cudaHostRegister of the
        # mappings, gate G-0') is recorded here only when the service really issues H2D from them
        self.host_register = "copy"
        self.batching = "mixed" if mix_workers else "per_worker"
        self.rings: list[ServiceRing] = []
        self._call_log = os.environ.get(CALL_LOG_ENV) or None
        # per (role, bucket): the calls by their decisions, and the workers' sections by theirs
        self._calls: dict[tuple[str, int], tuple[Counter[int], Counter[int]]] = {}
        self.processes: list[subprocess.Popen[bytes]] = []
        try:
            for index in range(workers):
                self.rings.append(ServiceRing(ring_name(run_id, index), self.params, timeout))
        except BaseException:
            self.stop()
            raise
        self.sources = [ring.query_source(self.layout) for ring in self.rings]
        self.replays_served = 0
        self.reloads = 0  # reloads by checkpoint id since start
        # rows served in this generation and in the one before, per (role, bucket)
        self._reservoirs: dict[tuple[str, int], cache.Reservoir] = {}
        self._previous: dict[tuple[str, int], cache.Reservoir] = {}
        self._started: _Started | None = None
        self._reloaded: _Reloaded | None = None  # a reload that has not been gated yet
        self._pairs_checked: set[tuple[tuple[str, str], ...]] = (
            set()
        )  # pairs whose cross-worker check ran
        self._first_gate_done = False
        self._chain = ""  # the report hash the next gate chains onto
        self._rinv_queries = 0  # the query count of the last full R-inv
        self._failed = False

    # -- environment --------------------------------------------------------------------------

    def ensure_environment(
        self, args: argparse.Namespace, ports: Any, scratch: Path, evidence: Any = None
    ) -> dict[str, Any]:
        """R-inv (or its cached result) and the fingerprint, written as ``inference-env.json``
        into ``scratch``; the service's own run of ``wave_host.ensure_environment``."""
        from areneon_ml.native_play import wave_host  # noqa: PLC0415 (a heavy module, lazily)

        driver = NativeDriver(self.inference, _NoSource(), require_environment=False)
        digests = {r: cache.weights_digest(net) for r, net in self.inference._networks.items()}
        found = wave_host.ensure_environment(  # RinvFailed here: it fails per worker too
            driver, self.inference, self.networks, self.game, args, ports, evidence
        )
        probe_of = ports.probe_of if ports.probe_of is not None else ports.pool_of
        queries = probe_of(args, self.networks, self.game)
        passed = measured = False
        if self.mix_workers:
            passed, measured = self._cross_worker_gate(args, ports, queries, evidence)
            self.mix_workers = passed  # ADR-034 §3: else R-inv holds per worker, not across them
        self.batching = "mixed" if self.mix_workers else "per_worker"
        document = fp.with_service(
            found,
            fp.service_entry(len(self.rings), self.gpus, self.host_register, self.batching),
        )
        wave_host.write_environment(str(scratch / fp.FINGERPRINT_FILE), document)
        # the driver has a report only of an R-inv it ran itself, not of an adopted result
        both = driver.report is not None and driver.report.passed and measured and passed
        self._started = _Started(args, ports, scratch, document, both, digests)
        self._chain = found["r_inv"]["report_sha256"]
        self._rinv_queries = found["r_inv"]["queries"]
        return document

    def _cross_worker_gate(
        self, args: argparse.Namespace, ports: Any, queries: Sequence[EncodedQuery], evidence: Any
    ) -> tuple[bool, bool]:
        """The cross-worker check, or its cached pass: whether it passed, and whether the full
        check ran here.

        With ``--rinv-cache`` and a pool identity the check has a key (``startup_cache.cross_key``).
        A stored pass is adopted only after the first ``CROSS_PROBE_CHECKS`` placements of the
        seeded sequence pass again on this process's device; anything else (no entry, a refused
        directory, a failing sample) runs the full check. Only a pass is stored.
        """
        from areneon_ml.native_play import setup  # noqa: PLC0415 (heavy, as in ``main``)

        pool_identity = getattr(ports, "pool_identity", None)
        if not args.rinv_cache or pool_identity is None:
            return self._full_cross_check(args, ports, queries)[0], True
        say = evidence or (lambda _event: None)
        store = cache.RinvCache(
            Path(args.rinv_cache), lambda m: say({"kind": "rinv_cache_note", "note": m})
        )
        key = cache.cross_key(
            base=fp.fingerprint(self.inference.config_hash, fp.r_inv_entry(False, 0, NO_REPORT)),
            runtime=cache.runtime_inputs(self.inference.device),
            game=self.game,
            fillers=setup.fillers(self.networks, self.game),
            pool_identity=pool_identity(args, self.networks, self.game),
            buckets=self.inference.buckets,
            checks=CROSS_CHECKS,
            graph_checks=CROSS_GRAPH_CHECKS,
            seed=args.seed,
        )
        event: dict[str, Any] = {"kind": "cross_cache", "key": key, "outcome": "miss"}
        passed = measured = False
        if store.lookup_cross(key):
            passed = self.cross_worker_check(queries, CROSS_PROBE_CHECKS, args.seed)
            event["outcome"] = "hit" if passed else "miss"
            event["reason"] = "sample matched" if passed else "sample differs"
        if not passed:
            passed, ran = self._full_cross_check(args, ports, queries)
            measured = True
            if passed:
                store.store_cross(key, ran)
        event["passed"] = passed
        event["pid"] = os.getpid()
        say(event)
        store.record(event)
        return passed, measured

    def cross_worker_check(self, queries: Sequence[EncodedQuery], checks: int, seed: int) -> bool:
        """R-inv across workers (ADR-034 §3): sections of two simulated workers share one replay,
        in either arrival order, and every row's logits and value must equal the bits its section
        gets served alone (the per-worker replay). Seeded; a bucket that cannot hold two rows is
        skipped (nothing to mix)."""
        by = rinv.by_graph(self.inference, queries)
        keys = sorted(k for k in by if self._can_mix(k))
        if not keys:
            return True
        rng = random.Random(seed)
        for _ in range(checks):
            role, index = keys[rng.randrange(len(keys))]
            if not rinv.mixed_placement(self.inference, role, index, by[(role, index)], rng):
                return False
        return True

    def _can_mix(self, graph: tuple[str, int]) -> bool:
        return self.inference.buckets[graph[1]].rows >= rinv.MIN_MIXED_ROWS

    def _graph_queries(self, args: argparse.Namespace, ports: Any) -> list[EncodedQuery]:
        """The ports' queries for every graph; none for ports that make none."""
        graph_queries_of = getattr(ports, "graph_queries_of", None)
        if graph_queries_of is None:
            return []
        found: list[EncodedQuery] = graph_queries_of(args, self.networks, self.game)
        return found

    def _full_cross_check(
        self, args: argparse.Namespace, ports: Any, queries: Sequence[EncodedQuery]
    ) -> tuple[bool, int]:
        """The full check across workers, and the placements it is made of: ``CROSS_CHECKS`` of
        ``queries``, then ``CROSS_GRAPH_CHECKS`` in each graph those queries do not reach, from the
        ports' ``graph_queries_of``, so that no graph serves mixed rows unchecked."""
        if not self.cross_worker_check(queries, CROSS_CHECKS, args.seed):
            return False, CROSS_CHECKS
        reached = rinv.by_graph(self.inference, queries)
        every = rinv.by_graph(self.inference, self._graph_queries(args, ports))
        more = [
            graph
            for graph in sorted(every)
            if graph not in reached and self._can_mix(graph)
            for _ in range(CROSS_GRAPH_CHECKS[graph[0]])
        ]
        rng = random.Random(args.seed)
        passed = all(
            rinv.mixed_placement(self.inference, role, index, every[(role, index)], rng)
            for role, index in more
        )
        return passed, CROSS_CHECKS + len(more)

    def set_ready(self) -> None:
        for ring in self.rings:
            ring.set_ready()

    # -- weights ------------------------------------------------------------------------------

    def reload(self, networks: Mapping[str, PolicyNetwork]) -> None:
        """Replace the weights by copying into the captured parameter storage (no re-capture).

        Only the values may change: the networks' configurations (hence the graph configuration
        hash) must equal the served ones, they must be built from the same game tables, and every
        tensor must have the captured storage's key, dtype and shape (and live on the CPU or the
        served device), else this refuses before touching anything. It also refuses while any
        half-wave is pending: the graphs read the parameters in place. The copy is all or
        nothing: on any failure the previous weights are restored, and if that cannot be done
        the service is marked failed and refuses to serve or reload. A reload that took effect
        leaves the service ungated: ``serve_step`` refuses until ``reload_gate`` has passed.
        """
        self._reload(networks, None)

    def _check_usable(self) -> None:
        if self._failed:
            raise ServiceError("the service failed: its weights could not be restored")

    def _stage(
        self, networks: Mapping[str, PolicyNetwork]
    ) -> list[tuple[str, PolicyNetwork, dict[str, torch.Tensor]]]:
        """Check a reload against the captured storage; nothing is touched."""
        self._check_usable()
        if not _same_config(self.networks, networks):
            raise ServiceError("a reload cannot change a network's configuration")
        if any(ring.poll() for ring in self.rings):
            raise ServiceError("a reload needs every half-wave answered first")
        staged: list[tuple[str, PolicyNetwork, dict[str, torch.Tensor]]] = []
        for role, fresh in networks.items():
            served = self.inference._networks[role]
            have, want = served.state_dict(), fresh.state_dict()
            if set(have) != set(want):
                raise ServiceError("a reload's tensors are not the captured storage's names")
            for name, target in have.items():
                source = want[name]
                if source.dtype != target.dtype or source.shape != target.shape:
                    raise ServiceError("a reload tensor's dtype or shape is not the captured one")
                if source.device.type not in ("cpu", target.device.type):
                    raise ServiceError("a reload tensor is not on the CPU or the served device")
                if source.is_floating_point() and not bool(torch.isfinite(source).all()):
                    raise ServiceError("a reload tensor holds a value that is not finite")
            if not _same_tables(served, fresh):
                raise ServiceError("a reload's networks are built from other game tables")
            staged.append((role, served, want))
        return staged

    def _reload(
        self,
        networks: Mapping[str, PolicyNetwork],
        expected: Mapping[str, str] | None,
        names: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """The copy of ``reload``; on success it marks the reload ungated (``reload_gate`` clears
        it) and returns the digest of the weights served, per role. ``names`` are what the gate
        reports as served (checkpoint ids), by default the weights' digests."""
        self._check_usable()
        staged = self._stage(networks)
        previous = {role: cache.weights_digest(served) for role, served, _ in staged}
        snapshot = {
            role: {n: t.detach().clone() for n, t in served.state_dict().items()}
            for role, served, _ in staged
        }
        try:
            with self._on_graph_stream():
                for _, served, want in staged:
                    before = {n: t.data_ptr() for n, t in served.state_dict().items()}
                    served.load_state_dict(want)  # in place: copy_ into each tensor
                    if before != {n: t.data_ptr() for n, t in served.state_dict().items()}:
                        raise ServiceError(
                            "a reload moved a parameter's storage"
                        )  # pragma: no cover
            if expected is not None:
                now = {role: cache.weights_digest(served) for role, served, _ in staged}
                if now != {role: expected[role] for role in now}:
                    raise ServiceError("the served weights' digest is not the checkpoint's")
        except BaseException:
            self._restore(staged, snapshot, previous)
            raise
        served_now = {role: cache.weights_digest(served) for role, served, _ in staged}
        self.reloads += 1  # after the digest check: a refused reload is not a reload
        self._reloaded = _Reloaded(self.reloads, dict(names or served_now), dict(served_now))
        return served_now

    def _restore(
        self,
        staged: list[tuple[str, PolicyNetwork, dict[str, torch.Tensor]]],
        snapshot: Mapping[str, Mapping[str, torch.Tensor]],
        previous: Mapping[str, str],
    ) -> None:
        """Put the snapshot back and check it; a service that cannot be restored is failed."""
        try:
            with self._on_graph_stream():
                for role, served, _ in staged:
                    served.load_state_dict(dict(snapshot[role]))
            if {role: cache.weights_digest(served) for role, served, _ in staged} != dict(previous):
                raise ServiceError("the restored weights are not the previous ones")
        except BaseException:
            self._failed = True
            raise

    @contextlib.contextmanager
    def _on_graph_stream(self) -> Iterator[None]:
        """Run the body on the stream the graphs replay on and finish it before leaving."""
        stream = self.inference.stream
        if stream is None:
            yield
            return
        stream.wait_stream(torch.cuda.current_stream(stream.device))  # pragma: no cover (CUDA)
        try:  # pragma: no cover (CUDA)
            with torch.cuda.stream(stream):
                yield
        finally:  # pragma: no cover (CUDA)
            stream.synchronize()

    def reload_ids(self, run_dir: Path, preview: str, battle: str) -> dict[str, str]:
        """Serve the checkpoints ``preview`` and ``battle`` of ``run_dir``; return the digest of
        the weights now served, per role.

        The pair is loaded through the id-checked checkpoint path first, so a missing, malformed,
        mismatched or wrong-role id raises before anything is changed. After the copy, the served
        weights' digest must equal the loaded checkpoint's, else this raises and the previous
        weights are restored.
        """
        fresh = setup.load_pair(run_dir, preview, battle, self.game)
        expected = {role: cache.weights_digest(net) for role, net in fresh.items()}
        return self._reload(fresh, expected, {"preview": preview, "battle": battle})

    def reload_gate(
        self, generation: int, evidence: Callable[[dict[str, Any]], None] | None = None
    ) -> dict[str, Any]:
        """The gate every reload passes before any half-wave is served; returns the gate's report.

        Row invariance belongs to the environment, so a reload does not repeat R-inv; this checks
        that it still holds, on the weights now served. Always, first: the self-referential probe
        (``startup_cache.gate_probe``) on every (role, bucket) graph, on rows served in the
        previous generation (the filler, and the start-up probe's queries where nothing was served),
        seeded from the generation. The full R-inv and the full cross-worker check then run on the
        first reload after start (unless the start's own still stand, ``_why_start_checks_fall``)
        and on every ``RELOAD_FULL_EVERY``-th reload, and at once when the probe fails; a failing
        full R-inv raises ``RinvFailed`` (the run stops). The first reload of each distinct
        checkpoint pair also runs the sampled cross-worker check (``CROSS_PROBE_CHECKS``
        placements, the full one when the sample fails); a failing full cross-worker check turns
        ``mix_workers`` off, as at start. On a pass
        ``inference-env.json`` is rewritten: same fields and fingerprint, ``r_inv.report_sha256``
        chained to the start report (see the module docstring), ``batching`` as now. Each outcome
        goes to ``evidence`` as a ``reload_gate`` event with its kind and timing; the timing is
        never part of the hashed report.
        """
        self._check_usable()
        started, reloaded = self._started, self._reloaded
        if started is None or reloaded is None:
            raise ServiceError("a reload gate follows ensure_environment and a reload by id")
        args, ports = started.args, started.ports
        say = evidence or (lambda _event: None)
        began = time.perf_counter()
        probe_of = ports.probe_of if ports.probe_of is not None else ports.pool_of
        with phase(PHASE_PROCESS, "gate_probe"):
            fallback = probe_of(args, self.networks, self.game)
            plan = cache.gate_plan(
                self.inference, self._take_reservoirs(), fallback, sorted(self.networks)
            )
            probe = cache.gate_probe(self.inference, plan, _generation_seed(args.seed, generation))
        first = not self._first_gate_done
        falls = self._why_start_checks_fall(started, reloaded, probe is not None) if first else None
        full = falls is not None or reloaded.number % RELOAD_FULL_EVERY == 0 or probe is None
        report: dict[str, Any] = {
            "generation": generation,
            "gate": "full" if full else "probe",
            "checkpoints": dict(reloaded.checkpoints),
            "weights": dict(reloaded.digests),
            "probe": probe or {},
            "probe_queries": len(probe or {}),
            "probe_passed": probe is not None,
            **({"full_checks": "start"} if first and not full else {}),
        }
        event: dict[str, Any] = {
            "kind": "reload_gate",
            "generation": generation,
            "gate": report["gate"],
            **({"start_checks": falls or "stand"} if first else {}),
        }

        def finish(passed: bool) -> None:
            event["passed"] = passed
            event["seconds"] = round(time.perf_counter() - began, 3)
            event["pid"] = os.getpid()
            say(event)
            if args.rinv_cache:
                cache.RinvCache(Path(args.rinv_cache)).record(event)

        if full:
            with phase(PHASE_PROCESS, "gate_rinv_pool"):
                pool = ports.pool_of(args, self.networks, self.game)
                more = self._graph_queries(args, ports)
            with phase(PHASE_PROCESS, "gate_rinv"):
                result = rinv.run_rinv(self.inference, pool, args.rinv_checks, args.seed, more)
            report["r_inv"] = {"queries": result.queries, "report_sha256": result.sha256()}
            if not result.passed:
                finish(False)
                raise RinvFailed("the row-invariance check did not pass after a reload")
            self._rinv_queries = result.queries
        self._first_gate_done = True
        with phase(PHASE_PROCESS, "gate_cross"):
            report["cross_checks"] = self._reload_cross(
                reloaded, full, fallback, plan, args, ports, generation
            )
        report["batching"] = "mixed" if self.mix_workers else "per_worker"
        chained = sha256_hex(jcs({"prev": self._chain, "gate": report}))
        document = dict(started.document)
        document["r_inv"] = fp.r_inv_entry(True, self._rinv_queries, chained)
        _replace_environment(started.directory, document)
        self._chain = chained
        self._reloaded = None
        event["report_sha256"] = chained
        finish(True)
        return report

    def _why_start_checks_fall(
        self, started: _Started, reloaded: _Reloaded, probe_passed: bool
    ) -> str | None:
        """Why the first reload after a start must repeat the full checks; None when the start's
        own stand, as a repeat would be the same measurement of the same weights."""
        if not started.measured:
            return "the start did not measure and pass both"
        if reloaded.digests != started.digests:
            return "the weights are not the measured ones"
        now = fp.fingerprint(self.inference.config_hash, fp.r_inv_entry(False, 0, NO_REPORT))
        then = {name: started.document.get(name) for name in now}  # without the service's fields
        if not fp.same_environment(now, then):
            return "the environment changed"
        if not probe_passed:
            return "the probe failed"
        if reloaded.number % RELOAD_FULL_EVERY == 0:
            return f"every {RELOAD_FULL_EVERY}th reload"
        return None

    def _take_reservoirs(self) -> dict[tuple[str, int], cache.Reservoir]:
        """The rows served since the last gate, or those of the generation before when none were."""
        fresh, self._reservoirs = self._reservoirs, {}
        if any(len(r) for r in fresh.values()):
            self._previous = fresh
        return self._previous

    def _reload_cross(  # noqa: PLR0913, PLR0917
        self,
        reloaded: _Reloaded,
        full: bool,
        fallback: Sequence[EncodedQuery],
        plan: Mapping[tuple[str, int], Sequence[EncodedQuery]],
        args: argparse.Namespace,
        ports: Any,
        generation: int,
    ) -> int:
        """The cross-worker checks of a gate; returns the placements the last check ran (0: none).

        The full check runs with a full gate; otherwise the sample runs the first time a pair of
        checkpoint ids is served, and the full check follows a failing sample. A full check that
        fails turns mixing off.
        """
        pair = tuple(sorted(reloaded.checkpoints.items()))
        first = pair not in self._pairs_checked
        self._pairs_checked.add(pair)
        if not self.mix_workers or not (full or first):
            return 0
        if full:
            passed, ran = self._full_cross_check(args, ports, fallback)
        else:
            served = [q for queries in plan.values() for q in queries]
            ran = CROSS_PROBE_CHECKS
            passed = self.cross_worker_check(
                served, CROSS_PROBE_CHECKS, _generation_seed(args.seed, generation)
            )
            if not passed:
                passed, ran = self._full_cross_check(args, ports, fallback)
        if not passed:
            self.mix_workers = False  # R-inv holds per worker, not across workers
            self.batching = "per_worker"
        return ran

    # -- control channel ----------------------------------------------------------------------

    def serve_control(
        self,
        run_dir: Path,
        requests_fd: int = 0,
        replies_fd: int = 1,
        *,
        until_idle: float | None = None,
        evidence: Callable[[dict[str, Any]], None] | None = None,
    ) -> int:
        """Serve the workers and the control channel (``service-control/1``) until it ends.

        Requests are JSON lines on ``requests_fd``, one JSON line of reply on ``replies_fd`` for
        each. The loop waits on the workers' request eventfds and on ``requests_fd`` together, so
        a request is handled between two half-waves and never delays an answer. Requests:

        - ``{"kind":"reload","generation":G,"preview":id,"battle":id}``: ``reload_ids`` on the
          checkpoints of ``run_dir``, then ``reload_gate(G)``; replies ``{"kind":"reloaded",
          "generation":G,"gate":<kind>,"passed":true,"served":{role: digest}}``, or
          ``{"kind":"refused","rule":...}`` (a half-wave is pending, an id is refused: the
          previous weights keep serving). A gate that fails replies refused and ends the service
          with 1: nothing is served on weights that did not pass.
        - ``{"kind":"status"}``: ``{"kind":"status","workers_alive":b,"replays":n}``.
        - ``{"kind":"stop"}``, or the end of ``requests_fd``: ``stop()`` and return 0.

        An unknown kind or field, a malformed line or a line over ``CONTROL_MAX_LINE`` bytes is
        answered ``refused``; only the last also ends the service (1). A serve error (a
        forward that raised: the sections in flight were answered with the error status) is
        reported unasked as ``{"kind":"failed","rule":...}``, then the service stops and returns
        1. With ``until_idle`` and no workers the loop also ends after that many seconds without
        a request or a half-wave.
        """
        say = evidence or (lambda _event: None)
        buffer = b""
        quiet_since = time.monotonic()
        code: int | None = None
        while code is None:
            try:
                served = self.serve_step(
                    timeout=IDLE_SECONDS if until_idle is None else CONTROL_POLL_SECONDS,
                    wake=(requests_fd,),
                )
            except Exception as exc:
                self._reply(replies_fd, {"kind": "failed", "rule": f"{type(exc).__name__}: {exc}"})
                code = 1
                break
            if served:
                quiet_since = time.monotonic()
            ready, _, _ = select.select([requests_fd], [], [], 0)
            if not ready:
                if until_idle is not None and time.monotonic() - quiet_since >= until_idle:
                    break
                continue
            quiet_since = time.monotonic()
            chunk = os.read(requests_fd, 65536)
            if not chunk:
                break
            buffer += chunk
            while code is None and b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                if len(line) > CONTROL_MAX_LINE:  # a complete line, however it arrived
                    code = self._over_the_limit(replies_fd)
                else:
                    code = self._control_line(line, run_dir, replies_fd, say)
            if code is None and len(buffer) > CONTROL_MAX_LINE:  # a line with no end yet
                code = self._over_the_limit(replies_fd)
        self.stop()
        return 0 if code is None else code

    def _over_the_limit(self, replies_fd: int) -> int:
        self._reply(replies_fd, {"kind": "refused", "rule": "a request line is over the limit"})
        return 1

    @staticmethod
    def _reply(fd: int, document: dict[str, Any]) -> None:
        data = jcs(document) + b"\n"
        while data:
            data = data[os.write(fd, data) :]

    def _control_line(
        self, line: bytes, run_dir: Path, replies_fd: int, say: Callable[[dict[str, Any]], None]
    ) -> int | None:
        """Handle one request; the exit code when it ends the service, else ``None``."""
        try:
            request = parse_control(line)
        except ValueError as exc:
            self._reply(replies_fd, {"kind": "refused", "rule": str(exc)})
            return None
        kind = request["kind"]
        if kind == "stop":
            return 0
        if kind == "status":
            self._reply(
                replies_fd,
                {
                    "kind": "status",
                    "workers_alive": self.workers_alive(),
                    "replays": self.replays_served,
                },
            )
            return None
        try:
            served = self.reload_ids(run_dir, request["preview"], request["battle"])
        except (ServiceError, ValueError) as exc:
            self._reply(replies_fd, {"kind": "refused", "rule": f"{type(exc).__name__}: {exc}"})
            return 1 if self._failed else None
        try:
            self.note_calls(request["generation"])
            report = self.reload_gate(request["generation"], say)
        except (ServiceError, RinvFailed) as exc:
            self._reply(replies_fd, {"kind": "refused", "rule": f"{type(exc).__name__}: {exc}"})
            return 1
        self._reply(
            replies_fd,
            {
                "kind": "reloaded",
                "generation": request["generation"],
                "gate": report["gate"],
                "passed": True,
                "served": served,
            },
        )
        return None

    # -- serving ------------------------------------------------------------------------------

    def serve_step(self, timeout: float = IDLE_SECONDS, wake: Sequence[int] = ()) -> int:
        """Wait for any worker's wake (at most ``timeout``), then serve everything published.

        The wake is drained before the control words are read (the spec's wake order), so a
        request published at any moment is seen by this step or leaves its eventfd readable.
        The wait also ends when a descriptor of ``wake`` is readable (the control channel's), which
        is then left for the caller to read. Returns the number of sections answered (0 after a
        quiet timeout or a wake).
        """
        self._check_usable()
        if self._reloaded is not None:
            raise ServiceError("a reload has not passed its gate: no half-wave is served")
        for ring in self.rings:
            ring._drain(ring.req_fd)
        pending = self._gather()
        if not pending:
            fds = [r.req_fd for r in self.rings]
            ready, _, _ = select.select([*fds, *wake], [], [], timeout)
            for ring in self.rings:
                if ring.req_fd in ready:
                    ring._drain(ring.req_fd)
            pending = self._gather()
        if self.calls_ahead > 1:
            return self._serve_ahead(pending, wake)
        return self._serve(pending)

    def _gather(self, taken: Container[tuple[int, int]] = ()) -> list[_Pending]:
        """The published sections that wait for an answer, without those ``taken`` already."""
        out: list[_Pending] = []
        for r, ring in enumerate(self.rings):
            for i in ring.poll():
                if (r, i) in taken:
                    continue
                out.append(_Pending(r, i, self.sources[r].queries(i, ring.rows(i))))
        return out

    def _serve(self, pending: list[_Pending]) -> int:
        try:
            for role, bucket, batch in self._batches(pending):
                queries = [q for item in batch for q in item.queries]
                _, _, probabilities = self.inference.forward_rows(role, bucket, queries)
                self._answer(role, bucket, batch, probabilities)
        except BaseException:
            self._fail(pending)
            raise
        return len(pending)

    def _serve_ahead(self, pending: list[_Pending], wake: Sequence[int]) -> int:
        """``_serve`` with up to ``calls_ahead`` calls on the way: while the device works on one,
        this thread prepares the next, also from sections published meanwhile.

        Calls are answered in the order they were issued. None is on the way when this returns or
        raises an error that failed its sections, so a reload, a stop and a control request never
        meet one: once a descriptor of ``wake`` is readable, nothing new is taken.
        """
        waiting = {(item.ring, item.section): item for item in pending}
        queue = deque(self._batches(pending))
        out: deque[tuple[_Batch, Issued]] = deque()
        taking, served = True, 0
        try:
            while queue or out:
                room = len(out) < self.calls_ahead
                if not (out and self.inference.finished(out[0][1])):
                    if queue and room:
                        role, bucket, batch = queue.popleft()
                        queries = [q for item in batch for q in item.queries]
                        issued = self.inference.issue_rows(role, bucket, queries)
                        out.append(((role, bucket, batch), issued))
                        continue
                    if room and taking:
                        new, taking = self._arrived(waiting, wake)
                        waiting.update({(item.ring, item.section): item for item in new})
                        queue.extend(self._batches(new))
                        continue
                (role, bucket, batch), issued = out.popleft()
                self._answer(role, bucket, batch, self.inference.finish_rows(issued))
                for item in batch:
                    del waiting[(item.ring, item.section)]
                served += len(batch)
        except BaseException:
            self._fail(waiting.values())
            raise
        return served

    def _arrived(
        self, waiting: Container[tuple[int, int]], wake: Sequence[int]
    ) -> tuple[list[_Pending], bool]:
        """The sections published since, after a wait of at most one poll for the first; and whether
        to go on taking sections, which ends when a descriptor of ``wake`` is readable."""
        fds = [ring.req_fd for ring in self.rings]
        ready, _, _ = select.select([*fds, *wake], [], [], POLL_SECONDS)
        if any(fd in ready for fd in wake):
            return [], False
        if not ready:
            return [], True
        for ring in self.rings:
            if ring.req_fd in ready:
                ring._drain(ring.req_fd)
        return self._gather(waiting), True

    def _fail(self, items: Iterable[_Pending]) -> None:
        """Answer every one of ``items`` that has no answer yet with the error status."""
        for item in items:
            ring = self.rings[item.ring]
            if ring.req_seq(item.section) != ring.done_seq(item.section):
                ring.fail(item.section)

    def _batches(self, pending: Iterable[_Pending]) -> Iterator[_Batch]:
        """Pack sections into replays of at most the bucket's rows, graph by graph, in ring then
        section order; a section is never split across replays."""
        groups: dict[tuple[str, int], list[_Pending]] = {}
        for item in pending:
            section = self.rings[item.ring].sections[item.section]
            groups.setdefault((rl.ROLE_ORDER[section.role], section.bucket), []).append(item)
        for (role, bucket), items in sorted(groups.items()):
            rows = self.inference.buckets[bucket].rows
            batch: list[_Pending] = []
            count = 0
            for item in items:
                # without mixing (ADR-034 §3, if R-inv fails across workers) a section is its own
                # replay
                if batch and (not self.mix_workers or count + len(item.queries) > rows):
                    yield role, bucket, batch
                    batch, count = [], 0
                batch.append(item)
                count += len(item.queries)
            yield role, bucket, batch

    def _answer(
        self, role: str, bucket: int, batch: list[_Pending], probabilities: torch.Tensor
    ) -> None:
        queries = [q for item in batch for q in item.queries]
        self.replays_served += 1
        if self._call_log is not None:
            calls, sections = self._calls.setdefault((role, bucket), (Counter(), Counter()))
            calls[len(queries)] += 1
            sections.update(len(item.queries) for item in batch)
        # before the answers are out: the queries are views of the sections' memory, which a worker
        # may overwrite as soon as it has its answer. Only a row that is kept is copied.
        reservoir = self._reservoirs.setdefault((role, bucket), cache.Reservoir())
        for query in queries:
            reservoir.offer(query)
        at = 0
        for item in batch:
            n = len(item.queries)
            self.rings[item.ring].complete(item.section, probabilities[at : at + n])
            at += n

    def note_calls(self, before: int | None) -> None:
        """Append what was counted since the last line to the file of ``ARENEON_CALL_LOG``, before
        generation ``before`` (None: the service ends). A line that cannot be written is lost."""
        counted, self._calls = self._calls, {}
        if self._call_log is None or not counted:
            return
        graphs = [
            {
                "role": role,
                "width": self.inference.buckets[bucket].max_candidates,
                "rows": self.inference.buckets[bucket].rows,
                "calls": {str(n): calls[n] for n in sorted(calls)},
                "sections": {str(n): sections[n] for n in sorted(sections)},
            }
            for (role, bucket), (calls, sections) in sorted(counted.items())
        ]
        line = json.dumps({"before": before, "graphs": graphs}) + "\n"
        with contextlib.suppress(OSError), Path(self._call_log).open("a", encoding="utf-8") as log:
            log.write(line)

    # -- workers ------------------------------------------------------------------------------

    def worker_command(
        self, index: int, binary: str, environment: str, extra: Sequence[str] = ()
    ) -> list[str]:
        """The worker's command line; ``extra`` are the arguments every worker shares beside its
        ring (the format export, the engine data root, the encoder configuration, ...)."""
        ring = self.rings[index]
        return [
            binary,
            "--policy",
            "ring",
            "--ring-fd",
            str(ring.fd),
            "--ring-req-fd",
            str(ring.req_fd),
            "--ring-done-fd",
            str(ring.done_fd),
            "--service-pid",
            str(os.getpid()),
            "--encoder-version",
            self.encoder_version,
            "--environment",
            environment,
            *extra,
        ]

    def spawn_workers(
        self,
        binary: str,
        environment: str,
        popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
        extra: Sequence[str] = (),
    ) -> None:
        """Start every worker (from this, the service's main thread: PR_SET_PDEATHSIG follows it).

        Worker ``i``'s stdin and stdout are this process's fds ``stdio_base + 2i`` and
        ``stdio_base + 2i + 1`` (the driver's pipes); its ring memfd and eventfd pair are
        inherited. After each
        start this process closes its own copies of the two pipe descriptors, so the driver sees
        end of file when the worker dies.
        """
        if self.stdio_base is None:
            raise ServiceError("the driver's pipe descriptors were not given")
        for i, ring in enumerate(self.rings):
            stdin, stdout = self.stdio_base + 2 * i, self.stdio_base + 2 * i + 1
            try:
                self.processes.append(
                    popen(
                        self.worker_command(i, binary, environment, extra),
                        stdin=stdin,
                        stdout=stdout,
                        pass_fds=(ring.fd, ring.req_fd, ring.done_fd),
                        close_fds=True,
                    )
                )
            except OSError as exc:
                raise ServiceError("a worker could not be started") from exc
            for fd in (stdin, stdout):
                os.close(fd)
                self._stdio_open.discard(fd)

    def workers_alive(self) -> bool:
        return any(p.poll() is None for p in self.processes)

    def run(self, until_idle: float | None = None) -> int:
        """Serve until every spawned worker has exited (or, without workers, ``until_idle`` s of
        silence). Returns 0, or 1 after naming on stderr each worker that exited non-zero."""
        quiet_since = time.monotonic()
        while self.workers_alive() if self.processes else True:
            if self.serve_step() == 0:
                if until_idle is not None and time.monotonic() - quiet_since >= until_idle:
                    break
            else:
                quiet_since = time.monotonic()
        failed = [(i, p.returncode) for i, p in enumerate(self.processes) if p.returncode]
        for index, code in failed:
            print(
                f"areneon inference service: worker {index} exited with code {code}",
                file=sys.stderr,
            )
        return 1 if failed else 0

    def stop(self) -> None:
        """Mark the rings stopped, wake and reap the workers, close what the service holds.
        Once begun it is not repeated or interrupted by a signal (``exit_on_signal``)."""
        if self.stopping:
            return
        self.stopping = True
        for ring in self.rings:
            ring.stop()
        self.note_calls(None)
        for process in self.processes:
            if process.poll() is None:
                process.terminate()
        for process in self.processes:
            try:
                process.wait(timeout=STOP_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for ring in self.rings:
            ring.close()
        self.rings = []
        for fd in self._stdio_open:
            with contextlib.suppress(OSError):
                os.close(fd)
        self._stdio_open = set()


_CONTROL_FIELDS: dict[str, frozenset[str]] = {
    "reload": frozenset({"kind", "generation", "preview", "battle"}),
    "status": frozenset({"kind"}),
    "stop": frozenset({"kind"}),
}


def parse_control(line: bytes) -> dict[str, Any]:
    """One ``service-control/1`` request, or ``ValueError`` naming the rule it broke."""
    try:
        request = json.loads(line.decode("utf-8"))
    except ValueError as exc:  # UnicodeDecodeError and JSONDecodeError are both ValueErrors
        raise ValueError("a request is one JSON object per line") from exc
    if not isinstance(request, dict):
        raise ValueError("a request is one JSON object per line")
    kind = request.get("kind")
    if not isinstance(kind, str) or kind not in _CONTROL_FIELDS:
        raise ValueError(f"a request kind is one of {sorted(_CONTROL_FIELDS)}")
    if set(request) != _CONTROL_FIELDS[kind]:
        raise ValueError(f"a {kind} request has exactly the fields {sorted(_CONTROL_FIELDS[kind])}")
    if kind == "reload":
        generation = request["generation"]
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
            raise ValueError("a reload's generation is a non-negative integer")
        if not all(isinstance(request[k], str) for k in ("preview", "battle")):
            raise ValueError("a reload's checkpoint ids are strings")
    return request


def exit_on_signal(active: list[InferenceService]) -> Callable[[int, Any], None]:
    """The SIGTERM/SIGHUP handler of a control-mode service: leave the main flow with
    ``SystemExit(128 + signal)`` so that ``stop()`` runs, unless ``active``'s service is already
    stopping (it is then left to finish)."""

    def handler(signum: int, _frame: Any) -> None:
        if active and active[0].stopping:
            return
        raise SystemExit(128 + signum)

    return handler


def bind_to_parent(parent_pid: int) -> None:
    """Die with the parent: set the parent-death signal, then check the parent is still
    ``parent_pid`` (it may have died before the call, which the signal cannot report)."""
    _set_pdeathsig()
    if os.getppid() != parent_pid:
        raise ServiceError("the service's parent is not --parent-pid: it exited, so this stops")


class _NoSource:
    """The environment gate plays no game: a driver needs a source only to play."""

    def queries(self, half: int, rows: Sequence[Any]) -> list[EncodedQuery]:  # pragma: no cover
        raise ServiceError("the environment gate holds no rows")


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="areneon_ml.native_play.service", description=__doc__, allow_abbrev=False
    )
    parser.add_argument("--run-id", required=True, help="lowercase hex, at most 32 characters")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--worker-bin", required=True, help="areneon-wave-worker")
    parser.add_argument("--environment-dir", required=True, help="where inference-env.json goes")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rows", type=int, default=None)
    parser.add_argument(
        "--largest-first",
        action="store_true",
        default=os.environ.get(LARGEST_FIRST_ENV) == "1",
        help="capture the graphs of the largest batches first (less GPU memory, the same answers); "
        f"also with {LARGEST_FIRST_ENV}=1",
    )
    parser.add_argument("--temperature-ppm", type=int, default=FULL_TEMPERATURE_PPM)
    parser.add_argument("--run-dir")
    parser.add_argument("--preview")
    parser.add_argument("--battle")
    parser.add_argument("--seeded-config")
    parser.add_argument("--engine-data")
    parser.add_argument("--rinv-checks", type=int, default=2_000)
    parser.add_argument("--rinv-views", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--gpus",
        type=int,
        default=max(1, torch.cuda.device_count()),
        help="GPUs of the run (recorded in inference-env.json); default: the visible devices",
    )
    parser.add_argument("--stdio-base", type=int, default=WORKER_STDIO_BASE)
    parser.add_argument("--dex", help="the format export (dex.json) every worker reads")
    parser.add_argument(
        "--open-dex",
        help="the open-sheet format's export (dex.json), for the entries that name the open regime",
    )
    parser.add_argument("--root", help="the root of the engine data (default: the repository)")
    parser.add_argument("--slots", type=int, default=None, help="game slots of each worker")
    parser.add_argument(
        "--in-flight",
        choices=["half", "all"],
        default=None,
        help="how many of its games a worker has in flight at once, up to --slots: half of them "
        "(a worker's default) or all. The records are the same; all holds twice the row buffers",
    )
    parser.add_argument(
        "--halves",
        choices=["turn", "go-on"],
        default=None,
        help="whether a worker's half-wave waits for its turn after its moves (a worker's default) "
        "or goes on to its next questions, once every game has started. The records are the same",
    )
    parser.add_argument(
        "--calls-ahead",
        type=int,
        choices=CALLS_AHEAD,
        default=1,
        help="calls on the way to the device at once: with 2 the next one is prepared while the "
        "device works. One thread and one stream either way, and the same answers",
    )
    parser.add_argument("--regime", choices=["closed", "open"], default=None)
    parser.add_argument("--damage-aware-config", help="the damage-aware seat's configuration")
    parser.add_argument(
        "--sheet-config",
        help=(
            "a JSON file naming the sheet belief the workers build the opponent_sheet block from "
            "(prior, vocabulary, belief_config, features_hash, routing_ledger, and sha256: the "
            "SHA-256 of every file read); written by packages/team-dataset/scripts/"
            "native-sheet-config.ts; needed exactly when the encoder has the opponent_sheet option"
        ),
    )
    parser.add_argument(
        "--features-config",
        help=(
            "a JSON file naming what the workers build the damage feature rows with (the probe "
            "ledger, the form table and the mechanics config with their SHA-256, the format "
            "export and the two services); written by packages/team-dataset/scripts/"
            "native-features-config.ts; needed exactly when the encoder has the "
            "candidate_features option"
        ),
    )
    parser.add_argument("--rinv-cache", default=os.environ.get("ARENEON_RINV_CACHE"))
    parser.add_argument(
        "--control",
        action="store_true",
        help="serve for the whole run: requests on stdin, replies on stdout (service-control/1)",
    )
    parser.add_argument("--parent-pid", type=int, help="with --control: the process to die with")
    return parser.parse_args(list(argv))


def encoder_config_text(
    encoder: dict[str, Any], sheet_config: str | None, features_config: str | None = None
) -> str:
    """The encoder configuration file the workers read: the network's encoder, under ``sheet`` the
    sheet belief of ``--sheet-config`` and under ``features`` what ``--features-config`` names, each
    when there is one (a worker refuses the encoder option without its member)."""
    config = dict(encoder)
    for member, path in (("sheet", sheet_config), ("features", features_config)):
        if path is not None:
            config[member] = json.loads(Path(path).read_text(encoding="utf-8"))
    return json.dumps(config, sort_keys=True)


def worker_arguments(args: argparse.Namespace, encoder_config: Path, root: str) -> list[str]:
    """What every worker is told beside its ring: the data it plays on, the encoder configuration
    the service serves (a worker's rows are the service's buckets, so ``--rows`` is shared) and
    the optional play settings. Paths and numbers only; nothing of a game."""
    out = ["--root", root, "--encoder-config", str(encoder_config)]
    if args.dex is not None:
        out += ["--dex", args.dex]
    if args.open_dex is not None:
        out += ["--open-dex", args.open_dex]
    if args.rows is not None:
        out += ["--rows", str(args.rows)]
    if args.slots is not None:
        out += ["--slots", str(args.slots)]
    if args.in_flight is not None:
        out += ["--in-flight", args.in_flight]
    if args.halves is not None:
        out += ["--halves", args.halves]
    if args.regime is not None:
        out += ["--regime", args.regime]
    regimes = os.environ.get(REGIMES_ENV, "")
    if regimes not in ("", *REGIMES):
        raise ServiceError(f"{REGIMES_ENV} is one of {', '.join(REGIMES)}")
    if regimes:
        out += ["--regimes", regimes]
    if args.damage_aware_config is not None:
        out += ["--damage-aware-config", args.damage_aware_config]
    if args.control:  # a run-lifetime service: a worker serves one request line per generation
        out += ["--requests", "session"]
    return out


def main(argv: Sequence[str], ports: Any = None, control_fds: tuple[int, int] = (0, 1)) -> int:
    """Start the service: networks, rings, R-inv, the workers, then serve until they exit.

    With ``--control`` (and ``--parent-pid``) the service lives for the run: it dies with its
    parent and serves the ``service-control/1`` channel on ``control_fds`` (stdin and stdout)
    until it ends, see ``InferenceService.serve_control``.
    """
    from areneon_ml.native_play import queries as corpus  # noqa: PLC0415
    from areneon_ml.native_play import setup, wave_host  # noqa: PLC0415

    args = parse_args(argv)
    running: list[InferenceService] = []  # the service, once made, for the signal handler
    if args.control != (args.parent_pid is not None) or (args.control and not args.run_dir):
        print(
            "areneon inference service: --control, --parent-pid and --run-dir are given together",
            file=sys.stderr,
        )
        return 1
    if args.control:
        for signum in (signal.SIGTERM, signal.SIGHUP):  # so that stop() runs: workers reaped
            signal.signal(signum, exit_on_signal(running))
        try:
            bind_to_parent(args.parent_pid)
        except ServiceError as exc:
            print(f"areneon inference service: {exc}", file=sys.stderr)
            return 1
    ports = ports if ports is not None else wave_host.DEFAULT_PORTS
    sync = cuda_sync.set_blocking_sync(torch.device(args.device))  # before any CUDA context
    if sync is not None:
        print(SERVICE_EVIDENCE_PREFIX + jcs(sync).decode(), file=sys.stderr, flush=True)
    with phase(PHASE_PROCESS, "networks"):
        nets, game = ports.networks_of(args)
    stops = {signal.SIGTERM, signal.SIGHUP}
    if args.control:  # held until the service is registered, so a signal cannot slip between
        signal.pthread_sigmask(signal.SIG_BLOCK, stops)
    try:
        with phase(PHASE_PROCESS, "init"):
            service = InferenceService(
                nets,
                setup.fillers(nets, game),
                game,
                run_id=args.run_id,
                workers=args.workers,
                device=torch.device(args.device),
                rows=args.rows,
                temperature_ppm=args.temperature_ppm,
                gpus=args.gpus,
                stdio_base=args.stdio_base,
                largest_first=args.largest_first,
                calls_ahead=args.calls_ahead,
            )
        running.append(service)
    except BaseException:
        if args.control:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, stops)
        raise
    code = 0
    try:
        if args.control:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, stops)  # a held signal arrives here
        directory = Path(args.environment_dir)
        directory.mkdir(parents=True, exist_ok=True)
        with phase(PHASE_PROCESS, "environment"):
            service.ensure_environment(args, ports, directory)
        config = directory / ENCODER_CONFIG_FILE
        config.write_text(
            encoder_config_text(
                service.networks["battle"].config.encoder.as_dict(),
                args.sheet_config,
                args.features_config,
            ),
            encoding="utf-8",
        )
        with phase(PHASE_PROCESS, "spawn"):
            service.spawn_workers(
                args.worker_bin,
                str(directory / fp.FINGERPRINT_FILE),
                extra=worker_arguments(args, config, args.root or str(corpus.REPO)),
            )
        service.set_ready()
        if args.control:
            code = service.serve_control(Path(args.run_dir), *control_fds)
        else:
            code = service.run()
    finally:
        service.stop()
    return code


if __name__ == "__main__":  # pragma: no cover
    import sys

    started(PHASE_PROCESS)  # the interpreter and every import, before the service starts
    raise SystemExit(main(sys.argv[1:]))
