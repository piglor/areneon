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
no re-capture. R-inv is a property of the environment and the graph configuration, not of the
weights' values, and runs once at start (``ensure_environment``, with the R-inv result cache).

Spawn contract (the Rust worker, ``areneon-wave-worker``): ``spawn_workers`` starts worker ``i``
with ``--policy ring --ring-name <n> --ring-req-fd <fd> --ring-done-fd <fd> --service-pid <pid>
--encoder-version enc<N>:<hex> --environment <inference-env.json>`` and ``pass_fds`` the eventfd
pair; its stdin and stdout are the descriptors the driver gave the service (``3 + 2i`` and
``4 + 2i``), see ``docs/architecture/native-inference-ring.md``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import select
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from areneon_ml.model.encoder import EncodedQuery, Encoder, encoder_version
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import PolicyNetwork
from areneon_ml.native_play import fingerprint as fp
from areneon_ml.native_play import ring_layout as rl
from areneon_ml.native_play import setup
from areneon_ml.native_play import startup_cache as cache
from areneon_ml.native_play.buckets import DEFAULT_CANDIDATE_BUCKETS, bucket_index
from areneon_ml.native_play.host import NO_REPORT, NativeDriver
from areneon_ml.native_play.inference import BucketedInference
from areneon_ml.native_play.ring import ServiceRing, ring_name
from areneon_ml.native_play.softmax import FULL_TEMPERATURE_PPM
from areneon_ml.native_play.startup_cache import CROSS_PROBE_CHECKS

WORKER_STDIO_BASE = 3  # the driver's pipes for worker i are the service's fds 3 + 2i and 4 + 2i
IDLE_SECONDS = 1.0
STOP_GRACE_SECONDS = 5.0  # terminate, wait this long, then kill
MIN_MIXED_ROWS = 2
ENCODER_CONFIG_FILE = "encoder-config.json"
CROSS_CHECKS = 200  # placements of the cross-worker R-inv variant at start


class ServiceError(RuntimeError):
    """The service cannot serve (a reload that would need a re-capture, a spawn that failed)."""


@dataclass(frozen=True)
class _Pending:
    ring: int
    section: int
    queries: list[EncodedQuery]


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
    ) -> None:
        if workers < 1:
            raise ServiceError("a service needs at least one worker")
        self.stdio_base = stdio_base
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
        self.processes: list[subprocess.Popen[bytes]] = []
        try:
            for index in range(workers):
                self.rings.append(ServiceRing(ring_name(run_id, index), self.params, timeout))
        except BaseException:
            self.stop()
            raise
        self.sources = [ring.query_source(self.layout) for ring in self.rings]
        self.replays_served = 0
        self._failed = False

    # -- environment --------------------------------------------------------------------------

    def ensure_environment(
        self, args: argparse.Namespace, ports: Any, scratch: Path, evidence: Any = None
    ) -> dict[str, Any]:
        """R-inv (or its cached result) and the fingerprint, written as ``inference-env.json``
        into ``scratch``; the service's own run of ``wave_host.ensure_environment``."""
        from areneon_ml.native_play import wave_host  # noqa: PLC0415 (a heavy module, lazily)

        driver = NativeDriver(self.inference, _NoSource(), require_environment=False)
        found = wave_host.ensure_environment(  # RinvFailed here: it fails per worker too
            driver, self.inference, self.networks, self.game, args, ports, evidence
        )
        probe_of = ports.probe_of if ports.probe_of is not None else ports.pool_of
        queries = probe_of(args, self.networks, self.game)
        if self.mix_workers and not self._cross_worker_gate(args, ports, queries, evidence):
            self.mix_workers = False  # ADR-034 §3: R-inv holds per worker, not across workers
        self.batching = "mixed" if self.mix_workers else "per_worker"
        document = fp.with_service(
            found,
            fp.service_entry(len(self.rings), self.gpus, self.host_register, self.batching),
        )
        wave_host.write_environment(str(scratch / fp.FINGERPRINT_FILE), document)
        return document

    def _cross_worker_gate(
        self, args: argparse.Namespace, ports: Any, queries: Sequence[EncodedQuery], evidence: Any
    ) -> bool:
        """The cross-worker check, or its cached pass.

        With ``--rinv-cache`` and a pool identity the check has a key (``startup_cache.cross_key``).
        A stored pass is adopted only after the first ``CROSS_PROBE_CHECKS`` placements of the
        seeded sequence pass again on this process's device; anything else (no entry, a refused
        directory, a failing sample) runs the full check. Only a pass is stored.
        """
        from areneon_ml.native_play import setup  # noqa: PLC0415 (heavy, as in ``main``)

        pool_identity = getattr(ports, "pool_identity", None)
        if not args.rinv_cache or pool_identity is None:
            return self.cross_worker_check(queries, CROSS_CHECKS, args.seed)
        say = evidence or (lambda _event: None)
        store = cache.RinvCache(
            Path(args.rinv_cache), lambda m: say({"kind": "rinv_cache_note", "note": m})
        )
        key = cache.cross_key(
            base=fp.fingerprint(self.inference.config_hash, fp.r_inv_entry(False, 0, NO_REPORT)),
            runtime=cache.runtime_inputs(self.inference.device),
            game=self.game,
            networks=self.networks,
            fillers=setup.fillers(self.networks, self.game),
            pool_identity=pool_identity(args, self.networks, self.game),
            buckets=self.inference.buckets,
            checks=CROSS_CHECKS,
            seed=args.seed,
        )
        event: dict[str, Any] = {"kind": "cross_cache", "key": key, "outcome": "miss"}
        passed = False
        if store.lookup_cross(key):
            passed = self.cross_worker_check(queries, CROSS_PROBE_CHECKS, args.seed)
            event["outcome"] = "hit" if passed else "miss"
            event["reason"] = "sample matched" if passed else "sample differs"
        if not passed:
            passed = self.cross_worker_check(queries, CROSS_CHECKS, args.seed)
            if passed:
                store.store_cross(key, CROSS_CHECKS)
        event["passed"] = passed
        event["pid"] = os.getpid()
        say(event)
        store.record(event)
        return passed

    def cross_worker_check(self, queries: Sequence[EncodedQuery], checks: int, seed: int) -> bool:
        """R-inv across workers (ADR-034 §3): sections of two simulated workers share one replay,
        in either arrival order, and every row's logits and value must equal the bits its section
        gets served alone (the per-worker replay). Seeded; a bucket that cannot hold two rows is
        skipped (nothing to mix)."""
        by: dict[tuple[str, int], list[EncodedQuery]] = {}
        for q in queries:
            index = bucket_index(int(q.pending.shape[0]), self.inference.buckets)
            by.setdefault((q.kind, index), []).append(q)
        keys = sorted(k for k in by if self.inference.buckets[k[1]].rows >= MIN_MIXED_ROWS)
        if not keys:
            return True
        rng = random.Random(seed)
        for _ in range(checks):
            role, index = keys[rng.randrange(len(keys))]
            rows = self.inference.buckets[index].rows
            n1 = rng.randrange(1, rows)
            n2 = rng.randrange(1, rows - n1 + 1)
            pool = by[(role, index)]
            a = [pool[rng.randrange(len(pool))] for _ in range(n1)]
            b = [pool[rng.randrange(len(pool))] for _ in range(n2)]
            alone = [self.inference.forward_rows(role, index, part) for part in (a, b)]
            for first, second, order in ((a, b, (0, 1)), (b, a, (1, 0))):
                together = self.inference.forward_rows(role, index, first + second)
                at = 0
                for which in order:
                    n = len(alone[which][0])
                    for k in (0, 1):  # logits and value
                        if not torch.equal(together[k][at : at + n], alone[which][k]):
                            return False
                    at += n
        return True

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
        the service is marked failed and refuses to serve or reload.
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
            if not _same_tables(served, fresh):
                raise ServiceError("a reload's networks are built from other game tables")
            staged.append((role, served, want))
        return staged

    def _reload(
        self, networks: Mapping[str, PolicyNetwork], expected: Mapping[str, str] | None
    ) -> None:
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
        self._reload(fresh, expected)
        return {role: cache.weights_digest(self.inference._networks[role]) for role in fresh}

    # -- serving ------------------------------------------------------------------------------

    def serve_step(self, timeout: float = IDLE_SECONDS) -> int:
        """Wait for any worker's wake (at most ``timeout``), then serve everything published.

        The wake is drained before the control words are read (the spec's wake order), so a
        request published at any moment is seen by this step or leaves its eventfd readable.
        Returns the number of sections answered (0 after a quiet timeout).
        """
        self._check_usable()
        for ring in self.rings:
            ring._drain(ring.req_fd)
        pending = self._gather()
        if not pending:
            fds = [r.req_fd for r in self.rings]
            ready, _, _ = select.select(fds, [], [], timeout)
            for ring in self.rings:
                if ring.req_fd in ready:
                    ring._drain(ring.req_fd)
            pending = self._gather()
        return self._serve(pending)

    def _gather(self) -> list[_Pending]:
        out: list[_Pending] = []
        for r, ring in enumerate(self.rings):
            for i in ring.poll():
                out.append(_Pending(r, i, self.sources[r].queries(i, ring.rows(i))))
        return out

    def _serve(self, pending: list[_Pending]) -> int:
        groups: dict[tuple[str, int], list[_Pending]] = {}
        for item in pending:
            section = self.rings[item.ring].sections[item.section]
            groups.setdefault((rl.ROLE_ORDER[section.role], section.bucket), []).append(item)
        try:
            for (role, bucket), items in sorted(groups.items()):
                self._replays(role, bucket, items)
        except BaseException:
            for item in pending:
                ring = self.rings[item.ring]
                if ring.req_seq(item.section) != ring.done_seq(item.section):
                    ring.fail(item.section)
            raise
        return len(pending)

    def _replays(self, role: str, bucket: int, items: list[_Pending]) -> None:
        """Pack sections into replays of at most the bucket's rows, in ring then section order;
        a section is never split across replays."""
        rows = self.inference.buckets[bucket].rows
        batch: list[_Pending] = []
        count = 0
        for item in items:
            # without mixing (ADR-034 §3, if R-inv fails across workers) a section is its own replay
            if batch and (not self.mix_workers or count + len(item.queries) > rows):
                self._replay(role, bucket, batch)
                batch, count = [], 0
            batch.append(item)
            count += len(item.queries)
        if batch:
            self._replay(role, bucket, batch)

    def _replay(self, role: str, bucket: int, batch: list[_Pending]) -> None:
        queries = [q for item in batch for q in item.queries]
        _, _, probabilities = self.inference.forward_rows(role, bucket, queries)
        self.replays_served += 1
        at = 0
        for item in batch:
            n = len(item.queries)
            self.rings[item.ring].complete(item.section, probabilities[at : at + n])
            at += n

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
            "--ring-name",
            "/" + os.path.basename(ring.path),  # the worker names the object with a leading slash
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
        ``stdio_base + 2i + 1`` (the driver's pipes); its eventfd pair is inherited. After each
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
                        pass_fds=(ring.req_fd, ring.done_fd),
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
        for ring in self.rings:
            ring.stop()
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


class _NoSource:
    """The environment gate plays no game: a driver needs a source only to play."""

    def queries(self, half: int, rows: Sequence[Any]) -> list[EncodedQuery]:  # pragma: no cover
        raise ServiceError("the environment gate holds no rows")


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="areneon_ml.native_play.service", description=__doc__)
    parser.add_argument("--run-id", required=True, help="lowercase hex, at most 32 characters")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--worker-bin", required=True, help="areneon-wave-worker")
    parser.add_argument("--environment-dir", required=True, help="where inference-env.json goes")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rows", type=int, default=None)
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
    parser.add_argument("--root", help="the root of the engine data (default: the repository)")
    parser.add_argument("--slots", type=int, default=None, help="game slots of each worker")
    parser.add_argument("--regime", choices=["closed", "open"], default=None)
    parser.add_argument("--damage-aware-config", help="the damage-aware seat's configuration")
    parser.add_argument("--rinv-cache", default=os.environ.get("ARENEON_RINV_CACHE"))
    return parser.parse_args(list(argv))


def worker_arguments(args: argparse.Namespace, encoder_config: Path, root: str) -> list[str]:
    """What every worker is told beside its ring: the data it plays on, the encoder configuration
    the service serves (a worker's rows are the service's buckets, so ``--rows`` is shared) and
    the optional play settings. Paths and numbers only; nothing of a game."""
    out = ["--root", root, "--encoder-config", str(encoder_config)]
    if args.dex is not None:
        out += ["--dex", args.dex]
    if args.rows is not None:
        out += ["--rows", str(args.rows)]
    if args.slots is not None:
        out += ["--slots", str(args.slots)]
    if args.regime is not None:
        out += ["--regime", args.regime]
    if args.damage_aware_config is not None:
        out += ["--damage-aware-config", args.damage_aware_config]
    return out


def main(argv: Sequence[str], ports: Any = None) -> int:
    """Start the service: networks, rings, R-inv, the workers, then serve until they exit."""
    from areneon_ml.native_play import queries as corpus  # noqa: PLC0415
    from areneon_ml.native_play import setup, wave_host  # noqa: PLC0415

    args = parse_args(argv)
    ports = ports if ports is not None else wave_host.DEFAULT_PORTS
    nets, game = ports.networks_of(args)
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
    )
    code = 0
    try:
        directory = Path(args.environment_dir)
        directory.mkdir(parents=True, exist_ok=True)
        service.ensure_environment(args, ports, directory)
        config = directory / ENCODER_CONFIG_FILE
        config.write_text(
            json.dumps(service.networks["battle"].config.encoder.as_dict(), sort_keys=True),
            encoding="utf-8",
        )
        service.spawn_workers(
            args.worker_bin,
            str(directory / fp.FINGERPRINT_FILE),
            extra=worker_arguments(args, config, args.root or str(corpus.REPO)),
        )
        service.set_ready()
        code = service.run()
    finally:
        service.stop()
    return code


if __name__ == "__main__":  # pragma: no cover
    import sys

    raise SystemExit(main(sys.argv[1:]))
