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
import os
import select
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from areneon_ml.model.encoder import EncodedQuery, Encoder, encoder_version
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import PolicyNetwork
from areneon_ml.native_play import fingerprint as fp
from areneon_ml.native_play import ring_layout as rl
from areneon_ml.native_play.buckets import DEFAULT_CANDIDATE_BUCKETS
from areneon_ml.native_play.host import NativeDriver
from areneon_ml.native_play.inference import BucketedInference
from areneon_ml.native_play.ring import ServiceRing, ring_name
from areneon_ml.native_play.softmax import FULL_TEMPERATURE_PPM

WORKER_STDIO_BASE = 3  # the driver's pipes for worker i are the service's fds 3 + 2i and 4 + 2i
IDLE_SECONDS = 1.0


class ServiceError(RuntimeError):
    """The service cannot serve (a reload that would need a re-capture, a spawn that failed)."""


@dataclass(frozen=True)
class _Pending:
    ring: int
    section: int
    queries: list[EncodedQuery]


def _same_config(a: Mapping[str, PolicyNetwork], b: Mapping[str, PolicyNetwork]) -> bool:
    return set(a) == set(b) and all(a[r].config.as_dict() == b[r].config.as_dict() for r in a)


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
    ) -> None:
        if workers < 1:
            raise ServiceError("a service needs at least one worker")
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
            self.inference.token_rows,
            encoder.max_picks,
        )
        self.run_id = run_id
        self.mix_workers = mix_workers
        self.gpus = gpus
        # the service copies each section into its own buffers; zero-copy (cudaHostRegister of the
        # mappings, gate G-0') is recorded here only when the service really issues H2D from them
        self.host_register = "copy"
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

    # -- environment --------------------------------------------------------------------------

    def ensure_environment(
        self, args: argparse.Namespace, ports: Any, scratch: Path, evidence: Any = None
    ) -> dict[str, Any]:
        """R-inv (or its cached result) and the fingerprint, written as ``inference-env.json``
        into ``scratch``; the service's own run of ``wave_host.ensure_environment``."""
        from areneon_ml.native_play import wave_host  # noqa: PLC0415 (a heavy module, lazily)

        driver = NativeDriver(self.inference, _NoSource(), require_environment=False)
        found = wave_host.ensure_environment(
            driver, self.inference, self.networks, self.game, args, ports, evidence
        )
        document = fp.with_service(
            found, fp.service_entry(len(self.rings), self.gpus, self.host_register)
        )
        wave_host.write_environment(str(scratch / fp.FINGERPRINT_FILE), document)
        return document

    def set_ready(self) -> None:
        for ring in self.rings:
            ring.set_ready()

    # -- weights ------------------------------------------------------------------------------

    def reload(self, networks: Mapping[str, PolicyNetwork]) -> None:
        """Replace the weights by copying into the captured parameter storage (no re-capture).

        Only the values may change: the networks' configurations (hence the graph configuration
        hash) must equal the served ones, else a re-capture would be needed and this refuses.
        """
        if not _same_config(self.networks, networks):
            raise ServiceError("a reload cannot change a network's configuration")
        for role, fresh in networks.items():
            served = self.inference._networks[role]
            before = {n: t.data_ptr() for n, t in served.state_dict().items()}
            served.load_state_dict(fresh.state_dict())  # in place: copy_ into each tensor
            if before != {n: t.data_ptr() for n, t in served.state_dict().items()}:
                raise ServiceError("a reload moved a parameter's storage")  # pragma: no cover

    # -- serving ------------------------------------------------------------------------------

    def serve_step(self, timeout: float = IDLE_SECONDS) -> int:
        """Wait for any worker's wake (at most ``timeout``), then serve everything published.

        The wake is drained before the control words are read (the spec's wake order), so a
        request published at any moment is seen by this step or leaves its eventfd readable.
        Returns the number of sections answered (0 after a quiet timeout).
        """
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

    def worker_command(self, index: int, binary: str, environment: str) -> list[str]:
        ring = self.rings[index]
        return [
            binary,
            "--policy",
            "ring",
            "--ring-name",
            os.path.basename(ring.path),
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
        ]

    def spawn_workers(
        self,
        binary: str,
        environment: str,
        stdio_base: int = WORKER_STDIO_BASE,
        popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
    ) -> None:
        """Start every worker (from this, the service's main thread: PR_SET_PDEATHSIG follows it).

        Worker ``i``'s stdin and stdout are this process's fds ``stdio_base + 2i`` and
        ``stdio_base + 2i + 1`` (the driver's pipes); its eventfd pair is inherited.
        """
        for i, ring in enumerate(self.rings):
            try:
                self.processes.append(
                    popen(
                        self.worker_command(i, binary, environment),
                        stdin=stdio_base + 2 * i,
                        stdout=stdio_base + 2 * i + 1,
                        pass_fds=(ring.req_fd, ring.done_fd),
                        close_fds=True,
                    )
                )
            except OSError as exc:
                raise ServiceError("a worker could not be started") from exc

    def workers_alive(self) -> bool:
        return any(p.poll() is None for p in self.processes)

    def run(self, until_idle: float | None = None) -> None:
        """Serve until every spawned worker has exited (or, without workers, ``until_idle`` s of
        silence)."""
        quiet_since = time.monotonic()
        while self.workers_alive() if self.processes else True:
            if self.serve_step() == 0:
                if until_idle is not None and time.monotonic() - quiet_since >= until_idle:
                    return
            else:
                quiet_since = time.monotonic()

    def stop(self) -> None:
        for ring in self.rings:
            ring.stop()
        for process in self.processes:
            if process.poll() is None:
                process.terminate()
        for process in self.processes:
            process.wait()
        for ring in self.rings:
            ring.close()
        self.rings = []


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
    parser.add_argument("--stdio-base", type=int, default=WORKER_STDIO_BASE)
    parser.add_argument("--rinv-cache", default=os.environ.get("ARENEON_RINV_CACHE"))
    return parser.parse_args(list(argv))


def main(argv: Sequence[str], ports: Any = None) -> int:
    """Start the service: networks, rings, R-inv, the workers, then serve until they exit."""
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
    )
    try:
        directory = Path(args.environment_dir)
        directory.mkdir(parents=True, exist_ok=True)
        service.ensure_environment(args, ports, directory)
        service.spawn_workers(
            args.worker_bin, str(directory / fp.FINGERPRINT_FILE), args.stdio_base
        )
        service.set_ready()
        service.run()
    finally:
        service.stop()
    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys

    raise SystemExit(main(sys.argv[1:]))
