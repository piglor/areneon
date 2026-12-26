"""The issuing driver of the native play host (ADR-032 section 3, step L3d, #1537 and #1538).

One Python thread drives the two half-waves of the Rust host (``crates/areneon-loop/src/host.rs``)
and issues every GPU forward on the one dedicated stream of ``BucketedInference``. The loop is the
host's own, turn by turn: ``wait(h)`` (the extension drops the GIL), then either ``advance(h)``
when no row is waiting (a refill; ``False`` retires the half-wave) or a forward of the parked rows
by role and bucket whose probabilities are written in place into ``h``'s answer buffer, then
``apply(h)``. While ``h`` is on the GPU the other half-wave's last submitted job (``advance`` or
``apply``) runs on the Rust pool, which is the overlap; the next ``wait`` is on that other half.

Everything the driver needs from the host is the small ``HostPort`` protocol below: the real PyO3
binding drops in where ``fake_host.FakeHost`` stands in the tests. The observation rows (the
encoder's queries) come through ``QuerySource`` and the CUDA registration of the answer buffers
through ``PinnedRegistrar``, so the logic runs on a CPU torch.

Failure is the attempt's as a whole (ADR-010 erratum A10): any host, inference or contract error
raises ``AttemptFailed`` with no records, the buffers are released and the driver stays usable for
a new attempt on a new host; nothing is restarted within an attempt. The environment gate
(``ensure_environment``) runs R-inv and writes the fingerprint (ADR-032 section 4).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch

from areneon_ml.model.encoder import EncodedQuery
from areneon_ml.model.network import ROLES
from areneon_ml.native_play import fingerprint as fp
from areneon_ml.native_play import rinv
from areneon_ml.native_play.inference import BucketedInference

HALVES = 2
FLOAT_BYTES = 4
SUM_TOLERANCE = 1e-3
NO_REPORT = "0" * fp.HASH_LENGTH


class DriverError(RuntimeError):
    """The driver cannot proceed (a broken host, query source or environment contract)."""


class AttemptFailed(DriverError):
    """The attempt failed as a whole at ``phase``; nothing is committed and the cause is chained."""

    def __init__(self, phase: str, message: str) -> None:
        super().__init__(f"native attempt failed in {phase}: {message}")
        self.phase = phase


class EnvironmentChanged(DriverError):
    """The fingerprint differs from the committed generations' and no change was accepted."""


class RinvFailed(DriverError):
    """R-inv did not pass: the byte-identical claim does not hold, native play stops."""


class RowView(Protocol):
    """A parked row, by counts and ids only (``RowInfo`` of the host)."""

    @property
    def role(self) -> str: ...
    @property
    def bucket(self) -> int: ...
    @property
    def slot(self) -> int: ...
    @property
    def seat(self) -> int: ...
    @property
    def request_seq(self) -> int: ...
    @property
    def candidates(self) -> int: ...
    @property
    def offset(self) -> int: ...


class WaitedView(Protocol):
    @property
    def rows(self) -> int: ...
    @property
    def answer_len(self) -> int: ...
    @property
    def live(self) -> int: ...


class BufferView(Protocol):
    @property
    def address(self) -> int: ...
    @property
    def capacity(self) -> int: ...


class HostPort(Protocol):
    """What the driver calls of ``Host::EXPORTS`` (``new`` is the factory, ``make_host``)."""

    def advance(self, half: int) -> bool: ...
    def wait(self, half: int) -> WaitedView: ...
    def rows(self, half: int) -> Sequence[RowView]: ...
    def answers(self, half: int) -> memoryview:
        """A writable float32 (format ``f``) view of the first ``answer_len`` values."""
        ...

    def buffer(self, half: int) -> BufferView: ...
    def apply(self, half: int) -> None: ...
    def take_records(self) -> list[Any]: ...
    def stats(self) -> Any: ...


class QuerySource(Protocol):
    """The encoded queries of parked rows, in the rows' order (the observation crate's seam)."""

    def queries(self, half: int, rows: Sequence[Any]) -> Sequence[EncodedQuery]: ...


class PinnedRegistrar(Protocol):
    """``cudaHostRegister`` and ``cudaHostUnregister`` of a host buffer, by address."""

    def register(self, address: int, nbytes: int) -> None: ...
    def unregister(self, address: int) -> None: ...


@dataclass(frozen=True)
class RowInfo:
    role: str
    bucket: int
    slot: int
    seat: int
    request_seq: int
    candidates: int
    offset: int
    # The arena fields of a row the binding encoded (``None``/0 when the host encodes no rows):
    # the ordinal of its state tensors, the token rows written, the player's own among them and
    # whether it is a Team Preview row. Defaults keep every fake-host construction unchanged.
    ordinal: int | None = None
    mon_rows: int = 0
    n_own: int = 0
    preview: bool = False


@dataclass(frozen=True)
class Waited:
    rows: int
    answer_len: int
    live: int


@dataclass(frozen=True)
class BufferHandle:
    address: int
    capacity: int


class NullRegistrar:
    """No registration: the CPU twin has no CUDA driver to register with."""

    def register(self, address: int, nbytes: int) -> None:
        return None

    def unregister(self, address: int) -> None:
        return None


class CudaHostRegistrar:  # pragma: no cover (needs a CUDA device)
    """Pins the host's answer buffers once with the CUDA driver (gate G-0).

    The probabilities reach the buffer by a host-side copy from the replay's CPU tensors, so the
    pinning is the precondition of a later direct device-to-host copy into it (a follow-up that
    needs an inference API taking a destination), not a gain by itself. CUDA rounds a registered
    range to whole pages and refuses a page registered twice, which is why the host allocates each
    answer buffer page-aligned and page-padded (MC-1); an empty half-wave still gets one page.
    """

    def __init__(self) -> None:
        self._cudart: Any = torch.cuda.cudart()  # type: ignore[no-untyped-call]

    def register(self, address: int, nbytes: int) -> None:
        status = int(self._cudart.cudaHostRegister(address, nbytes, 0))
        if status != 0:
            raise DriverError(f"cudaHostRegister failed with status {status}")

    def unregister(self, address: int) -> None:
        status = int(self._cudart.cudaHostUnregister(address))
        if status != 0:
            raise DriverError(f"cudaHostUnregister failed with status {status}")


def make_registrar(device: torch.device) -> PinnedRegistrar:
    if device.type == "cuda":
        return CudaHostRegistrar()  # pragma: no cover
    return NullRegistrar()


@dataclass(frozen=True)
class AttemptResult:
    """A finished attempt: the host's records in the order taken, its stats and the work done."""

    records: list[Any]
    stats: Any
    rows: int
    replays: int


class NativeDriver:
    """Issues the forwards of one attempt at a time; usable again after a failed attempt."""

    def __init__(
        self,
        inference: BucketedInference,
        source: QuerySource,
        registrar: PinnedRegistrar | None = None,
        require_environment: bool = True,
    ) -> None:
        self.inference = inference
        self.source = source
        self.registrar = registrar if registrar is not None else make_registrar(inference.device)
        self.require_environment = require_environment
        self.attempts = 0
        self._bucket_index = {b.max_candidates: i for i, b in enumerate(inference.buckets)}
        self._phase = "start"
        self._rows = 0
        self._verified: dict[str, Any] | None = None
        self.report: rinv.RinvReport | None = None
        """The last R-inv report this driver measured (None after adopting a cached one)."""

    # -- one attempt -----------------------------------------------------------------------

    def run_attempt(self, make_host: Callable[[], HostPort]) -> AttemptResult:
        """Play a host's whole plan; any failure is ``AttemptFailed`` and no records."""
        if self.require_environment and self._verified is None:
            raise EnvironmentChanged("run ensure_environment (R-inv and the fingerprint) first")
        self.attempts += 1
        self._phase, self._rows = "start", 0
        replays = self.inference.replays
        registered: list[int] = []
        succeeded = False
        try:
            host = make_host()
            live = self._register(host, registered)
            records, stats = self._play(host, live)
            succeeded = True
        except AttemptFailed:
            raise
        except Exception as exc:
            message = str(exc) if isinstance(exc, DriverError) else type(exc).__name__
            raise AttemptFailed(self._phase, message) from exc
        finally:
            self._release(registered, strict=succeeded)
        return AttemptResult(records, stats, self._rows, self.inference.replays - replays)

    def _register(self, host: HostPort, registered: list[int]) -> list[int]:
        """Register each half-wave's answer buffer once (the fake host's empty ones are skipped)."""
        self._phase = "register"
        live = []
        for half in range(HALVES):
            handle = host.buffer(half)
            if handle.capacity == 0:
                continue
            self.registrar.register(handle.address, handle.capacity * FLOAT_BYTES)
            registered.append(handle.address)
            live.append(half)
        return live

    def _release(self, registered: list[int], strict: bool) -> None:
        failure: Exception | None = None
        for address in registered:
            try:
                self.registrar.unregister(address)
            except Exception as exc:  # keep releasing the others
                failure = failure or exc
        if failure is not None and strict:
            raise AttemptFailed("unregister", type(failure).__name__) from failure

    def _play(self, host: HostPort, live: list[int]) -> tuple[list[Any], Any]:
        retired = {half for half in range(HALVES) if half not in live}
        records: list[Any] = []
        self._phase = "advance"
        for half in live:
            if not host.advance(half):
                retired.add(half)
        turn = 0
        while len(retired) < HALVES:
            half = turn % HALVES
            turn += 1
            if half in retired:
                continue
            self._phase = "wait"
            waited = host.wait(half)
            records.extend(host.take_records())
            if waited.rows == 0:
                self._phase = "advance"
                if not host.advance(half):
                    retired.add(half)
                continue
            self._answer(host, half, waited)
            self._phase = "apply"
            host.apply(half)
        records.extend(host.take_records())
        return records, host.stats()

    # -- one half-wave's forwards ----------------------------------------------------------

    def _answer(self, host: HostPort, half: int, waited: WaitedView) -> None:
        """Forward the parked rows by role and bucket into the half-wave's answer buffer."""
        self._phase = "rows"
        rows = list(host.rows(half))
        self._check_rows(rows, waited)
        self._phase = "queries"
        queries = list(self.source.queries(half, rows))
        self._check_queries(rows, queries)
        self._phase = "answers"
        raw = host.answers(half)
        if raw.format != "f" or raw.readonly or raw.nbytes < waited.answer_len * FLOAT_BYTES:
            raise DriverError("answers must be a writable float32 view of the rows' candidates")
        out = torch.frombuffer(raw, dtype=torch.float32, count=waited.answer_len)
        # Forwards go by role then bucket (the order of ``plan_replays``), not the host's replay
        # order; the answers do not depend on it because R-inv holds the rows independent.
        groups: dict[tuple[str, int], list[int]] = {}
        for position, row in enumerate(rows):
            groups.setdefault((row.role, self._bucket_index[row.bucket]), []).append(position)
        for (role, index), members in sorted(groups.items()):
            capacity = self.inference.buckets[index].rows
            for start in range(0, len(members), capacity):
                chunk = members[start : start + capacity]
                _, _, probabilities = self.inference.forward_rows(
                    role, index, [queries[i] for i in chunk]
                )
                for row_number, position in enumerate(chunk):
                    row = rows[position]
                    out[row.offset : row.offset + row.candidates] = probabilities[
                        row_number, : row.candidates
                    ]
        if not bool(torch.isfinite(out).all()) or bool((out < 0).any()):
            raise DriverError("probabilities must be finite and not negative")
        for row in rows:
            total = float(out[row.offset : row.offset + row.candidates].sum())
            if abs(total - 1.0) > SUM_TOLERANCE:
                raise DriverError("a row's probabilities do not sum to one")
        self._rows += len(rows)

    def _check_rows(self, rows: Sequence[RowView], waited: WaitedView) -> None:
        if len(rows) != waited.rows:
            raise DriverError("the rows do not match the wait")
        expected = 0
        if len({(row.slot, row.seat) for row in rows}) != len(rows):
            raise DriverError("two parked rows name the same slot and seat")
        for row in rows:
            if row.role not in ROLES:
                raise DriverError("a row names a role the inference does not hold")
            if row.offset != expected or row.candidates < 1:
                raise DriverError("the rows' offsets are not contiguous")
            if row.bucket not in self._bucket_index or row.candidates > row.bucket:
                raise DriverError("a row names a bucket the inference does not hold")
            expected += row.candidates
        if expected != waited.answer_len:
            raise DriverError("the rows' candidates do not add up to the answer length")

    def _check_queries(self, rows: Sequence[RowView], queries: Sequence[EncodedQuery]) -> None:
        if len(queries) != len(rows):
            raise DriverError("one query per parked row")
        for row, query in zip(rows, queries, strict=True):
            if query.kind != row.role or int(query.pending.shape[0]) != row.candidates:
                raise DriverError("a query does not match its row")

    # -- the environment gate --------------------------------------------------------------

    def ensure_environment(  # noqa: PLR0913, PLR0917
        self,
        generation_dir: Path,
        pool: Sequence[EncodedQuery],
        checks: int,
        seed: int,
        committed: Path | None = None,
        accept_change: bool = False,
        cached: Mapping[str, Any] | None = None,
        graph_queries: Sequence[EncodedQuery] = (),
    ) -> dict[str, Any]:
        """Check the environment and write ``inference-env.json`` into ``generation_dir``.

        R-inv (``run_rinv`` on ``pool`` and ``graph_queries``) runs on the first call and again
        whenever this process's fingerprint changes; a failed R-inv raises ``RinvFailed`` and
        writes nothing. A fingerprint that differs from the committed generations' (``committed``,
        an earlier ``inference-env.json``) raises ``EnvironmentChanged`` unless ``accept_change``
        (``--accept-environment-change``).

        ``cached`` is a *passed* R-inv entry that an earlier process measured under the very same
        inputs (``startup_cache.rinv_key``: the caller holds the proof); it stands in for the
        measurement, and the fingerprint is written from it exactly as from a fresh one.
        """
        config_hash = self.inference.config_hash
        base = fp.fingerprint(config_hash, fp.r_inv_entry(False, 0, NO_REPORT))
        if (
            committed is not None
            and not accept_change
            and not fp.same_environment(base, fp.read_fingerprint(committed))
        ):
            raise EnvironmentChanged("the inference environment differs from the committed one")
        if self._verified is None or not fp.same_environment(base, self._verified):
            if cached is not None:
                self.report = None
                entry = dict(cached)
            else:
                report = rinv.run_rinv(self.inference, pool, checks, seed, graph_queries)
                self.report = report
                if not report.passed:
                    raise RinvFailed("the row-invariance check did not pass")
                entry = fp.r_inv_entry(True, report.queries, report.sha256())
            self._verified = fp.fingerprint(config_hash, entry)
        fp.write_fingerprint(generation_dir, self._verified)
        return dict(self._verified)
