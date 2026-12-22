"""Which native host plays a run's generations, recorded in the run directory.

The hosts answer the same request with the same games, so the choice is no part of the run config,
its hash or a policy id. It does change two files of a generation's hashed tree
(``inference-env.json`` and ``served-weights.json``), and a run that quietly moved from one host
to another would hold generations that cannot be compared with each other. So the driver writes the
host down before the first generation and refuses to continue with another one, unless the operator
asks for the switch (``--switch-play-host``), which is recorded with the generation it starts at.

``<run>/native/host.json`` is ``{"format": "native-host/1", "hosts": [{"from_generation": G,
"host": H}, ...]}``, in ascending generations, outside every hash like the rest of the directory.
A run that began before this record is read from its last generation's summary.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs

from areneon_ml.loop import layout
from areneon_ml.loop.native_run import NativeRun, NativeStandingError, summary_dir

HOST_RECORD = "host.json"
HOST_FORMAT = "native-host/1"
#: The native engine's own server, a game at a time (a native run without ``--native-wave``).
ENGINE = "engine"
#: The batched wave host, one process for each generation (``--native-wave``).
WAVE_HOST = "wave-host"
#: The inference service and its Rust workers (``--native-workers``), started once for the run and
#: reloaded for each generation.
SERVICE = "service"
#: The same, started again for each generation (with ``--per-generation-process``).
SERVICE_PER_GENERATION = "service-per-generation"
HOSTS = (ENGINE, WAVE_HOST, SERVICE, SERVICE_PER_GENERATION)


def host_of(native: NativeRun) -> str:
    """The host the run's flags ask for."""
    if native.workers is not None:
        return SERVICE_PER_GENERATION if native.per_generation else SERVICE
    return WAVE_HOST if native.wave else ENGINE


def _record(run_dir: Path) -> list[dict[str, Any]] | None:
    path = summary_dir(run_dir) / HOST_RECORD
    if not path.exists():
        return None
    try:
        found = layout.read_json(path)
        hosts = found["hosts"]
        starts = [entry["from_generation"] for entry in hosts]
        valid = (
            set(found) == {"format", "hosts"}
            and found["format"] == HOST_FORMAT
            and hosts != []
            and all(set(entry) == {"from_generation", "host"} for entry in hosts)
            and all(entry["host"] in HOSTS for entry in hosts)
            and all(type(start) is int and start >= 1 for start in starts)
            and starts == sorted(set(starts))
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise NativeStandingError(f"native/{HOST_RECORD} cannot be read") from error
    if not valid:
        raise NativeStandingError(f"native/{HOST_RECORD} is not a {HOST_FORMAT} record")
    return hosts  # type: ignore[no-any-return]


def _before_the_record(run_dir: Path, last_committed: int) -> str:
    """The host of a run that has generations and no record, from its last summary."""
    try:
        summary = layout.read_json(summary_dir(run_dir) / f"g{last_committed:06d}.json")
    except (OSError, ValueError) as error:
        raise NativeStandingError(
            "the run does not say which native host played its generations: "
            "give --switch-play-host to continue it with the one asked for"
        ) from error
    return WAVE_HOST if "wave" in summary else ENGINE


def bind_host(run_dir: Path, native: NativeRun, last_committed: int) -> None:
    """Hold the run to its host: write it down for a new run, and refuse another one later.

    ``last_committed`` is the run's newest committed generation (0: only the starting checkpoints).
    A host under which nothing was committed binds nothing. Needs the run lock.
    """
    host = host_of(native)
    recorded = _record(run_dir)
    if recorded is not None and recorded[-1]["host"] == host:
        return
    kept = [entry for entry in recorded or [] if entry["from_generation"] <= last_committed]
    if not kept and last_committed > 0:
        try:
            played = _before_the_record(run_dir, last_committed)
        except NativeStandingError:
            if not native.switch_host:
                raise
        else:
            kept = [{"from_generation": 1, "host": played}]
    if kept and kept[-1]["host"] != host and not native.switch_host:
        raise NativeStandingError(
            f"the run's generations are played by the native host '{kept[-1]['host']}' and this "
            f"start asks for '{host}': give the run's own flags, or --switch-play-host to change "
            f"the host from generation {last_committed + 1}"
        )
    if not kept or kept[-1]["host"] != host:
        kept.append({"from_generation": last_committed + 1, "host": host})
    directory = summary_dir(run_dir)
    directory.mkdir(exist_ok=True)
    record = {"format": HOST_FORMAT, "hosts": kept}
    layout.write_atomic(directory / HOST_RECORD, jcs(record) + b"\n")  # a kill leaves it whole
