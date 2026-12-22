"""How much of a generation's tensor audit is run: all of it at first, then a sample (ADR-032 §5.4).

The audit rebuilds a decision's tensors from the written Episode and compares them with the ones
the native loop played on. A run on the inference service audits every decision until it has five
clean full generations, then the decisions of every Nth game. Anything the comparison depends on
starts the count again: the environment the policy ran in (``inference-env.json``) or the worker
program that builds the tensors.

The schedule holds no state of its own. It is read from the committed generations, so a resumed run
goes on where it was. The environment is known only once a generation has been played, and it can
change only between two processes, so the first generation of every process is audited in full.

What a generation was asked for is kept beside its summary, in ``native/g<N>.json`` under ``audit``
(outside every hash): ``{"setting": "full" | "sampled:N", "worker_sha256": ...}``.
"""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from areneon_ml.loop import layout
from areneon_ml.loop.native_run import summary_dir
from areneon_ml.loop.native_service import ServiceCommandError

FULL = "full"
SAMPLED = "sampled"
#: Clean generations audited in full before the audit is sampled.
FULL_GENERATIONS = 5
#: The audit's stride in the throughput window: every 13th game, so more than the 5% of the
#: decisions the sample may not go below.
STRIDE = 13
#: A sample holds at least 1,024 decisions; games differ in length, so twice that is aimed at.
SAMPLE_TARGET = 2 * 1024
ENVIRONMENT = "inference-env.json"


@dataclass(frozen=True)
class _Played:
    environment: dict[str, Any]
    worker: str
    stride: int
    clean: bool
    decisions: int


def worker_digest(command: Sequence[str]) -> str:
    """The SHA-256 of the worker program a service command names (``--worker-bin``)."""
    named = [b for a, b in itertools.pairwise(command) if a == "--worker-bin"]
    named += [a.partition("=")[2] for a in command if a.startswith("--worker-bin=")]
    if len(named) != 1:
        raise ServiceCommandError("the inference service's command names one --worker-bin")
    try:
        return hashlib.sha256(Path(named[0]).read_bytes()).hexdigest()
    except OSError as error:
        raise ServiceCommandError("the --worker-bin program cannot be read") from error


def _stride(setting: str) -> int:
    return 1 if setting == FULL else int(setting.removeprefix(f"{SAMPLED}:"))


def _played(run_dir: Path, generation: int) -> _Played | None:
    """What a committed generation's audit covered, or None when its files do not say."""
    try:
        summary = layout.read_json(summary_dir(run_dir) / f"g{generation:06d}.json")
        environment = layout.read_json(layout.generation_dir(run_dir, generation) / ENVIRONMENT)
        # The report hash names the checks of one generation, not the environment.
        environment["r_inv"] = {**environment["r_inv"], "report_sha256": ""}
        stride = _stride(summary["audit"]["setting"])
        return _Played(
            environment,
            summary["audit"]["worker_sha256"],
            stride,
            summary["committed_attempt"] == 1,
            summary["tensor_audit"]["checked"] * stride,
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def audit_setting(run_dir: Path, last_committed: int, worker: str, *, first: bool) -> str:
    """The audit of the generation after ``last_committed``, as the play script reads it.

    ``first`` says that this process has played no generation yet. A generation whose files do not
    say how it was audited ends the count, so missing evidence means a full audit.
    """
    newest = _played(run_dir, last_committed)
    if first or newest is None or newest.worker != worker:
        return FULL
    clean = 0
    for generation in range(last_committed, 0, -1):
        found = _played(run_dir, generation)
        if found is None or (found.environment, found.worker) != (newest.environment, worker):
            return FULL
        if found.stride > 1:
            break  # it was sampled in this environment, after its own five
        clean += found.clean
        if clean == FULL_GENERATIONS:
            break
    else:
        return FULL
    stride = min(STRIDE, newest.decisions // SAMPLE_TARGET)
    return FULL if stride <= 1 else f"{SAMPLED}:{stride}"
