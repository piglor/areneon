"""How much of a generation's tensor audit is run: all of it at first, then a sample (ADR-032 §5.4).

The audit rebuilds a decision's tensors from the written Episode and compares them with the ones
the native loop played on. A run on the inference service audits every decision until it has five
clean full generations under what the comparison depends on, then the decisions of every 13th
game. What it depends on is recorded with each generation:

* the environment the policy ran in (``inference-env.json`` of the generation);
* the worker program that builds the tensors;
* the code that plays and re-reads them: the encoder, the reducer, the inference service and the
  TypeScript that writes and reads the Episodes (``CODE``).

A change of any of them starts the count again, also when it first shows in a sampled generation.

The schedule holds no state of its own. It is read from the committed generations, so a resumed run
goes on where it was. The environment is known only once a generation has been played, so the
first generation of every driver process is audited in full.

The play script holds a sample to its floor (at least 5% of the auditable decisions and 1,024 of
them): it audits further games before the generation can commit. What a generation was asked for is
kept beside its summary, in ``native/g<N>.json`` under ``audit`` (outside every hash):
``{"setting": "full" | "sampled:13", "worker_sha256": ..., "code_sha256": ...}``.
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
#: The audit of the throughput window: the decisions of every 13th game.
SAMPLED = "sampled:13"
#: Clean generations audited in full before the audit is sampled.
FULL_GENERATIONS = 5
ENVIRONMENT = "inference-env.json"
#: The sources a recorded or a recomputed tensor is made by, below the repository.
CODE = (
    ("ml/areneon_ml", "*.py"),
    ("packages/public-state/src", "*"),
    ("packages/showdown-bridge/src", "*"),
    ("packages/opponent-model/src", "*"),
    ("packages/native-engine-bridge/src", "*"),
    ("packages/team-dataset/src", "*"),
)


@dataclass(frozen=True)
class Programs:
    """What a generation's tensors are made and re-made by, apart from its environment."""

    worker_sha256: str
    code_sha256: str


@dataclass(frozen=True)
class ProgramFiles:
    """Where the programs of a run are, to be read whenever a play process starts."""

    worker: Path
    repo: Path

    def read(self) -> Programs:
        try:
            worker = hashlib.sha256(self.worker.read_bytes()).hexdigest()
        except OSError as error:
            raise ServiceCommandError("the --worker-bin program cannot be read") from error
        code = hashlib.sha256()
        for directory, pattern in CODE:
            for path in sorted((self.repo / directory).rglob(pattern)):
                if path.is_file() and path.suffix != ".pyc":
                    name = path.relative_to(self.repo).as_posix()
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    code.update(f"{name} {digest}\n".encode())
        return Programs(worker, code.hexdigest())


@dataclass(frozen=True)
class _Played:
    environment: dict[str, Any]
    programs: Programs
    full: bool
    clean: bool


def worker_program(command: Sequence[str]) -> Path:
    """The worker program a service command names (``--worker-bin``)."""
    named = [b for a, b in itertools.pairwise(command) if a == "--worker-bin"]
    named += [a.partition("=")[2] for a in command if a.startswith("--worker-bin=")]
    if len(named) != 1:
        raise ServiceCommandError("the inference service's command names one --worker-bin")
    return Path(named[0])


def _played(run_dir: Path, generation: int) -> _Played | None:
    """How a committed generation was audited, or None when its files do not say."""
    try:
        summary = layout.read_json(summary_dir(run_dir) / f"g{generation:06d}.json")
        environment = layout.read_json(layout.generation_dir(run_dir, generation) / ENVIRONMENT)
        # The report hash names the checks of one generation, not the environment.
        environment["r_inv"] = {**environment["r_inv"], "report_sha256": ""}
        audit = summary["audit"]
        return _Played(
            environment,
            Programs(audit["worker_sha256"], audit["code_sha256"]),
            audit["setting"] == FULL,
            summary["committed_attempt"] == 1,
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def audit_setting(run_dir: Path, last_committed: int, programs: Programs, *, first: bool) -> str:
    """The audit of the generation after ``last_committed``, as the play script reads it.

    ``first`` says that this process has played no generation yet. Sampled generations are passed
    over but must agree with the newest one: five clean full ones under the same environment and
    programs are needed, with nothing else in between. A generation whose files do not say how it
    was audited ends the count, so missing evidence means a full audit.
    """
    newest = _played(run_dir, last_committed)
    if first or newest is None or newest.programs != programs:
        return FULL
    clean = 0
    for generation in range(last_committed, 0, -1):
        found = _played(run_dir, generation)
        if found is None or found.programs != programs or found.environment != newest.environment:
            return FULL
        clean += found.full and found.clean
        if clean == FULL_GENERATIONS:
            return SAMPLED
    return FULL
