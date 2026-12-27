"""A run that goes on in another inference environment (ADR-032 §4): what changed, and since when.

A run may continue on another machine, with another GPU, driver or processor. The new environment
passes the row-invariance check before anything is played, and the audit schedule audits in full
again. What ends there is a claim: the same generation played again gives the same bytes only in
the environment it was played in. So the first generation of a new environment holds one more
file, ``environment-change.json``, committed with it: the generation it was compared with and the
names of the fields that differ. A generation in the environment of the one before holds none.

The environment is ``inference-env.json`` without the outcome of the row-invariance check and
without how the inference service is run (its workers, its GPUs, how rows are batched): a game
does not depend on those.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs

from areneon_ml.loop import layout
from areneon_ml.loop.audit_schedule import ENVIRONMENT

ENVIRONMENT_CHANGE = "environment-change.json"
#: How the service is run; a test holds them to the fields its writer has.
SERVICE_FIELDS = ("transport", "workers", "gpus", "host_register", "batching")
_NOT_COMPARED = frozenset({"r_inv", *SERVICE_FIELDS})
#: What can differ. A report shows these names, so a record with another text is refused; a test
#: holds them to the fields its writer has.
COMPARED_FIELDS = frozenset(
    {
        "gpu_name",
        "sm_count",
        "compute_capability",
        "driver_version",
        "cuda_runtime_version",
        "cublas_version",
        "cudnn_version",
        "torch_version",
        "cublas_workspace_config",
        "matmul_allow_tf32",
        "cudnn_allow_tf32",
        "float32_matmul_precision",
        "torch_compile",
        "graph_config_hash",
        "processor",
    }
)


@dataclass(frozen=True)
class EnvironmentChange:
    """The first generation of another environment: the generation it was compared with (the
    newest before it that has a record of one) and the fields that differ, sorted."""

    after_generation: int
    fields: tuple[str, ...]

    def write(self, directory: Path) -> None:
        record = {"after_generation": self.after_generation, "fields": list(self.fields)}
        layout.write_json(directory / ENVIRONMENT_CHANGE, record)


def read_change(directory: Path) -> EnvironmentChange | None:
    """The record of a generation; None when it was played in the environment of the one before."""
    path = directory / ENVIRONMENT_CHANGE
    if not path.exists():
        return None
    raw = layout.read_json(path)
    if isinstance(raw, dict) and set(raw) == {"after_generation", "fields"}:
        after, names = raw["after_generation"], raw["fields"]
        named = (
            isinstance(names, list)
            and names
            and all(isinstance(n, str) and n in COMPARED_FIELDS for n in names)
        )
        if type(after) is int and after >= 0 and named:
            return EnvironmentChange(after, tuple(names))
    raise ValueError(f"{ENVIRONMENT_CHANGE} does not name a generation and the fields that changed")


def _environment(directory: Path) -> dict[str, Any] | None:
    """What of a generation's environment is compared; None when none of its games had one (all
    were played on Showdown)."""
    path = directory / ENVIRONMENT
    if not path.exists():
        return None
    return {k: v for k, v in layout.read_json(path).items() if k not in _NOT_COMPARED}


def _value(environment: Mapping[str, Any], name: str) -> str:
    return jcs(environment[name]).decode() if name in environment else "not recorded"


def find_change(run_dir: Path, generation: int, work: Path) -> tuple[EnvironmentChange, str] | None:
    """Whether ``generation``, played into ``work``, had another environment than the newest
    committed generation that has a record of one; with the fields and both values in words."""
    now = _environment(work)
    if now is None:
        return None
    for earlier in range(generation - 1, 0, -1):
        before = _environment(layout.generation_dir(run_dir, earlier))
        if before is None:
            continue
        differ = {n for n in now.keys() | before.keys() if _value(now, n) != _value(before, n)}
        names = tuple(sorted(differ))
        if not names:
            return None
        words = ", ".join(f"{n} ({_value(before, n)}, now {_value(now, n)})" for n in names)
        return EnvironmentChange(earlier, names), words
    return None
