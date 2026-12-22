"""The declared limits of a rented run, and what must hold before it starts.

The limits are one JSON file, written before the run and never changed during it: every number the
watchdog (``areneon_ml.loop.watchdog``) stops a run on is in it, none is in code. The file is
closed (an unknown or missing key is refused), holds integers only and is named by its hash.

:func:`preflight` refuses a start whose inputs are not what the owner declared. Each refusal has a
fixed code and states a rule, never a value, a path or an environment variable's content.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs, sha256_hex

from areneon_ml.loop import layout

FORMAT = "run-limits/1"
PRIVATE_LINEAGE = "private-"
PLACEHOLDER = "CHANGE-ME"
#: Names that hold a credential, by how they start. A run reads local files only, so it needs none:
#: the upload of its results is another process with its own environment.
CREDENTIAL_NAMES = ("AWS_", "R2_", "CLOUDFLARE_", "CF_API", "GH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN")
CREDENTIAL_FLAGS = ("access", "secret", "session-token", "token", "credential", "endpoint")

REFUSALS = {
    "limits_invalid": "the limits file is not a complete run-limits/1 file of whole numbers",
    "limits_other_run": "the limits file names another run than the run config",
    "limits_changed": "the limits file is not the one this run was started with",
    "limits_generations": "--generations is above the limits file's max_generations",
    "config_unreadable": "the run config cannot be read",
    "run_key_placeholder": "the run config's run_key is still the CHANGE-ME placeholder",
    "population_run": "a population run is not supported",
    "private_run": "a private lineage does not run here",
    "dataset_missing": "the run config names no readable team dataset",
    "dataset_not_synthetic": "the team dataset is not labelled synthetic",
    "credentials_on_command_line": "a credential option or variable is on the command line",
    "credentials_in_environment": "a credential is set in the run's environment; a run needs none",
    "host_not_installed": "this checkout has no record of a finished run-host setup",
    "host_other_commit": "the checkout is not at the commit the run-host setup installed",
    "tree_dirty": "the checkout has changed tracked files",
    "native_changed": "an installed native file or the ledger is not the one the setup recorded",
    "ledger_other": "the run config declares another ledger than the installed one",
    "run_stopped": "the watchdog stopped this run; read its stop record before starting it again",
}


class PreflightError(ValueError):
    """The run may not start; ``codes`` names every broken rule."""

    def __init__(self, codes: Sequence[str]) -> None:
        super().__init__("\n".join(f"{code}: {REFUSALS[code]}" for code in codes))
        self.codes = tuple(codes)


@dataclass(frozen=True)
class RunLimits:
    run_key: str
    #: Hours of the run command, all its starts on this machine together.
    max_hours: int
    max_generations: int
    #: After this generation, its time against the prediction.
    calibration_generation: int
    calibration_seconds: int
    calibration_permille: int
    clip_ppm: int
    kl_ppm: int
    forfeit_ppm: int
    #: The generations whose networks are checked for a collapse.
    collapse_generations: tuple[int, ...]
    disk_used_permille: int
    #: Committed generations that may wait for their copy in the results bucket.
    max_unpushed_generations: int
    #: Every so many generations the newest pair plays its own pair from as many before, in games.
    plateau_every: int
    plateau_games: int
    #: This many results in a row under the score (ppm of the points) stop the run.
    plateau_score_ppm: int
    plateau_results: int
    hash: str


_NUMBERS = (
    "max_hours",
    "max_generations",
    "calibration_generation",
    "calibration_seconds",
    "calibration_permille",
    "clip_ppm",
    "kl_ppm",
    "forfeit_ppm",
    "disk_used_permille",
    "max_unpushed_generations",
    "plateau_every",
    "plateau_games",
    "plateau_score_ppm",
    "plateau_results",
)


def _whole(value: object, least: int = 1) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= least


def read_limits(path: Path) -> RunLimits:
    """The limits file, or ``limits_invalid``."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PreflightError(["limits_invalid"]) from exc
    keys = {"format", "run_key", "collapse_generations", *_NUMBERS}
    if (
        not isinstance(raw, dict)
        or set(raw) != keys
        or raw["format"] != FORMAT
        or not isinstance(raw["run_key"], str)
        or not all(_whole(raw[name]) for name in _NUMBERS)
        or not isinstance(raw["collapse_generations"], list)
        or not raw["collapse_generations"]
        or not all(_whole(g) for g in raw["collapse_generations"])
        or raw["plateau_games"] % 2  # every team pair is played from both seats
    ):
        raise PreflightError(["limits_invalid"])
    return RunLimits(
        run_key=raw["run_key"],
        collapse_generations=tuple(raw["collapse_generations"]),
        hash=sha256_hex(jcs(raw)),
        **{name: raw[name] for name in _NUMBERS},
    )


@dataclass(frozen=True)
class Start:
    """What the run is about to be started with."""

    limits: RunLimits
    config: Path
    generations: int
    #: The whole command line, to look for a credential on it.
    argv: Sequence[str]
    environ: Mapping[str, str]
    #: The checkout, its HEAD and whether its tracked files are changed.
    repo: Path
    head: str
    dirty: bool
    stopped: bool


#: Where the run-host setup records what it installed, and the files it recorded by hash.
INSTALLED = ".tmp/run-host/installed.json"
NATIVE_FILES = {
    "module": ".tmp/ninjask/python/ninjask/_core.abi3.so",
    "probe": ".tmp/ninjask/target/release/ninjask-probe",
    "extension": ".tmp/loop-py/python/areneon_loop_py.abi3.so",
    "worker": ".tmp/loop-py/bin/areneon-wave-worker",
    "ledger": ".tmp/native-ledger.jsonl",
}


def _config_codes(start: Start, raw: Mapping[str, Any]) -> list[str]:
    codes = []
    run_key = str(raw.get("seeds", {}).get("run_key", ""))
    if run_key.startswith(PLACEHOLDER):
        codes.append("run_key_placeholder")
    if run_key != start.limits.run_key:
        codes.append("limits_other_run")
    if raw.get("population") is not None:
        codes.append("population_run")
    if str(raw.get("lineage_id", "")).startswith(PRIVATE_LINEAGE):
        codes.append("private_run")
    try:
        folder = start.repo / raw["team_dataset"]["path"]
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError):
        codes.append("dataset_missing")
    else:
        if not isinstance(manifest, dict) or manifest.get("data_class") != "synthetic":
            codes.append("dataset_not_synthetic")
    return codes


def _host_codes(start: Start, raw: Mapping[str, Any]) -> list[str]:
    codes = ["tree_dirty"] if start.dirty else []
    try:
        host = json.loads((start.repo / INSTALLED).read_text(encoding="utf-8"))
        commit, native = host["commit"], host["native"]
    except (OSError, ValueError, KeyError, TypeError):
        return [*codes, "host_not_installed"]
    if commit != start.head:
        codes.append("host_other_commit")
    declared = {b.get("admission_hash") for b in raw.get("generation", {}).get("backends", [])}
    if native is None:
        return [*codes, "ledger_other"] if declared else codes
    if declared - {native["ledger_hash"]}:
        codes.append("ledger_other")
    for name, path in NATIVE_FILES.items():
        file = start.repo / path
        if not file.is_file() or layout.sha256_file(file) != native["sha256"].get(name):
            return [*codes, "native_changed"]
    return codes


def preflight(start: Start) -> None:
    """Raise :class:`PreflightError` with every rule the start breaks."""
    codes = ["run_stopped"] if start.stopped else []
    words = [word.lstrip("-").lower().replace("_", "-") for word in start.argv if word[:2] == "--"]
    if any(w.startswith(CREDENTIAL_FLAGS) for w in words) or any(
        word.startswith(CREDENTIAL_NAMES) for word in start.argv
    ):
        codes.append("credentials_on_command_line")
    if any(value and name.startswith(CREDENTIAL_NAMES) for name, value in start.environ.items()):
        codes.append("credentials_in_environment")
    if start.generations > start.limits.max_generations:
        codes.append("limits_generations")
    try:
        raw = json.loads(start.config.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError
    except (OSError, ValueError):
        raise PreflightError([*codes, "config_unreadable"]) from None
    codes += _config_codes(start, raw) + _host_codes(start, raw)
    if codes:
        raise PreflightError(codes)
