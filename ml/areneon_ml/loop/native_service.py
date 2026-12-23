"""What a native run's play processes are started with: their flags and their environment.

A run with ``--native-workers`` plays its native games on one inference service and N Rust game
workers that live for the whole run, the way the throughput window measures them. The window's
launcher is TypeScript and this is its twin for the training loop: the same flags and the same
environment, held equal by ``fixtures/native-loop/session-command.json``, so that what is measured
is what trains. Everything here is operational: no hashed record carries any of it.

``ARENEON_WAVE_SERVICE_COMMAND`` (a JSON list: the program, then its fixed arguments) names the
service, as it does for the window. The play adds the run's own arguments (its id, the workers,
the run directory and each generation's checkpoints), so the command holds none of them.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from areneon_ml.loop.native_run import NativeRequest

SERVICE_COMMAND = "ARENEON_WAVE_SERVICE_COMMAND"
WAVE_HOST_COMMAND = "ARENEON_WAVE_HOST_COMMAND"
AUDIT_COMMAND = "ARENEON_AUDIT_COMMAND"
SERVICE_MODULE = "areneon_ml.native_play.service"
MAX_WORKERS = 999
MAX_THREADS = 1024
#: What a generation decides, so a service command that fixes it is refused.
_PER_GENERATION = ("--preview", "--battle", "--seeded-config")


class ServiceCommandError(ValueError):
    """The inference service of the run cannot be started from what the environment says."""


@dataclass(frozen=True)
class PlayFiles:
    """The files and the interpreter a run's play processes read (they never change in a run)."""

    config: Path
    engine_data: Path
    worker_python: str


def service_command(env: Mapping[str, str], slots: int | None = None) -> list[str]:
    """The run's inference service command, checked before anything starts. ``slots``: the
    profile's game slots of each worker, added unless the command already names them."""
    text = env.get(SERVICE_COMMAND, "")
    if text == "":
        raise ServiceCommandError(
            f"--native-workers needs {SERVICE_COMMAND}: a JSON list, the inference service's "
            "program and its fixed arguments"
        )
    try:
        command = json.loads(text)
    except ValueError:
        command = None
    if not isinstance(command, list) or not all(isinstance(item, str) for item in command):
        raise ServiceCommandError(f"{SERVICE_COMMAND} is not a JSON list of strings")
    if SERVICE_MODULE not in command:
        raise ServiceCommandError(f"{SERVICE_COMMAND} does not run {SERVICE_MODULE}")
    for flag in _PER_GENERATION:
        if any(item == flag or item.startswith(f"{flag}=") for item in command):
            raise ServiceCommandError(
                f"{SERVICE_COMMAND} gives {flag}: every generation is played with its own "
                "checkpoints, which the play adds"
            )
    if slots is None:
        return command
    named = [b for a, b in itertools.pairwise([*command, ""]) if a == "--slots"]
    named += [item.partition("=")[2] for item in command if item.startswith("--slots=")]
    if named not in ([], [str(slots)]):
        raise ServiceCommandError(
            f"{SERVICE_COMMAND} gives --slots {', '.join(named)} and the native profile {slots}: "
            "leave it out of the command"
        )
    return command if named else [*command, "--slots", str(slots)]


#: What a command may give beside a profile: files, and the slots the profile itself names.
PROFILED_FLAGS = frozenset(
    {
        "--worker-bin",
        "--dex",
        "--open-dex",
        "--root",
        "--engine-data",
        "--damage-aware-config",
        "--sheet-config",
        "--features-config",
        "--rinv-cache",
        "--slots",
    }
)


def profiled_flags(command: Sequence[str]) -> dict[str, str]:
    """The flags of a service command that is started with a native profile, or a
    ``ServiceCommandError``. Everything that is not a file can change the speed without a word, so
    only the known flags are let through, whole and once, after ``[env PYTHONPATH=...]
    INTERPRETER -m`` and the module (``fixtures/native-loop/profiled-command-cases.json``)."""

    def refuse(what: str) -> ServiceCommandError:
        return ServiceCommandError(
            f"{SERVICE_COMMAND} gives {what}: with a native profile the command holds only the "
            "interpreter, its PYTHONPATH, the service's files and the profile's slots"
        )

    if SERVICE_MODULE not in command:
        raise ServiceCommandError(f"{SERVICE_COMMAND} does not run {SERVICE_MODULE}")
    at = command.index(SERVICE_MODULE)
    before = list(command[:at])
    if before[:1] == ["env"]:
        before = before[1:]
        while before and "=" in before[0]:
            if not before[0].startswith("PYTHONPATH="):
                raise refuse(before[0].partition("=")[0])
            before = before[1:]
    if len(before) != 2 or before[1] != "-m":  # noqa: PLR2004 (the interpreter and -m)
        raise refuse(" ".join(before))
    found: dict[str, str] = {}
    rest = list(command[at + 1 :])
    while rest:
        name, joined, value = rest.pop(0).partition("=")
        if name not in PROFILED_FLAGS or name in found or (not joined and not rest):
            raise refuse(name)
        found[name] = value if joined else rest.pop(0)
    return found


def native_flags(native: NativeRequest | None) -> tuple[str, ...]:
    """The wave flags of a run's play command: the same for every generation of the run."""
    if native is None or not native.wave:
        return ()
    values = (
        ("--native-threads", native.threads),
        ("--native-workers", native.workers),
        ("--native-routed", native.routed),
    )
    given = [part for name, value in values if value is not None for part in (name, str(value))]
    return ("--native-wave", *given)


def native_environment(
    native: NativeRequest | None, files: PlayFiles, env: Mapping[str, str]
) -> dict[str, str] | None:
    """The environment of a native wave run's play processes; None: the driver's own, unchanged."""
    if native is None or not native.wave:
        return None
    found = dict(env)
    if found.get(AUDIT_COMMAND, "") == "":
        found[AUDIT_COMMAND] = _json(
            [
                files.worker_python,
                *("-m", "areneon_ml.loop.digest_service"),
                *("--config", str(files.config)),
                *("--engine-data", str(files.engine_data)),
            ]
        )
    if native.threads is not None:
        found["RAYON_NUM_THREADS"] = found["ARENEON_NATIVE_THREADS"] = str(native.threads)
    if native.workers is not None:
        # The one place that builds the run's service command: an argument that depends on the
        # run's config (the sheet belief's --sheet-config) is added to the list here.
        found[SERVICE_COMMAND] = _json(service_command(env, native.slots))
    return found


def _json(command: list[str]) -> str:
    return json.dumps(command, separators=(",", ":"), ensure_ascii=False)
