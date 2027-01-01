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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from areneon_ml.loop.games_overlap import NO_OVERLAP, GamesOverlap
from areneon_ml.loop.native_run import NativeRequest

SERVICE_COMMAND = "ARENEON_WAVE_SERVICE_COMMAND"
WAVE_HOST_COMMAND = "ARENEON_WAVE_HOST_COMMAND"
AUDIT_COMMAND = "ARENEON_AUDIT_COMMAND"
SERVICE_MODULE = "areneon_ml.native_play.service"
MAX_WORKERS = 999
MAX_THREADS = 1024
#: The play units of one machine, as the play script limits them.
MAX_UNITS = 16
#: The service's arguments that only the run's own options give (``GamesOverlap.flags``).
OVERLAP_FLAGS = ("--in-flight", "--halves", "--calls-ahead")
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
    #: What the inference service needs for a run whose pair reads the opponent sheet
    #: (``sheet_flags``), beside what its command names.
    sheet: Mapping[str, str] = field(default_factory=dict)
    #: What it needs for a run whose pair reads damage rows (``features_flags``).
    features: Mapping[str, str] = field(default_factory=dict)


def _named(command: Sequence[str], flag: str) -> str | None:
    """What the command gives for ``flag``, or None."""
    for item, following in itertools.pairwise([*command, ""]):
        if item == flag:
            return following
        if item.startswith(f"{flag}="):
            return item.partition("=")[2]
    return None


def _dex(command: Sequence[str]) -> Path:
    dex = _named(command, "--dex")
    if dex is None:
        raise ServiceCommandError(f"{SERVICE_COMMAND} names no --dex, the format's export")
    return Path(dex)


def sheet_flags(config: Mapping[str, Any], command: Sequence[str], sheet: Path) -> dict[str, str]:
    """The arguments the run's config adds to its service command: ``--sheet-config`` (``sheet``,
    the file the play side writes) for an encoder that reads ``opponent_sheet``, and the open
    format's export, which lies beside the closed one's, for a run with ``sheet_regimes``. One
    the command names itself is left as it is: the service checks it against the run."""
    found: dict[str, str] = {}
    options = config["model"]["encoder"].get("options") or {}
    if "opponent_sheet" in options and _named(command, "--sheet-config") is None:
        found["--sheet-config"] = str(sheet)
    regimes = config.get("sheet_regimes")
    if regimes is not None and _named(command, "--open-dex") is None:
        opened = _dex(command).with_name(f"{regimes['open_format']}.json")
        if not opened.is_file():
            raise ServiceCommandError(
                f"the run plays open-sheet games too, and {opened.name} is not beside the --dex of "
                f"{SERVICE_COMMAND}: export that format as well, or name it with --open-dex"
            )
        found["--open-dex"] = str(opened)
    return found


@dataclass(frozen=True)
class FeaturesFile:
    """What the play side writes the damage rows' configuration from."""

    #: The directory `make ninjask` writes the format exports under.
    exports: Path
    flags: Mapping[str, str]


def features_file(
    config: Mapping[str, Any], command: Sequence[str], out: Path
) -> FeaturesFile | None:
    """The configuration of the damage rows (``out``, the file the play side writes) for an encoder
    that reads ``candidate_features``. None: the run has none, or its command names its own, which
    the play holds to the run."""
    options = config["model"]["encoder"].get("options") or {}
    if "candidate_features" not in options or _named(command, "--features-config") is not None:
        return None
    exports = _dex(command).parent
    if exports.name != "format":
        raise ServiceCommandError(
            f"the --dex of {SERVICE_COMMAND} is not in a directory named format, as `make ninjask` "
            "writes it: name the damage rows' configuration with --features-config"
        )
    return FeaturesFile(exports.parent, {"--features-config": str(out)})


def _refuse_overlap(command: Sequence[str]) -> None:
    for flag in OVERLAP_FLAGS:
        if any(item == flag or item.startswith(f"{flag}=") for item in command):
            raise ServiceCommandError(
                f"{SERVICE_COMMAND} gives {flag}: leave it to --all-games-at-once, "
                "--halves-go-on and --calls-ahead of the run, which the memory guard reads too"
            )


def service_command(
    env: Mapping[str, str],
    slots: int | None = None,
    rows: int | None = None,
    overlap: GamesOverlap = NO_OVERLAP,
) -> list[str]:
    """The run's inference service command, checked before anything starts. ``slots``: the
    profile's game slots of each worker, added unless the command already names them. ``rows``:
    the profile's rows of an inference graph, which the command must not name. ``overlap``: what
    the run's options add, which the command must not name either."""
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
    _refuse_overlap(command)
    if overlap.flags:
        added = [part for flag in overlap.flags.items() for part in flag]
        return [*service_command(env, slots, rows), *added]
    if rows is not None:
        if any(item == "--rows" or item.startswith("--rows=") for item in command):
            raise ServiceCommandError(
                f"{SERVICE_COMMAND} gives --rows and the native profile {rows}: leave it out of "
                "the command"
            )
        return [*service_command(env, slots), "--rows", str(rows)]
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


def profiled_flags(
    command: Sequence[str], rows: int | None = None, overlap: GamesOverlap = NO_OVERLAP
) -> dict[str, str]:
    """The flags of a service command that is started with a native profile, or a
    ``ServiceCommandError``. Everything that is not a file can change the speed without a word, so
    only the known flags are let through, whole and once, after ``[env PYTHONPATH=...]
    INTERPRETER -m`` and the module (``fixtures/native-loop/profiled-command-cases.json``).
    ``rows``: the profile's, for a command that has them from it; ``--rows`` is refused else, and
    so are the flags of ``overlap``, the run's own options."""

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
    theirs = {**({} if rows is None else {"--rows": str(rows)}), **overlap.flags}
    found: dict[str, str] = {}
    rest = list(command[at + 1 :])
    while rest:
        name, joined, value = rest.pop(0).partition("=")
        if name not in PROFILED_FLAGS | theirs.keys() or name in found or (not joined and not rest):
            raise refuse(name)
        found[name] = value if joined else rest.pop(0)
        if name in theirs and found[name] != theirs[name]:
            raise refuse(name)
    return found


def native_flags(native: NativeRequest | None) -> tuple[str, ...]:
    """The wave flags of a run's play command: the same for every generation of the run."""
    if native is None or not native.wave:
        return ()
    values = (
        ("--native-threads", native.threads),
        ("--native-workers", native.workers),
        ("--native-routed", native.routed),
        ("--native-units", native.units if native.units > 1 else None),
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
        # The one place that builds the run's service command.
        added = [part for flag in {**files.sheet, **files.features}.items() for part in flag]
        command = service_command(env, native.slots, native.rows, native.overlap)
        found[SERVICE_COMMAND] = _json([*command, *added])
    return found


def _json(command: list[str]) -> str:
    return json.dumps(command, separators=(",", ":"), ensure_ascii=False)
