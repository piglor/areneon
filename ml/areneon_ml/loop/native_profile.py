"""The settings a native run plays with, in one named file per kind of machine.

``config/native-play/<name>.json`` holds the workers, threads, slots and policy workers of a
native run on the inference service, the audit rule it runs under and the machine it was made for.
The training loop (``--native-profile``) and the throughput launcher read the same file, so what is
measured is what trains and nobody types a setting by hand. A file a run has used is never edited:
other settings are a new file. ``packages/team-dataset/src/native-profile.ts`` is the launcher's
reader; both are held to ``fixtures/native-loop/native-profile-cases.json``.

A run keeps the profile it was started with: ``<run>/native/profile.json`` names it, outside every
hash, and a resume with another one (or with none) is refused unless ``--switch-native-profile``
asks for it. The profile changes no game, only how fast they are played.
"""

from __future__ import annotations

import json
import os
import pwd
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from areneon_contracts.contracts import jcs, sha256_hex

from areneon_ml.loop import layout
from areneon_ml.loop.games_overlap import NO_OVERLAP, GamesOverlap
from areneon_ml.loop.native_service import OVERLAP_FLAGS, profiled_flags

#: ``/2`` adds ``writers``: how many finished games are written at once, each with a thread that
#: rebuilds its opponent sheet blocks. A file of ``/1`` leaves it to the play script (2).
#: ``/3`` adds ``service_rows``: the rows of every inference graph. An older file leaves them to the
#: service (512, and 128 for the widest graph).
#: ``/4`` has the fields of ``/3``. The sizes of ``MACHINE_SIZES`` may be ``auto`` in it: worked out
#: from the machine a run starts on (``machine_sizes``). Its ``machine`` may be ``any``.
PROFILE_FORMATS = (
    "native-play-profile/1",
    "native-play-profile/2",
    "native-play-profile/3",
    "native-play-profile/4",
)
_ROWS_TOO = {"writers", "service_rows"}
_ADDED: tuple[set[str], ...] = (set(), {"writers"}, _ROWS_TOO, _ROWS_TOO)
AUTO: Literal["auto"] = "auto"
MACHINE_SIZES = ("native_workers", "native_threads", "writers")
ANY = "any"
#: The one audit rule there is (``loop.audit_schedule``): a profile states it and cannot weaken it.
AUDIT = "full:5,sampled:13"
STATUSES = ("provisional", "measured")
_NAME = re.compile(r"[a-z0-9][a-z0-9.-]{0,63}")
_COUNTS = {
    "native_workers": 999,
    "native_threads": 1024,
    "service_slots": 1024,
    "policy_workers": 6,
}
_FIELDS = {"format", "name", "status", "basis", "machine", "seat_shadow", "audit", *_COUNTS}
#: Variables of the environment that change how fast a run plays: recorded, not refused.
SPEED_VARIABLES = (
    "ARENEON_NATIVE_REGIMES",
    "ARENEON_RINV_CACHE",
    "ARENEON_TRAP_SCENARIOS",
    "CUBLAS_WORKSPACE_CONFIG",
    "CUDA_VISIBLE_DEVICES",
    "MALLOC_ARENA_MAX",
    "MKL_NUM_THREADS",
    "NODE_OPTIONS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "PYTORCH_ALLOC_CONF",
    "PYTORCH_CUDA_ALLOC_CONF",
    "RAYON_NUM_THREADS",
    "UV_THREADPOOL_SIZE",
)
_MACHINE = {"logical_cpus", "gpu_name", "gpu_memory_mib"}
#: How far a GPU's memory may be from the profile's (drivers report less than a card's name says).
_MEMORY_PERCENT = 10

USE_RECORD = "profile.json"
USE_FORMAT = "native-profile-use/1"


class ProfileError(ValueError):
    """A native play profile that cannot be used; the message names the rule."""


@dataclass(frozen=True)
class NativeProfile:
    name: str
    sha256: str
    status: str
    native_workers: int | Literal["auto"]
    native_threads: int | Literal["auto"]
    service_slots: int
    policy_workers: int
    #: The machine it was made for; all three are None for any machine.
    logical_cpus: int | None
    gpu_name: str | None
    gpu_memory_mib: int | None
    #: How often the damage-aware seat replays its own decisions, and with which seed.
    shadow_rate_ppm: int
    shadow_seed: int
    #: The writers of finished games, or None: the file is older than the setting.
    writers: int | Literal["auto"] | None = None
    #: The rows of every inference graph, or None: the service's own.
    service_rows: int | None = None


#: At most as many as the play script takes.
_WRITERS = 64
#: Two rows are the fewest that hold two workers, and no graph is larger than the service's own.
_ROWS = (2, 512)


def _count(value: object, most: int) -> bool:
    return type(value) is int and 1 <= value <= most


def _whole(value: Any) -> Any:
    """``3.0`` is the number 3 in JSON, and in the launcher's language."""
    if isinstance(value, dict):
        return {name: _whole(item) for name, item in value.items()}
    return int(value) if isinstance(value, float) and value.is_integer() else value


def parse_profile(raw: object) -> NativeProfile:
    """The profile, or a ``ProfileError`` that names the field at fault."""
    raw = _whole(raw)

    def rule(held: bool, name: str, text: str) -> None:
        if not held:
            raise ProfileError(f"a native play profile's {name} {text}")

    named_format = raw.get("format") if isinstance(raw, dict) else None
    known = named_format in PROFILE_FORMATS
    fields = _FIELDS | (_ADDED[PROFILE_FORMATS.index(named_format)] if known else set())
    if not isinstance(raw, dict) or set(raw) != fields:
        raise ProfileError(f"a native play profile's fields are exactly {sorted(fields)}")
    rule(known, "format", f"is one of {', '.join(PROFILE_FORMATS)}")
    named = isinstance(raw["name"], str) and _NAME.fullmatch(raw["name"]) is not None
    rule(named, "name", "is lowercase letters, digits, dots and dashes")
    rule(raw["status"] in STATUSES, "status", f"is one of {list(STATUSES)}")
    said = isinstance(raw["basis"], str) and raw["basis"].strip() != ""
    rule(said, "basis", "says where its settings come from")
    general = named_format == PROFILE_FORMATS[3]
    for name, most in {**_COUNTS, "writers": _WRITERS}.items():
        auto = general and name in MACHINE_SIZES
        held = name not in raw or _count(raw[name], most) or (auto and raw[name] == AUTO)
        rule(held, name, f"is a whole number from 1 to {most}{f' or {AUTO}' if auto else ''}")
    if "service_rows" in raw:
        rows, (least, most) = raw["service_rows"], _ROWS
        held = _count(rows, most) and rows >= least
        rule(held, "service_rows", f"is a whole number from {least} to {most}")
    rule(raw["audit"] == AUDIT, "audit", f"is {AUDIT}: a profile cannot weaken the audit")
    machine: dict[str, Any] = raw["machine"] if isinstance(raw["machine"], dict) else {}
    anywhere = general and raw["machine"] == ANY
    rule(
        anywhere
        or (
            set(machine) == _MACHINE
            and _count(machine["logical_cpus"], 4096)
            and _count(machine["gpu_memory_mib"], 1 << 24)
            and isinstance(machine["gpu_name"], str)
            and machine["gpu_name"].strip() != ""
        ),
        "machine",
        f"names its logical_cpus, gpu_name and gpu_memory_mib{f' or is {ANY}' if general else ''}",
    )
    shadow: dict[str, Any] = raw["seat_shadow"] if isinstance(raw["seat_shadow"], dict) else {}
    rule(
        set(shadow) == {"rate_ppm", "seed"}
        and _count(shadow["rate_ppm"], 1_000_000)
        and _count(shadow["seed"], 1 << 31),
        "seat_shadow",
        "names its rate_ppm and seed",
    )
    counts: dict[str, Any] = {name: raw[name] for name in _COUNTS}
    made_for: dict[str, Any] = {name: machine.get(name) for name in _MACHINE}
    return NativeProfile(
        raw["name"],
        sha256_hex(jcs(raw)),
        raw["status"],
        **counts,
        **made_for,
        shadow_rate_ppm=shadow["rate_ppm"],
        shadow_seed=shadow["seed"],
        writers=raw.get("writers"),
        service_rows=raw.get("service_rows"),
    )


def read_profile(path: Path) -> NativeProfile:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ProfileError("the native play profile cannot be read") from error
    return parse_profile(raw)


def check_seat_shadow(profile: NativeProfile, seat_config: Path) -> None:
    """Hold the damage-aware seat's configuration to the profile's shadow: it costs time."""
    try:
        seat = json.loads(seat_config.read_text(encoding="utf-8"))
        held = (seat["shadow_rate_ppm"], seat["shadow_seed"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ProfileError(
            "the --damage-aware-config file cannot be read or sets no shadow_rate_ppm and seed"
        ) from error
    # The seat reads the seed as hexadecimal text.
    if held != (profile.shadow_rate_ppm, f"{profile.shadow_seed:x}"):
        raise ProfileError(
            f"the --damage-aware-config file shadows with {held[0]} ppm and seed {held[1]!r}, "
            f"not the native profile's {profile.shadow_rate_ppm} and '{profile.shadow_seed:x}'"
        )


@dataclass(frozen=True)
class Machine:
    logical_cpus: int
    #: The first GPU ``nvidia-smi`` lists; None where there is none.
    gpu_name: str | None
    gpu_memory_mib: int | None


_SMI = ("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits")


def read_machine(query: Sequence[str] = _SMI) -> Machine:
    """What the run is on. The GPU is asked from outside: this process must not start CUDA before
    the learner has set it up. The throughput launcher asks the same way."""
    cpus = len(os.sched_getaffinity(0))
    try:
        said = subprocess.run(query, capture_output=True, text=True, timeout=30, check=True).stdout
        name, memory = said.splitlines()[0].rsplit(",", 1)
        return Machine(cpus, name.strip(), int(memory))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return Machine(cpus, None, None)


#: A home directory of anybody, with whatever stands before it (a drive, a mount).
_HOME = re.compile(
    r"(?:/[^/:\s\"'=,]+)*(?:(?<![A-Za-z0-9])[A-Za-z]:)?[/\\](?:home|Users)[/\\]"
    r"(?:[^/\\:\"'=,\s]+(?: [^/\\:\"'=,\s-][^/\\:\"'=,\s]*(?=[/\\]))*)"
)


def machine_user() -> tuple[str, str]:
    """This user's home directory and name, each empty where the machine has none."""
    try:
        name = pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        name = ""
    return os.path.expanduser("~"), name


#: An absolute path, or one below the ``~`` that took a home directory's place.
_ABSOLUTE = re.compile(r"(?<![A-Za-z0-9_.~/\\-])(?:[A-Za-z]:|~)?[/\\][^\s:\"'=,]*")
#: The system's own directories: what stands in them is named by the system, not after a user.
_SYSTEM = re.compile(r"(?:[A-Za-z]:)?/(?:usr|bin|sbin|lib|lib64|opt|etc)(?:/|$)")


def kept_text(text: str, root: Path, user: tuple[str, str] | None = None) -> str:
    """Text for the record, without a user's name: a path in the repository is relative to it, one
    in a home directory begins with ``~``, and a directory or file named as ``user`` (a home
    directory and a name, by default this machine's) is ``<user>`` in any other absolute path
    outside the system's directories (``kept-text-cases.json``)."""
    home, name = machine_user() if user is None else user
    here = rf"(?<![\w.~/-]){re.escape(str(root))}"
    text = re.sub(rf"{here}/(?=[^\s:/])", "", text)
    text = re.sub(rf"{here}/?(?=$|[\s:])", ".", text)
    home = home.rstrip("/")
    if home not in ("", "~") and _SYSTEM.fullmatch(home) is None:
        own = rf"(?<![A-Za-z0-9_.~/-]){re.escape(home)}(?=$|[/\\:\s\"'=,])"
        text = re.sub(own, "~", text)
    text = _HOME.sub("~", text)
    if name in ("", "root"):  # no person's name
        return text
    segment = re.compile(rf"(?<=[/\\]){re.escape(name)}(?=$|[/\\])")

    def named(path: re.Match[str]) -> str:
        return path[0] if _SYSTEM.match(path[0]) else segment.sub("<user>", path[0])

    return _ABSOLUTE.sub(named, text)


def speed_environment(env: Mapping[str, str], root: Path) -> dict[str, str]:
    return {name: kept_text(env[name], root) for name in SPEED_VARIABLES if name in env}


#: What the service command names beside files it reads as they are: a directory, a cache that
#: grows, a number.
_NO_CONTENTS = ("--root", "--rinv-cache", "--slots", "--rows", *OVERLAP_FLAGS)


@dataclass(frozen=True)
class ServiceRecord:
    """The inference service as started: its command, and what the files it names held."""

    command: tuple[str, ...]
    #: Flag (or ``interpreter``) to the SHA-256 of the file; None where there is no such file.
    files: dict[str, str | None]


def service_record(
    command: Sequence[str],
    root: Path,
    rows: int | None = None,
    overlap: GamesOverlap = NO_OVERLAP,
) -> ServiceRecord:
    """``command``: one that ``profiled_flags`` accepts for a profile with these ``rows`` and a run
    with this ``overlap``; its relative paths are from ``root``."""
    named = {"interpreter": command[command.index("-m") - 1]}
    flags = profiled_flags(command, rows, overlap).items()
    named.update({flag: path for flag, path in flags if flag not in _NO_CONTENTS})
    return ServiceRecord(
        tuple(kept_text(item, root) for item in command),
        {
            flag: layout.sha256_file(root / path) if (root / path).is_file() else None
            for flag, path in named.items()
        },
    )


@dataclass(frozen=True)
class Start:
    """What a start of the run is on, kept with the profile."""

    machine: Machine
    differs: tuple[str, ...]
    environment: dict[str, str]
    service: ServiceRecord


class MadeFor(Protocol):
    """The machine a settings file was made for."""

    @property
    def logical_cpus(self) -> int | None: ...
    @property
    def gpu_name(self) -> str | None: ...
    @property
    def gpu_memory_mib(self) -> int | None: ...


def machine_differences(profile: MadeFor, machine: Machine) -> list[str]:
    """How the machine differs from the one the profile was made for: a warning, never a refusal
    (an equal machine may be rented under another name)."""
    if profile.logical_cpus is None or profile.gpu_name is None or profile.gpu_memory_mib is None:
        return []  # made for any machine
    out = []
    if machine.logical_cpus != profile.logical_cpus:
        out.append(f"{machine.logical_cpus} logical CPUs, not {profile.logical_cpus}")
    if machine.gpu_name is None or machine.gpu_memory_mib is None:
        out.append(f"no visible GPU, not a {profile.gpu_name}")
        return out
    if profile.gpu_name.lower() not in machine.gpu_name.lower():
        out.append(f"the GPU {machine.gpu_name}, not a {profile.gpu_name}")
    apart = abs(machine.gpu_memory_mib - profile.gpu_memory_mib)
    if apart * 100 > profile.gpu_memory_mib * _MEMORY_PERCENT:
        out.append(f"{machine.gpu_memory_mib} MiB of GPU memory, not {profile.gpu_memory_mib}")
    return out


def _used(directory: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The profiles of the run and its starts, in ascending generations."""
    path = directory / USE_RECORD
    if not path.exists():
        return [], []
    fields = {
        "profiles": {"from_generation", "name", "sha256"},
        "starts": {"from_generation", "machine", "differs", "environment", "service"},
    }
    try:
        found = layout.read_json(path)
        valid = set(found) == {"format", *fields} and found["format"] == USE_FORMAT
        for name, keys in fields.items():
            starts = [entry["from_generation"] for entry in found[name]]
            valid = (
                valid
                and all(set(entry) == keys for entry in found[name])
                and all(type(start) is int and start >= 1 for start in starts)
                and starts == sorted(starts)
            )
        valid = valid and found["profiles"] != []
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ProfileError(f"native/{USE_RECORD} cannot be read") from error
    if not valid:
        raise ProfileError(f"native/{USE_RECORD} is not a {USE_FORMAT} record")
    return found["profiles"], found["starts"]


def bind_profile(
    directory: Path,
    profile: NativeProfile | None,
    last_committed: int,
    *,
    switch: bool,
    start: Start | None = None,
) -> None:
    """Hold a run on the inference service to its profile (``directory``: its ``native/``), and
    keep what each start is on.

    ``None`` is a run whose settings were typed by hand. A profile under which nothing was
    committed binds nothing. Needs the run lock.
    """
    uses, starts = _used(directory)
    if profile is None and not uses:
        return
    asked = {
        "name": None if profile is None else profile.name,
        "sha256": None if profile is None else profile.sha256,
    }

    def same(use: dict[str, Any]) -> bool:
        return all(use[key] == value for key, value in asked.items())

    before = (list(uses), list(starts))
    if not (uses and same(uses[-1])):
        uses = [use for use in uses if use["from_generation"] <= last_committed]
        if not uses and last_committed > 0:
            uses = [{"from_generation": 1, "name": None, "sha256": None}]
        if uses and not same(uses[-1]) and not switch:
            raise ProfileError(
                f"the run's generations were played with the native profile {uses[-1]['name']!r} "
                f"and this start asks for {asked['name']!r} (or for other contents under that "
                "name): give the run's own, or --switch-native-profile to change it from "
                f"generation {last_committed + 1}"
            )
        if not uses or not same(uses[-1]):
            uses.append({"from_generation": last_committed + 1, **asked})
    if start is not None:
        # As JSON holds it: a list for a tuple.
        said = json.loads(json.dumps(asdict(start)))
        if not starts or any(starts[-1][key] != value for key, value in said.items()):
            starts.append({"from_generation": last_committed + 1, **said})
    if (uses, starts) == before:
        return
    directory.mkdir(exist_ok=True)
    record = {"format": USE_FORMAT, "profiles": uses, "starts": starts}
    layout.write_atomic(directory / USE_RECORD, jcs(record) + b"\n")
