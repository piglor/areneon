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
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs, sha256_hex

from areneon_ml.loop import layout

PROFILE_FORMAT = "native-play-profile/1"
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
_FIELDS = {"format", "name", "status", "basis", "machine", "audit", *_COUNTS}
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
    native_workers: int
    native_threads: int
    service_slots: int
    policy_workers: int
    logical_cpus: int
    gpu_name: str
    gpu_memory_mib: int


def _count(value: object, most: int) -> bool:
    return type(value) is int and 1 <= value <= most


def parse_profile(raw: object) -> NativeProfile:
    """The profile, or a ``ProfileError`` that names the field at fault."""

    def rule(held: bool, name: str, text: str) -> None:
        if not held:
            raise ProfileError(f"a native play profile's {name} {text}")

    if not isinstance(raw, dict) or set(raw) != _FIELDS:
        raise ProfileError(f"a native play profile's fields are exactly {sorted(_FIELDS)}")
    rule(raw["format"] == PROFILE_FORMAT, "format", f"is {PROFILE_FORMAT}")
    named = isinstance(raw["name"], str) and _NAME.fullmatch(raw["name"]) is not None
    rule(named, "name", "is lowercase letters, digits, dots and dashes")
    rule(raw["status"] in STATUSES, "status", f"is one of {list(STATUSES)}")
    said = isinstance(raw["basis"], str) and raw["basis"].strip() != ""
    rule(said, "basis", "says where its settings come from")
    for name, most in _COUNTS.items():
        rule(_count(raw[name], most), name, f"is a whole number from 1 to {most}")
    rule(raw["audit"] == AUDIT, "audit", f"is {AUDIT}: a profile cannot weaken the audit")
    machine: dict[str, Any] = raw["machine"] if isinstance(raw["machine"], dict) else {}
    rule(
        set(machine) == _MACHINE
        and _count(machine["logical_cpus"], 4096)
        and _count(machine["gpu_memory_mib"], 1 << 24)
        and isinstance(machine["gpu_name"], str)
        and machine["gpu_name"].strip() != "",
        "machine",
        "names its logical_cpus, gpu_name and gpu_memory_mib",
    )
    return NativeProfile(
        raw["name"],
        sha256_hex(jcs(raw)),
        raw["status"],
        **{name: raw[name] for name in _COUNTS},
        **{name: machine[name] for name in _MACHINE},
    )


def read_profile(path: Path) -> NativeProfile:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ProfileError("the native play profile cannot be read") from error
    return parse_profile(raw)


@dataclass(frozen=True)
class Machine:
    logical_cpus: int
    #: The learner's GPU; None where none is visible.
    gpu_name: str | None
    gpu_memory_mib: int | None


def machine_differences(profile: NativeProfile, machine: Machine) -> list[str]:
    """How the machine differs from the one the profile was made for: a warning, never a refusal
    (an equal machine may be rented under another name)."""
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


def _uses(directory: Path) -> list[dict[str, Any]]:
    path = directory / USE_RECORD
    if not path.exists():
        return []
    try:
        found = layout.read_json(path)
        uses = found["profiles"]
        starts = [use["from_generation"] for use in uses]
        valid = (
            set(found) == {"format", "profiles"}
            and found["format"] == USE_FORMAT
            and uses != []
            and all(set(use) == {"from_generation", "name", "sha256"} for use in uses)
            and all(type(start) is int and start >= 1 for start in starts)
            and starts == sorted(set(starts))
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ProfileError(f"native/{USE_RECORD} cannot be read") from error
    if not valid:
        raise ProfileError(f"native/{USE_RECORD} is not a {USE_FORMAT} record")
    return uses  # type: ignore[no-any-return]


def bind_profile(
    directory: Path, profile: NativeProfile | None, last_committed: int, *, switch: bool
) -> None:
    """Hold a run on the inference service to its profile (``directory``: its ``native/``).

    ``None`` is a run whose settings were typed by hand. A profile under which nothing was
    committed binds nothing. Needs the run lock.
    """
    uses = _uses(directory)
    if profile is None and not uses:
        return
    asked = {
        "name": None if profile is None else profile.name,
        "sha256": None if profile is None else profile.sha256,
    }

    def same(use: dict[str, Any]) -> bool:
        return all(use[key] == value for key, value in asked.items())

    if uses and same(uses[-1]):
        return
    kept = [use for use in uses if use["from_generation"] <= last_committed]
    if not kept and last_committed > 0:
        kept = [{"from_generation": 1, "name": None, "sha256": None}]
    if kept and not same(kept[-1]) and not switch:
        raise ProfileError(
            f"the run's generations were played with the native profile {kept[-1]['name']!r} and "
            f"this start asks for {asked['name']!r} (or for other contents under that name): give "
            "the run's own, or --switch-native-profile to change it from generation "
            f"{last_committed + 1}"
        )
    if not kept or not same(kept[-1]):
        kept.append({"from_generation": last_committed + 1, **asked})
    directory.mkdir(exist_ok=True)
    record = {"format": USE_FORMAT, "profiles": kept}
    layout.write_atomic(directory / USE_RECORD, jcs(record) + b"\n")
