"""The settings a run's learner trains with, in one named file per kind of machine.

``config/learner/<name>.json`` holds what the options ``--learner-micro-batch``,
``--learner-resident-mb``, ``--learner-shared-parts`` and ``--early-load-workers`` set, and the
machine it was made for (``--learner-profile``), so that nobody types them by hand. How the games
are played is in another file (``native_profile``). A file a run has used is never edited: other
settings are a new file.

The settings are operational: they are in no run config and move no format or identity. The size of
the parts and the shared parts round the weights differently, though, so a run's checkpoints are
others with them. The metrics record both, and a run that goes on refuses to change the shared parts
by itself (``--switch-learner-path``).
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from areneon_ml.loop.native_profile import machine_differences, read_machine

PROFILE_FORMAT = "learner-profile/1"
#: ``measured``: with everything beside it that a run has on the machine.
STATUSES = ("provisional", "measured")
_MACHINE = {"logical_cpus": int, "gpu_name": str, "gpu_memory_mib": int}
_SETTINGS = {
    "micro_batch": int,
    "resident_mb": int,
    "shared_parts": bool,
    "early_load_workers": int,
}
_WORDS = {
    int: "a whole number from 1",
    str: "a text that says something",
    bool: "true or false",
    dict: "an object",
}
_FIELDS = {"format": str, "name": str, "status": str, "basis": str, "machine": dict, **_SETTINGS}


class LearnerProfileError(ValueError):
    """A learner settings file that cannot be used; the message names the rule."""


@dataclass(frozen=True)
class LearnerProfile:
    name: str
    status: str
    micro_batch: int
    resident_mb: int
    shared_parts: bool
    early_load_workers: int
    logical_cpus: int
    gpu_name: str
    gpu_memory_mib: int


def _held(raw: object, fields: dict[str, type], what: str) -> dict[str, Any]:
    if not isinstance(raw, dict) or set(raw) != set(fields):
        raise LearnerProfileError(f"{what} fields are exactly {sorted(fields)}")
    for name, kind in fields.items():
        value = raw[name]
        # A number counts something here: at least one, and never a truth value.
        if type(value) is not kind or value in ("", {}) or (type(value) is int and value < 1):
            raise LearnerProfileError(f"{what} {name} is {_WORDS[kind]}")
    return raw


def parse_profile(raw: object) -> LearnerProfile:
    """The settings, or a ``LearnerProfileError`` that names the field at fault."""
    found = _held(raw, _FIELDS, "a learner profile's")
    if found["format"] != PROFILE_FORMAT:
        raise LearnerProfileError(f"a learner profile's format is {PROFILE_FORMAT}")
    if found["status"] not in STATUSES:
        raise LearnerProfileError(f"a learner profile's status is one of {list(STATUSES)}")
    machine = _held(found["machine"], _MACHINE, "a learner profile's machine's")
    settings = {name: found[name] for name in _SETTINGS}
    return LearnerProfile(found["name"], found["status"], **settings, **machine)


def read_profile(path: Path) -> LearnerProfile:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise LearnerProfileError("the learner profile cannot be read") from error
    return parse_profile(raw)


def warn_of_another_machine(profile: LearnerProfile) -> None:
    """Said, never refused: an equal machine may be rented under another name."""
    differs = machine_differences(profile, read_machine())
    if differs:
        sys.stderr.write(
            f"areneon loop: WARNING: the learner profile {profile.name} was made for another "
            f"machine: this one has {'; '.join(differs)}. The learner may be slower here or run "
            "out of GPU memory.\n"
        )
