"""The settings every start of a declared run has (standard library only).

How fast a run plays and trains is set by options of its start, not by its run config. Some of them round the weights
differently (`--learner-profile` with shared parts, `--learner-micro-batch`), so runs that are compared must all have the
same ones, on every machine and after every stop. A declaration therefore holds them in its field `start_settings`:

* the declaration of the sheet experiment (`.tmp/sheet-experiment/declaration.json`), with the settings of its trial;
* the declaration of a production run (`config/production/*.json`), found by its `run_key`.

`scripts/start_run.py` takes them from there. An option that is typed all the same has to say the same, and an option that
is neither declared nor one of `FREE` is refused. Any other run is started with the options it is given.

The field is an object: the option, and its value as a text, or `true` for an option without one. A reviewed file of
`config/experiments/` holds the settings a trial starts with.
"""

# ruff: noqa: E501  (rule messages read better unwrapped)
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts import run_budget

FIELD = "start_settings"
FORMAT = "start-settings/1"
#: The settings for an L4 with 12 CPUs.
L4 = "config/experiments/start-settings-l4-v3.json"
#: Those for one RTX PRO 6000 with 48 processors.
G4 = "config/experiments/start-settings-g4-v1.json"
PLAY = "--native-play"
#: Games with open and with closed team sheets are played at the same time. `scripts/start_run.py` reads it itself: it is a
#: variable of the run's environment, not one of its options.
REGIMES_TOGETHER = "--regimes-together"
#: The rebuild of the opponent sheet blocks plays only the trapping scenarios that the engine's own data do not rule out. A
#: variable too.
NEEDED_SCENARIOS = "--needed-trap-scenarios"
#: What can be a start setting: the options with a value, then those without. In this order they are given to the run.
VALUED = (
    PLAY,
    "--learner-profile",
    "--learner-micro-batch",
    "--learner-resident-mb",
    "--early-load-workers",
    "--load-processes",
    "--check-processes",
    "--rows-check-threads",
    "--calls-ahead",
)
SWITCHES = (
    "--learner-shared-parts",
    "--parallel-checks",
    "--load-beside-checks",
    "--train-beside-checks",
    "--train-before-stream",
    "--hand-over-early",
    "--hash-beside-training",
    "--early-start-check",
    "--rescore-every-graph",
    "--writer-threads",
    "--keep-writer-threads",
    "--early-checks",
    "--learner-ready-actions",
    "--all-games-at-once",
    "--halves-go-on",
    REGIMES_TOGETHER,
    NEEDED_SCENARIOS,
)
#: What a start of a declared run may add, for it changes neither the speed nor the weights; True: it has a value.
FREE = {"--generations": True, "--prune-keep": True, "--check-only": False, "--profile": False}
PRODUCTION = "config/production"


class Wrong(Exception):
    """Settings that are not what the rule asks for; the message states the rule."""


def check(value: object, source: str) -> dict[str, Any]:
    """The start settings in this value, or a refusal that names where it is from."""
    if not isinstance(value, dict):
        raise Wrong(f"{source} names no start settings ({FIELD})")
    for name, setting in value.items():
        if name in SWITCHES:
            if setting is not True:
                raise Wrong(f"{source}: {name} is true, or left out")
        elif name not in VALUED:
            raise Wrong(f"{source}: {name} is no start setting")
        elif not isinstance(setting, str) or not setting:
            raise Wrong(f"{source}: {name} is a text")
    if PLAY not in value:
        raise Wrong(f"{source}: the start settings name the native engine's ({PLAY})")
    return dict(value)


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Wrong(f"{path.name} cannot be read") from None
    if not isinstance(value, dict):
        raise Wrong(f"{path.name} is not a JSON object")
    return value


def on_record(root: Path, file: str | Path) -> dict[str, Any]:
    """The settings of a reviewed file."""
    found = _read(root / file)
    if found.get("format") != FORMAT:
        raise Wrong(f"{file} is not of the format {FORMAT}")
    return check(found.get(FIELD), str(file))


def words(settings: Mapping[str, Any]) -> list[str]:
    """The settings as options of `scripts/start_run.py`."""
    valued = [word for name in VALUED if name in settings for word in (name, settings[name])]
    return valued + [name for name in SWITCHES if name in settings]


def of_run(root: Path, run_key: str, *, experiment: bool = False) -> dict[str, Any] | None:
    """The start settings declared for this run; None when it is not a declared one."""
    if experiment:
        path = root / run_budget.DECLARATION
        # Without its declaration the run is refused for that, with another message.
        return check(_read(path).get(FIELD), run_budget.DECLARATION) if path.is_file() else None
    for path in sorted((root / PRODUCTION).glob("*.json")):
        declared = _read(path)
        if declared.get("run_key") == run_key:
            return check(declared.get(FIELD), f"{PRODUCTION}/{path.name}")
    return None


def fill(
    settings: Mapping[str, Any], play: str | None, rest: Sequence[str]
) -> tuple[str, list[str]]:
    """The native engine's settings and the other options of a declared run's start, whether they were typed or not."""
    if play is not None:
        _same(settings, PLAY, play)
    free: list[str] = []
    given = iter(rest)
    for word in given:
        name, joined, value = word.partition("=")
        valued = FREE.get(name, name in VALUED)
        if name not in FREE and name not in settings:
            raise Wrong(
                f"{name} is not among the start settings the run is declared with ({FIELD})"
            )
        if not valued:
            if joined:
                raise Wrong(f"{name} takes no value")
        elif not joined and (value := next(given, "")) == "":
            raise Wrong(f"{name} needs a value")
        if name in FREE:
            free += [name, value] if valued else [name]
        elif valued:
            _same(settings, name, value)
    named = {name: value for name, value in settings.items() if name != PLAY}
    return settings[PLAY], [*words(named), *free]


def _same(settings: Mapping[str, Any], name: str, value: str) -> None:
    if value != settings[name]:
        raise Wrong(
            f"the run is declared with other start settings: {name} is {settings[name]} there ({FIELD})"
        )
