"""The declared limits of a rented run, and what must hold before it starts.

The limits are one JSON file, written before the run and never changed during it: every number the
watchdog (``areneon_ml.loop.watchdog``) stops a run on is in it, none is in code. (One rule is the
same for every run and has its own reviewed file: :mod:`areneon_ml.loop.refused_games`.) The file is
closed (an unknown or missing key is refused), holds integers only and is named by its hash.

:func:`preflight` refuses a start whose inputs are not what the owner declared. Each refusal has a
fixed code and states a rule, never a value, a path or an environment variable's content.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs, sha256_hex

from areneon_ml.loop import layout
from areneon_ml.private import engine_comparison
from areneon_ml.private.owner_session import OwnerSessionError
from areneon_ml.private.private_root import PrivateRootError, assert_private_root
from areneon_ml.private.start_permit import assert_permitted, teams_sha256
from areneon_ml.progress.eval_dataset import validation_teams

FORMAT = "run-limits/1"
PRIVATE_LINEAGE = "private-"
PLACEHOLDER = "CHANGE-ME"
#: Names of variables that hold a secret. A run reads local files only, so it needs none: the upload
#: of its results is another process with its own environment. ``AWS_REGION`` and the like are fine.
SECRET_NAME = re.compile(
    r"(^|_)(SECRETS?|TOKENS?|PASSWORD|PASSWD|CREDENTIALS?|ACCESS_KEY|API_?KEY|PRIVATE_KEY)(_|$)"
)

REFUSALS = {
    "limits_invalid": "the limits file is not a complete run-limits/1 file of whole numbers",
    "limits_other_run": "the limits file names another run than the run config",
    "limits_changed": "the limits file is not the one this run was started with",
    "limits_generations": "--generations is above the limits file's max_generations",
    "config_unreadable": "the run config cannot be read",
    "run_key_placeholder": "the run config's run_key is still the CHANGE-ME placeholder",
    "learning_rate_collapsed": "a new network of this format and size collapsed at this learning"
    " rate or a lower one (config/experiments/collapsed-learning-rates.json)",
    "population_run": "a population run is not supported",
    "private_run": "a private lineage, or a run on teams that are not generated, does not run here",
    "real_teams_other": "the limits file is of a run on the owner's teams, and the run config names"
    " none of them",
    "private_place": "a run on the owner's teams has its run directory below private-data, open to"
    " its owner only, with the run config in it",
    "owner_start": "the owner has not allowed this start (areneon_ml.private.start_permit)",
    "engines_not_compared": "the engines were not compared on this run's teams without a"
    " difference, by this commit (scripts.compare_engines)",
    "stop_without_owner": "a stop of this run was not accepted with the owner's permit; accept it"
    " with scripts.start_run --accept-stop, not by hand",
    "dataset_missing": "the run config names no readable team dataset",
    "dataset_not_synthetic": "the team dataset is not labelled synthetic",
    "credentials_on_command_line": "a credential option or variable is on the command line",
    "credentials_in_environment": "a credential is set in the run's environment; a run needs none",
    "host_not_installed": "the checkout has no record of a finished run-host setup by its version",
    "host_other_commit": "the checkout is not at the commit the run-host setup installed",
    "tree_dirty": "the checkout has changed tracked files",
    "native_changed": "an installed native file or the ledger is not the one the setup recorded",
    "ledger_other": "the run config declares another ledger than the installed one",
    "probe_ledger_missing": "the run config names a native probe whose ledger the setup did not"
    " record: only the probe ledger of the installed engine commits may be used",
    "native_play_slow": "the run config names a native engine, but the start has neither"
    " --native-profile nor --native-wave, so the run would play on the slow path; give"
    " --native-profile config/native-play/<name>.json, or to want it so --allow-slow-native"
    " and, among the run's own options, --unaudited-experiment",
    "native_profile_missing": "--native-wave without --native-profile plays with settings no speed"
    " test describes; give --native-profile config/native-play/<name>.json, or"
    " --unmeasured-native-settings to type them by hand",
    "native_unaudited": "--allow-slow-native needs --unaudited-experiment among the run's own"
    " options: the run command refuses the slow path without it",
    "memory_guard_off": "--no-memory-guard switches off the check that the run fits the memory;"
    " leave it out, or add --allow-no-memory-guard to want it so",
    "plateau_teams_missing": "the limits file names teams for the plateau match, and"
    " --plateau-teams is no readable dataset of generated teams",
    "plateau_teams_few": "the teams of --plateau-teams are too few for plateau_games: a team plays"
    " in two games at most",
    "plateau_teams_not_declared": "--plateau-teams needs plateau_teams_hash in the limits file",
    "watch_state_invalid": "the watchdog's own state of this run cannot be read",
    "watch_state_missing": "the run has generations but no state of a watchdog; if no watchdog ever"
    " watched it, say so with --never-watched",
    "watch_state_lost": "this run was watched before, and the watchdog's state is gone or older"
    " than what the results push stored; pull the run from the bucket",
    "stop_not_accepted": "the run was stopped more often than there are accepted stops; rename its"
    " stop.json to accepted-stop-<n>.json, never delete it",
    "watchdog_running": "another watchdog is watching this run",
    "run_in_progress": "another process runs this run, and it is not one a watchdog left behind",
    "run_stopped": "the watchdog stopped this run; read its stop record before starting it again",
}


class PreflightError(ValueError):
    """The run may not start; ``codes`` names every broken rule."""

    def __init__(self, codes: Sequence[str], detail: str = "") -> None:
        lines = [f"{code}: {REFUSALS[code]}" for code in codes]
        super().__init__("\n".join([*lines, detail] if detail else lines))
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
    #: In how many of them in a row a network has an alarm before the run is stopped.
    collapse_alarms_in_a_row: int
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
    #: The hash of the team dataset that match is played with; None: the run's validation teams.
    plateau_teams_hash: str | None = None
    #: The run is one on the owner's teams, which starts by their permit only.
    real_teams: bool = False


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


#: May be left out, which is 1: the first alarm stops the run.
IN_A_ROW = "collapse_alarms_in_a_row"
#: May be left out: then the plateau match is played with the run's own validation teams.
TEAMS_HASH = "plateau_teams_hash"
#: May be left out, or true: the run plays with teams of the owner.
REAL_TEAMS = "real_teams"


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
        or set(raw) - {IN_A_ROW, TEAMS_HASH, REAL_TEAMS} != keys
        or raw["format"] != FORMAT
        or not isinstance(raw["run_key"], str)
        or not all(_whole(raw[name]) for name in _NUMBERS)
        or not isinstance(raw["collapse_generations"], list)
        or not raw["collapse_generations"]
        or not all(_whole(g) for g in raw["collapse_generations"])
        or raw["plateau_games"] % 2  # every team pair is played from both seats
        or not _whole(raw.get(IN_A_ROW, 1))
        or (TEAMS_HASH in raw and not re.fullmatch(r"[0-9a-f]{64}", str(raw[TEAMS_HASH])))
        or raw.get(REAL_TEAMS, True) is not True
    ):
        raise PreflightError(["limits_invalid"])
    checked, in_a_row = raw["collapse_generations"], raw.get(IN_A_ROW, 1)
    if in_a_row > 1 and checked != list(range(checked[0], checked[0] + len(checked))):
        raise PreflightError(["limits_invalid"])  # "in a row" needs every generation between
    return RunLimits(
        run_key=raw["run_key"],
        collapse_generations=tuple(checked),
        collapse_alarms_in_a_row=in_a_row,
        hash=sha256_hex(jcs(raw)),
        plateau_teams_hash=raw.get(TEAMS_HASH),
        real_teams=REAL_TEAMS in raw,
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
    #: The owner wants a native run on the slow path (``--allow-slow-native``).
    slow_native: bool = False
    #: The owner wants a run whose memory is not checked (``--allow-no-memory-guard``).
    unguarded_memory: bool = False
    #: Where the teams of the plateau match are (``--plateau-teams``).
    plateau_teams: Path | None = None
    run_dir: Path | None = None


#: Where the run-host setup records what it installed: the commit and, for the native engine, the
#: ledger's hash and every file by its path in the checkout with its hash.
INSTALLED = ".tmp/run-host/installed.json"


#: The learning rates at which the new networks of a format collapsed.
COLLAPSED_RATES = (
    Path(__file__).resolve().parents[3] / "config/experiments/collapsed-learning-rates.json"
)


def _collapsed_rate(raw: Mapping[str, Any]) -> bool:
    """Whether the run learns at a rate at which networks of its format and size collapsed, or
    does not say at which rate it learns."""
    rates_known = json.loads(COLLAPSED_RATES.read_text(encoding="utf-8"))["rates"]
    known = next((one for one in rates_known if raw.get("format_id") in one["formats"]), None)
    if known is None or raw.get("model", {}).get("d_model", 0) < known["d_model"]:
        return False
    ppo = raw.get("ppo", {})
    rates = [ppo.get("learning_rate_micro")]
    rates.append(ppo.get("learning_rate_schedule", {}).get("final_micro", 0))
    return any(rate is None or rate >= known["learning_rate_micro"] for rate in rates)


def _config_codes(start: Start, raw: Mapping[str, Any]) -> list[str]:
    codes = []
    run_key = str(raw.get("seeds", {}).get("run_key", ""))
    if run_key.startswith(PLACEHOLDER):
        codes.append("run_key_placeholder")
    if run_key != start.limits.run_key:
        codes.append("limits_other_run")
    if _collapsed_rate(raw):
        codes.append("learning_rate_collapsed")
    if raw.get("population") is not None:
        codes.append("population_run")
    real_teams = raw.get("public_teams") is not None or raw.get("private_pool") is not None
    if start.limits.real_teams:
        if raw.get("private_pool") is None:
            codes.append("real_teams_other")
    elif real_teams or str(raw.get("lineage_id", "")).startswith(PRIVATE_LINEAGE):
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


def _probe_ledger_recorded(
    raw: Mapping[str, Any], probe: Mapping[str, Any], files: Mapping[str, str]
) -> bool:
    """Whether the setup recorded the ledger of this probe's engine commit, one file an engine
    pair. What is in it is held to the config when the run starts."""
    commit = re.escape(str(probe.get("backend_commit"))[:8])
    name = (
        rf"config/backends/{raw.get('format_id')}\.native-probe\.admission\.\w{{8}}-{commit}\.jsonl"
    )
    return any(re.fullmatch(name, path) for path in files)


def _host_codes(start: Start, raw: Mapping[str, Any]) -> list[str]:
    codes = ["tree_dirty"] if start.dirty else []
    try:
        host = json.loads((start.repo / INSTALLED).read_text(encoding="utf-8"))
        commit, native = host["commit"], host["native"]
        ledger = None if native is None else str(native["ledger_hash"])
        files = {} if native is None else {str(p): str(h) for p, h in native["files"].items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return [*codes, "host_not_installed"]
    if commit != start.head:
        codes.append("host_other_commit")
    backends = raw.get("generation", {}).get("backends", [])
    probes = [b for b in backends if b.get("kind") == "probe-native"]
    if {b.get("admission_hash") for b in backends if b not in probes} - {ledger}:
        codes.append("ledger_other")
    if any(not _probe_ledger_recorded(raw, probe, files) for probe in probes):
        codes.append("probe_ledger_missing")
    for path, digest in files.items():
        file = start.repo / path
        if not file.is_file() or layout.sha256_file(file) != digest:
            return [*codes, "native_changed"]
    return codes


def _native_play_codes(start: Start, raw: Mapping[str, Any], names: Sequence[str]) -> list[str]:
    """What keeps a native run from the fast play. The run command itself takes a start on the
    slow path with ``--unaudited-experiment``, which says nothing about its speed."""
    backends = raw.get("generation", {}).get("backends", [])
    if all(b.get("kind") == "probe-native" for b in backends) or "--native-profile" in names:
        return []
    if "--native-wave" not in names:
        if not start.slow_native:
            return ["native_play_slow"]
        return [] if "--unaudited-experiment" in names else ["native_unaudited"]
    return [] if "--unmeasured-native-settings" in names else ["native_profile_missing"]


def _memory_guard_off(names: Sequence[str]) -> bool:
    """Whether the run's options switch its memory guard off, shortened as its parser allows."""
    return any(n.startswith("--no-m") and "--no-memory-guard".startswith(n) for n in names)


def is_secret(name: str) -> bool:
    """Whether a variable or an option is named like one that holds a secret, in any case."""
    return SECRET_NAME.search(name.lstrip("-").replace("-", "_").upper()) is not None


def _plateau_codes(start: Start) -> list[str]:
    """The plateau match's own teams. Node holds them to their hash when the match is played."""
    if start.limits.plateau_teams_hash is None:
        return [] if start.plateau_teams is None else ["plateau_teams_not_declared"]
    try:
        if start.plateau_teams is None:
            raise ValueError
        path = start.plateau_teams / "manifest.json"
        if json.loads(path.read_text(encoding="utf-8"))["data_class"] != "synthetic":
            raise ValueError
        teams = validation_teams(start.plateau_teams)
    except (OSError, ValueError, KeyError, TypeError):
        return ["plateau_teams_missing"]
    return ["plateau_teams_few"] if teams < start.limits.plateau_games else []


def _owner_codes(start: Start, raw: Mapping[str, Any]) -> tuple[list[str], str]:
    """What a run on the owner's teams needs beside the rest, and which rule of the permit broke."""
    if not start.limits.real_teams or raw.get("private_pool") is None:
        return [], ""
    try:
        if start.run_dir is None:
            raise PrivateRootError("unreadable")
        run_dir = assert_private_root(start.run_dir)
        if start.config.resolve().parent != run_dir:
            return ["private_place"], ""
    except PrivateRootError as error:
        return ["private_place"], str(error)
    codes, detail = [], ""
    try:
        # Before the team file is read, so that an agent's session never does.
        assert_permitted(raw, run_dir, start.environ, last_round=start.generations)
        teams = teams_sha256(raw, run_dir)
    except (OwnerSessionError, PrivateRootError) as error:
        return ["owner_start"], str(error)
    except (KeyError, TypeError):  # a field that decides the teams is not there
        return ["config_unreadable"], ""
    backends = raw.get("generation", {}).get("backends", [])
    ledger = next((b.get("admission_hash") for b in backends), None)
    of = engine_comparison.facts(raw, teams, start.head, ledger)
    if backends and not engine_comparison.passed(run_dir, of):
        codes.append("engines_not_compared")
    stops = run_dir.with_name(f"{run_dir.name}.watch").glob("accepted-stop-*.json")
    if not all(_by_owner(stop) for stop in stops):
        codes.append("stop_without_owner")
    return codes, detail


#: What ``scripts/start_run.py`` adds to a stop it accepted with the owner's permit for it.
BY_OWNER = "accepted_by_owner"


def _by_owner(stop: Path) -> bool:
    try:
        return json.loads(stop.read_text(encoding="utf-8"))[BY_OWNER] is True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def preflight(start: Start) -> None:
    """Raise :class:`PreflightError` with every rule the start breaks."""
    codes = ["run_stopped"] if start.stopped else []
    # The name of every option and of every NAME=value: never a value.
    names = [word.partition("=")[0] for word in start.argv if word[:2] == "--" or "=" in word]
    if any(map(is_secret, names)):
        codes.append("credentials_on_command_line")
    if any(value and is_secret(name) for name, value in start.environ.items()):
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
    codes += _native_play_codes(start, raw, names)
    codes += _plateau_codes(start)
    if _memory_guard_off(names) and not start.unguarded_memory:
        codes.append("memory_guard_off")
    owners, detail = _owner_codes(start, raw)
    if codes := [*codes, *owners]:
        raise PreflightError(codes, detail)
