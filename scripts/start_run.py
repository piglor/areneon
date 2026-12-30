"""Start a training run on a machine `scripts/setup-run-host.sh` has set up (standard library only).

  .venv/bin/python -m scripts.start_run --config FILE --native-play NAME <options of the watchdog and of the run>

It fills in what the machine and the run config already say, and then becomes the watchdog
(`python -m areneon_ml.loop.watchdog`), so its process number, its signals and its exit codes are the watchdog's:

* the interpreters, Node, the native module, the battle ledger and the engine-data table of the run's format;
* for a run with a native engine, the inference service's command (`ARENEON_WAVE_SERVICE_COMMAND`) and the settings file
  `config/native-play/NAME.json`.

A run of the sheet experiment and a production run start with the settings their declaration names (`scripts/start_settings.py`):
they need not be typed, and other ones are refused.

A run of the sheet experiment starts only when its hours fit into what is left of the experiment's budget, and no other
one before the first has reached its generation (`scripts/run_budget.py`).

After a stop, `--accept-stop N --run-dir DIR` accepts the run's stop number N: its record is kept beside the run under
another name, and with `--config` the run goes on. The watchdog's log and `scripts/run_status.py` print the whole command.
A later stop has another number, so a command that is used again accepts nothing new.

A start by hand, a systemd service and a container's restart loop give the same line, and need nothing in their
environment. The command it starts is printed first. Exit code 2: the start is refused here (never tried again).
"""

# ruff: noqa: E501  (rule messages read better unwrapped)
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from scripts import run_budget, run_host, run_status, start_settings

ROOT = Path(__file__).resolve().parent.parent
#: Which version of the engine-data table each format uses; a checkout without the record has version 1 of each.
TABLES = "config/regulation/engine-data.json"
WATCHDOG = ("-m", "areneon_ml.loop.watchdog")
#: What the watchdog prints after a stop: the command that accepts it and goes on, `{stop}` for the stop's number.
GO_ON = "ARENEON_GO_ON"


#: The declaration of the sheet experiment (`scripts/sheet_experiment.py`), and how its runs' keys end.
EXPERIMENT = run_budget.DECLARATION
EXPERIMENT_RUN = re.compile(r"-(sheet|control)-[ab]$")
#: What its collapse rule says of itself once it is set.
DECIDED = "declared"
#: The stop after a collapse check that could not be made.
UNCHECKED = "collapse_unchecked"
#: The declarations of production runs (`scripts/production_run.py`).
PRODUCTION = "config/production"
PRODUCTION_FORMAT = "production-run/1"
#: Read by the inference service, and kept with the run's record of its speed settings.
REGIMES_ENV = "ARENEON_NATIVE_REGIMES"
#: Read by the play process, and kept the same way.
TRAP_SCENARIOS_ENV = "ARENEON_TRAP_SCENARIOS"
#: The start settings that are variables of the environment.
VARIABLES = {
    start_settings.REGIMES_TOGETHER: (REGIMES_ENV, "together"),
    start_settings.NEEDED_SCENARIOS: (TRAP_SCENARIOS_ENV, "needed"),
}
#: Where `scripts.production_run write` puts the run config, its limits and the record of what it was made of.
PRODUCTION_FILES = ".tmp/production"


class Refused(Exception):
    """A start this machine or this config does not allow; the message states the rule."""


@dataclass(frozen=True)
class Command:
    argv: list[str]
    #: What is set on top of the environment the start has.
    env: dict[str, str]


def read(path: Path, what: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Refused(f"{what} cannot be read") from None
    if not isinstance(value, dict):
        raise Refused(f"{what} is not a JSON object")
    return value


def engine_data(root: Path, format_id: str) -> Path:
    """The engine-data table of a format, in the version the record names."""
    version = 1
    if (root / TABLES).exists():
        version = read(root / TABLES, TABLES).get("versions", {}).get(format_id)
        if version is None:
            raise Refused(f"{TABLES} names no table for the run's format")
    name = "engine-data.json" if version == 1 else f"engine-data-{version}.json"
    return root / "fixtures/showdown" / format_id / name


def service_command(root: Path, python: Path, format_id: str, table: Path) -> list[str]:
    """The inference service's program and files. The run adds what follows from its config (its checkpoints, the
    sheets', the damage rows' and the open format's files)."""
    paths = (root / "ml", root / "packages/schema/python", root / ".tmp/loop-py/python")
    files = {
        "--worker-bin": root / ".tmp/loop-py/bin/areneon-wave-worker",
        "--dex": root / run_host.MODULE / "data/format" / f"{format_id}.json",
        "--root": root,
        "--engine-data": table,
    }
    named = [word for flag, path in files.items() for word in (flag, str(path))]
    return [
        "env",
        f"PYTHONPATH={':'.join(map(str, paths))}",
        str(python),
        "-m",
        run_host.SERVICE_MODULE,
        *named,
    ]


def check_experiment(root: Path, config: Mapping[str, Any]) -> None:
    """A run of the sheet experiment starts only as declared, and when every rule of the declaration is set."""
    run_key = str(config.get("seeds", {}).get("run_key"))
    if not EXPERIMENT_RUN.search(run_key):
        return
    if not (path := root / EXPERIMENT).is_file():
        raise Refused(f"a run of the sheet experiment needs its declaration at {EXPERIMENT}")
    declared = read(path, "the declaration")
    recorded = declared.get("run_config_hashes", {}).get(run_key)
    if recorded is None:
        raise Refused(f"{EXPERIMENT} is of an experiment without this run")
    if declared.get("collapse_rule", {}).get("status") != DECIDED:
        raise Refused(
            "the experiment's collapse rule is provisional: it is declared before the first game"
        )
    # Here, and not above: this file is also read where nothing is installed yet.
    from areneon_contracts.contracts import jcs, sha256_hex  # noqa: PLC0415

    if sha256_hex(jcs(config)) != recorded:
        raise Refused(f"the run config is not the one the declaration records ({EXPERIMENT})")


def still_open(declared: Mapping[str, Any]) -> list[str]:
    """What of a production run is not decided: the empty values, and what else the declaration lists as open."""
    empty = [name for name, value in declared.items() if value is None]
    listed = [str(one["name"]) for one in declared.get("open", [])]
    return list(dict.fromkeys([*empty, *listed]))


def strength_teams(root: Path, declared: Mapping[str, Any]) -> dict[str, Any]:
    """The reviewed file of the generated teams this production run's strength check is played with; it has one set."""
    named = str(declared["strength_check"]["teams"])
    if not re.fullmatch(r"config/evaluation/[a-z0-9][a-z0-9.-]*\.json", named):
        raise Refused("strength_check: teams is a file of config/evaluation/")
    teams = read(root / named, "the file of the strength check's teams")
    if len(teams.get("sets", [])) != 1:
        raise Refused("strength_check: the file of its teams has one set")
    return teams


def check_production(
    root: Path, config: Mapping[str, Any], limits: Path | None
) -> dict[str, Any] | None:
    """A production run starts from the config and the limits made of its declaration as it stands, and only when nothing in
    that is open. Other limits could switch its collapse check off. Returns that declaration; None for any other run."""
    if config.get("format") == PRODUCTION_FORMAT:
        raise Refused("this is a declaration: `scripts.production_run write` makes the run config")
    run_key = config.get("seeds", {}).get("run_key")
    for path in sorted((root / PRODUCTION).glob("*.json")):
        declared = read(path, "a declaration of a production run")
        if declared.get("run_key") != run_key:
            continue
        name = path.relative_to(root)
        if names := still_open(declared):
            raise Refused(f"still open: {', '.join(names)} ({name})")
        record = root / PRODUCTION_FILES / f"record-{run_key}.json"
        if not record.is_file():
            raise Refused(
                f"a production run needs {record.relative_to(root)}, which `scripts.production_run write` makes"
            )
        # Here, and not above: this file is also read where nothing is installed yet.
        from areneon_contracts.contracts import jcs, sha256_hex  # noqa: PLC0415

        made = read(record, "the record of the production run's config")
        if made.get("declaration_hash") != sha256_hex(jcs(declared)):
            raise Refused(f"the declaration has changed since the run config was made ({name})")
        if made.get("run_config_hash") != sha256_hex(jcs(config)):
            raise Refused(f"the run config is not the one made of the declaration ({name})")
        if limits is None:
            raise Refused(
                f"a production run needs --limits {PRODUCTION_FILES}/limits-{run_key}.json"
            )
        if made.get("limits_hash") != sha256_hex(jcs(read(limits, "the limits file"))):
            raise Refused("the limits file is not the one made with the run config")
        return declared
    return None


def command(
    root: Path,
    config: Path,
    profile: str | None,
    rest: Sequence[str],
    *,
    limits: Path | None = None,
) -> Command:
    """The watchdog's command line and environment for this run config on this machine. `limits`: the file among `rest`."""
    host = read(root / run_host.STATE / run_host.INSTALLED, "the record of the run-host setup")
    raw = read(config, "the run config")
    check_experiment(root, raw)
    declared = check_production(root, raw, limits)
    format_id = str(raw.get("format_id"))
    generation = raw.get("generation", {})
    table = engine_data(root, format_id)
    shipped = root / ".venv/bin/python"
    learner = root / run_host.GPU_ENV / ".venv/bin/python" if "gpu_torch" in host else shipped
    env = {"PATH": f"{host['node_bin']}:{os.environ.get('PATH', '/usr/bin:/bin')}"}
    argv = [str(learner), *WATCHDOG, "--config", str(config), "--engine-data", str(table)]
    argv += ["--worker-python", str(shipped), "--node", f"{host['node_bin']}/node"]
    argv += ["--keep-records"]  # a results push that starts late needs them
    variables = [word for word in rest if word in VARIABLES]
    rest = [word for word in rest if word not in VARIABLES]
    if start_settings.NEEDED_SCENARIOS in variables and any(
        word.split("=")[0] == "--native-units" for word in rest
    ):
        # A contradiction must stop the whole run, and a run in shares does not count the scenarios.
        raise Refused(f"{start_settings.NEEDED_SCENARIOS} is not for a run with --native-units")
    if declared is not None and declared["strength_check"] != "off":
        folder = root / ".tmp/inputs" / declared["run_key"] / "strength-teams"
        teams = strength_teams(root, declared)["sets"][0]["dataset_id"]
        argv += ["--plateau-teams", str(folder / teams)]
    if not generation.get("backends"):
        if profile is not None:
            raise Refused("--native-play is for a run whose config names a native engine")
        if variables:
            raise Refused(f"{variables[0]} is for a run whose config names a native engine")
        return Command([*argv, *rest], env)
    if host.get("native") is None:
        raise Refused("the run config names a native engine, and this machine was set up without")
    if profile is None:
        raise Refused("a run with a native engine needs --native-play NAME (config/native-play/)")
    settings = root / "config/native-play" / f"{profile}.json"
    if not settings.is_file():
        raise Refused("--native-play names no file of config/native-play/")
    if any(b.get("actor") == "damage-aware" for b in generation.get("baseline_games", [])):
        raise Refused("a damage-aware opponent needs a seat record this setup does not install")
    module = root / run_host.MODULE
    env |= {
        "ARENEON_NINJASK_PYTHON": str(shipped),
        "ARENEON_NINJASK_DATA": str(module / "data"),
        "ARENEON_NINJASK_PYTHONPATH": str(module / "python"),
        "ARENEON_WAVE_SERVICE_COMMAND": json.dumps(
            service_command(root, learner, format_id, table)
        ),
    }
    env |= dict(VARIABLES[word] for word in variables)
    argv += ["--backend-ledger", str(root / run_host.LEDGER)]
    argv += ["--native-profile", str(settings.relative_to(root))]
    return Command([*argv, *rest], env)


def declared_settings(
    root: Path, config: Path, play: str | None, rest: Sequence[str]
) -> tuple[str | None, Sequence[str]]:
    """The settings file of the native engine and the other options: a declared run's are those of its declaration."""
    run_key = str(read(config, "the run config").get("seeds", {}).get("run_key"))
    try:
        ours = EXPERIMENT_RUN.search(run_key) is not None
        settings = start_settings.of_run(root, run_key, experiment=ours)
        return (play, rest) if settings is None else start_settings.fill(settings, play, rest)
    except start_settings.Wrong as exc:
        raise Refused(str(exc)) from None


def check_budget(root: Path, config: Path, limits: Path | None, run_dir: Path | None) -> str | None:
    """Whether the hours of this run fit into the experiment's; what the watchdog is told, None for any other run."""
    run_key = str(read(config, "the run config").get("seeds", {}).get("run_key"))
    if not EXPERIMENT_RUN.search(run_key):
        return None
    if limits is None or run_dir is None:
        raise Refused("a run of the sheet experiment needs --limits and --run-dir")
    declared = read(root / EXPERIMENT, "the declaration")
    where = (limits.resolve(), run_dir.resolve())
    try:
        said, words = run_budget.check_start(
            root, declared, run_key, *where, time.time(), run_status.boot_time()
        )
    except run_budget.OverBudget as exc:
        raise Refused(str(exc)) from None
    print(f"start-run: {said}", file=sys.stderr, flush=True)
    return words


def unit_name(cgroup: str) -> str | None:
    """The systemd unit of a process, from its `/proc/<pid>/cgroup`."""
    last = cgroup.strip().rpartition("/")[2]
    return last.removesuffix(".service") if last.endswith(".service") else None


def go_on(root: Path, run_dir: Path, start: Sequence[str]) -> str:
    """The command that accepts the run's next stop and goes on in the way this start was made."""
    program = f"cd {shlex.quote(str(root))} && "
    python = ".venv/bin/python -m scripts.start_run"
    accept = "--accept-stop {stop}"
    if os.environ.get("SYSTEMD_EXEC_PID") == str(os.getpid()):
        unit = unit_name(Path("/proc/self/cgroup").read_text(encoding="utf-8"))
        there = shlex.quote(str(run_dir))
        return f"{program}{python} {accept} --run-dir {there} && systemctl --user start {unit}"
    log = shlex.quote(str(run_dir.with_name(f"{run_dir.name}.watch") / "start.log"))
    again = f"nohup setsid {python} {accept} {shlex.join(start)} >> {log} 2>&1 &"
    return f"{program}{{ {again} sleep 20; tail -n 3 {log}; }}"


def _checked_by_hand(root: Path, run_dir: Path, stop: Mapping[str, Any]) -> dict[str, Any] | None:
    """The output of the collapse check made by hand, which a run of the sheet experiment needs after
    `collapse_unchecked`; None for any other run. It is refused when the rule would have stopped the run."""
    run_key = str(run_status.read(run_dir / "run-config.json").get("seeds", {}).get("run_key"))
    if not EXPERIMENT_RUN.search(run_key):
        return None
    # Here, and not above: this file is also read where nothing is installed yet.
    from areneon_ml.inspector import collapse_check  # noqa: PLC0415

    generation = int(stop["generation"])
    rule = read(root / EXPERIMENT, "the declaration")["collapse_rule"]
    path = collapse_check.output_file(run_dir, generation)
    if not path.exists():
        raise Refused(f"make the check first: {collapse_check.command(run_dir, generation)}")
    made = read(path, "the output of the collapse check")
    if (why := collapse_check.problem(made, run_dir, generation, rule)) is not None:
        raise Refused(f"the stop stays: {why}")
    return dict(made)


def _owners_permit(run_dir: Path, number: int, given: Path | None) -> dict[str, Any] | None:
    """What a stop of a run on the owner's teams is marked with once they have allowed to go on after exactly this one, in
    their terminal or by their start permit; None for any other run. A run that never began has no config of its own yet: then the
    `given` one says which kind it is, and without that a stop below `private-data` stays."""
    path = run_dir / "run-config.json"
    if not path.exists():
        if given is None and "private-data" in run_dir.parts:
            raise Refused(
                "the run has no config yet: name it with --config, the stop stays until then"
            )
        path = given or path
    config = read(path, "the run's config") if path.exists() else {}
    if config.get("private_pool") is None:
        return None
    # Here, and not above: this file is also read where nothing is installed yet.
    from areneon_ml.loop.run_limits import BY_OWNER  # noqa: PLC0415
    from areneon_ml.private.owner_session import OwnerSessionError  # noqa: PLC0415
    from areneon_ml.private.private_root import PrivateRootError  # noqa: PLC0415
    from areneon_ml.private.start_permit import assert_owner_start  # noqa: PLC0415

    try:
        assert_owner_start(config, run_dir, stop=number)
    except (OwnerSessionError, PrivateRootError) as exc:
        raise Refused(str(exc)) from None
    return {BY_OWNER: True}


def _replace(stop: Path, record: Mapping[str, Any]) -> None:
    partial = stop.with_name(".stop.json.partial")
    partial.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
    partial.replace(stop)


def accept_stop(root: Path, run_dir: Path, number: int, config: Path | None = None) -> str:
    """Accept the run's stop of this number; what was done. `config` is the start's, if one was given. The record keeps its cause under another name."""
    folder = run_dir.with_name(f"{run_dir.name}.watch")
    stop, accepted = folder / "stop.json", folder / f"accepted-stop-{number}.json"
    if accepted.exists():
        return f"stop {number} was accepted before"
    if not stop.exists():
        raise Refused(f"the run has no open stop {number}")
    if run_status.watching(run_status.read(folder / "watch.json").get("pid")):
        raise Refused("the watchdog is still ending the run: try again in a few minutes")
    if number != (due := len(list(folder.glob("accepted-stop-*.json"))) + 1):
        raise Refused(f"the open stop is number {due}, not {number}: read its cause first")
    record = run_status.read(stop)
    if (by_owner := _owners_permit(run_dir, number, config)) is not None:
        record |= by_owner
        _replace(stop, record)
    cause = record.get("cause")
    if cause == UNCHECKED and (made := _checked_by_hand(root, run_dir, record)) is not None:
        _replace(stop, record | {"collapse_check": made})
    stop.rename(accepted)
    return f"accepted stop {number} ({cause})"


def become(argv: Sequence[str], env: Mapping[str, str]) -> NoReturn:
    os.execve(argv[0], list(argv), dict(env))


def main(
    argv: Sequence[str] | None = None,
    *,
    root: Path = ROOT,
    start: Callable[[Sequence[str], Mapping[str, str]], int] = become,
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.start_run",
        epilog="Every other option goes to the watchdog, and from there to the run.",
        allow_abbrev=False,
    )
    parser.add_argument("--config", type=Path, help="the run config")
    parser.add_argument("--limits", type=Path, help="the watchdog's limits file")
    parser.add_argument("--run-dir", type=Path, help="where the run is")
    parser.add_argument("--accept-stop", type=int, help="the number of the stop to accept")
    parser.add_argument(
        "--native-play", dest="profile", help="a file of config/native-play/, without .json"
    )
    args, rest = parser.parse_known_args(argv)
    if args.config is None and args.accept_stop is None:
        parser.error("--config is required")
    if args.accept_stop is not None and args.run_dir is None:
        parser.error("--accept-stop needs --run-dir")
    # The watchdog starts in the checkout; these are named from where this command is given.
    paths = {"--limits": args.limits, "--run-dir": args.run_dir}
    named = [w for flag, path in paths.items() if path for w in (flag, str(path.resolve()))]
    try:
        found = None
        if args.config is not None:  # first: a start that is refused accepts nothing
            config = args.config.resolve()
            play, options = declared_settings(root, config, args.profile, rest)
            found = command(root, config, play, [*named, *options], limits=args.limits)
            if (words := check_budget(root, config, args.limits, args.run_dir)) is not None:
                found.env[run_budget.ENV] = words
        if args.accept_stop is not None:
            done = accept_stop(root, args.run_dir.resolve(), args.accept_stop, args.config)
            print(f"start-run: {done}", file=sys.stderr, flush=True)
    except Refused as exc:
        print(f"start-run: refused: {exc}", file=sys.stderr)
        return 2
    if found is None:
        return 0
    if args.run_dir is not None:
        typed = [] if args.profile is None else ["--native-play", args.profile]
        again = ["--config", str(config), *typed, *named, *rest]
        found.env[GO_ON] = go_on(root, args.run_dir.resolve(), again)
    print(f"start-run: {shlex.join(found.argv)}", file=sys.stderr, flush=True)
    os.chdir(root)
    return start(found.argv, {**os.environ, **found.env})


if __name__ == "__main__":
    raise SystemExit(main())
