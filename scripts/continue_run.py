"""Start a published run on this machine, or go on with it where its last machine ended (standard library only).

  .venv/bin/python -m scripts.continue_run --run-key KEY --manifest-hash HEX --inputs-bucket NAME --results-bucket NAME

The same command for a new machine, for one that restarted and for the first one. The machine is set up
(`scripts/setup-run-host.sh`) at the commit the inputs name. It

1. fetches the run's inputs, checked against the manifest hash, unless they are here;
2. asks the results bucket how far the run is, claims the run for this machine, and pulls it when this machine has nothing
   of it. The machine that had the run before ends its own part when it sees the claim;
3. starts the watchdog and the results push as two systemd services of this user. They start again after a crash and after a
   restart of the machine. With `--no-service` it prints the two commands instead.

The inputs must have been published with the way the run is started (`run-inputs.ts publish --generations N --limits FILE --
<start options>`). The credentials lie in two files outside the checkout, `~/inputs-KEY.env` and `~/results-KEY.env`
(`--credentials DIR` for another folder). `scripts/with_credentials.py` gives them to the one command that needs them. This
program only checks the form of the files before it starts anything, and no message holds a value.

Exit code 0: started, or printed; 1: a step failed, its own message is above; 2: refused, the message says why.
"""

# ruff: noqa: E501  (messages and unit lines read better unwrapped)
from __future__ import annotations

import argparse
import getpass
import json
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts import run_host, run_status, start_run, with_credentials

ROOT = Path(__file__).resolve().parent.parent
RUN_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
INPUTS_COMMAND = "packages/team-dataset/scripts/run-inputs.ts"
RESULTS_COMMAND = "packages/team-dataset/scripts/run-archive.ts"
UNITS = ".config/systemd/user"


class Refused(Exception):
    """The run cannot go on here; the message states the rule."""


class Failed(Exception):
    """A command failed; it has said why itself."""


#: Runs a command in the checkout and gives what it printed; `Failed` when it did not end well.
Run = Callable[[Sequence[str]], str]


def shell(argv: Sequence[str]) -> str:
    done = subprocess.run(argv, cwd=ROOT, stdout=subprocess.PIPE, text=True, check=False)
    if done.returncode != 0:
        raise Failed
    return done.stdout


@dataclass(frozen=True)
class Place:
    """Where things of one run are on this machine."""

    root: Path
    key: str
    credentials: Path
    node: str

    @property
    def inputs(self) -> Path:
        return self.root / ".tmp/inputs" / self.key

    @property
    def run(self) -> Path:
        return self.root / run_status.RUNS / self.key

    def secret(self, which: str) -> Path:
        path = self.credentials / f"{which}-{self.key}.env"
        if not path.is_file():
            raise Refused(f"the {which} credential is not there: put it into {path}")
        try:
            with_credentials.credentials(path)
        except with_credentials.Refused as exc:
            raise Refused(str(exc)) from None
        return path

    def using(self, which: str, *words: str) -> list[str]:
        """A Node command with the credentials of a file, for that command only."""
        python = str(self.root / ".venv/bin/python")
        given = ["-m", "scripts.with_credentials", str(self.secret(which))]
        return [python, *given, self.node, *words]


def last_line(text: str) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(text.strip().splitlines()[-1])
    return value


def load(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Refused(
            f"{path} is not there or cannot be read: publish the inputs with --generations, or start the run by hand"
        ) from exc
    if not isinstance(value, dict):
        raise Refused(f"{path} is not a JSON object")
    return value


def fetch(place: Place, bucket: str, pin: str, run: Run) -> None:
    if place.inputs.exists():
        return  # it appears only whole and checked
    words = ["fetch", "--run-key", place.key, "--out", str(place.inputs)]
    words += ["--bucket", bucket, "--manifest-hash", pin]
    run(place.using("inputs", INPUTS_COMMAND, *words))


def declare(place: Place) -> None:
    """Put the experiment's declaration where the start looks for it; never over another one."""
    given = place.inputs / "start/declaration.json"
    if not given.is_file():
        return
    there = place.root / start_run.EXPERIMENT
    if there.is_file() and there.read_bytes() != given.read_bytes():
        raise Refused(f"{start_run.EXPERIMENT} is another declaration than the one published")
    there.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(given, there)


def restore(place: Place, bucket: str, run: Run) -> str:
    """Bring the run to where the bucket has it; says what was found."""

    def generations() -> int:
        asked = ["check", "--run-dir", str(place.inputs), "--bucket", bucket]
        return int(last_line(run(place.using("results", RESULTS_COMMAND, *asked)))["generations"])

    stored = generations()
    claim = ["claim", "--run-dir", str(place.inputs), "--for", str(place.run), "--bucket", bucket]
    if place.run.exists():
        here = list((place.run / "generations").glob("g[0-9]*"))
        if len(here) < stored:
            raise Refused(
                f"the bucket holds {stored} generations of this run and this machine {len(here)}: another machine went on "
                f"with it. End that one, or give this one back. To go on here, move {place.run}* away and give the command again"
            )
        run(place.using("results", RESULTS_COMMAND, *claim))
        return f"goes on here, with {len(here)} generations ({stored} of them in the bucket)"
    run(place.using("results", RESULTS_COMMAND, *claim))
    stored = generations()  # again: until the claim the old machine may have stored one more
    if stored == 0:
        return "starts from the beginning: the bucket holds nothing of it"
    words = ["pull", "--run-key", place.key, "--out", str(place.run), "--bucket", bucket]
    words += ["--to-go-on"]
    run(place.using("results", RESULTS_COMMAND, *words))
    return f"goes on after {stored} generations pulled from the bucket"


def commands(place: Place, bucket: str, generations: int | None) -> tuple[list[str], list[str]]:
    """The start and the push of the run, as the published inputs say."""
    start = load(place.inputs / "start/options.json")
    options = start.get("options")
    if start.get("format") != "run-start/1" or not isinstance(options, list):
        raise Refused("start/options.json has another format than this checkout reads")
    until = str(start["generations"] if generations is None else generations)
    begin = [str(place.root / ".venv/bin/python"), "-m", "scripts.start_run"]
    begin += ["--config", str(place.inputs / "run-config.json")]
    begin += ["--limits", str(place.inputs / "start/limits.json")]
    begin += ["--run-dir", str(place.run), "--generations", until, *map(str, options)]
    words = ["push", "--run-dir", str(place.run), "--bucket", bucket]
    words += ["--follow", "--until-generation", until]
    return begin, place.using("results", RESULTS_COMMAND, *words)


def quoted(argv: Sequence[str]) -> str:
    """A command as a systemd unit takes it, every word as it is."""
    escaped = {"\\": "\\\\", '"': '\\"', "$": "$$", "%": "%%"}
    return " ".join('"' + "".join(escaped.get(c, c) for c in word) + '"' for word in argv)


def unit_name(what: str, key: str) -> str:
    return f"areneon-{what}-{key}.service"


def unit(place: Place, what: str, lines: Sequence[str], *, starts: bool = True) -> str:
    """The text of a unit; `starts`: with the machine, once it is enabled."""
    install = ["", "[Install]", "WantedBy=default.target"] if starts else []
    root = str(place.root).replace("%", "%%")
    return "\n".join(
        [
            "[Unit]",
            f"Description=Areneon {what} of {place.key}",
            "StartLimitIntervalSec=0",
            "",
            "[Service]",
            f"WorkingDirectory={root}",
            *lines,
            *install,
            "",
        ]
    )


def units(
    place: Place, begin: Sequence[str], push: Sequence[str], results: Sequence[str]
) -> Mapping[str, str]:
    # No end that was meant is taken for a crash: finished (0), ended by `kill` (143), and what the watchdog says is
    # never tried again. After a restart of the machine the service starts all the same, unless stop_run.py was given.
    exits = ["RestartPreventExitStatus=2 3 20 21", "SuccessExitStatus=143"]
    # By default systemd ends the whole service when the kernel kills one process of it for its memory, with the
    # signal of an end in order, which counts as no failed try: the run would be started again without end.
    exits += ["OOMPolicy=continue"]
    waits = f"until [ -e {shlex.quote(str(place.run / 'run-config.json'))} ]; do sleep 5; done"
    run_lines = [f"ExecStart={quoted(begin)}", "Restart=on-failure", "RestartSec=30", *exits]
    push_lines, results_lines = (
        [
            f"ExecStartPre={quoted(['/bin/bash', '-c', waits])}",
            f"ExecStart={quoted(argv)}",
            "TimeoutStartSec=infinity",
            "Restart=on-failure",
            "RestartSec=60",
            "RestartPreventExitStatus=3",  # another machine went on with the run
        ]
        for argv in (push, results)
    )
    follows = push.index("--follow")
    once = [
        *push[:follows],
        *push[follows + 3 :],
    ]  # what there is now; scripts/stop_run.py starts it
    last_lines = ["Type=oneshot", f"ExecStart={quoted(once)}", "TimeoutStartSec=infinity"]
    return {
        unit_name("run", place.key): unit(
            place, "training run", [*run_lines, "TimeoutStopSec=300"]
        ),
        unit_name("push", place.key): unit(place, "results push", push_lines),
        unit_name("evaluations", place.key): unit(place, "evaluation results", results_lines),
        unit_name("last-push", place.key): unit(place, "last push", last_lines, starts=False),
    }


def serve(home: Path, made: Mapping[str, str], run: Run) -> None:
    folder = home / UNITS
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in made.items():
        (folder / name).write_text(text, encoding="utf-8")
    # They go on without a login, and after a restart. By name: else it asks for a session, and there may be none.
    run(["loginctl", "enable-linger", getpass.getuser()])
    run(["systemctl", "--user", "daemon-reload"])
    begun = [name for name, text in made.items() if "[Install]" in text]
    run(["systemctl", "--user", "enable", *begun])
    run(["systemctl", "--user", "restart", "--no-block", *begun])


def say(line: str) -> None:
    print(f"continue-run: {line}", file=sys.stderr, flush=True)


def main(
    argv: Sequence[str] | None = None,
    *,
    root: Path = ROOT,
    home: Path | None = None,
    run: Run = shell,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.continue_run", allow_abbrev=False)
    parser.add_argument("--run-key", required=True)
    parser.add_argument("--manifest-hash", required=True, help="what `publish` printed")
    parser.add_argument("--inputs-bucket", required=True)
    parser.add_argument("--results-bucket", required=True)
    parser.add_argument("--credentials", type=Path, help="the folder of the two credential files")
    parser.add_argument("--generations", type=int, help="end earlier than published")
    parser.add_argument(
        "--evaluation-dataset",
        type=Path,
        action="append",
        default=[],
        help="synthetic teams of an evaluation, also if they are made later; once for each",
    )
    parser.add_argument("--no-service", action="store_true", help="print the two commands")
    args = parser.parse_args(argv)
    home = Path.home() if home is None else home
    try:
        if not RUN_KEY.fullmatch(args.run_key):
            raise Refused("this is not a run key")
        installed = run_status.read(root / run_host.STATE / run_host.INSTALLED)
        if "node_bin" not in installed:
            raise Refused("this machine is not set up: scripts/setup-run-host.sh")
        folder = home if args.credentials is None else args.credentials.resolve()
        place = Place(root, args.run_key, folder, f"{installed['node_bin']}/node")
        if run_status.watching(
            run_status.read(Path(f"{place.run}.watch") / "watch.json").get("pid")
        ):
            raise Refused("the run plays here already: `.venv/bin/python -m scripts.run_status`")
        place.secret("results")  # before anything is fetched or started
        fetch(place, args.inputs_bucket, args.manifest_hash, run)
        declare(place)
        begin, push = commands(place, args.results_bucket, args.generations)
        results = ["push-evaluations", "--run-dir", str(place.run), "--bucket", args.results_bucket]
        results += ["--follow"]
        for dataset in args.evaluation_dataset:
            results += ["--evaluation-dataset", str(root / dataset)]
        results = place.using("results", RESULTS_COMMAND, *results)
        say(f"{place.key} {restore(place, args.results_bucket, run)}")
        run([*begin, "--check-only"])
        if args.no_service:
            print(json.dumps({"run": begin, "push": push, "evaluations": results}))
            return 0
        made = units(place, begin, push, results)
        serve(home, made, run)
    except Refused as exc:
        say(f"refused: {exc}")
        return 2
    except Failed:
        say(
            "a step failed; its message is above. Nothing was started. The same command tries again"
        )
        return 1
    say("started. Look at it with `.venv/bin/python -m scripts.run_status`, or")
    for what in ("run", "push"):
        say(f"  journalctl --user -u {shlex.quote(unit_name(what, place.key))} -n 20")
    say(f"Stop it with `.venv/bin/python -m scripts.stop_run --run-key {shlex.quote(place.key)}`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
