"""A rented machine's run in small, on a machine ``scripts/setup-run-host.sh`` has just set up.

The ``run-host`` workflow runs it in the installed checkout. It starts a tiny run with
``scripts/start_run.py``, under the supervisor of ``docs/run-watchdog.md`` that ``--supervisor``
names:

1. the watchdog is killed: the run ends with it, and the supervisor starts both again;
2. the training loop is killed as in the trial (``docs/rented-run.md``): nothing of it is left, and
   its watchdog starts the run again;
3. ``systemd`` only: the account's service manager is restarted, as at a reboot (a runner cannot
   reboot itself), and the service comes back without a login;
4. the run reaches its last generation, the supervisor ends, and no process is left;
5. the collapse check of ``docs/checkpoint-health.md`` can be made on the run's networks;
6. the results go to a stand-in bucket that refuses deletes, ``release`` lets the machine go, and a
   slim pull elsewhere gives back the same records;
7. a second run is published with the way it is started, and ``scripts/continue_run.py`` starts it.
   Its machine is lost: everything of it is killed and deleted. The same command goes on from the
   stand-in bucket to the last generation. Then the first machine comes back, and is refused.
8. ``systemd`` only, on the first machine of that second run: its watchdog is killed as in a crash,
   and the service starts it again. Its watchdog is ended by ``kill``, the run by
   ``scripts/stop_run.py``, and at the end the run finishes: each time nothing starts again for
   longer than the restart delay, and after ``stop_run`` not after a restart of the manager either.

No GPU, no native engine and no credential: the bucket is a directory. It is for a machine that
plays nothing else: only its own run is killed, but "nothing is left" looks at every process.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path.cwd()
FILES = ROOT / ".tmp/rehearsal"
RUN = ROOT / ".tmp/runs/rehearsal"
KEY = "rehearsal"
GENERATIONS = 12
WAIT = 420.0
#: The two command lines of the trial's kill step.
LOOP = r"^[^ ]*python[^ ]* -m areneon_ml.loop run "
LEFT = r"[a]reneon_ml|[p]lay-generation|[w]ave-worker"
START = [
    *(".venv/bin/python", "-m", "scripts.start_run", "--config", ".tmp/rehearsal/run.json"),
    *("--limits", ".tmp/rehearsal/limits.json", "--run-dir", ".tmp/runs/rehearsal"),
    *("--generations", str(GENERATIONS)),
]
BUCKET = ["--bucket", "a-stand-in"]
ARCHIVE = "packages/team-dataset/scripts/run-archive.ts"
UNIT = "areneon-run"
STAND_IN = ROOT / "packages/team-dataset/test/stand-in-bucket.ts"
#: The run that changes its machine.
MOVED = "moved"
MOVED_RUN = ROOT / ".tmp/runs/moved"
MOVED_END = 30
#: Longer than the restart delays of the two services.
QUIET = 75.0


def sh(*argv: str, **env: str) -> str:
    done = subprocess.run(
        argv, check=False, env={**os.environ, **env}, capture_output=True, text=True
    )
    if done.returncode != 0:
        raise SystemExit(f"{' '.join(argv[:4])} ended with {done.returncode}: {done.stderr}")
    return done.stdout


def say(text: str) -> None:
    print(f"rehearsal: {text}", flush=True)


def until(what: str, true: Callable[[], bool], seconds: float = WAIT) -> None:
    end = time.monotonic() + seconds
    while not true():
        if time.monotonic() > end:
            raise SystemExit(f"rehearsal: waited too long for: {what}")
        time.sleep(0.5)
    say(what)


def write_files() -> None:
    installed = json.loads((ROOT / ".tmp/run-host/installed.json").read_text())
    os.environ["PATH"] = f"{installed['node_bin']}:{os.environ['PATH']}"
    record = json.loads((ROOT / "config/regulation/active.json").read_text())
    name = record["format_id"]
    dataset = f"fixtures/teams/{name}/datasets/fixtures-v1"
    script = "packages/team-dataset/scripts/dataset-hash.ts"
    digest = sh("node", script, "--dir", dataset, "--format", name).strip()
    tiny = "fixtures/contracts/v1/training-run-config/valid/tiny.json"
    config: dict[str, Any] = json.loads((ROOT / tiny).read_text())
    config["format_id"], config["seeds"]["run_key"] = name, KEY
    config["generation"]["excluded_abilities"] = []
    config["team_dataset"] = {"path": dataset, "dataset_hash": digest}
    limits = {
        **{"format": "run-limits/1", "run_key": KEY, "max_hours": 1},
        **{"max_generations": GENERATIONS, "calibration_generation": GENERATIONS},
        **{"calibration_seconds": 600, "calibration_permille": 1300, "clip_ppm": 1000000},
        # Never reached: a tiny network after a few games may well be flat (see `health`).
        **{"kl_ppm": 1000000, "forfeit_ppm": 1000000, "collapse_generations": [GENERATIONS + 1]},
        **{"disk_used_permille": 990, "max_unpushed_generations": GENERATIONS + 1},
        **{"plateau_every": GENERATIONS + 1, "plateau_games": 2, "plateau_score_ppm": 1},
        "plateau_results": 1,
    }
    FILES.mkdir(parents=True, exist_ok=True)
    (FILES / "run.json").write_text(json.dumps(config))
    (FILES / "limits.json").write_text(json.dumps(limits))


class Loop:
    """The container's restart loop."""

    def __init__(self) -> None:
        script = ROOT / "docs/run-watchdog.md"
        text = script.read_text().split("nohup setsid bash -c '", 1)[1].split("' > /dev/null", 1)[0]
        self.text = text.replace("<the start command>", " ".join(START))
        assert self.text != text
        self.child: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        with (FILES / "supervisor.log").open("wb") as log:
            self.child = subprocess.Popen(
                ["bash", "-c", self.text], stdout=log, stderr=log, start_new_session=True
            )

    def ended(self) -> bool:
        assert self.child is not None
        code = self.child.poll()
        if code not in (None, 0):
            raise SystemExit(f"rehearsal: the restart loop ended with {code}")
        return code == 0

    def reboot(self) -> None:
        """A container that is restarted needs its loop started again by hand."""


class Systemd:
    """The service of the account."""

    def __init__(self) -> None:
        text = (ROOT / "docs/run-watchdog.md").read_text().split("```ini\n", 1)[1]
        unit = text.split("```", 1)[0]
        words = " ".join(START[1:])
        unit = unit.replace("%h/areneon", str(ROOT)).replace("<the options above>", "")
        lines = [
            f"ExecStart={ROOT}/.venv/bin/python {words}" if line.startswith("ExecStart=") else line
            for line in unit.splitlines()
        ]
        folder = Path.home() / ".config/systemd/user"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{UNIT}.service").write_text("\n".join(lines) + "\n")
        os.environ.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")

    def start(self) -> None:
        sh("sudo", "loginctl", "enable-linger", getpass.getuser())
        until("the account's service manager runs", self.manager_runs, 60)
        sh("systemctl", "--user", "daemon-reload")
        sh("systemctl", "--user", "enable", "--now", UNIT)

    @staticmethod
    def manager_runs() -> bool:
        argv = ["systemctl", "--user", "show-environment"]
        return subprocess.run(argv, check=False, capture_output=True).returncode == 0

    def ended(self) -> bool:
        shown = sh("systemctl", "--user", "show", UNIT, "--property=ActiveState,Result")
        if "ActiveState=failed" in shown:
            raise SystemExit(f"rehearsal: the service failed: {shown}")
        return "ActiveState=inactive" in shown and "Result=success" in shown

    def reboot(self) -> None:
        before = watchdog()
        sh("sudo", "systemctl", "restart", f"user@{os.getuid()}.service")
        until("the service came back by itself", lambda: restarted(before))


def watchdog() -> int:
    try:
        return int(json.loads(Path(f"{RUN}.watch/watch.json").read_text())["pid"])
    except (OSError, ValueError, KeyError):
        return 0


def restarted(before: int) -> bool:
    now = watchdog()
    return now not in (0, before) and Path(f"/proc/{now}").exists()


def measured(generation: int) -> bool:
    return (RUN / f"metrics/g{generation:06d}.json").is_file()


def played(supervisor: Loop | Systemd, generation: int) -> bool:
    """Whether the generation is there; a supervisor that gave up ends the rehearsal."""
    if measured(generation):
        return True
    if supervisor.ended():
        raise SystemExit("rehearsal: the run ended before its last generation")
    return False


def processes(pattern: str) -> list[str]:
    argv = ["pgrep", "-f", "--", pattern]
    return subprocess.run(argv, check=False, capture_output=True, text=True).stdout.split()


def own_loops() -> list[int]:
    """The training loops of this rehearsal's own run directory, and of no other run."""
    found = []
    for pid in processes(LOOP):
        try:
            words = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if str(RUN).encode() in words:
            found.append(int(pid))
    return found


def kills(supervisor: Loop | Systemd) -> None:
    supervisor.start()
    until("generation 1 is committed", lambda: played(supervisor, 1))
    before = watchdog()
    loops = own_loops()
    os.kill(before, signal.SIGKILL)
    until("the killed watchdog was started again", lambda: restarted(before))
    if set(loops) & set(own_loops()):
        raise SystemExit("rehearsal: the run of the killed watchdog is still there")
    until("generation 2 is committed", lambda: played(supervisor, 2))
    before = watchdog()
    for pid in own_loops():
        os.kill(pid, signal.SIGKILL)
    until("nothing of the killed loop is left", lambda: processes(LEFT) == [str(before)], 29)
    until("the watchdog started the run again", lambda: own_loops() != [])
    if watchdog() != before:
        raise SystemExit("rehearsal: the watchdog did not outlive its run")
    until("generation 3 is committed", lambda: played(supervisor, 3))
    supervisor.reboot()
    until(f"generation {GENERATIONS} is committed", lambda: played(supervisor, GENERATIONS))
    until("the supervisor ended", supervisor.ended, 120)
    if processes(LEFT):
        raise SystemExit("rehearsal: the finished run left processes behind")
    if Path(f"{RUN}.watch/stop.json").exists():
        raise SystemExit("rehearsal: the watchdog stopped the run")


def health() -> None:
    """The collapse check can be made on this machine; what it says of so small a network is no
    verdict on the machine, so an alarm (1) passes and a check that cannot be made (2) does not."""
    argv = [".venv/bin/python", "-m", "areneon_ml.inspector.checkpoint_health"]
    argv += ["--run-dir", str(RUN), "--generation", str(GENERATIONS)]
    done = subprocess.run(argv, check=False, capture_output=True, text=True)
    if done.returncode not in (0, 1) or not done.stdout.startswith(f"generation {GENERATIONS} "):
        raise SystemExit(f"rehearsal: the collapse check could not be made: {done.stderr}")
    say(f"the collapse check was made:\n{done.stdout}")


def stand_in() -> dict[str, str]:
    """A machine's credentials, and what makes its bucket a directory."""
    return {
        "STAND_IN_BUCKET": str(FILES / "bucket"),
        "AWS_ACCESS_KEY_ID": "standin" * 3,
        "AWS_SECRET_ACCESS_KEY": "standin" * 6,
        "AWS_ENDPOINT_URL": f"https://{'0' * 32}.r2.cloudflarestorage.com",
        "AWS_DEFAULT_REGION": "auto",
        "NODE_OPTIONS": f"--import={STAND_IN}",
    }


def results() -> None:
    program = ["node", ARCHIVE]

    def archive(*words: str) -> dict[str, Any]:
        found: dict[str, Any] = json.loads(
            sh(*program, *words, *BUCKET, **stand_in()).splitlines()[-1]
        )
        say(f"{words[0]}: {json.dumps(found)[:300]}")
        return found

    run = ["--run-dir", str(RUN)]
    assert archive("check", *run)["delete_denied"] is True
    archive("push", *run, "--follow", "--until-generation", str(GENERATIONS))
    assert archive("release", *run)["release"] is True
    home = FILES / "home"
    assert archive("pull", "--run-key", KEY, "--out", str(home), "--slim")["slim"] is True
    names = ["run-config.json", f"metrics/g{GENERATIONS:06d}.json"]
    names += [f"generations/g{GENERATIONS:06d}/manifest.json"]
    for name in names:
        there, here = ((d / name).read_bytes() for d in (RUN, home))
        assert hashlib.sha256(there).digest() == hashlib.sha256(here).digest(), name
    say("the slim copy holds the run's own records")


def publish() -> str:
    """Publish the second run as its owner does at home; the manifest hash."""
    config = json.loads((FILES / "run.json").read_text())
    dataset = config["team_dataset"]["path"]
    config["seeds"]["run_key"] = MOVED
    config["team_dataset"]["path"] = f".tmp/inputs/{MOVED}/dataset"
    limits = json.loads((FILES / "limits.json").read_text()) | {
        **{"run_key": MOVED, "max_generations": MOVED_END, "calibration_generation": MOVED_END},
        **{"collapse_generations": [MOVED_END + 1], "plateau_every": MOVED_END + 1},
        "max_unpushed_generations": MOVED_END + 1,
    }
    (FILES / "moved.json").write_text(json.dumps(config))
    (FILES / "limits-moved.json").write_text(json.dumps(limits))
    commit = sh("git", "rev-parse", "HEAD").strip()
    argv = ["node", "packages/team-dataset/scripts/run-inputs.ts", "publish", *BUCKET]
    argv += ["--run-config", str(FILES / "moved.json"), "--dataset-dir", dataset]
    argv += ["--commit", commit, "--generations", str(MOVED_END)]
    argv += ["--limits", str(FILES / "limits-moved.json"), "--", "--load-processes", "1"]
    found: dict[str, Any] = json.loads(sh(*argv, **stand_in()).splitlines()[-1])
    return str(found["manifest_hash"])


class Machine:
    """A machine that knows no more than the command of the checklist and its two credentials."""

    def __init__(self, pin: str, services: bool) -> None:
        self.services = services
        self.children: list[subprocess.Popen[bytes]] = []
        self.argv = [".venv/bin/python", "-m", "scripts.continue_run", "--run-key", MOVED]
        self.argv += ["--manifest-hash", pin, "--credentials", str(FILES)]
        self.argv += ["--inputs-bucket", "a-stand-in", "--results-bucket", "a-stand-in"]
        self.argv += [] if services else ["--no-service"]
        made = stand_in()
        text = "".join(f"{n}='{value}'\n" for n, value in made.items() if n.startswith("AWS_"))
        self.bucket = {n: value for n, value in made.items() if not n.startswith("AWS_")}
        if services:
            self.give_bucket()
        for which in ("inputs", "results"):
            path = FILES / f"{which}-{MOVED}.env"
            path.write_text(text)
            path.chmod(0o600)

    def give_bucket(self) -> None:
        words = [f"{n}={value}" for n, value in self.bucket.items()]
        sh("systemctl", "--user", "set-environment", *words)

    def ask(self) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, **self.bucket}
        done = subprocess.run(self.argv, check=False, env=env, capture_output=True, text=True)
        say(f"continue_run ended with {done.returncode}:\n{done.stderr}")
        return done

    def go(self) -> str:
        done = self.ask()
        if done.returncode != 0:
            raise SystemExit("rehearsal: the run was not started")
        if not self.services:
            made = json.loads(done.stdout)
            self.spawn(made["run"])
            until("the run has begun", (MOVED_RUN / "run-config.json").exists)
            self.spawn(made["push"])
        return done.stderr

    def spawn(self, argv: list[str]) -> None:
        with (FILES / f"moved-{len(self.children)}.log").open("wb") as log:
            self.children.append(
                subprocess.Popen(
                    argv,
                    env={**os.environ, **self.bucket},
                    stdout=log,
                    stderr=log,
                    start_new_session=True,
                )
            )

    def ended(self) -> bool:
        """Whether the run and its push ended well; one that failed ends the rehearsal."""
        if self.services:
            shown = [
                sh("systemctl", "--user", "show", unit, "--property=ActiveState,Result")
                for unit in self.units()
            ]
            if any("ActiveState=failed" in text for text in shown):
                raise SystemExit(f"rehearsal: a service failed: {shown}")
            return all("ActiveState=inactive" in t and "Result=success" in t for t in shown)
        codes = [child.poll() for child in self.children]
        if any(codes):
            raise SystemExit(f"rehearsal: the run or its push ended with {codes}")
        return all(code == 0 for code in codes)

    @staticmethod
    def units() -> list[str]:
        return [f"areneon-run-{MOVED}.service", f"areneon-push-{MOVED}.service"]

    def lose(self) -> None:
        """Nothing of the machine is left; its run is put aside, for it comes back later."""
        if self.services:
            sh("systemctl", "--user", "kill", "--signal=KILL", *self.units())
            sh("systemctl", "--user", "disable", "--now", *self.units())
            for unit in self.units():
                (Path.home() / ".config/systemd/user" / unit).unlink()
        for child in self.children:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        self.children = []
        until("nothing of the lost machine runs", lambda: processes(LEFT) == [], 60)
        put_aside("old")
        shutil.rmtree(ROOT / ".tmp/inputs" / MOVED)


def moved_watchdog() -> int:
    try:
        return int(json.loads(Path(f"{MOVED_RUN}.watch/watch.json").read_text())["pid"])
    except (OSError, ValueError, KeyError):
        return 0


def plays(machine: Machine, before: int) -> bool:
    """Whether another watchdog than ``before`` lives; a service that gave up ends the rehearsal."""
    machine.ended()
    now = moved_watchdog()
    return now not in (0, before) and Path(f"/proc/{now}").exists()


def stays_quiet(what: str, units: list[str]) -> None:
    """Nothing of the run starts for longer than the restart delay."""
    until(f"the run has ended: {what}", lambda: processes(LEFT) == [], 60)
    shown = [
        "systemctl",
        "--user",
        "show",
        "--property=ActiveState,NRestarts,ExecMainStartTimestamp",
    ]
    before = sh(*shown, *units)
    end = time.monotonic() + QUIET
    while time.monotonic() < end:
        if processes(LEFT) or sh(*shown, *units) != before:
            raise SystemExit(f"rehearsal: something started again: {what}")
        time.sleep(1)
    if "activ" in before.replace("inactive", ""):
        raise SystemExit(f"rehearsal: a service is not at rest: {what}: {before}")
    say(f"nothing started again for {QUIET:.0f} s: {what}")


def crash_and_stops(machine: Machine) -> None:
    """A crash comes back; a deliberate end does not."""
    run, push = machine.units()
    until("the second run plays", lambda: plays(machine, 0))
    until("its first generation is in the bucket", lambda: stored() > 0)
    before = moved_watchdog()
    os.kill(before, signal.SIGKILL)
    until("the crashed run came back by itself", lambda: plays(machine, before))
    os.kill(moved_watchdog(), signal.SIGTERM)
    stays_quiet("its watchdog was ended by kill", [run])
    before = moved_watchdog()
    machine.go()
    until("the one command goes on with it", lambda: plays(machine, before))
    done = subprocess.run(
        [".venv/bin/python", "-m", "scripts.stop_run", "--run-key", MOVED],
        check=False,
        capture_output=True,
        text=True,
    )
    say(f"stop_run ended with {done.returncode}:\n{done.stderr}")
    if done.returncode != 0:
        raise SystemExit("rehearsal: the run was not stopped")
    newest = len(list((MOVED_RUN / "generations").glob("g[0-9]*")))
    assert stored() >= newest - 1  # the newest may have been stopped before its metrics
    stays_quiet("stop_run", [run, push])
    sh("sudo", "systemctl", "restart", f"user@{os.getuid()}.service")
    until("the account's service manager runs", Systemd.manager_runs, 60)
    machine.give_bucket()
    stays_quiet("stop_run, and the machine restarted", [run, push])
    before = moved_watchdog()
    machine.go()
    until("the one command goes on with it again", lambda: plays(machine, before))


def put_aside(name: str) -> None:
    (FILES / name).mkdir()
    for path in MOVED_RUN.parent.glob(f"{MOVED}*"):
        path.rename(FILES / name / path.name)


def stored() -> int:
    """How many generations of the second run the stand-in bucket holds."""
    return len(list((FILES / "bucket/results" / MOVED / "generations").glob("*.json")))


def moved(services: bool) -> None:
    machine = Machine(publish(), services)
    assert "starts from the beginning" in machine.go()
    if services:
        crash_and_stops(machine)
    until("two generations are in the bucket", lambda: stored() > 1 or machine.ended())
    machine.lose()
    held = stored()
    if held > MOVED_END:
        raise SystemExit("rehearsal: the run ended before its machine was lost")
    assert f"goes on after {held} generations pulled" in machine.go()
    until("the run and its push ended on the new machine", machine.ended)
    if services:
        stays_quiet("the run is finished", machine.units())
    assert stored() == MOVED_END + 1
    assert (MOVED_RUN / f"metrics/g{MOVED_END:06d}.json").is_file()
    put_aside("new")
    for path in (FILES / "old").iterdir():
        path.rename(MOVED_RUN.parent / path.name)
    late = machine.ask()
    if late.returncode != 2 or "another machine went on with it" not in late.stderr:
        raise SystemExit("rehearsal: the first machine was not refused when it came back")
    say("a new machine ended the run, and the first one was refused when it came back")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--supervisor", choices=("loop", "systemd"), required=True)
    args = parser.parse_args()
    write_files()
    kills(Loop() if args.supervisor == "loop" else Systemd())
    health()
    results()
    moved(services=args.supervisor == "systemd")
    return 0


if __name__ == "__main__":
    sys.exit(main())
