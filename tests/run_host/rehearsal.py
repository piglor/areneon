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
   slim pull elsewhere gives back the same records.

No GPU, no native engine and no credential: the bucket is a directory. It is for a machine that
plays nothing else: only its own run is killed, but "nothing is left" looks at every process.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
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


def results() -> None:
    stand_in = {
        "STAND_IN_BUCKET": str(FILES / "bucket"),
        "AWS_ACCESS_KEY_ID": "standin" * 3,
        "AWS_SECRET_ACCESS_KEY": "standin" * 6,
        "AWS_ENDPOINT_URL": f"https://{'0' * 32}.r2.cloudflarestorage.com",
        "AWS_DEFAULT_REGION": "auto",
    }
    program = ["node", "--import", "./packages/team-dataset/test/stand-in-bucket.ts", ARCHIVE]

    def archive(*words: str) -> dict[str, Any]:
        found: dict[str, Any] = json.loads(
            sh(*program, *words, *BUCKET, **stand_in).splitlines()[-1]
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--supervisor", choices=("loop", "systemd"), required=True)
    args = parser.parse_args()
    write_files()
    kills(Loop() if args.supervisor == "loop" else Systemd())
    health()
    results()
    return 0


if __name__ == "__main__":
    sys.exit(main())
