"""The run's one play session (``loop.play_session``) and the player that keeps it.

The "node" here is the Python interpreter and the "play script" a Python program that speaks the
``generation-session/1`` lines, so the process handling is real and the engine is not needed; the
real script's side is tested in ``packages/showdown-bridge`` and end to end in
``training-loop.python.test.ts``.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from areneon_ml.loop import play_session
from areneon_ml.loop.native_run import NativeRequest
from areneon_ml.loop.play import NodePlayer, PlayError, PlayRequest, SessionSlot, kill_group
from areneon_ml.loop.play_session import PlaySession, SessionGeneration

SCRIPTS = "packages/showdown-bridge/scripts"

#: A play script for both modes. ``CONTROL`` (a JSON file read at every request) can say: ``fail``
#: (generation -> exit code), ``die`` (a generation at which the process exits without a word),
#: ``hang`` (a generation that never ends), ``other_end`` (a generation answered as another one),
#: ``usage`` (print a resource_usage line).
SCRIPT = r"""
import json, os, sys, time
CONTROL = "@CONTROL@"
args = sys.argv[1:]
with open("@PIDS@", "a") as pids:
    pids.write(f"{os.getpid()}\n")
with open("@ARGV@", "a") as record:
    record.write(json.dumps(args) + "\n")

def control():
    return json.load(open(CONTROL)) if os.path.exists(CONTROL) else {}

def play(generation, preview, battle, policy_id, out, native):
    plan = control()
    key = str(generation)
    os.makedirs(out, exist_ok=True)
    body = {"generation": generation, "preview": preview, "battle": battle,
            "policy_id": policy_id, "native": native}
    with open(os.path.join(out, "generation.json"), "w") as f:
        json.dump(body, f, sort_keys=True)
    if "usage" in plan:
        print(json.dumps({"resource_usage": plan["usage"]}), flush=True)
    print(f"played {generation}", flush=True)
    sys.stderr.write(f"stderr of {generation}\n")
    sys.stderr.flush()
    if key in plan.get("hang", []):
        time.sleep(60)
    if key in plan.get("die", []):
        os._exit(7)
    return plan.get("fail", {}).get(key, 0), plan

if "--session" not in args:
    flag = lambda name: args[args.index(name) + 1]
    native = flag("--native-state") if "--native-state" in args else None
    code, _ = play(int(flag("--generation")), flag("--preview"), flag("--battle"),
                   flag("--policy-id"), flag("--out"), native)
    sys.exit(code)

print(json.dumps({"kind": "session", "format": "generation-session/1"}), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    if request["kind"] == "end":
        break
    if request["kind"] == "reload":
        with open("@RELOADS@", "a") as record:
            record.write(line)
        continue
    code, plan = play(request["generation"], request["preview"], request["battle"],
                      request["policy_id"], request["out"], request.get("native_state"))
    shown = plan.get("other_end", {}).get(str(request["generation"]), request["generation"])
    print(json.dumps({"kind": "generation_end", "generation": shown, "code": code}), flush=True)
    if code != 0:
        sys.exit(code)
"""


class Rig:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.control = tmp_path / "control.json"
        self.pids = tmp_path / "pids.txt"
        self.argv = tmp_path / "argv.txt"
        scripts = tmp_path / SCRIPTS
        scripts.mkdir(parents=True, exist_ok=True)
        text = (
            SCRIPT.replace("@CONTROL@", str(self.control))
            .replace("@PIDS@", str(self.pids))
            .replace("@ARGV@", str(self.argv))
            .replace("@RELOADS@", str(tmp_path / "reloads.txt"))
        )
        (scripts / "play-generation.ts").write_text(text)
        self.player = NodePlayer(
            repo=tmp_path,
            node=sys.executable,
            node_flags=(),  # Python stands in for Node
            worker_python="/venv/python",
            run_dir=tmp_path / "run",
            config_path=tmp_path / "run" / "run-config.json",
            engine_data=tmp_path / "data.json",
            encoder_version="enc1:x",
            memory_guard=False,
            session=True,
        )

    def say(self, **plan: Any) -> None:
        self.control.write_text(json.dumps(plan))

    def request(self, generation: int, out: Path | None = None, **kw: Any) -> PlayRequest:
        return PlayRequest(
            generation,
            "policy:abc",
            "p" * 64,
            "b" * 64,
            out or self.tmp / f"out{generation}",
            **kw,
        )

    def starts(self) -> int:
        return len(self.pids.read_text().split()) if self.pids.exists() else 0

    def first_session_pid(self) -> int:
        return int(self.pids.read_text().split()[0])


@pytest.fixture
def rig(tmp_path: Path) -> Iterator[Rig]:
    found = Rig(tmp_path)
    yield found
    found.player.close()  # a test that failed leaves no session (or SIGTERM handler) behind


def files_of(directory: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(directory)): p.read_bytes()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def pid_gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def wait_gone(pid: int) -> bool:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if pid_gone(pid):
            return True
        time.sleep(0.05)
    return False


# -- persistent equals fresh -----------------------------------------------------------


def test_a_persistent_session_writes_the_bytes_of_a_fresh_process_for_each_generation(
    rig: Rig,
) -> None:
    fresh = replace(rig.player, session=False, slot=SessionSlot())
    for generation in (1, 2, 3):
        fresh.play(rig.request(generation, rig.tmp / "fresh" / str(generation)))
    assert rig.starts() == 3  # one process for each generation
    rig.pids.unlink()
    for generation in (1, 2, 3):
        rig.player.play(rig.request(generation, rig.tmp / "kept" / str(generation)))
    assert rig.starts() == 1  # one process for the run
    rig.player.close()
    assert files_of(rig.tmp / "kept") == files_of(rig.tmp / "fresh")
    assert files_of(rig.tmp / "kept")  # and there is something to compare


def test_a_native_generation_sends_its_three_fields_and_the_run_flags_once(rig: Rig) -> None:
    native = NativeRequest(rig.tmp / "state.json", rig.tmp / "sum.json", "routed:x", True, 4)
    rig.player.play(rig.request(1, native=native))
    rig.player.play(rig.request(2, native=native))
    rig.player.close()
    (argv,) = (json.loads(line) for line in rig.argv.read_text().splitlines())
    assert "--session" in argv
    assert argv[argv.index("--native-wave") :][:3] == ["--native-wave", "--native-routed", "4"]
    for forbidden in ("--generation", "--preview", "--native-state", "--out", "--policy-id"):
        assert forbidden not in argv  # a request carries these
    written = json.loads((rig.tmp / "out2" / "generation.json").read_text())
    assert written["native"] == str(rig.tmp / "state.json")


def test_the_session_command_carries_the_operational_flags_like_the_one_shot_one(
    rig: Rig,
) -> None:
    chosen = replace(
        rig.player,
        slot=SessionSlot(),
        policy_workers=3,
        game_processes=2,
        profile=True,
        batch_seam=True,
        max_concurrent_starts=1,
    )
    chosen.play(rig.request(1))
    chosen.close()
    (argv,) = (json.loads(line) for line in rig.argv.read_text().splitlines())
    for expected in (
        ["--policy-workers", "3"],
        ["--game-processes", "2"],
        ["--max-concurrent-starts", "1"],
        ["--worker-python", "/venv/python"],
    ):
        at = argv.index(expected[0])
        assert argv[at : at + 2] == expected
    assert "--profile" in argv
    assert "--batch-seam" in argv


def test_the_node_heap_cap_goes_before_the_session_script_only(rig: Rig) -> None:
    capped = replace(rig.player, slot=SessionSlot(), node_heap_mb=512)
    command = capped._session_command(rig.request(1))
    assert command[1:3] == [
        "--max-old-space-size=512",
        str(rig.tmp / SCRIPTS / "play-generation.ts"),
    ]
    assert command.count("--max-old-space-size=512") == 1
    flagged = replace(capped, node_flags=("--a-flag",))._session_command(rig.request(1))
    assert flagged[1:3] == ["--a-flag", "--max-old-space-size=512"]


def test_what_the_script_reports_about_its_processes_is_kept_for_each_generation(
    rig: Rig,
) -> None:
    rig.say(usage={"game_process_peak_rss_bytes": 5, "policy_worker_peak_rss_bytes": 6})
    rig.player.play(rig.request(1))
    assert rig.player.resource_usage == {"game_process": 5, "policy_worker": 6}
    rig.say()
    rig.player.play(rig.request(2))
    assert rig.player.resource_usage == {}  # cleared for each generation
    rig.player.close()


def test_a_gpu_inference_run_keeps_the_process_for_each_generation(rig: Rig) -> None:
    chosen = replace(rig.player, slot=SessionSlot(), gpu_inference=True)
    chosen.play(rig.request(1))
    chosen.play(rig.request(2))
    assert rig.starts() == 2
    assert chosen.slot.session is None
    chosen.close()  # nothing to close


def test_the_native_flags_of_a_session_are_the_runs_and_cannot_change(rig: Rig) -> None:
    native = NativeRequest(rig.tmp / "state.json", rig.tmp / "sum.json", "routed:x", True, 4)
    rig.player.play(rig.request(1, native=native))
    with pytest.raises(PlayError, match="other native flags"):
        rig.player.play(rig.request(2))
    rig.player.close()


# -- failure closes the session --------------------------------------------------------


def test_the_next_pair_is_sent_ahead_only_to_a_session_that_is_up(rig: Rig) -> None:
    rig.player.reload(1, "p", "b")  # no session yet: its first generation loads its own pair
    assert rig.starts() == 0
    rig.player.play(rig.request(1))
    rig.player.reload(2, "p" * 64, "b" * 64)
    rig.player.play(rig.request(2))
    sent = [json.loads(line) for line in (rig.tmp / "reloads.txt").read_text().splitlines()]
    assert sent == [{"kind": "reload", "generation": 2, "preview": "p" * 64, "battle": "b" * 64}]


def test_a_session_that_is_gone_is_the_next_generations_failure_not_the_reloads(rig: Rig) -> None:
    rig.player.play(rig.request(1))
    session = rig.player.slot.session
    assert session is not None
    child = session._child
    assert child is not None

    class Broken:
        def write(self, _text: str) -> None:
            raise BrokenPipeError

    pipe, child.stdin = child.stdin, cast("Any", Broken())
    session.reload(2, "p", "b")  # the process lives, its input does not
    child.stdin = pipe
    child.kill()
    child.wait()
    session.reload(2, "p", "b")
    with pytest.raises(PlayError, match=r"(?s)is not running.*stderr of 1"):  # with its last words
        rig.player.play(rig.request(2))


def test_a_generation_that_fails_kills_the_session_and_it_is_not_restarted(rig: Rig) -> None:
    rig.player.play(rig.request(1))
    rig.say(fail={"2": 1})
    with pytest.raises(PlayError, match=r"(?s)generation 2 failed \(exit 1\).*stderr of 2") as e:
        rig.player.play(rig.request(2))
    assert "stderr of 1" not in str(e.value)  # the tail is the failing generation's own
    rig.say()
    with pytest.raises(PlayError, match="not running"):
        rig.player.play(rig.request(3))
    assert rig.starts() == 1  # no new process: the driver stops, a new driver starts one
    rig.player.close()


def test_a_session_that_dies_in_a_generation_is_a_play_error_with_its_stderr(rig: Rig) -> None:
    rig.say(die=["1"])
    with pytest.raises(PlayError, match=r"ended during generation 1 \(exit 7\).*stderr of 1"):
        rig.player.play(rig.request(1))
    rig.player.close()


def test_a_generation_past_its_time_limit_kills_the_session(rig: Rig) -> None:
    rig.say(hang=["1"])
    timed = replace(rig.player, slot=SessionSlot(), generation_timeout_s=1.0)
    with pytest.raises(PlayError, match="time limit of 1 s during generation 1"):
        timed.play(rig.request(1))
    assert wait_gone(rig.first_session_pid())
    timed.close()


def test_a_generation_end_for_another_generation_is_refused(rig: Rig) -> None:
    rig.say(other_end={"1": 9})
    with pytest.raises(PlayError, match="ended generation 9"):
        rig.player.play(rig.request(1))
    assert wait_gone(rig.first_session_pid())


def test_an_interrupt_in_a_generation_kills_the_session_and_propagates(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.player.play(rig.request(1))
    pid = rig.first_session_pid()
    session = rig.player.slot.session
    assert session is not None

    def interrupted(*_a: Any, **_k: Any) -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr(session._lines, "get", interrupted)
    with pytest.raises(KeyboardInterrupt):
        rig.player.play(rig.request(2))
    assert wait_gone(pid)


def test_a_session_that_cannot_start_is_a_play_error(rig: Rig) -> None:
    with pytest.raises(PlayError, match="cannot start"):
        PlaySession([str(rig.tmp / "missing")]).start()


def test_a_session_that_ends_before_its_first_line_is_a_play_error(rig: Rig) -> None:
    session = PlaySession([sys.executable, "-c", "import sys; sys.stderr.write('boom'); exit(3)"])
    with pytest.raises(PlayError, match=r"ended during start \(exit 3\): boom"):
        session.start()


def test_a_session_that_prints_another_first_line_is_refused_and_killed(rig: Rig) -> None:
    session = PlaySession(
        [sys.executable, "-c", "print('hello', flush=True); import time; time.sleep(60)"]
    )
    with pytest.raises(PlayError, match="did not print its session line"):
        session.start()
    assert not session.alive


def test_a_session_that_never_starts_is_killed_after_its_start_limit(rig: Rig) -> None:
    session = PlaySession([sys.executable, "-c", "import time; time.sleep(60)"], start_wait_s=0.5)
    with pytest.raises(PlayError, match=r"time limit of 0\.5 s during start and was killed"):
        session.start()
    assert not session.alive


def test_a_session_cannot_be_started_twice_or_played_before_it_starts(rig: Rig) -> None:
    session = PlaySession([sys.executable, "-c", "print('x')"])
    with pytest.raises(PlayError, match="not running"):
        session.play(SessionGeneration(1, "p", "b", "x", "o"))
    ok = PlaySession(
        [
            sys.executable,
            "-c",
            "import json,sys;"
            "print(json.dumps({'kind':'session','format':'generation-session/1'}),flush=True);"
            "sys.stdin.read()",
        ]
    )
    ok.start()
    with pytest.raises(PlayError, match="already started"):
        ok.start()
    ok.close()
    ok.close()  # closing again does nothing
    assert not ok.alive


def test_a_closed_stdin_in_a_generation_is_a_play_error(rig: Rig) -> None:
    session = PlaySession(
        [
            sys.executable,
            "-c",
            "import json,os;"
            "print(json.dumps({'kind':'session','format':'generation-session/1'}),flush=True);"
            "os.close(0)",
        ]
    )
    session.start()
    deadline = time.monotonic() + 10
    while session.alive and time.monotonic() < deadline:
        time.sleep(0.05)
    session._child.stdin.close()  # type: ignore[union-attr]  # a write now fails
    with pytest.raises(PlayError, match=r"not running|cannot send"):
        session.play(SessionGeneration(1, "p", "b", "x", "o"))


def test_a_broken_pipe_in_a_generation_is_a_play_error(rig: Rig) -> None:
    session = PlaySession(
        [
            sys.executable,
            "-c",
            "import json,os,time;"
            "print(json.dumps({'kind':'session','format':'generation-session/1'}),flush=True);"
            "os.close(0);time.sleep(60)",
        ]
    )
    session.start()
    time.sleep(0.3)
    with pytest.raises(PlayError, match="cannot send generation 1"):
        session.play(SessionGeneration(1, "p", "b", "x", "o"))
    assert not session.alive


def test_close_kills_a_session_that_does_not_leave(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(play_session, "CLOSE_WAIT_S", 0.3)
    session = PlaySession(
        [
            sys.executable,
            "-c",
            "import json,time;"
            "print(json.dumps({'kind':'session','format':'generation-session/1'}),flush=True);"
            "time.sleep(60)",
        ]
    )
    session.start()
    started = time.monotonic()
    session.close()
    assert time.monotonic() - started < 30
    assert not session.alive


def test_a_session_ended_by_the_run_leaves_no_process(rig: Rig) -> None:
    rig.player.play(rig.request(1))
    pid = rig.first_session_pid()
    rig.player.close()
    assert wait_gone(pid)
    assert rig.player.slot.session is None


# -- a stopped driver ends its session ----------------------------------------------------


def test_a_killed_driver_leaves_a_session_that_ends_when_its_input_closes(rig: Rig) -> None:
    """A driver killed alone leaves a session whose closed stdin ends it."""
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            f"import sys; sys.path[:0] = [{str(Path(play_session.__file__).parents[2])!r}];"
            "from areneon_ml.loop.play_session import PlaySession;"
            f"s = PlaySession([sys.executable, {str(rig.tmp / SCRIPTS / 'play-generation.ts')!r},"
            "'--session']); s.start(); print('ready', flush=True);"
            "import time; time.sleep(60)",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert child.stdout is not None
    assert child.stdout.readline().strip() == "ready"
    session_pid = rig.first_session_pid()
    child.kill()
    child.wait()
    assert wait_gone(session_pid)


def test_close_kills_a_session_that_stopped_reading_its_input(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(play_session, "CLOSE_WAIT_S", 0.3)
    session = PlaySession(
        [
            sys.executable,
            "-c",
            "import json,os,time;"
            "print(json.dumps({'kind':'session','format':'generation-session/1'}),flush=True);"
            "os.close(0);time.sleep(60)",
        ]
    )
    session.start()
    time.sleep(0.3)
    session.close()  # the write of `end` fails: the wait and the kill settle it
    assert not session.alive


TREE = (
    "import json,os,subprocess,sys,time;"
    "g=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);"
    "open(sys.argv[1],'w').write(str(g.pid));"
)
HELLO = "print(json.dumps({'kind':'session','format':'generation-session/1'}),flush=True);"


def tree_session(tmp: Path, then: str) -> tuple[PlaySession, Path]:
    pidfile = tmp / "grandchild.pid"
    return (
        PlaySession([sys.executable, "-c", TREE + HELLO + then, str(pidfile)]),
        pidfile,
    )


def test_a_node_that_exits_by_itself_leaves_nothing_of_its_tree_running(rig: Rig) -> None:
    session, pidfile = tree_session(rig.tmp, "sys.stdin.readline();os._exit(3)")
    session.start()
    grandchild = int(pidfile.read_text())
    with pytest.raises(PlayError, match=r"ended during generation 1 \(exit 3\)"):
        session.play(SessionGeneration(1, "p", "b", "x", "o"))
    assert wait_gone(grandchild)


def test_closing_a_session_whose_node_left_a_child_behind_kills_it(rig: Rig) -> None:
    session, pidfile = tree_session(rig.tmp, "sys.stdin.readline();os._exit(0)")
    session.start()
    grandchild = int(pidfile.read_text())
    session.close()
    assert wait_gone(grandchild)


def test_a_second_sigterm_while_closing_still_kills_the_whole_tree(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, pidfile = tree_session(rig.tmp, "time.sleep(60)")
    session.start()
    grandchild = int(pidfile.read_text())
    child_pid = session._child.pid  # type: ignore[union-attr]

    def stop(_signal: int, _frame: object) -> None:
        raise SystemExit(143)

    before = signal.signal(signal.SIGTERM, stop)
    timer = threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGTERM))
    timer.start()
    try:
        with pytest.raises(SystemExit):
            session.close()  # waits for a Node that ignores `end`; the signal lands here
    finally:
        timer.cancel()
        signal.signal(signal.SIGTERM, before)
    assert wait_gone(child_pid)
    assert wait_gone(grandchild)
    assert not session.alive


def test_the_session_does_not_touch_the_signal_handlers(rig: Rig) -> None:
    before = signal.getsignal(signal.SIGTERM)
    rig.player.play(rig.request(1))
    assert signal.getsignal(signal.SIGTERM) == before
    rig.player.close()
    assert signal.getsignal(signal.SIGTERM) == before


@pytest.mark.parametrize("end", ["'code':False", "'code':'0'", "'code':0.0"])
def test_a_generation_end_whose_code_is_not_the_integer_zero_is_a_failure(
    rig: Rig, end: str
) -> None:
    session = PlaySession(
        [
            sys.executable,
            "-c",
            "import json,sys;" + HELLO + "sys.stdin.readline();"
            f"print(json.dumps({{'kind':'generation_end','generation':1,{end}}}),flush=True);"
            "sys.stdin.read()",
        ]
    )
    session.start()
    with pytest.raises(PlayError, match="failed"):
        session.play(SessionGeneration(1, "p", "b", "x", "o"))
    assert not session.alive


def test_a_generation_end_whose_generation_is_a_boolean_is_refused(rig: Rig) -> None:
    session = PlaySession(
        [
            sys.executable,
            "-c",
            "import json,sys;" + HELLO + "sys.stdin.readline();"
            "print(json.dumps({'kind':'generation_end','generation':True,'code':0}),flush=True);"
            "sys.stdin.read()",
        ]
    )
    session.start()
    with pytest.raises(PlayError, match="ended generation"):
        session.play(SessionGeneration(1, "p", "b", "x", "o"))


def test_the_stderr_file_is_released_and_its_tail_kept_for_the_error(rig: Rig) -> None:
    rig.say(fail={"1": 1})
    with pytest.raises(PlayError, match="stderr of 1"):
        rig.player.play(rig.request(1))
    session = rig.player.slot.session
    assert session is not None
    assert session._stderr.closed
    rig.say()
    clean = replace(rig.player, slot=SessionSlot())
    clean.play(rig.request(1))
    kept = clean.slot.session
    assert kept is not None
    clean.close()
    assert kept._stderr.closed


def test_a_session_that_is_slow_to_start_is_killed_after_its_own_limit(rig: Rig) -> None:
    script = rig.tmp / SCRIPTS / "play-generation.ts"
    script.write_text("import time; time.sleep(60)")
    slow = replace(rig.player, slot=SessionSlot(), session_start_wait_s=0.5)
    with pytest.raises(PlayError, match=r"time limit of 0\.5 s during start"):
        slow.play(rig.request(1))


def test_the_start_limit_follows_the_generation_limit_unless_given(rig: Rig) -> None:
    script = rig.tmp / SCRIPTS / "play-generation.ts"
    script.write_text("import time; time.sleep(60)")
    derived = replace(rig.player, slot=SessionSlot(), generation_timeout_s=0.5)
    with pytest.raises(PlayError, match=r"time limit of 0\.5 s during start"):
        derived.play(rig.request(1))


def bystander(tmp: Path) -> subprocess.Popen[bytes]:
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])


def test_kill_group_leaves_a_process_that_took_a_reaped_childs_pid(rig: Rig) -> None:
    child = subprocess.Popen([sys.executable, "-c", "pass"], text=True)
    child.wait()
    other = bystander(rig.tmp)
    try:
        child.pid = other.pid  # the pid was freed by the reap and an unrelated process got it
        kill_group(child)
        time.sleep(0.3)
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def test_aborting_a_dead_session_again_never_signals_a_reused_pid(rig: Rig) -> None:
    session = PlaySession([sys.executable, "-c", "import sys; sys.exit(3)"])
    with pytest.raises(PlayError, match="ended during start"):
        session.start()  # the failure path has aborted once already
    other = bystander(rig.tmp)
    try:
        session._child.pid = other.pid  # type: ignore[union-attr]
        session.abort()
        session.close()
        time.sleep(0.3)
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def test_the_tree_is_noted_on_a_timer_even_when_the_node_never_goes_quiet(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(play_session, "SNAPSHOT_EVERY_S", 0.3)
    pidfile = rig.tmp / "late.pid"
    script = (
        "import json,os,subprocess,sys,time;" + HELLO + "sys.stdin.readline();"
        "t=time.time();g=None\n"
        "while time.time()-t<1.5:\n"
        "    print('chatter',flush=True);time.sleep(0.05)\n"
        "    if g is None and time.time()-t>0.5:\n"
        "        g=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])\n"
        f"        open({str(pidfile)!r},'w').write(str(g.pid))\n"
        "os._exit(3)"
    )
    session = PlaySession([sys.executable, "-c", script])
    session.start()
    with pytest.raises(PlayError, match="ended during generation 1"):
        session.play(SessionGeneration(1, "p", "b", "x", "o"))
    late = int(pidfile.read_text())
    assert late in session._tree  # noted mid-generation, while Node was still talking
    assert wait_gone(late)


def test_two_generations_can_be_sent_and_are_received_in_the_order_of_sending(rig: Rig) -> None:
    player = replace(rig.player, next_round_early=True)
    first, second = rig.request(1), rig.request(2)
    player.send(first)
    player.send(second)
    session = player.slot.session
    assert session is not None
    assert session.busy
    with pytest.raises(PlayError, match="generation 2 is not the next one"):
        player.receive(second)
    player.receive(first)
    assert session.busy
    player.receive(second)
    assert not session.busy
    assert rig.starts() == 1
    assert "--next-round-early" in rig.argv.read_text()
    session.close()


def test_the_memory_guard_looks_once_while_generations_overlap(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the driver's order: there is always one in play when the next is sent."""
    looked: list[int] = []
    monkeypatch.setattr(NodePlayer, "_guard", lambda *_: looked.append(1))
    rig.player.send(rig.request(1))
    for generation in (1, 2, 3):
        rig.player.send(rig.request(generation + 1))
        rig.player.receive(rig.request(generation))
    assert looked == [1]
    rig.player.receive(rig.request(4))
    rig.player.send(rig.request(5))  # one that is played again, when nothing is in play
    assert looked == [1, 1]
    rig.player.receive(rig.request(5))
    assert rig.player.slot.session is not None
    rig.player.slot.session.close()
