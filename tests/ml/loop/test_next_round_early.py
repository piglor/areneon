"""``--next-round-early``: the games of a round are played while the round before it is still
checked and trained on. Every kept file is that of the run that plays one round after the other, and
what a round found is never lost when its games are not kept. The play side is a stand-in that plays
a round as soon as it is asked for, which is earlier than the real one does."""

from __future__ import annotations

import multiprocessing
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.learner.config import RunConfig
from areneon_ml.learner.early import EarlyLoad
from areneon_ml.loop import driver, layout, own_model_check
from areneon_ml.loop.audit_schedule import FULL, SAMPLED, Programs
from areneon_ml.loop.backend_events import append_aborted, read_run_log
from areneon_ml.loop.driver import ConfigRefusedError, Loop, LoopError
from areneon_ml.loop.native_run import NativeRun, NativeStandingError
from areneon_ml.loop.play import PlayError, PlayRequest
from areneon_ml.loop.round_ahead import UNSETTLED, VOID
from areneon_ml.loop.train_ahead import TrainAhead

from tests.ml.learner.support import tiny_config
from tests.ml.learner.test_early import WAIT
from tests.ml.loop.support import Killed, killer, make_loop
from tests.ml.loop.test_early_load import CheckedPlayer
from tests.ml.loop.test_native_run import H, NativePlayer, next_event
from tests.ml.loop.test_own_model_check import RULE
from tests.ml.loop.test_train_beside import files

CONFIG = tiny_config(rounds_behind=1)
LEDGER = {"kind": "ledger", "cause": "shadow_difference", "admission_hash": H}
CANARY = {"kind": "mode", "cause": "canary_failure", "backend_mode": "showdown"}
TAINT = {"kind": "taint", "cause": "shadow_difference", "generations": [1]}

#: What a round finds: (the round, how often it was asked for, its standing) to events.
Finds = Callable[[int, int, dict[str, Any]], list[dict[str, Any]]]


def nothing(_generation: int, _nth: int, _state: dict[str, Any]) -> list[dict[str, Any]]:
    return []


class Player(NativePlayer):
    """Plays what it is sent at once and answers in order, with the events that ``finds`` names."""

    def __init__(self, finds: Finds = nothing, config: RunConfig = CONFIG) -> None:
        super().__init__()
        self.know(finds, config)

    def know(self, finds: Finds, config: RunConfig = CONFIG) -> None:
        self.config = config
        self.finds = finds
        self.said: list[str] = []
        self.waiting: list[int] = []

    def play(self, request: PlayRequest) -> None:
        super().play(request)
        assert request.native is not None
        state = layout.read_json(request.native.state_path)
        # The play side's own rule: the log names no round after the first uncommitted one.
        assert all(e["generation"] <= state["last_committed"] + 1 for e in state["events"])
        nth = sum(r.generation == request.generation for r in self.requests)
        chain = list(state["events"])
        known = len(chain)
        for found in self.finds(request.generation, nth, state):
            chain.append(next_event(chain, request.generation, **found))
        summary = layout.read_json(request.native.summary_path)
        summary["events"] = chain[known:]
        layout.write_json(request.native.summary_path, summary)

    def send(self, request: PlayRequest) -> None:
        self.said.append(f"send {request.generation}")
        self.waiting.append(request.generation)
        self.play(request)

    def receive(self, request: PlayRequest) -> None:
        self.said.append(f"receive {request.generation}")
        assert self.waiting.pop(0) == request.generation


def made(run_dir: Path, player: Player, early: bool = True, on_stage: Any = None) -> Loop:
    loop = make_loop(run_dir, player.config, player, on_stage)
    loop.native = NativeRun({"marker": "ledger"}, {"routing_format": 2}, wave=True, workers=2)
    loop.next_round_early = early
    return loop


def kept(run_dir: Path) -> dict[str, bytes]:
    """Every file of the run but the timings and what was kept of games that do not count."""
    return {name: data for name, data in files(run_dir).items() if "/void-g" not in name}


def log(run_dir: Path) -> list[tuple[str, Any]]:
    return [(e["cause"], e.get("generations")) for e in read_run_log(run_dir)]


def in_order(tmp_path: Path, rounds: int, finds: Finds = nothing) -> dict[str, bytes]:
    run_dir = tmp_path / "in-order"
    made(run_dir, Player(finds), early=False).run(rounds)
    return kept(run_dir)


def test_rounds_side_by_side_are_the_rounds_of_a_run_one_after_the_other(tmp_path: Path) -> None:
    player = Player()

    def hook(generation: int, stage: str) -> None:
        player.said.append(f"{stage} {generation}")

    made(tmp_path / "run", player, on_stage=hook).run(5)
    assert kept(tmp_path / "run") == in_order(tmp_path, 5)
    asked = [line for line in player.said if line.split()[0] in {"send", "receive", "committed"}]
    assert asked == [
        "committed 0",
        *("send 1", "send 2", "receive 1", "committed 1"),
        *("send 3", "receive 2", "committed 2"),
        *("send 4", "receive 3", "committed 3"),
        *("send 5", "receive 4", "committed 4"),
        *("receive 5", "committed 5"),
    ]
    assert list((tmp_path / "run" / "native").glob(".*")) == []


@pytest.mark.parametrize("found_in", [1, 2, 3, 4])
def test_a_round_that_changes_the_ledger_makes_the_next_one_play_again(
    tmp_path: Path, found_in: int, capsys: pytest.CaptureFixture[str]
) -> None:
    """Also when it was itself played early: then it finds the difference once more in its turn."""

    def finds(generation: int, _nth: int, _state: dict[str, Any]) -> list[dict[str, Any]]:
        return [LEDGER] if generation == found_in else []

    player = Player(finds)
    made(tmp_path / "run", player).run(5)
    assert kept(tmp_path / "run") == in_order(tmp_path, 5, finds)
    plays = [r.generation for r in player.requests]
    assert plays.count(found_in + 1) >= 2
    assert player.waiting == []
    assert f"generation {found_in + 1} is played again" in capsys.readouterr().err


def test_a_round_that_was_played_early_knows_every_round_before_it_when_it_counts(
    tmp_path: Path,
) -> None:
    def finds(generation: int, _nth: int, _state: dict[str, Any]) -> list[dict[str, Any]]:
        return [LEDGER] if generation == 3 else []

    player = Player(finds)
    made(tmp_path, player).run(4)
    early, again = (
        state
        for request, state in zip(player.requests, player.states, strict=True)
        if request.generation == 3
    )
    assert [[c["generation"] for c in s["committed"]] for s in (early, again)] == [[1], [1, 2]]


def once(generation: int, *events: dict[str, Any]) -> Finds:
    return lambda g, nth, _state: list(events) if (g, nth) == (generation, 1) else []


def test_a_difference_that_does_not_show_again_stops_the_run_until_a_person_has_looked(
    tmp_path: Path,
) -> None:
    with pytest.raises(LoopError, match=r"(?s)generation 3 found a difference .* none when"):
        made(tmp_path, Player(once(3, LEDGER))).run(5)
    held = tmp_path / "native" / UNSETTLED.format(3)
    assert layout.read_json(held)["events"][0]["cause"] == "shadow_difference"
    with pytest.raises(LoopError, match="generation 3 found a difference"):
        made(tmp_path, Player()).run(5)  # a new start does not forget it
    held.unlink()
    made(tmp_path, Player()).run(5)
    assert layout.generation_dir(tmp_path, 5).is_dir()
    assert log(tmp_path) == []


def test_a_canary_in_a_round_played_early_halts_native_play_and_stops_the_run(
    tmp_path: Path,
) -> None:
    with pytest.raises(LoopError, match=r"generation 3.* has halted native play \(canary_failure"):
        made(tmp_path, Player(once(3, TAINT, CANARY))).run(5)
    # Round 2 was not committed when round 3 was asked for: it is tainted like those before it.
    written = read_run_log(tmp_path)
    assert log(tmp_path) == [("shadow_difference", [1, 2]), ("canary_failure", None)]
    assert not layout.generation_dir(tmp_path, 3).exists()
    assert (tmp_path / "native" / VOID.format(3)).is_file()
    player = Player()
    made(tmp_path, player).run(5)
    modes = [[e for e in state["events"] if e["kind"] == "mode"] for state in player.states]
    assert all(found[0]["backend_mode"] == "showdown" for found in modes)
    assert read_run_log(tmp_path) == written  # once


def test_the_first_native_round_is_tainted_by_a_canary_that_did_not_know_of_it(
    tmp_path: Path,
) -> None:
    with pytest.raises(LoopError, match="has halted native play"):
        made(tmp_path, Player(once(2, CANARY))).run(3)
    assert log(tmp_path) == [("shadow_difference", [1]), ("canary_failure", None)]


@pytest.mark.parametrize("found", [(CANARY,), (TAINT, CANARY), (LEDGER,)])
@pytest.mark.parametrize("stage", ["played", "trained", "committed"])
def test_what_an_early_round_found_survives_a_stop_of_the_machine(
    tmp_path: Path, stage: str, found: tuple[dict[str, Any], ...]
) -> None:
    """Whether the round before it is committed or not."""
    with pytest.raises(Killed):
        made(tmp_path, Player(once(3, *found)), on_stage=killer(2, stage)).run(5)
    assert log(tmp_path) == []
    if found == (LEDGER,):
        with pytest.raises(LoopError, match="generation 3 found a difference"):
            made(tmp_path, Player()).run(5)
        return
    player = Player()
    made(tmp_path, player).run(5)
    first = 3 if stage == "committed" else 2
    assert player.states[0]["last_committed"] == first - 1
    assert player.requests[0].generation == first  # it is played, on Showdown
    assert {e["generation"] for e in read_run_log(tmp_path)} == {first}
    assert log(tmp_path)[-1] == ("canary_failure", None)
    assert all(any(e["kind"] == "mode" for e in state["events"]) for state in player.states)


def test_a_halt_of_an_early_round_survives_a_change_by_the_round_before_it(tmp_path: Path) -> None:
    def finds(generation: int, nth: int, _state: dict[str, Any]) -> list[dict[str, Any]]:
        return [LEDGER] if generation == 1 else [CANARY] if (generation, nth) == (2, 1) else []

    with pytest.raises(LoopError, match="has halted native play"):
        made(tmp_path, Player(finds)).run(3)
    assert [cause for cause, _ in log(tmp_path)] == [
        "shadow_difference",
        "shadow_difference",
        "canary_failure",
    ]


@pytest.mark.parametrize("before", [(LEDGER,), (CANARY,)])
def test_a_run_starts_again_when_both_rounds_found_something_and_the_log_had_neither(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before: tuple[dict[str, Any], ...]
) -> None:
    """The machine stops between the commit of round 2 and the writing of its events to the log."""

    def finds(generation: int, nth: int, _state: dict[str, Any]) -> list[dict[str, Any]]:
        return {2: list(before), 3: [CANARY]}.get(generation, []) if nth == 1 else []

    def stops(_run: Path, directory: Path) -> int:
        if directory.name == "g000002":
            raise Killed
        return 0

    with monkeypatch.context() as patch:
        patch.setattr(driver, "append_committed", stops)
        # Round 2 is not played early, or it would be played again for what it found.
        loop = made(tmp_path, Player(finds))
        loop.next_round_early = False
        loop.run(1)
        with pytest.raises(Killed):
            made(tmp_path, Player(finds)).run(5)
    assert log(tmp_path) == []
    player = Player()
    made(tmp_path, player).run(5)
    causes = [cause for cause, _ in log(tmp_path)]
    assert causes == [before[0]["cause"], "shadow_difference", "canary_failure"]
    assert player.requests[0].generation == 3
    assert any(e["kind"] == "mode" for e in player.states[0]["events"])


def test_a_difference_that_a_change_of_the_ledger_removes_need_not_show_again(
    tmp_path: Path,
) -> None:
    """Rounds 3 and 4 find the same difference, and neither does once the ledger is revised."""

    def finds(generation: int, _nth: int, state: dict[str, Any]) -> list[dict[str, Any]]:
        return [LEDGER] if generation in {3, 4} and not state["events"] else []

    player = Player(finds)
    made(tmp_path / "run", player).run(5)
    assert [r.generation for r in player.requests].count(4) == 3
    assert kept(tmp_path / "run") == in_order(tmp_path, 5, finds)


class Fails(Player):
    """Its round ``bad`` fails the first time, after it has written what it found."""

    def __init__(self, bad: int, *found: dict[str, Any]) -> None:
        super().__init__(once(bad, *found))
        self.bad = bad
        self.delta = {"revoked": bad} if LEDGER in found else None

    def play(self, request: PlayRequest) -> None:
        super().play(request)
        if request.generation == self.bad:
            assert request.native is not None
            summary = layout.read_json(request.native.summary_path)
            more = {"aborted": True, "ledger_delta": self.delta}
            layout.write_json(request.native.summary_path, summary | more)
            if not self.waiting:
                raise PlayError("its play failed")

    def receive(self, request: PlayRequest) -> None:
        super().receive(request)
        if request.generation == self.bad:
            raise PlayError("its play failed")


def test_a_round_that_fails_in_order_logs_what_it_took_out_of_the_ledger(tmp_path: Path) -> None:
    with pytest.raises(PlayError, match="its play failed"):
        made(tmp_path, Fails(2, LEDGER), early=False).run(3)
    assert log(tmp_path) == [("shadow_difference", None)]
    player = Player()
    made(tmp_path, player, early=False).run(3)
    assert player.states[0]["ledger_delta"] == {"revoked": 2}


def test_a_difference_of_an_early_round_that_fails_has_to_show_again(tmp_path: Path) -> None:
    """Round 3 did not know of round 2, so it cannot say whether its difference taints that one."""
    with pytest.raises(PlayError, match="its play failed"):
        made(tmp_path, Fails(3, LEDGER, TAINT)).run(5)
    assert layout.generation_dir(tmp_path, 2).is_dir()
    assert log(tmp_path) == []
    with pytest.raises(LoopError, match="generation 3 found a difference"):
        made(tmp_path, Player()).run(5)
    knowing = TAINT | {"generations": [1, 2]}
    player = Player(once(3, LEDGER, knowing))
    made(tmp_path, player).run(5)
    assert [e["generation"] for e in player.states[0]["committed"]] == [1, 2]
    assert log(tmp_path) == [("shadow_difference", None), ("shadow_difference", [1, 2])]


def test_a_canary_of_an_early_round_that_fails_taints_the_round_it_did_not_know_of(
    tmp_path: Path,
) -> None:
    with pytest.raises(PlayError, match="its play failed"):
        made(tmp_path, Fails(3, TAINT, CANARY)).run(5)
    halted = [("shadow_difference", [1, 2]), ("canary_failure", None)]
    assert log(tmp_path) == halted
    made(tmp_path, Player()).run(5)
    assert log(tmp_path) == halted


def test_a_stop_while_an_early_halt_is_logged_keeps_what_left_the_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whether the machine stops before or after the events are in the log."""
    for after in (False, True):

        def stops(run_dir: Path, events: Any, after: bool = after) -> int:
            if after:
                append_aborted(run_dir, events)
            raise Killed

        run_dir = tmp_path / str(after)
        with monkeypatch.context() as patch:
            patch.setattr("areneon_ml.loop.round_ahead.append_aborted", stops)
            with pytest.raises((Killed, PlayError)):
                made(run_dir, Fails(3, LEDGER, CANARY)).run(5)
        player = Player()
        made(run_dir, player).run(5)
        assert player.states[0]["ledger_delta"] == {"revoked": 3}
        causes = [cause for cause, _ in log(run_dir)]
        assert causes == ["shadow_difference", "shadow_difference", "canary_failure"]


def test_a_round_that_cannot_be_sent_does_not_hide_why_the_one_before_failed(
    tmp_path: Path,
) -> None:
    class Gone(Player):
        broken: tuple[int, ...] = (2,)

        def send(self, request: PlayRequest) -> None:
            if request.generation == 3:
                raise PlayError("the play session is not running")
            super().send(request)

        def receive(self, request: PlayRequest) -> None:
            super().receive(request)
            if request.generation in self.broken:
                raise PlayError("generation 2 failed")

    with pytest.raises(PlayError, match="generation 2 failed"):
        made(tmp_path / "a", Gone()).run(5)
    fine = Gone()
    fine.broken = ()
    with pytest.raises(PlayError, match="is not running"):
        made(tmp_path / "b", fine).run(5)


@pytest.mark.parametrize("generation", [1, 2, 3, 4])
@pytest.mark.parametrize("stage", ["played", "trained", "written", "committed"])
def test_a_run_that_was_killed_goes_on_to_the_same_files(
    tmp_path: Path, generation: int, stage: str
) -> None:
    def finds(number: int, _nth: int, _state: dict[str, Any]) -> list[dict[str, Any]]:
        return [LEDGER] if number == 2 else []

    with pytest.raises(Killed):
        made(tmp_path / "run", Player(finds), on_stage=killer(generation, stage)).run(4)
    made(tmp_path / "run", Player(finds)).run(4)
    # The same stop of a run in order: one right after a commit leaves no summary of that round.
    other = tmp_path / "in-order"
    with pytest.raises(Killed):
        made(other, Player(finds), early=False, on_stage=killer(generation, stage)).run(4)
    made(other, Player(finds), early=False).run(4)
    assert kept(tmp_path / "run") == kept(other)


def test_an_early_round_that_fails_stops_the_run_in_its_turn(tmp_path: Path) -> None:
    class Fails(Player):
        def receive(self, request: PlayRequest) -> None:
            super().receive(request)
            if request.generation == 3:
                raise PlayError("generation 3 failed")

    with pytest.raises(PlayError, match="generation 3 failed"):
        made(tmp_path / "run", Fails()).run(5)
    assert layout.generation_dir(tmp_path / "run", 2).is_dir()
    made(tmp_path / "run", Player()).run(5)
    assert kept(tmp_path / "run") == in_order(tmp_path, 5)


def test_the_deadline_of_the_check_with_the_runs_own_model_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 3 is asked for when round 1 is the newest, and round 2 is the last that may be played
    natively without a pass."""
    monkeypatch.setattr(own_model_check, "load_native_check_rule", lambda: RULE)
    monkeypatch.setattr(own_model_check, "needs_check", lambda _config: True)
    player = Player()
    made(tmp_path, player).run(4)
    assert log(tmp_path) == [("check_overdue", None)]
    counted = {r.generation: s for r, s in zip(player.requests, player.states, strict=True)}
    assert {g: len(s["events"]) for g, s in counted.items()} == {1: 0, 2: 0, 3: 1, 4: 1}


def test_a_round_is_audited_no_less_than_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 3 was asked for as a sample; with round 2 known it is to be audited in full."""

    class Files:
        def read(self, _before: Programs | None) -> Programs:
            return Programs("a" * 64, "b" * 64, "b" * 64)

        def code_digest(self) -> str:
            return "b" * 64

    asked: list[tuple[int, bool]] = []

    def setting(_run: Path, last: int, _programs: Programs, *, first: bool) -> str:
        asked.append((last, first))
        return FULL if last == 2 or first else SAMPLED

    monkeypatch.setattr(driver, "audit_setting", setting)
    player = Player()
    loop = made(tmp_path, player)
    assert loop.native is not None
    loop.native = replace(loop.native, programs=Files())  # type: ignore[arg-type]
    loop.run(4)
    audits = [
        (r.generation, s["audit"]) for r, s in zip(player.requests, player.states, strict=True)
    ]
    assert audits == [(1, FULL), (2, FULL), (3, SAMPLED), (3, FULL), (4, FULL)]
    assert asked[:2] == [(0, True), (0, True)]  # both rounds of a new process


def test_it_needs_an_older_pair_to_play_and_a_service_that_lives_for_the_run(
    tmp_path: Path,
) -> None:
    with pytest.raises(ConfigRefusedError, match=r"needs ppo\.rounds_behind"):
        made(tmp_path, Player(config=tiny_config())).run(1)
    for change in ({"workers": None}, {"units": 2}):
        loop = made(tmp_path, Player())
        assert loop.native is not None
        loop.native = replace(loop.native, **change)
        with pytest.raises(ConfigRefusedError, match="one play unit whose inference service"):
            loop.run(1)
    loop = made(tmp_path, Player())
    on_a_gpu = replace(CONFIG.generation, inference_device="cuda")
    loop.config = replace(CONFIG, generation=on_a_gpu)
    with pytest.raises(ConfigRefusedError, match="one play unit whose inference service"):
        loop.run(1)
    loop.native = None
    with pytest.raises(ConfigRefusedError, match="one play unit whose inference service"):
        loop.run(1)


def test_a_summary_that_was_cut_off_stops_the_start(tmp_path: Path) -> None:
    with pytest.raises(Killed):
        made(tmp_path, Player(), on_stage=killer(1, "trained")).run(3)
    (tmp_path / "native" / ".summary-g000002.json").write_text('{"events": [')
    with pytest.raises(NativeStandingError, match="cannot be read"):
        made(tmp_path, Player()).run(3)


def test_a_halt_keeps_what_the_round_took_out_of_the_ledger_when_nothing_came_between(
    tmp_path: Path,
) -> None:
    class Revokes(Player):
        def play(self, request: PlayRequest) -> None:
            super().play(request)
            assert request.native is not None
            summary = layout.read_json(request.native.summary_path)
            if summary["events"]:
                summary["ledger_delta"] = {"revoked": request.generation}
                layout.write_json(request.native.summary_path, summary)

    def both(generation: int, nth: int, _state: dict[str, Any]) -> list[dict[str, Any]]:
        return [LEDGER, CANARY] if (generation, nth) == (3, 1) else []

    with pytest.raises(LoopError, match="has halted native play"):
        made(tmp_path / "fits", Revokes(both)).run(5)
    assert log(tmp_path / "fits") == [
        ("shadow_difference", None),  # the ledger's
        ("shadow_difference", [2]),  # the round before, which it did not know of
        ("canary_failure", None),
    ]
    player = Player()
    made(tmp_path / "fits", player).run(4)
    assert player.states[0]["ledger_delta"] == {"revoked": 3}

    def one_after_the_other(generation: int, nth: int, _state: Any) -> list[dict[str, Any]]:
        return [[], [LEDGER], [LEDGER, CANARY]][generation] if nth == 1 and generation < 3 else []

    with pytest.raises(LoopError, match="has halted native play"):
        made(tmp_path / "grown", Revokes(one_after_the_other)).run(5)
    player = Player()
    made(tmp_path / "grown", player).run(4)
    assert player.states[0]["ledger_delta"] == {"revoked": 1}  # that of the round before it


def test_a_difference_cannot_show_again_on_showdown_and_does_not_stop_the_run(
    tmp_path: Path,
) -> None:
    def finds(generation: int, nth: int, _state: dict[str, Any]) -> list[dict[str, Any]]:
        return {2: [LEDGER], 3: [CANARY]}.get(generation, []) if nth == 1 else []

    with pytest.raises(LoopError, match=r"generation 3.* has halted native play"):
        made(tmp_path, Player(finds)).run(4)
    assert (tmp_path / "native" / UNSETTLED.format(2)).is_file()
    made(tmp_path, Player()).run(4)
    assert not (tmp_path / "native" / UNSETTLED.format(2)).exists()
    assert (tmp_path / "native" / VOID.format(2)).is_file()


class Checked(Player, CheckedPlayer):
    """Also leaves word of its stream. Its checks end only after the update of their round; the
    next round is played meanwhile, from the last game on."""

    def __init__(self, finds: Finds = nothing) -> None:
        CheckedPlayer.__init__(self, self.check)
        self.know(finds)
        self.updates: dict[str, TrainAhead] = {}
        self.plays: dict[int, Future[None]] = {}
        self.written: list[threading.Event] = []
        self.pool = ThreadPoolExecutor(2)

    def check(self, out: Path) -> None:
        self.written[-1].set()
        deadline = time.monotonic() + WAIT
        while (
            (ahead := self.updates.get(out.name)) is None
            or (thread := ahead._thread) is None
            or thread.is_alive()
        ):
            assert time.monotonic() < deadline, f"no update beside the checks of {out.name}"
            time.sleep(0.01)

    def send(self, request: PlayRequest) -> None:
        before = self.written[-1] if self.written else None
        mine = threading.Event()

        def play() -> None:
            if before is not None:
                assert before.wait(WAIT)
            self.written.append(mine)
            self.play(request)

        self.plays[request.generation] = self.pool.submit(play)

    def receive(self, request: PlayRequest) -> None:
        self.plays.pop(request.generation).result()


def test_rounds_trained_beside_their_checks_go_side_by_side_too(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each round is loaded while the one before it is checked, and trained on after its commit."""
    player = Checked()
    loop = made(tmp_path / "run", player)
    assert loop.native is not None
    loop.native = replace(loop.native, parallel_checks=True)
    loop.early_load_workers, loop.early_load_mb = 2, 64
    loop.load_beside_checks = loop.train_beside_checks = True
    real = loop._early_load

    loaders: dict[int, set[int | None]] = {}
    trained: list[int] = []

    def committed(generation: int) -> bool:
        return layout.generation_dir(tmp_path / "run", generation).is_dir()

    def early_load(
        generation: int, ahead: TrainAhead | None, may_train: threading.Event
    ) -> EarlyLoad | None:
        assert ahead is not None
        assert generation < 3 or (committed(generation - 2) and not committed(generation - 1))
        begin = ahead.begin

        def begins(games: Sequence[Any]) -> None:
            assert generation == 1 or committed(generation - 1)
            trained.append(generation)
            begin(games)

        vars(ahead)["begin"] = begins
        player.updates[layout.partial_dir(tmp_path, generation).name] = ahead
        load = real(generation, ahead, may_train)
        assert load is not None
        loaders[generation] = {process.pid for process in load.processes}
        return load

    vars(loop)["_early_load"] = early_load
    loop.run(4)
    player.pool.shutdown()
    said = capsys.readouterr().err
    assert [f"generation {g}: " in said for g in range(1, 5)] == [True] * 4
    assert said.count("trained beside the checks") == 4
    assert trained == [1, 2, 3, 4]
    # Two sets of processes take turns, also without --keep-loaders.
    assert loaders[1] == loaders[3]
    assert loaders[2] == loaders[4]
    assert not loaders[1] & loaders[2]
    assert kept(tmp_path / "run") == in_order(tmp_path, 4)


def test_what_loads_a_round_that_is_played_again_or_never_trained_on_ends(tmp_path: Path) -> None:
    started: list[EarlyLoad] = []

    def loading(run_dir: Path, player: Player) -> Loop:
        loop = made(run_dir, player)
        loop.early_load_workers, loop.early_load_mb = 2, 64
        real = loop._early_load

        def early_load(*asked: Any) -> EarlyLoad | None:
            load = real(*asked)
            assert load is not None
            started.append(load)
            return load

        vars(loop)["_early_load"] = early_load
        return loop

    def finds(generation: int, _nth: int, state: dict[str, Any]) -> list[dict[str, Any]]:
        return [LEDGER] if generation == 2 and not state["events"] else []

    loading(tmp_path / "run", Player(finds)).run(4)
    assert len(started) > 4  # some of them for games that were thrown away
    assert kept(tmp_path / "run") == in_order(tmp_path, 4, finds)
    with pytest.raises(LoopError, match="has halted native play"):
        loading(tmp_path / "halted", Player(once(2, CANARY))).run(3)
    with pytest.raises(PlayError, match="its play failed"):
        loading(tmp_path / "failed", Fails(2, LEDGER)).run(4)
    assert all(load._closed for load in started)
    assert not [child for child in multiprocessing.active_children() if child.is_alive()]
