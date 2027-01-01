"""What a round was played on (``loop.play_round``): the part of a run's standing that decides how
a round is played stays the same over a clean round and changes with every event, and a round is
taken over only while it still holds."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import layout
from areneon_ml.loop.backend_events import append_aborted, read_run_log
from areneon_ml.loop.driver import LoopError
from areneon_ml.loop.native_run import (
    ABORTED_DELTA,
    LEDGER_DELTA,
    NativeRun,
    standing_mark,
    standing_state,
    summary_dir,
)
from areneon_ml.loop.play import PlayRequest

from tests.ml.loop.test_native_run import NativePlayer, loop, next_event

NATIVE = NativeRun(ledger={"marker": "ledger"}, routing={"routing_format": 2})
MODE: dict[str, Any] = {"kind": "mode", "cause": "canary_failure", "backend_mode": "showdown"}


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Three rounds: the first adds an event, the others are clean."""
    run_dir = tmp_path_factory.mktemp("rounds")
    loop(run_dir, NativePlayer()).run(3)
    return run_dir


def test_a_clean_round_leaves_what_the_next_one_plays_on_as_it_was(run: Path) -> None:
    """Its history and its number are new; neither decides how a game is played."""
    one, three = (standing_state(NATIVE, run, last) for last in (1, 3))
    assert one["committed"] != three["committed"]
    assert one["last_committed"] != three["last_committed"]
    assert standing_mark(NATIVE, run, 1) == standing_mark(NATIVE, run, 3)


def test_an_event_changes_what_the_next_round_plays_on(run: Path, tmp_path: Path) -> None:
    empty = standing_mark(NATIVE, tmp_path, 0)
    assert empty != standing_mark(NATIVE, run, 1)


def test_a_revised_ledger_changes_it_too(tmp_path: Path) -> None:
    """Also without a look at the events, and wherever the revision is kept."""
    loop(tmp_path, NativePlayer()).run(2)
    marks = [standing_mark(NATIVE, tmp_path, 2)]
    sidecar = summary_dir(tmp_path) / ABORTED_DELTA
    layout.write_json(sidecar, {"after_seq": 1, "delta": {"revoked": ["species:x"]}})
    marks.append(standing_mark(NATIVE, tmp_path, 2))
    staged = layout.generation_dir(tmp_path, 2) / LEDGER_DELTA
    layout.write_json(staged, {"after_seq": 2, "delta": {"revoked": ["species:y"]}})
    marks.append(standing_mark(NATIVE, tmp_path, 2))
    assert len(set(marks)) == 3
    # A round that is not committed yet says nothing.
    assert standing_mark(NATIVE, tmp_path, 1) == marks[1]


def test_another_routing_is_another_standing(run: Path) -> None:
    other = replace(NATIVE, routing={"routing_format": 1})
    assert standing_mark(other, run, 3) != standing_mark(NATIVE, run, 3)


def test_the_journaled_heads_may_change_while_a_round_plays(tmp_path: Path) -> None:
    """Their file lies outside the run and nothing locks it. It decides no game, so the round and
    the event it found are kept, also when the file is only half written at that moment."""
    heads = tmp_path / "heads.json"
    heads.write_text("[]")

    class Journals(NativePlayer):
        def play(self, request: PlayRequest) -> None:
            super().play(request)
            if request.generation == 2:
                assert request.native is not None
                summary = layout.read_json(request.native.summary_path)
                summary["events"] = [next_event(self.states[-1]["events"], 2, **MODE)]
                layout.write_json(request.native.summary_path, summary)
                heads.write_text('[{"seq": ')

    made = loop(tmp_path / "run", Journals())
    made.native = replace(made.native, journaled_heads=heads)
    made.run(2)
    assert read_run_log(tmp_path / "run")[-1]["cause"] == "canary_failure"


def test_a_round_whose_standing_no_longer_holds_is_not_taken_over(tmp_path: Path) -> None:
    """An event that another one wrote while the games were played: nothing of the round is kept,
    and the next start plays it on the standing that holds."""

    class Halted(NativePlayer):
        halted = False

        def play(self, request: PlayRequest) -> None:
            super().play(request)
            if request.generation == 2 and not self.halted:
                self.halted = True
                event = next_event(self.states[-1]["events"], 1, **MODE)
                append_aborted(tmp_path, [event])

    player = Halted()
    with pytest.raises(LoopError, match="generation 2 was played on a standing that no longer"):
        loop(tmp_path, player).run(2)
    assert not layout.generation_dir(tmp_path, 2).exists()
    loop(tmp_path, player).run(2)
    assert layout.generation_dir(tmp_path, 2).is_dir()
    assert player.states[-1]["events"] == read_run_log(tmp_path)
    assert len(player.states[-1]["events"]) == 2
