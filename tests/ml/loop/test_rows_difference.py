"""A run whose native feature rows were found wrong, through the real driver.

Every earlier native generation is marked, no pair that learned from one can be adopted without the
owner's clear, and the report and the watchdog say that the run plays on Showdown, since when and
why. The events are the ones the play script hands back for a planted wrong answer (the TypeScript
generation test plants it).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.backend_event import log_head
from areneon_contracts.contracts import jcs
from areneon_ml.checkpoint.provenance import ProvenanceError
from areneon_ml.loop import layout
from areneon_ml.loop.adoption import adoptable, adoption_answer
from areneon_ml.loop.backend_events import EVENT_LOG, known_events, on_showdown, read_run_log
from areneon_ml.loop.driver import LoopError, provenance_graph
from areneon_ml.loop.play import PlayRequest
from areneon_ml.report.model import read_report_model
from areneon_ml.report.render import build_report

from tests.ml.loop.test_native_run import NativePlayer, loop, next_event
from tests.ml.loop.test_watchdog import FakeChild, watch
from tests.ml.report.support import make_run


class HaltedPlayer(NativePlayer):
    """Hands back, in ``at``, the events of a row that differs: the earlier native generations are
    tainted and native play halts. With ``clear`` the owner clears them in the next generation."""

    def __init__(self, at: int, *, clear: bool = False) -> None:
        super().__init__()
        self.at, self.clear = at, clear

    def play(self, request: PlayRequest) -> None:
        super().play(request)
        assert request.native is not None
        chain = list(self.states[-1]["events"])
        events: list[dict[str, Any]] = []

        def add(**spec: Any) -> None:
            events.append(next_event([*chain, *events], request.generation, **spec))

        earlier = list(range(1, self.at))
        if request.generation == self.at:
            add(kind="taint", cause="shadow_difference", generations=earlier)
            add(kind="mode", cause="canary_failure", backend_mode="showdown")
        if self.clear and request.generation == self.at + 1:
            add(kind="clear", cause="owner_decision", generations=earlier)
            add(kind="mode", cause="owner_decision", backend_mode="native")
        path = request.native.summary_path
        layout.write_json(path, json.loads(path.read_text()) | {"events": events})


def pair_of(run: Path, generation: int) -> list[str]:
    folder = layout.generation_dir(run, generation) / "records"
    return [
        json.loads((folder / f"{role}.json").read_text())["checkpoint_id"]
        for role in ("preview", "battle")
    ]


def test_no_pair_that_learned_from_a_marked_generation_is_adoptable(tmp_path: Path) -> None:
    run = tmp_path / "run"
    loop(run, HaltedPlayer(3)).run(3)
    assert [e["kind"] for e in read_run_log(run)] == ["taint", "mode"]
    graph = provenance_graph(run)
    marked = {*pair_of(run, 1), *pair_of(run, 2)}
    # Generation 3 was played again on Showdown, but its pair comes from the marked ones.
    for generation in (1, 2, 3):
        assert set(graph.tainted_ancestry(pair_of(run, generation))) <= marked
        with pytest.raises(ProvenanceError, match="uncleared taint"):
            graph.assert_adoptable(pair_of(run, generation))
    graph.assert_adoptable(pair_of(run, 0))
    with pytest.raises(LoopError, match="uncleared taint"):
        adoptable(run)
    assert adoptable(run, 0)["generation"] == 0


def test_the_owners_clear_lifts_the_mark(tmp_path: Path) -> None:
    run = tmp_path / "run"
    loop(run, HaltedPlayer(2, clear=True)).run(3)
    provenance_graph(run).assert_adoptable(pair_of(run, 3))
    assert not [why for why in adoption_answer(run)["reasons"] if "taint" in why]
    assert on_showdown(read_run_log(run)) is None


def test_the_report_and_the_watchdog_say_since_when_and_why(tmp_path: Path) -> None:
    run = tmp_path / "run"
    loop(run, HaltedPlayer(3)).run(3)
    found = on_showdown(read_run_log(run))
    assert found is not None
    assert (found.generation, found.cause, found.tainted) == (3, "canary_failure", (1, 2))
    words = found.text()
    assert "plays on Showdown" in words
    assert "since generation 3 (1970-01-01" in words
    assert words.endswith("g1, g2")

    # A run the report can read (it needs whole plans), with that log beside it.
    readable = tmp_path / "readable"
    make_run(readable, 3)
    assert read_report_model(readable, None).on_showdown is None
    shutil.copy(run / EVENT_LOG, readable / EVENT_LOG)
    model = read_report_model(readable, None)
    assert model.on_showdown == found
    assert EVENT_LOG in model.inputs
    page = build_report(model)
    assert "plays on Showdown" in page
    assert "g1, g2" in page

    made, said = watch(tmp_path, FakeChild(ends_after=3))
    made.judge.run_dir = run
    made._engine()
    made._engine()
    assert [line for line in said if "WARNING" in line] == [f"watchdog: WARNING: {words}"]
    # A torn last line stops neither: the report says it, and the halt stays said.
    for folder in (run, readable):
        with (folder / EVENT_LOG).open("a") as log:
            log.write('{"torn"')
    made._engine()
    assert made.halted == found
    assert made.judge.notes == []
    page = build_report(read_report_model(readable, None))
    assert "plays on Showdown" in page
    assert "event log is torn" in page
    # A line that is whole and wrong is a note of the watchdog.
    (run / EVENT_LOG).write_text("{}\n")
    made._engine()
    assert "backend event log" in made.judge.notes[-1]


@pytest.mark.parametrize("left", [0, 1])
def test_a_deleted_or_shortened_log_does_not_hide_the_mark(tmp_path: Path, left: int) -> None:
    run = tmp_path / "run"
    loop(run, HaltedPlayer(3)).run(3)
    whole = known_events(run)
    assert whole.warning is None
    lines = (run / EVENT_LOG).read_text().splitlines(keepends=True)
    if left:
        (run / EVENT_LOG).write_text("".join(lines[:left]))
    else:
        (run / EVENT_LOG).unlink()
    known = known_events(run)
    assert known.events == whole.events
    assert (whole.lost, known.lost) == (0, 2 - left)
    assert known.warning is not None
    assert f"lacks {2 - left} events" in known.warning
    # The log is not made whole in secret: the answer refuses, and names the head the log has.
    answer = adoption_answer(run)
    assert [why for why in answer["reasons"] if "lines of it are lost" in why]
    assert answer["event_log_head"] == log_head(whole.events[:left])
    with pytest.raises(ProvenanceError, match="uncleared taint"):
        provenance_graph(run).assert_adoptable(pair_of(run, 3))
    # A log that says something else than the generation's copy is refused, not believed.
    changed = json.loads(lines[0]) | {"generations": [1]}
    (run / EVENT_LOG).write_bytes(jcs(changed) + b"\n")
    with pytest.raises(ValueError, match="conflicts"):
        known_events(run)


def test_a_torn_last_line_is_a_warning_and_no_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "run"
    loop(run, HaltedPlayer(3)).run(3)
    before = adoption_answer(run)
    assert "torn" not in capsys.readouterr().err
    with (run / EVENT_LOG).open("a") as log:
        log.write('{"torn"')
    assert adoption_answer(run) == before
    assert "the last line of the backend event log is torn" in capsys.readouterr().err


def test_a_later_halt_does_not_move_the_start_of_the_stay() -> None:
    chain: list[dict[str, Any]] = []
    for generation, cause in ((2, "operator_off"), (4, "canary_failure")):
        spec = {"kind": "mode", "cause": cause, "backend_mode": "showdown"}
        chain.append(next_event(chain, generation, **spec))
    found = on_showdown(chain)
    assert found is not None
    assert (found.generation, found.cause) == (2, "operator_off")
    assert found.text().endswith("none")
    assert on_showdown([]) is None
