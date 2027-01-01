"""A natively played generation through the driver (ADR-032 section 7, N7 S7f): the standing file
the play script is given, the events it hands back staged in the partial directory and appended
to the run log after the commit, the history entry kept with the generation, and a resume that
appends what a crash kept out of the log. The play script is a stand-in (the real one is exercised
by the TypeScript tests): the driver is what is under test here."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch
from areneon_contracts.backend_event import GENESIS, line_hash
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_ml import phase_log
from areneon_ml.loop import driver, layout, native_run
from areneon_ml.loop.backend_events import EVENT_LOG, STAGED, read_run_log
from areneon_ml.loop.driver import LearnerMemoryError
from areneon_ml.loop.games_overlap import GamesOverlap
from areneon_ml.loop.metrics import metrics_path
from areneon_ml.loop.native_run import (
    HISTORY,
    NativeRun,
    NativeStandingError,
    StandingEncoder,
    native_diagnostics,
    standing_state,
)
from areneon_ml.loop.play import PlayError, PlayRequest
from areneon_ml.loop.routed_id import routed_policy_id_of

from tests.ml.loop.support import FakePlayer, Killed, killer, make_loop

H = "a" * 64
ROUTED_KEY = "routed_behaviour_policy_id"


def next_event(previous: list[dict[str, Any]], generation: int, **spec: Any) -> dict[str, Any]:
    prev = line_hash(previous[-1]) if previous else GENESIS
    return {
        "schema_version": 1,
        "seq": len(previous),
        "prev": prev,
        "at": 1_000 + len(previous),
        "attempt": 1,
        "generation": generation,
        **spec,
    }


class NativePlayer(FakePlayer):
    """Plays like the fake side and, for a native request, answers like the play script: a ledger
    event on generation 1 (a re-run), a history entry, and a summary file."""

    def __init__(self) -> None:
        super().__init__()
        self.states: list[dict[str, Any]] = []

    def play(self, request: PlayRequest) -> None:
        super().play(request)
        native = request.native
        assert native is not None
        state = json.loads(native.state_path.read_text())
        self.states.append(state)
        assert native.routed_policy_id == routed_policy_id_of(request.policy_id)
        events = []
        if request.generation == 1:
            events = [
                next_event(
                    state["events"],
                    1,
                    kind="ledger",
                    cause="shadow_difference",
                    admission_hash=H,
                )
            ]
        # The training set of a native generation names the routed id (ADR-032 section 4).
        out = request.out_dir
        training_set = json.loads((out / "training-set.json").read_text())
        training_set[ROUTED_KEY] = native.routed_policy_id
        layout.write_json(out / "training-set.json", training_set)
        generation = json.loads((out / "generation.json").read_text())
        generation["training_set_hash"] = sha256_hex(jcs(training_set))
        layout.write_json(out / "generation.json", generation)
        layout.write_json(
            native.summary_path,
            {
                "committed_attempt": 2 if events else 1,
                "events": events,
                "history": {"generation": request.generation, "entities": ["species:x"]},
                "tensor_audit": {"mode": "off", "checked": 0, "mismatched": 0, "ms": 0},
            },
        )


def loop(run: Path, player: NativePlayer, on_stage: Any = None) -> Any:
    made = make_loop(run, player=player, on_stage=on_stage)
    made.native = NativeRun(ledger={"marker": "ledger"}, routing={"routing_format": 2})
    return made


def test_a_native_run_stages_events_and_history_and_appends_after_the_commit(
    tmp_path: Path,
) -> None:
    player = NativePlayer()
    loop(tmp_path, player).run(2)
    # The play script was given the run's standing: the ledger, the routing, the log so far and the
    # committed generations' entities, and the last committed generation.
    assert [s["last_committed"] for s in player.states] == [0, 1]
    assert player.states[0]["ledger"] == {"marker": "ledger"}
    assert player.states[0]["events"] == []
    assert "threads" not in player.states[0]
    assert "audit" not in player.states[0]
    assert len(player.states[1]["events"]) == 1
    assert player.states[1]["committed"] == [{"generation": 1, "entities": ["species:x"]}]
    first = layout.generation_dir(tmp_path, 1)
    assert (first / HISTORY).exists()
    assert len(read_run_log(tmp_path)) == 1
    assert (first / STAGED).read_text() == (tmp_path / EVENT_LOG).read_text()
    # Generation 2 added no event: it stages the same chain (the reader needs one from seq 0) and
    # appending it changes nothing.
    assert (layout.generation_dir(tmp_path, 2) / STAGED).read_text() == (first / STAGED).read_text()
    assert len(read_run_log(tmp_path)) == 1
    assert sorted(p.name for p in (tmp_path / "native").iterdir()) == [
        "g000001.json",
        "g000002.json",
        "host.json",
    ]


def test_the_phase_log_divides_each_generation_and_says_what_no_phase_covers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "phases.jsonl"
    monkeypatch.setenv(phase_log.ENV, str(log))
    loop(tmp_path / "run", NativePlayer()).run(1)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [row["phase"] for row in rows if row["process"] == "loop"] == [
        *("write", "seal", "metrics", "generation_unnamed", "generation"),
        *("start_loaders", "play_standing", "play_session", "play_stage", "play", "load"),
        *("train", "write", "write", "seal", "metrics", "record_native", "end_loaders"),
        *("generation_unnamed", "generation"),
    ]


@pytest.mark.parametrize("overlap", [GamesOverlap(), GamesOverlap(True, True, 2)])
def test_what_runs_at_the_same_time_reaches_the_play_request(
    tmp_path: Path, overlap: GamesOverlap
) -> None:
    player = NativePlayer()
    made = make_loop(tmp_path, player=player)
    made.native = NativeRun({}, {}, wave=True, overlap=overlap)
    made.run(1)
    asked = player.requests[0].native
    assert asked is not None
    assert asked.overlap == overlap


def test_the_wave_settings_reach_the_play_request_and_the_threads_the_standing(
    tmp_path: Path,
) -> None:
    player = NativePlayer()
    made = make_loop(tmp_path, player=player)
    made.native = NativeRun({}, {}, wave=True, routed=1, workers=3, threads=2, units=2)
    made.run(1)
    found = player.requests[0].native
    assert found is not None
    assert (found.wave, found.routed, found.workers, found.threads) == (True, 1, 3, 2)
    assert found.units == 2
    assert player.states[0]["threads"] == 2
    # The two checks after the play run one after the other unless the run asks for them at once.
    assert "parallel_checks" not in player.states[0]
    beside = NativePlayer()
    made = make_loop(tmp_path / "beside", player=beside)
    made.native = NativeRun({}, {}, wave=True, parallel_checks=True)
    made.run(1)
    assert beside.states[0]["parallel_checks"] is True
    # The re-score takes its 1% alone unless the run asks for a look at every graph.
    assert "rescore_every_graph" not in player.states[0]
    every = NativePlayer()
    made = make_loop(tmp_path / "every", player=every)
    made.native = NativeRun({}, {}, wave=True, rescore_every_graph=True)
    made.run(1)
    assert every.states[0]["rescore_every_graph"] is True
    # The finished games are written on the play thread unless the run asks for threads.
    assert "writer_threads" not in player.states[0]
    written = NativePlayer()
    made = make_loop(tmp_path / "written", player=written)
    made.native = NativeRun({}, {}, wave=True, writer_threads=True)
    made.run(1)
    assert written.states[0]["writer_threads"] is True
    given = [one.requests[0].native for one in (player, written)]
    assert [native is not None and native.writer_threads for native in given] == [False, True]
    # The checks start after the stream unless the run asks for them earlier.
    assert "early_checks" not in player.states[0]
    sooner = NativePlayer()
    made = make_loop(tmp_path / "sooner", player=sooner)
    made.native = NativeRun({}, {}, wave=True, parallel_checks=True, early_checks=True)
    made.run(1)
    assert sooner.states[0]["early_checks"] is True
    # Each check has one part unless the run asks for more.
    assert "check_processes" not in player.states[0]
    assert "rows_check_threads" not in player.states[0]
    split = NativePlayer()
    made = make_loop(tmp_path / "split", player=split)
    made.native = NativeRun({}, {}, wave=True, check_processes=3)
    made.run(1)
    assert split.states[0]["check_processes"] == 3
    asked = split.requests[0].native
    assert asked is not None
    assert asked.check_processes == 3
    assert asked.rows_threads == 0


def test_the_writers_threads_stay_only_when_the_run_says_so(tmp_path: Path) -> None:
    for keep in (False, True):
        player = NativePlayer()
        made = make_loop(tmp_path / str(keep), player=player)
        made.native = NativeRun({}, {}, wave=True, writer_threads=True, keep_writer_threads=keep)
        made.run(1)
        assert player.states[0].get("keep_writer_threads", False) is keep
        native = player.requests[0].native
        assert native is not None
        assert native.keep_writer_threads is keep


@pytest.mark.parametrize(
    ("parts", "at_once", "threads"), [(1, False, 0), (1, True, 1), (3, False, 3), (3, True, 3)]
)
def test_the_play_is_told_how_many_threads_check_the_damage_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parts: int, at_once: bool, threads: int
) -> None:
    """Only for the memory guard. The play process does one part itself, but not beside others."""
    monkeypatch.setattr(driver, "features_hash", lambda config: H)
    player = NativePlayer()
    made = make_loop(tmp_path, player=player)
    made.native = NativeRun({}, {}, wave=True, check_processes=parts, parallel_checks=at_once)
    made.run(1)
    asked = player.requests[0].native
    assert asked is not None
    assert asked.rows_threads == threads


@pytest.mark.parametrize(("reads", "threads"), [(True, 4), (False, 0)])
def test_the_row_check_can_have_threads_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reads: bool, threads: int
) -> None:
    monkeypatch.setattr(driver, "features_hash", lambda config: H if reads else None)
    player = NativePlayer()
    made = make_loop(tmp_path, player=player)
    made.native = NativeRun(
        {}, {}, wave=True, check_processes=3, parallel_checks=True, rows_check_threads=4
    )
    made.run(1)
    assert player.states[0]["rows_check_threads"] == 4
    assert player.states[0]["check_processes"] == 3
    asked = player.requests[0].native
    assert asked is not None
    assert asked.rows_threads == threads


def test_a_crash_between_the_commit_and_the_append_is_repaired_at_the_resume(
    tmp_path: Path,
) -> None:
    with pytest.raises(Killed):
        loop(tmp_path, NativePlayer(), killer(1, "committed")).run(1)
    assert not (tmp_path / EVENT_LOG).exists()
    loop(tmp_path, NativePlayer()).run(1)
    assert len(read_run_log(tmp_path)) == 1


def test_a_move_to_showdown_is_said_once_with_its_cause(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class Halted(NativePlayer):
        def play(self, request: PlayRequest) -> None:
            super().play(request)
            native = request.native
            assert native is not None
            summary = layout.read_json(native.summary_path)
            summary["events"] = []
            if request.generation == 2:
                before = self.states[-1]["events"]
                mode = {"kind": "mode", "cause": "canary_failure", "backend_mode": "showdown"}
                summary["events"] = [next_event(before, 2, **mode)]
            layout.write_json(native.summary_path, summary)

    loop(tmp_path, Halted()).run(3)
    said = [line for line in capsys.readouterr().err.splitlines() if line]
    assert len([line for line in said if "the run plays on Showdown" in line]) == 1
    at = next(i for i, line in enumerate(said) if "the run plays on Showdown" in line)
    assert "since generation 2" in said[at]
    assert "WARNING" in said[at]


@pytest.mark.parametrize(
    ("comparison", "words"),
    [
        ("tensor_digest", "tensor digest"),
        ("sheet_block_hash", "opponent sheet hash"),
        ("offered_list", "native engine's list of choices"),
        ("another", "comparison another"),
    ],
)
def test_a_move_to_showdown_names_the_decision_that_differed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], comparison: str, words: str
) -> None:
    class Halted(NativePlayer):
        def play(self, request: PlayRequest) -> None:
            super().play(request)
            native = request.native
            assert native is not None
            summary = layout.read_json(native.summary_path)
            mode = {"kind": "mode", "cause": "canary_failure", "backend_mode": "showdown"}
            summary["events"] = [next_event([], 1, **mode)]
            summary["audit_failures"] = [
                {
                    "attempt": 1,
                    "comparison": comparison,
                    "plan_index": 7,
                    "player": "p2",
                    "request_seqs": [4, 6],
                }
            ]
            layout.write_json(native.summary_path, summary)

    loop(tmp_path, Halted()).run(1)
    said = [line for line in capsys.readouterr().err.splitlines() if line]
    at = next(i for i, line in enumerate(said) if "the run plays on Showdown" in line)
    assert said[at + 1] == (
        f"generation 1, attempt 1: the {words} of game 7, p2, differs at requests 4, 6"
    )


def test_each_kept_record_of_a_refused_game_is_said_after_the_commit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class Refusing(NativePlayer):
        def play(self, request: PlayRequest) -> None:
            super().play(request)
            for game, attempt, cause in ((12, 1, "refused_choice"), (7, 2, "candidate_list")):
                at = [{"player": "p2", "turn": 8, "request_seq": 10}]
                record = {"cause": cause, "attempt": attempt, "game": game, "at": at}
                folder = request.out_dir / layout.REFUSED_GAMES
                folder.mkdir(exist_ok=True)
                (folder / f"game-{game}-ab.json").write_text(json.dumps(record))

    loop(tmp_path / "run", Refusing()).run(1)
    said = [line for line in capsys.readouterr().err.splitlines() if "ALERT" in line]
    where = "p2, turn 8, request 10: kept as refused-games/game-"
    assert said == [
        f"ALERT native play: refused_choice in generation 1, attempt 1, game 12, {where}12-ab.json",
        f"ALERT native play: candidate_list in generation 1, attempt 2, game 7, {where}7-ab.json",
    ]


def test_the_routed_id_is_a_valid_policy_id_other_than_the_pairs() -> None:
    pair = "policy:" + "c" * 64
    routed = routed_policy_id_of(pair)
    assert re.fullmatch(r"policy:[0-9a-f]{64}", routed)
    assert routed != pair
    assert routed == routed_policy_id_of(pair)


class AbortingPlayer(NativePlayer):
    """A play script whose generation 1 does not commit (a canary halt): it writes the aborted
    summary with the events it wrote, and fails."""

    def __init__(self) -> None:
        super().__init__()
        self.abort_events: list[dict[str, Any]] = []

    def play(self, request: PlayRequest) -> None:
        native = request.native
        assert native is not None
        if request.generation != 1 or self.abort_events:
            return super().play(request)
        state = json.loads(native.state_path.read_text())
        self.states.append(state)
        self.abort_events = [
            next_event(
                state["events"], 1, kind="mode", cause="canary_failure", backend_mode="showdown"
            )
        ]
        layout.write_json(
            native.summary_path,
            {
                "aborted": True,
                "message": "x",
                "committed_attempt": None,
                "attempts": [],
                "events": self.abort_events,
                "discard_failed": False,
            },
        )
        raise PlayError("the generation did not commit")


def test_the_events_of_an_aborted_generation_outlive_it(tmp_path: Path) -> None:
    player = AbortingPlayer()
    with pytest.raises(PlayError):
        loop(tmp_path, player).run(1)
    # The canary halt is in the run log although nothing committed.
    assert [e["kind"] for e in read_run_log(tmp_path)][:1] == ["mode"]
    assert (layout.latest_complete(tmp_path) or object()).generation == 0  # type: ignore[attr-defined]
    # The resume is handed the halt.
    loop(tmp_path, player).run(1)
    assert [e["kind"] for e in player.states[-1]["events"]] == ["mode"]


def test_an_aborted_summary_a_crash_kept_unappended_is_appended_at_the_resume(
    tmp_path: Path,
) -> None:
    player = AbortingPlayer()
    layout.ensure_run_dirs(tmp_path)
    directory = tmp_path / "native"
    directory.mkdir()
    event = next_event([], 1, kind="mode", cause="canary_failure", backend_mode="showdown")
    layout.write_json(directory / ".summary-g000001.json", {"aborted": True, "events": [event]})
    player.abort_events = [event]  # so this player plays generation 1 normally
    loop(tmp_path, player).run(1)
    assert [e["kind"] for e in read_run_log(tmp_path)][:1] == ["mode"]


def test_stale_scratch_files_are_removed_at_the_resume(tmp_path: Path) -> None:
    directory = tmp_path / "native"
    directory.mkdir(parents=True)
    (directory / ".state-g000007.json").write_text("{}")
    layout.write_json(directory / ".summary-g000007.json", {"events": []})
    loop(tmp_path, NativePlayer()).run(0)
    assert not list(directory.glob(".*-g*.json"))


def test_a_torn_tail_of_the_run_log_is_cut_and_the_append_completes(tmp_path: Path) -> None:
    with pytest.raises(Killed):
        loop(tmp_path, NativePlayer(), killer(1, "committed")).run(1)
    staged = (layout.generation_dir(tmp_path, 1) / STAGED).read_text()
    # The append was killed half way through the line.
    (tmp_path / EVENT_LOG).write_text(staged[: len(staged) // 2])
    loop(tmp_path, NativePlayer()).run(1)
    assert (tmp_path / EVENT_LOG).read_text() == staged


def test_a_run_log_with_an_owner_clear_needs_its_journaled_heads(tmp_path: Path) -> None:
    taint = next_event([], 2, kind="taint", cause="shadow_difference", generations=[1])
    clear = next_event([taint], 3, kind="clear", cause="owner_decision", generations=[1])
    (tmp_path / EVENT_LOG).write_text("".join(jcs(e).decode() + "\n" for e in (taint, clear)))
    native = NativeRun(ledger={}, routing={})
    with pytest.raises(NativeStandingError, match="journaled"):
        standing_state(native, tmp_path, 1)
    heads = tmp_path / "heads.json"
    heads.write_text(json.dumps([{"seq": 1, "hash": line_hash(clear)}]))
    with_heads = NativeRun(ledger={}, routing={}, journaled_heads=heads)
    assert standing_state(with_heads, tmp_path, 1)["journaled"] == [
        {"seq": 1, "hash": line_hash(clear)}
    ]
    # A run with no clear needs none.
    (tmp_path / EVENT_LOG).write_text(jcs(taint).decode() + "\n")
    assert standing_state(native, tmp_path, 1)["journaled"] == []


def test_an_unreadable_aborted_summary_is_kept_and_refused(tmp_path: Path) -> None:
    layout.ensure_run_dirs(tmp_path)
    directory = tmp_path / "native"
    directory.mkdir()
    broken = directory / ".summary-g000001.json"
    broken.write_text("{not json")
    with pytest.raises(NativeStandingError, match="cannot be read"):
        loop(tmp_path, NativePlayer()).run(1)
    assert broken.exists()


def test_the_journaled_heads_file_is_checked(tmp_path: Path) -> None:
    native = NativeRun(ledger={}, routing={}, journaled_heads=tmp_path / "missing.json")
    with pytest.raises(NativeStandingError, match="cannot be read"):
        standing_state(native, tmp_path, 0)
    heads = tmp_path / "heads.json"
    for bad in ('{"seq": 1}', '[{"seq": "1", "hash": "' + "a" * 64 + '"}]', '[{"seq": 1}]', "[1]"):
        heads.write_text(bad)
        with pytest.raises(NativeStandingError, match="list of"):
            standing_state(NativeRun(ledger={}, routing={}, journaled_heads=heads), tmp_path, 0)


def test_the_play_error_survives_a_failed_recovery(tmp_path: Path) -> None:
    class Failing(NativePlayer):
        def play(self, request: PlayRequest) -> None:
            native = request.native
            assert native is not None
            # An unreadable summary makes the recovery itself fail.
            native.summary_path.write_text("{not json")
            raise PlayError("the play script failed")

    with pytest.raises(PlayError, match="the play script failed") as caught:
        loop(tmp_path, Failing()).run(1)
    assert isinstance(caught.value.__cause__, NativeStandingError)


DELTA = {"corpora": [], "entities": [], "revoked": [{"id": "x"}], "pairs_removed": []}


class RevokingPlayer(NativePlayer):
    """Generation 1 revokes: its summary carries the ledger delta the revision made."""

    def play(self, request: PlayRequest) -> None:
        super().play(request)
        native = request.native
        assert native is not None
        if request.generation == 1:
            summary = layout.read_json(native.summary_path)
            summary["ledger_delta"] = DELTA
            layout.write_json(native.summary_path, summary)


def test_the_ledger_in_force_after_a_revision_is_handed_to_the_next_generation(
    tmp_path: Path,
) -> None:
    player = RevokingPlayer()
    loop(tmp_path, player).run(3)
    assert [s.get("ledger_delta") for s in player.states] == [None, DELTA, DELTA]
    # It is staged with the generation (hashed) and survives a resume.
    assert (layout.generation_dir(tmp_path, 1) / "native-ledger-delta.json").exists()
    again = RevokingPlayer()
    loop(tmp_path, again).run(4)
    assert again.states[-1]["ledger_delta"] == DELTA


def test_an_aborted_generations_ledger_delta_outlives_it(tmp_path: Path) -> None:
    class Aborting(AbortingPlayer):
        def play(self, request: PlayRequest) -> None:
            native = request.native
            assert native is not None
            if request.generation == 1 and not self.abort_events:
                state = json.loads(native.state_path.read_text())
                self.abort_events = [
                    next_event(
                        state["events"],
                        1,
                        kind="ledger",
                        cause="shadow_difference",
                        admission_hash=H,
                    )
                ]
                layout.write_json(
                    native.summary_path,
                    {
                        "aborted": True,
                        "events": self.abort_events,
                        "ledger_delta": DELTA,
                        "attempts": [],
                        "committed_attempt": None,
                        "discard_failed": False,
                        "message": "x",
                    },
                )
                raise PlayError("the generation did not commit")
            try:
                super().play(request)
            finally:
                native = request.native
                assert native is not None
                if native.summary_path.exists():
                    summary = layout.read_json(native.summary_path)
                    if summary.get("aborted"):
                        summary["ledger_delta"] = DELTA
                        layout.write_json(native.summary_path, summary)

    player = Aborting()
    with pytest.raises(PlayError):
        loop(tmp_path, player).run(1)
    loop(tmp_path, player).run(1)
    assert player.states[-1]["ledger_delta"] == DELTA


def test_a_ledger_delta_without_a_ledger_event_in_the_log_is_refused(tmp_path: Path) -> None:
    layout.ensure_run_dirs(tmp_path)
    generation = layout.generation_dir(tmp_path, 1)
    generation.mkdir(parents=True)
    layout.write_json(generation / "native-ledger-delta.json", {"after_seq": 3, "delta": DELTA})
    with pytest.raises(NativeStandingError, match="no ledger event"):
        standing_state(NativeRun(ledger={}, routing={}), tmp_path, 1)


class DiagnosticPlayer(NativePlayer):
    """A native player whose summary reports an audit that ran and the opponent sheet blocks."""

    AUDIT: ClassVar[dict[str, Any]] = {"mode": "full", "checked": 9, "mismatched": 0, "ms": 4}
    BLOCKS: ClassVar[dict[str, Any]] = {"decisions": 9, "recomputed": 9, "ms": 120}

    def play(self, request: PlayRequest) -> None:
        super().play(request)
        assert request.native is not None
        path = request.native.summary_path
        found = layout.read_json(path) | {"tensor_audit": self.AUDIT, "sheet_blocks": self.BLOCKS}
        layout.write_json(path, found)


def metrics_of(run: Path, player: NativePlayer) -> dict[str, Any]:
    """The run metrics of generation 1 of a native run."""
    loop(run, player).run(1)
    found: dict[str, Any] = json.loads(metrics_path(run, 1).read_text())
    return found


def test_the_run_metrics_carry_the_summarys_audit_and_sheet_blocks(tmp_path: Path) -> None:
    metrics = metrics_of(tmp_path / "on", DiagnosticPlayer())
    assert metrics["tensor_audit"] == DiagnosticPlayer.AUDIT
    assert metrics["sheet_blocks"] == DiagnosticPlayer.BLOCKS
    # an audit that was off compared nothing, and this player's encoder reads no sheet
    plain = metrics_of(tmp_path / "off", NativePlayer())
    assert "tensor_audit" not in plain
    assert "sheet_blocks" not in plain
    assert native_diagnostics(None) == (None, None)


@pytest.mark.parametrize("workers", [None, 3])
def test_a_learner_without_enough_gpu_memory_says_what_else_is_on_the_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int | None
) -> None:
    made = loop(tmp_path, NativePlayer())
    made.native = replace(made.native, workers=workers, per_generation=workers is None)
    mib = 1 << 20
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (512 * mib, 22_528 * mib))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 9_000 * mib)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _device: 11_000 * mib)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _device: 11_900 * mib)

    def full(*_: Any) -> None:
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr("areneon_ml.learner.trainer.Learner.train", full)
    with pytest.raises(LearnerMemoryError) as refused:
        made.run(1)
    said = str(refused.value)
    assert "9000 MiB were its own, 512 of 22528 MiB are free" in said
    assert "at most it had 11000 MiB in use and 11900 MiB reserved" in said
    assert ("inference service stays on the same GPU" in said) is (workers is not None)
    assert not layout.generation_dir(tmp_path, 1).exists()


# -- the standing file's bytes: the root ledger is encoded once ----------------------------------

#: A root ledger with what the canonical form treats specially: key order, escapes, other scripts.
ROOT: dict[str, Any] = {
    "tier": "full",
    "backend": {"commit": "c" * 40, "a": 1},
    "entities": [{"id": "z\u00e9\u20ac", "n": 0}, {"id": '"\\\n', "n": -7}, {"n": 2, "id": ""}],
    "\ue000": 1,
    "\U0001f600": 2,
}


class LedgerEncodings:
    """Counts how often a value that holds the root ledger is encoded."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, ledger: dict[str, Any]) -> None:
        self.count = 0

        def counted(value: Any) -> bytes:
            whole = isinstance(value, dict) and value.get("ledger") is ledger
            self.count += value is ledger or whole
            return jcs(value)

        monkeypatch.setattr(native_run, "jcs", counted)


def test_the_standing_bytes_of_every_generation_are_those_of_a_full_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout.ensure_run_dirs(tmp_path)
    native = NativeRun(ledger=ROOT, routing={"routing_format": 2, "mix": ["b", "a"]})
    encodings = LedgerEncodings(monkeypatch, ROOT)
    encoder = StandingEncoder()
    events: list[dict[str, Any]] = []
    seen = set()
    for generation in range(1, 25):
        standing = standing_state(native, tmp_path, generation - 1)
        # The members the driver and the standing server add, in some generations only.
        if generation % 2:
            standing["threads"] = generation
        if generation % 3 == 0:
            standing |= {"writers": 2, "audit": "sampled:25"}
        full = jcs(standing) + b"\n"
        assert encoder.encode(standing) == full
        # A new process (a restart, another machine) holds nothing and reads the same run.
        assert StandingEncoder().encode(standing) == full
        seen.add(full)
        # The generation commits: its entities, and now and then a revision of the ledger.
        directory = layout.generation_dir(tmp_path, generation)
        directory.mkdir(parents=True)
        layout.write_json(
            directory / HISTORY,
            {"generation": generation, "entities": [f"e{generation}", "\u00e9"]},
        )
        if generation % 5 == 0:
            revision = {"kind": "ledger", "cause": "shadow_difference", "admission_hash": H}
            events.append(next_event(events, generation, **revision))
            (tmp_path / EVENT_LOG).write_bytes(b"".join(jcs(e) + b"\n" for e in events))
            layout.write_json(
                directory / "native-ledger-delta.json",
                {"after_seq": len(events), "delta": {**DELTA, "revoked": [{"id": generation}]}},
            )
    assert len(seen) == 24
    # Once by the encoder that is kept, and once by each of the 24 new ones.
    assert encodings.count == 1 + 24


def test_another_root_ledger_is_never_answered_with_the_held_bytes(tmp_path: Path) -> None:
    layout.ensure_run_dirs(tmp_path)
    encoder = StandingEncoder()
    for ledger in (ROOT, {**ROOT, "tier": "provisional"}, ROOT, {}):
        standing = standing_state(NativeRun(ledger=ledger, routing={}), tmp_path, 0)
        assert encoder.encode(standing) == jcs(standing) + b"\n"


def test_the_loop_encodes_its_root_ledger_once_for_all_generations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Raw(RevokingPlayer):
        def play(self, request: PlayRequest) -> None:
            assert request.native is not None
            raw = request.native.state_path.read_bytes()
            assert raw == jcs(json.loads(raw)) + b"\n"
            super().play(request)

    player = Raw()
    running = loop(tmp_path, player)
    assert running.native is not None
    encodings = LedgerEncodings(monkeypatch, running.native.ledger)
    running.run(4)
    assert len(player.states) == 4
    assert encodings.count == 1
