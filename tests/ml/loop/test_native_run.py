"""A natively played generation through the driver (ADR-032 section 7, N7 S7f): the standing file
the play script is given, the events it hands back staged in the partial directory and appended
to the run log after the commit, the history entry kept with the generation, and a resume that
appends what a crash kept out of the log. The play script is a stand-in (the real one is exercised
by the TypeScript tests): the driver is what is under test here."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.backend_event import GENESIS, line_hash
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_ml.loop import layout
from areneon_ml.loop.backend_events import EVENT_LOG, STAGED, read_run_log
from areneon_ml.loop.native_run import HISTORY, NativeRun, routed_policy_id_of
from areneon_ml.loop.play import PlayRequest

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
    ]


def test_a_crash_between_the_commit_and_the_append_is_repaired_at_the_resume(
    tmp_path: Path,
) -> None:
    with pytest.raises(Killed):
        loop(tmp_path, NativePlayer(), killer(1, "committed")).run(1)
    assert not (tmp_path / EVENT_LOG).exists()
    loop(tmp_path, NativePlayer()).run(1)
    assert len(read_run_log(tmp_path)) == 1


def test_the_routed_id_is_a_valid_policy_id_other_than_the_pairs() -> None:
    pair = "policy:" + "c" * 64
    routed = routed_policy_id_of(pair)
    assert re.fullmatch(r"policy:[0-9a-f]{64}", routed)
    assert routed != pair
    assert routed == routed_policy_id_of(pair)
