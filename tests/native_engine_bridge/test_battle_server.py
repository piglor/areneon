"""The native battle server's own logic, against a stand-in for the ``ninjask`` module (ADR-031 N2).

The real engine is exercised by the differential test of the package; here the
server's bookkeeping is: slots and handles, the forced tie (written once, never after the end),
the frame cap and the wire shapes.
"""

from __future__ import annotations

import importlib.util
import io
import json
import struct
import sys
import types
from pathlib import Path
from typing import Any

import pytest

SERVER = (
    Path(__file__).resolve().parents[2] / "packages/native-engine-bridge/python/battle_server.py"
)


class FakeBatch:
    """Just enough of ``ninjask.Batch``: one scripted battle per slot."""

    def __init__(self, dex: object, slots: int, **_: object) -> None:
        self.turn_limit = 0
        self.ended: set[int] = set()
        self.forced: dict[int, Any] = {}
        self.chosen: list[tuple[int, int, str]] = []
        self.slots = slots

    def reset(self, slot: int, p1: str, p2: str, seed: str, forced: Any = None) -> None:
        if p1 == "bad":
            raise ValueError("bad team")
        if p1 == "unported":
            raise ValueError(
                "unsupported item mirrorherb (Garchomp): the engine does not simulate mirrorherb"
            )
        self.ended.discard(slot)
        self.forced[slot] = forced

    def channel(self, slot: int, seat: str, start: int = 0) -> list[str]:
        return ["|start"][start:]

    def take_draws(self, slot: int) -> list[tuple[str, list[str], list[str]]]:
        return [("random", ["2"], ["1"])]

    def done(self, slot: int) -> bool:
        return slot in self.ended

    def winner(self, slot: int) -> str | None:
        return "p1" if slot in self.ended else None

    def turn(self, slot: int) -> int:
        return 3

    def candidates(self, slot: int, seat: str) -> list[tuple[str, bool]]:
        return [("move 1", False), ("move 2", True)]

    def request_hash(self, slot: int, seat: str) -> str:
        return "a" * 64

    def battle(self, slot: int) -> FakeBattle:
        return FakeBattle()

    def set_forced_draws(self, slot: int, draws: Any) -> None:
        self.forced[slot] = draws

    def choose(self, picks: list[tuple[int, int, str]]) -> bytes:
        self.chosen.extend(picks)
        if picks[0][2] == "win":
            self.ended.add(picks[0][0])
        return b"\x00"


class FakeBattle:
    def copy(self) -> FakeBattle:
        return self

    def choose(self, seat: str, choice: str) -> None:
        if choice == "move 2":
            raise ValueError("unavailable")


def load() -> types.ModuleType:
    fake = types.ModuleType("ninjask")
    fake.Batch = FakeBatch  # type: ignore[attr-defined]
    fake.Dex = types.SimpleNamespace(load=lambda path: object())  # type: ignore[attr-defined]
    sys.modules["ninjask"] = fake
    spec = importlib.util.spec_from_file_location("battle_server_under_test", SERVER)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load()


def server(slots: int = 2) -> Any:
    return MODULE.Server(object(), slots)


def start(srv: Any, mode: str = "natural", judge: str = "all", team: str = "x") -> dict[str, Any]:
    item = {
        "battle_id": "b",
        "seed": "s",
        "teams": {"p1": team, "p2": "y"},
        "draws": [{"method": "random", "args": ["2"], "result": ["1"]}],
        "mode": mode,
        "judge": judge,
    }
    out: dict[str, Any] = srv.handle({"op": "start", "items": [item]})["items"][0]
    return out


def test_a_start_returns_channels_draws_candidates_and_a_handle() -> None:
    srv = server()
    out = start(srv)
    assert out["ok"] is True
    assert out["handle"] == "b#0"
    body = out["output"]
    assert body["channels"] == {"p1": ["|start"], "p2": ["|start"]}
    assert body["draws"] == [{"method": "random", "args": ["2"], "result": ["1"]}]
    assert body["ended"] is False
    assert body["candidates"]["p1"] == [
        {"choice": "move 1", "pending": False, "legal": True},
        {"choice": "move 2", "pending": True, "legal": False},
    ]
    assert body["request_hash"] == {"p1": "a" * 64, "p2": "a" * 64}


def test_judge_pending_only_judges_the_pending_candidates() -> None:
    body = start(server(), judge="pending")["output"]
    assert [c["legal"] for c in body["candidates"]["p1"]] == [True, False]


def test_judge_none_lists_the_candidates_without_judging_any() -> None:
    body = start(server(), judge="none")["output"]
    assert body["candidates"]["p1"] == [
        {"choice": "move 1", "pending": False, "legal": True},
        {"choice": "move 2", "pending": True, "legal": True},
    ]


def test_a_refused_start_gives_its_slot_back_and_reports_only_the_error_class() -> None:
    srv = server(1)
    out = start(srv, team="bad")
    assert out == {"ok": False, "error": "ValueError"}
    assert start(srv)["ok"] is True


def test_an_unported_team_refusal_carries_its_text_and_no_other_error_does() -> None:
    srv = server(1)
    out = start(srv, team="unported")
    assert out["error"] == "ValueError"
    assert out["refusal"].startswith("unsupported item mirrorherb")
    assert "refusal" not in start(srv, team="bad")
    assert start(srv)["ok"] is True


def test_no_free_slot_is_that_battles_failure() -> None:
    srv = server(1)
    start(srv)
    assert start(srv) == {"ok": False, "error": "RuntimeError"}


def step(srv: Any, handle: str, actions: list[dict[str, Any]], draws: Any = None) -> dict[str, Any]:
    item = {"handle": handle, "actions": actions, "draws": draws or []}
    out: dict[str, Any] = srv.handle({"op": "step", "items": [item]})["items"][0]
    return out


def test_a_forced_tie_writes_the_tie_lines_once_and_ends_the_battle_without_a_winner() -> None:
    srv = server()
    handle = start(srv)["handle"]
    out = step(srv, handle, [{"kind": "command", "command": "forcetie"}])["output"]
    assert out["ended"] is True
    assert out["winner"] is None
    assert out["channels"]["p1"][-2:] == MODULE.FORCED_TIE_LINES
    assert out["candidates"] == {}
    again = step(srv, handle, [{"kind": "command", "command": "forcetie"}])["output"]
    assert again["channels"]["p1"] == []


def test_a_forced_tie_after_the_battle_ended_writes_nothing() -> None:
    srv = server()
    handle = start(srv)["handle"]
    out = step(
        srv,
        handle,
        [
            {"kind": "choice", "seat": "p1", "choice": "win"},
            {"kind": "command", "command": "forcetie"},
        ],
    )["output"]
    assert out["ended"] is True
    assert out["winner"] == "p1"
    assert MODULE.FORCED_TIE_LINES[1] not in out["channels"]["p1"]


def test_forced_mode_hands_the_steps_draws_to_the_engine() -> None:
    srv = server()
    handle = start(srv, mode="forced")["handle"]
    step(srv, handle, [], draws=[{"method": "random", "args": ["3"], "result": ["2"]}])
    assert srv.batch.forced[0] == [("random", ["3"], ["2"])]


def test_an_unknown_command_and_an_unknown_handle_are_that_battles_failure() -> None:
    srv = server()
    handle = start(srv)["handle"]
    assert step(srv, handle, [{"kind": "command", "command": "nope"}]) == {
        "ok": False,
        "error": "ValueError",
    }
    assert step(srv, "missing#9", []) == {"ok": False, "error": "KeyError"}


def test_release_frees_slots_and_ignores_unknown_handles() -> None:
    srv = server(1)
    handle = start(srv)["handle"]
    assert srv.handle({"op": "release", "handles": [handle, "missing#1"]}) == {"items": []}
    assert start(srv)["ok"] is True


def frame(payload: bytes) -> io.BytesIO:
    return io.BytesIO(struct.pack("<I", len(payload)) + payload)


def test_frames_are_read_whole_and_a_short_or_closed_stream_ends_the_loop() -> None:
    assert MODULE.read_frame(frame(b"{}")) == b"{}"
    assert MODULE.read_frame(io.BytesIO(b"")) is None
    assert MODULE.read_frame(io.BytesIO(struct.pack("<I", 5) + b"ab")) is None


def test_a_frame_above_the_maximum_fails_closed_before_it_is_read() -> None:
    huge = io.BytesIO(struct.pack("<I", MODULE.MAX_FRAME + 1))
    with pytest.raises(ValueError, match="larger than the maximum"):
        MODULE.read_frame(huge)


def test_the_draw_converters_round_trip() -> None:
    raw = [("shuffle", ["3", "0", "3"], ["2", "0", "1"])]
    assert MODULE.draws_in(MODULE.draws_out(raw)) == raw


def test_main_serves_frames_until_the_input_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = json.dumps({"op": "release", "handles": []}).encode()
    source = tmp_path / "in.bin"
    source.write_bytes(struct.pack("<I", len(request)) + request)
    sink = tmp_path / "out.bin"
    monkeypatch.setattr(
        sys, "argv", ["battle_server.py", "--dex", "d", "--in", str(source), "--out", str(sink)]
    )
    MODULE.main()
    data = sink.read_bytes()
    assert json.loads(data[4:]) == {"items": []}
