"""The digest service over a played game's own queries: one reduction per channel (#1539).

The writers ask for the digest of every decision of a game in turn, each query holding the
channel up to its request. Re-reducing that channel from its first line at every decision is
quadratic in the game's length; the service keeps one reduction per channel and feeds it only
the lines it has not seen. The digests are the reference encoder's, byte for byte
(``fixtures/native-loop/audit-stream-digests.json`` holds the digests the per-query path
gives: a new service, and so a whole reduction, for each query)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import digest_service
from areneon_ml.loop.digest_service import DigestService
from areneon_ml.reducer import reducer as reducer_module

from tests.ml.model.support import RANDOM, candidates_for, encoder, request_points

DIGESTS = Path(__file__).resolve().parents[3] / "fixtures/native-loop/audit-stream-digests.json"


def game_queries(path: Path, player: str) -> list[dict[str, Any]]:
    """The audit queries of one seat of a committed battle: its channel up to each request."""
    battle = json.loads(path.read_text())
    lines = battle["channels"][player]["lines"]
    team = {"team": battle["teams"][player]}
    return [
        {
            "observation": {
                "kind": "preview" if body.get("teamPreview") else "battle",
                "player": player,
                "log": lines[: position + 1],
                "team": team,
            },
            "candidates": candidates_for(body),
        }
        for position, body in request_points(lines)
    ]


def stream() -> dict[str, list[dict[str, Any]]]:
    return {
        f"{path.stem}-{player}": game_queries(path, player)
        for path in RANDOM[:3]
        for player in ("p1", "p2")
    }


def test_the_digests_are_the_ones_the_per_query_path_gave() -> None:
    recorded = json.loads(DIGESTS.read_text(encoding="utf-8"))
    service = DigestService(encoder())
    got = {name: [service.digest(q) for q in queries] for name, queries in stream().items()}
    assert got == recorded["digests"]
    assert all(len(items) > 3 for items in got.values())


def test_interleaved_games_give_the_same_digests_as_in_turn() -> None:
    recorded = json.loads(DIGESTS.read_text(encoding="utf-8"))["digests"]
    games = stream()
    service = DigestService(encoder())
    got: dict[str, list[str]] = {name: [] for name in games}
    # round robin: concurrent writers interleave their games' queries on the one service
    for number in range(max(len(items) for items in games.values())):
        for name, queries in games.items():
            if number < len(queries):
                got[name].append(service.digest(queries[number]))
    assert got == recorded


def test_a_repeat_and_a_step_back_restart_the_reduction_and_agree() -> None:
    queries = game_queries(RANDOM[0], "p1")
    service = DigestService(encoder())
    first = [service.digest(q) for q in queries]
    assert [service.digest(q) for q in queries[::-1]] == first[::-1]
    assert service.digest(queries[2]) == first[2]
    assert service.digest(queries[2]) == first[2]


def test_another_player_or_team_restarts_the_session_and_agrees() -> None:
    """Negative control: the same log under another player or team is not an extension."""
    queries = game_queries(RANDOM[0], "p1")
    other_seat = game_queries(RANDOM[0], "p2")
    service = DigestService(encoder())
    service.digest(queries[-1])
    (session,) = service._sessions
    assert session.continues(queries[-1])
    for changed in (
        {**queries[-1], "observation": {**queries[-1]["observation"], "player": "p2"}},
        {**queries[-1], "observation": {**queries[-1]["observation"], "team": {"team": []}}},
        {
            **queries[-1],
            "observation": {
                **queries[-1]["observation"],
                "team": other_seat[-1]["observation"]["team"],
            },
        },
    ):
        assert not session.continues(changed)
        fresh = DigestService(encoder())
        try:
            expected: object = fresh.digest(changed)
        except digest_service.DigestRefused:
            expected = None
        try:
            got: object = service.digest(changed)
        except digest_service.DigestRefused:
            got = None
        assert got == expected
    # the original channel still digests as before, whichever session serves it
    assert service.digest(queries[-1]) == DigestService(encoder()).digest(queries[-1])


def test_a_game_is_reduced_once_not_once_per_decision(monkeypatch: pytest.MonkeyPatch) -> None:
    queries = game_queries(RANDOM[0], "p1")
    assert len(queries) > 3
    fed = 0
    original = reducer_module.ChannelReducer.feed

    def counting(self: Any, line: str) -> Any:
        nonlocal fed
        fed += 1
        return original(self, line)

    monkeypatch.setattr(reducer_module.ChannelReducer, "feed", counting)
    service = DigestService(encoder())
    for query in queries:
        service.digest(query)
    assert fed == len(queries[-1]["observation"]["log"])


def test_a_refusal_leaves_the_service_usable_and_agreeing() -> None:
    queries = game_queries(RANDOM[0], "p1")
    service = DigestService(encoder())
    expected = [DigestService(encoder()).digest(q) for q in queries]
    service.digest(queries[0])
    broken = json.loads(json.dumps(queries[1]))
    broken["observation"]["log"].insert(len(broken["observation"]["log"]) - 1, "|split|p2")
    with pytest.raises(digest_service.DigestRefused):
        service.digest(broken)
    assert [service.digest(q) for q in queries] == expected


def test_the_pool_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(digest_service, "MAX_CHANNELS", 2)
    recorded = json.loads(DIGESTS.read_text(encoding="utf-8"))["digests"]
    games = stream()
    service = DigestService(encoder())
    got: dict[str, list[str]] = {name: [] for name in games}
    for number in range(max(len(items) for items in games.values())):
        for name, queries in games.items():
            if number < len(queries):
                got[name].append(service.digest(queries[number]))
    assert got == recorded  # more channels than slots: restarts, never a wrong digest
    assert len(service._sessions) == 2


def test_serve_over_a_game_is_byte_identical_to_the_recorded_answers() -> None:
    recorded = json.loads(DIGESTS.read_text(encoding="utf-8"))["digests"]
    name, queries = next(iter(stream().items()))
    out = io.StringIO()
    source = io.StringIO(
        "".join(json.dumps({"id": i, "query": q}) + "\n" for i, q in enumerate(queries))
    )
    assert digest_service.serve(DigestService(encoder()), source, out) == 0
    answers = [json.loads(line) for line in out.getvalue().splitlines()][1:]
    assert answers == [{"id": i, "digest": d} for i, d in enumerate(recorded[name])]
