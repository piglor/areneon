"""The driver keeps one play session for a run, ends it however the run ends, and a resumed run
starts a new one (no state of a dead session is read)."""

from __future__ import annotations

from pathlib import Path

import pytest
from areneon_ml.loop import layout
from areneon_ml.loop.play import PlayError, PlayRequest

from tests.ml.loop.support import FakePlayer, Killed, killer, make_loop, manifests


class SessionPlayer(FakePlayer):
    """A fake whose first ``play`` starts its "session" and whose ``close`` ends it."""

    def __init__(self, fail_at: int | None = None) -> None:
        super().__init__()
        self.session_open = False
        self.starts = 0
        self.closes = 0
        self.fail_at = fail_at

    def play(self, request: PlayRequest) -> None:
        if not self.session_open:
            self.session_open = True
            self.starts += 1
        if request.generation == self.fail_at:
            raise PlayError("the play session ended")
        super().play(request)

    def close(self) -> None:
        self.closes += 1
        self.session_open = False


def test_one_session_plays_every_generation_and_ends_with_the_run(tmp_path: Path) -> None:
    player = SessionPlayer()
    make_loop(tmp_path, player=player).run(3)
    assert [r.generation for r in player.requests] == [1, 2, 3]
    assert (player.starts, player.closes) == (1, 1)


def test_the_session_ends_when_a_generation_fails(tmp_path: Path) -> None:
    player = SessionPlayer(fail_at=2)
    with pytest.raises(PlayError):
        make_loop(tmp_path, player=player).run(3)
    assert (player.starts, player.closes) == (1, 1)
    # Generation 2 is void: its partial directory stays for the next driver to discard.
    assert layout.partial_dir(tmp_path, 2).is_dir()
    assert not layout.generation_dir(tmp_path, 2).exists()


def test_the_session_ends_when_the_driver_is_stopped(tmp_path: Path) -> None:
    player = SessionPlayer()
    with pytest.raises(Killed):
        make_loop(tmp_path, player=player, on_stage=killer(2, "played")).run(3)
    assert (player.starts, player.closes) == (1, 1)


def test_a_resumed_run_starts_a_new_session_and_replays_only_the_void_generation(
    tmp_path: Path,
) -> None:
    clean = tmp_path / "clean"
    make_loop(clean, player=SessionPlayer()).run(3)
    broken = tmp_path / "broken"
    dead = SessionPlayer(fail_at=2)
    with pytest.raises(PlayError):
        make_loop(broken, player=dead).run(3)
    resumed = SessionPlayer()
    result = make_loop(broken, player=resumed).run(3)
    assert result.resumed_from == 1
    assert result.discarded == [layout.partial_dir(broken, 2).name]
    assert [r.generation for r in resumed.requests] == [2, 3]  # from the commit, not the session
    assert (resumed.starts, resumed.closes) == (1, 1)  # a new session, ended by its run
    assert (dead.starts, dead.closes) == (1, 1)
    assert manifests(broken) == manifests(clean)


def test_a_player_with_no_session_is_left_alone(tmp_path: Path) -> None:
    make_loop(tmp_path, player=FakePlayer()).run(1)  # no close(): nothing to end
