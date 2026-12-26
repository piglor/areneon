"""``--early-start-check``: the next pair is sent to the inference service while this generation is
sealed. The generations are the same bytes, and nothing depends on the answer before the commit."""

from __future__ import annotations

from pathlib import Path

import pytest
from areneon_ml.loop import layout
from areneon_ml.loop.play import PlayError, PlayRequest

from tests.ml.loop.support import FakePlayer, make_loop, manifests


class Reloading(FakePlayer):
    """Notes what it is asked for, and what the run directory held then."""

    def __init__(self, run_dir: Path) -> None:
        super().__init__()
        self.run_dir = run_dir
        self.asked: list[tuple[str, int, str, str]] = []
        self.fails: int | None = None

    def reload(self, generation: int, preview: str, battle: str) -> None:
        # The service reads the checkpoints: they are stored. Their generation is not committed.
        for name in (preview, battle):
            assert list((self.run_dir / "checkpoints").rglob(f"*{name}*"))
        assert not layout.generation_dir(self.run_dir, generation - 1).exists()
        self.asked.append(("reload", generation, preview, battle))

    def play(self, request: PlayRequest) -> None:
        self.asked.append(("play", request.generation, request.preview, request.battle))
        if request.generation == self.fails:
            raise PlayError("the service refused the reload")
        super().play(request)


def test_the_next_pair_is_sent_before_the_commit_and_never_after_the_last_generation(
    tmp_path: Path,
) -> None:
    plain, ahead = Reloading(tmp_path / "plain"), Reloading(tmp_path / "ahead")
    make_loop(tmp_path / "plain", player=plain).run(3)
    loop = make_loop(tmp_path / "ahead", player=ahead)
    loop.early_start_check = True
    loop.run(3)
    assert [what[:2] for what in plain.asked] == [("play", 1), ("play", 2), ("play", 3)]
    assert [what[:2] for what in ahead.asked] == [
        ("reload", 1),
        ("play", 1),
        ("reload", 2),
        ("play", 2),
        ("reload", 3),
        ("play", 3),
    ]
    # Every generation is played with the pair that was sent ahead.
    sent, played = ahead.asked[::2], ahead.asked[1::2]
    assert [what[1:] for what in sent] == [what[1:] for what in played]
    assert manifests(tmp_path / "ahead") == manifests(tmp_path / "plain")


def test_a_check_that_fails_stops_the_run_after_the_generation_before_it_is_committed(
    tmp_path: Path,
) -> None:
    player = Reloading(tmp_path)
    player.fails = 2
    loop = make_loop(tmp_path, player=player)
    loop.early_start_check = True
    with pytest.raises(PlayError, match="refused the reload"):
        loop.run(3)
    assert layout.generation_dir(tmp_path, 1).is_dir()
    assert not layout.generation_dir(tmp_path, 2).exists()
    # Started again, the run goes on from there to the same end.
    player.fails = None
    make_loop(tmp_path, player=player).run(3)
    make_loop(tmp_path / "plain").run(3)
    assert manifests(tmp_path) == manifests(tmp_path / "plain")


def test_a_player_that_keeps_no_session_is_asked_nothing(tmp_path: Path) -> None:
    loop = make_loop(tmp_path)
    loop.early_start_check = True
    loop.run(2)
    assert len(manifests(tmp_path)) == 3
