"""The check that training code reads one player's view only."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import check_one_player_reads as check


@pytest.mark.parametrize(
    "line",
    [
        "state = batch.battle(0)",
        "legal = b.joint_choices(0)",
        "a = b.sample_joint_choice(0, rng)",
        "a = b.random_choice(0)",
        "c = batch.candidates(0, 'p1')",
        "lines = batch.channel(0, 'omniscient')",
        "batch.take_draws(0)",
        "from ninjask.choices import joint_choices",
        "f = getattr(batch, 'battle')",
    ],
)
def test_a_read_of_the_whole_battle_is_refused_everywhere(line: str) -> None:
    assert len(check.problems(line, "envs.py", True)) == 1
    assert check.problems(line, "net.py", False)[0].startswith("net.py:1: ")


def test_which_player_decides_stays_in_the_routing_file() -> None:
    line = "side = o['who']"
    assert check.problems(line, "envs.py", True) == []
    assert len(check.problems(line, "net.py", False)) == 1


def test_the_command_reads_every_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    model, envs = tmp_path / "model.py", tmp_path / "envs.py"
    args = [str(model), "--routing", str(envs)]
    model.write_text("x = o['obs']\n")
    envs.write_text("o = batch.observe()\nside = o['who']\nbatch.step([0])\nbatch.winner(0)\n")
    assert check.main(args) == 0
    model.write_text("x = batch.battle(0)\n")
    assert check.main(args) == 1
    assert "model.py:1: .battle" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError):  # a wrong path must not pass
        check.main([str(tmp_path / "missing.py")])
