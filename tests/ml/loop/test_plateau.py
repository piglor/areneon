"""The plateau match: when it is played, what stops the run, and what a failed one does."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop.plateau import Plateau, shared_options

from tests.ml.loop.test_run_limits import limits

#: Stands in for `python -m areneon_ml.loop`: keeps its arguments, prints the score a file names.
PROGRESS = """
import json, sys, time
from pathlib import Path

here = Path(__file__).parent
(here / "args.json").write_text(json.dumps(sys.argv[1:]))
score = json.loads((here / "score.json").read_text())
if score == "hang":
    time.sleep(60)
if score is None:
    sys.exit(3)
args = dict(zip(sys.argv[3::2], sys.argv[4::2]))
sample = {"match_id": f"anchor-g{args['--anchors']}-sample", "score_ppm": score}
other = {"match_id": f"anchor-g{args['--anchors']}-argmax", "score_ppm": 1}
print(json.dumps({"generations": [{"matches": [other, sample]}]}))
"""


@pytest.fixture
def plateau(tmp_path: Path) -> Plateau:
    (tmp_path / "progress.py").write_text(PROGRESS)
    return Plateau(
        tmp_path / "run",
        limits(tmp_path, plateau_every=5),
        tmp_path,
        [sys.executable, str(tmp_path / "progress.py")],
        ["--native-wave", "--engine-data", "data.json", "--node=node24"],
        {"PATH": os.environ["PATH"]},
    )


def play(plateau: Plateau, judged: int, score: Any) -> tuple[str, int] | None:
    """Start the match that is due at ``judged`` and wait for its result."""
    (plateau.folder / "score.json").write_text(json.dumps(score))
    assert plateau.step(judged) is None
    assert plateau.playing is not None
    plateau.playing[1].wait(30)
    return plateau.step(judged)


def test_the_newest_pair_plays_its_own_earlier_pair_at_every_fifth_generation(
    plateau: Plateau,
) -> None:
    assert plateau.step(4) is None
    assert plateau.playing is None
    assert play(plateau, 5, 600_000) is None
    args = json.loads((plateau.folder / "args.json").read_text())
    assert args[0] == "progress"
    assert args[1] == "--allow-pruned"
    named = dict(zip(args[2:-3:2], args[3:-3:2], strict=True))
    assert (named["--generation"], named["--anchors"], named["--anchor-games"]) == ("5", "0", "200")
    assert args[-3:] == ["--engine-data", "data.json", "--node=node24"]
    assert plateau.results == [(5, 600_000)]
    assert plateau.notes == ["generation 5: scores 60.0% against generation 0"]
    assert plateau.step(9) is None
    assert plateau.playing is None


def test_a_match_is_always_played_with_the_teams_of_the_run() -> None:
    """Another team dataset is never handed on, so the record is of the run's own teams."""
    other = ["--eval-dataset-dir", "x", "--eval-dataset-hash=y", "--node", "node24"]
    assert shared_options(other) == ["--node", "node24"]


def test_a_match_with_teams_of_its_own_names_them_and_their_hash(plateau: Plateau) -> None:
    """The run's validation teams are too few for a match of a thousand games."""
    own = replace(plateau.limits, plateau_teams_hash="a" * 64)
    match = replace(plateau, limits=own, teams=plateau.folder / "teams")
    assert play(match, 5, 600_000) is None
    args = json.loads((plateau.folder / "args.json").read_text())
    at = args.index("--eval-dataset-dir")
    teams = str(plateau.folder / "teams")
    assert args[at : at + 4] == ["--eval-dataset-dir", teams, "--eval-dataset-hash", "a" * 64]


def test_only_results_in_a_row_under_the_limit_stop_the_run(plateau: Plateau) -> None:
    assert play(plateau, 5, 519_999) is None
    assert play(plateau, 10, 520_000) is None
    assert play(plateau, 15, 400_000) is None
    assert play(plateau, 20, 519_999) == ("plateau", 20)


@pytest.mark.parametrize("score", [None, "not a number"])
def test_two_matches_in_a_row_without_a_score_stop_the_run(plateau: Plateau, score: Any) -> None:
    assert play(plateau, 5, score) is None  # it failed, or printed something else
    assert plateau.as_dict() == {"done": 5, "missed": 1, "results": []}
    assert plateau.notes[0].startswith("generation 5: its plateau match gave no score (")
    assert play(plateau, 10, 600_000) is None
    assert plateau.missed == 0  # not in a row
    assert play(plateau, 15, score) is None
    assert play(plateau, 20, score) == ("plateau_unchecked", 20)


def test_what_a_match_says_on_stderr_is_in_the_log(plateau: Plateau) -> None:
    script = plateau.folder / "progress.py"
    script.write_text('import sys; print("why", file=sys.stderr); sys.exit(sys.stdin.read() != "")')
    assert play(plateau, 5, 1) is None
    assert (plateau.folder / "watchdog.log").read_text() == "why\n"
    assert "gave no score (0)" in plateau.notes[0]


def test_the_run_goes_on_while_a_match_is_played_and_its_end_ends_the_match(
    plateau: Plateau,
) -> None:
    (plateau.folder / "score.json").write_text('"hang"')
    plateau.step(5)
    assert plateau.step(7) is None
    assert plateau.playing is not None
    child = plateau.playing[1]
    began = time.monotonic()
    plateau.end()
    assert child.poll() is not None
    assert time.monotonic() - began < 10
    plateau.end()  # nothing is being played


def test_a_later_start_goes_on_after_the_last_result(plateau: Plateau) -> None:
    again = Plateau(
        *(plateau.run_dir, plateau.limits, plateau.folder, plateau.command, [], {}),
        results=[(5, 1)],
        done=10,
        missed=1,
    )
    assert again.asked == 10


def test_only_the_shared_options_are_taken_over() -> None:
    words = ["--worker-python", "py", "--backend-ledger", "x", "--node", "n"]
    assert shared_options(words) == ["--worker-python", "py", "--node", "n"]
