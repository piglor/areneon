"""``ppo.mirrored_passes``: which picture each pass shows, which old probability it is divided by,
and what stays as it was. (The refused combinations are in ``test_config``.)"""

from __future__ import annotations

import random
from typing import Any

import pytest
import torch
from areneon_ml.learner.config import RunConfig, RunConfigError, read_run_config
from areneon_ml.learner.data import Trajectory, trajectories
from areneon_ml.learner.trainer import Learner
from areneon_ml.model.encoder import Encoder
from areneon_ml.model.mirror import PICTURES
from areneon_ml.model.network import ROLES

from tests.ml.learner.support import POLICY, edited_config, episode_lines, learner, stream_of
from tests.ml.learner.test_config import raw
from tests.ml.learner.test_trainer import weights_id
from tests.ml.model.mirrored import mirrored_example
from tests.ml.model.support import game


def mirrored(old: str | None = "picture", **ppo: Any) -> RunConfig:
    def edit(config: dict[str, Any]) -> None:
        if old is not None:
            config["ppo"]["mirrored_passes"] = {"old_probability": old}
        config["ppo"].update(ppo)

    return edited_config(edit)


def told(config: RunConfig, picture: int) -> list[Trajectory]:
    """The battle of one seat as the learner reads it when it is told in ``picture``."""
    examples = []
    for played in episode_lines(0, "p1", random.Random(5)):
        example = played
        at = [c["choice"] for c in example["candidates"]].index(example["choice"])
        if example["observation"]["kind"] == "battle":
            example = mirrored_example(played, *PICTURES[picture])
            example["choice"] = example["candidates"][at]["choice"]
        examples.append(example)
    text, manifest = stream_of(examples)
    encoders = {role: Encoder(game(), config.model.encoder) for role in ROLES}
    return trajectories(text, manifest, encoders, POLICY)


def battles(found: list[Trajectory]) -> list[Trajectory]:
    return [t for t in found if t.role == "battle"]


def pictures_shown(student: Learner, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    seen: list[tuple[str, int]] = []
    shown = student._shown

    def spy(role: str, batch: Any, picture: int) -> Any:
        if torch.is_grad_enabled():
            seen.append((role, picture))
        return shown(role, batch, picture)

    monkeypatch.setattr(student, "_shown", spy)
    return seen


def test_each_pass_shows_the_next_picture_of_every_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = mirrored(epochs=5)
    student = learner(config)
    seen = pictures_shown(student, monkeypatch)
    student.train(told(config, 0))
    for role in ROLES:
        order = [p for r, p in seen if r == role]
        per_pass = len(order) // 5
        # The fifth pass begins again with the board as played.
        assert order == [p for p in (0, 1, 2, 3, 0) for _ in range(per_pass)]


def test_the_old_probability_of_a_picture_is_the_one_of_the_mirrored_position() -> None:
    config = mirrored("picture", epochs=4)
    student = learner(config)
    table = student._table("battle", battles(told(config, 0)))
    assert len(table.picture_log_probs) == 4
    assert table.picture_log_probs[0] is table.old_log_prob
    for picture in (1, 2, 3):
        there = student._table("battle", battles(told(config, picture))).old_log_prob
        assert torch.allclose(table.picture_log_probs[picture], there, atol=1e-6)
        assert not torch.allclose(table.old_log_prob, there, atol=1e-6)  # the control


def test_a_picture_pass_on_frozen_weights_has_ratio_1_and_a_played_one_has_not() -> None:
    for old, one in (("picture", True), ("played", False)):
        student = learner(mirrored(old, epochs=2))
        table = student._table("battle", battles(told(student.config, 0)))
        now = student._score("battle", table.steps, table.resident, 1)[0]
        assert torch.allclose(now, table.picture_log_probs[1], atol=1e-6) is one


def test_a_run_shorter_than_four_passes_scores_only_the_pictures_it_shows() -> None:
    student = learner(mirrored(epochs=2))
    table = student._table("battle", battles(told(student.config, 0)))
    assert len(table.picture_log_probs) == 2


def test_without_the_block_nothing_is_scored_or_swapped_and_one_pass_is_the_same_bytes() -> None:
    plain, one = learner(mirrored(None, epochs=1)), learner(mirrored(epochs=1))
    assert plain._table("battle", battles(told(plain.config, 0))).picture_log_probs == ()
    # One pass shows only the board as played: the block changes nothing yet.
    assert plain.train(told(plain.config, 0)) == one.train(told(one.config, 0))
    assert weights_id(plain) == weights_id(one)


def test_the_block_changes_what_is_learned_and_repeats() -> None:
    ids = []
    for old in (None, "picture", "picture", "played"):
        student = learner(mirrored(old, epochs=4))
        student.train(told(student.config, 0))
        ids.append(weights_id(student))
    plain, picture, again, played = ids
    assert picture == again
    assert len({plain["battle"], picture["battle"], played["battle"]}) == 3
    assert plain["preview"] != picture["preview"]


@pytest.mark.parametrize("name", ["empty", "unknown"])
def test_the_block_names_its_old_probability(name: str) -> None:
    with pytest.raises(RunConfigError):
        read_run_config(raw(f"invalid/mirrored-passes-{name}.json"))


def test_the_sample_is_read() -> None:
    assert read_run_config(raw("valid/mirrored-passes.json")).ppo.mirrored_passes == "picture"
    assert read_run_config(raw()).ppo.mirrored_passes is None
