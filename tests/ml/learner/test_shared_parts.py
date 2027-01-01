"""``--learner-shared-parts``: the learner's Battle passes without padding and repeats.

One update is the default path's up to float rounding, for every learner option, and over many
steps the weights stay as near to it as the default path is to itself in other micro-batches.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.learner.trainer import Learner, LearnerError
from areneon_ml.model.batch import ResidentQueries
from areneon_ml.model.network import ROLES, PolicyNetwork

from tests.ml.learner.support import networks, tiny_config
from tests.ml.learner.test_micro_batch import CASES, close, run
from tests.ml.learner.test_trainer import trajs

CPU = torch.device("cpu")


@pytest.fixture
def shared(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Every learner built after the call has the option on."""

    def turn_on() -> None:
        real = Learner.__init__

        def init(self: Learner, *args: Any, **kwargs: Any) -> None:
            real(self, *args, **{**kwargs, "shared_parts": True})

        monkeypatch.setattr(Learner, "__init__", init)

    return turn_on


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_first_steps_gradients_and_the_report_are_the_default_paths(
    name: str, tmp_path: Path, shared: Callable[[], None]
) -> None:
    case = CASES[name]()
    _, report, grads = run(case, 5, tmp_path)
    shared()
    student, report_s, grads_s = run(case, 5, tmp_path)
    assert student.networks["battle"].shared_parts
    assert all(anchor.shared_parts for anchor in student.anchors.values())
    assert len(grads) == len(grads_s)
    for one, other in zip(grads[0], grads_s[0], strict=True):
        assert torch.allclose(one, other, rtol=1e-3, atol=1e-5)
    close(report, report_s)


def weights_after(updates: int, **options: Any) -> tuple[torch.Tensor, int]:
    """All weights after some updates on the same games, and the optimiser steps they took."""
    config = tiny_config()
    student = Learner(config, networks(config), CPU, **options)
    games = trajs(config)
    steps = 0

    def count(*_: Any) -> None:
        nonlocal steps
        steps += 1

    for optimiser in student.optimisers.values():
        optimiser.register_step_post_hook(count)
    for _ in range(updates):
        student.train(games)
    return torch.cat(
        [p.detach().flatten() for role in ROLES for p in student.networks[role].parameters()]
    ), steps


def test_the_difference_does_not_outgrow_that_of_another_micro_batch() -> None:
    def apart(updates: int) -> tuple[float, float, float, int]:
        start, _ = weights_after(0)
        plain, steps = weights_after(updates, micro_batch=5)
        other, _ = weights_after(updates, micro_batch=7)
        shared, _ = weights_after(updates, micro_batch=5, shared_parts=True)
        moved = float((plain - start).norm())
        return (
            float((shared - plain).norm()) / moved,
            float((other - plain).norm()) / moved,
            moved,
            steps,
        )

    _, _, _, each = apart(1)
    ours, today, moved, steps = apart(math.ceil(300 / each))
    print(
        f"after {steps} steps: moved {moved:.4g}, shared {ours:.3g}, other micro-batch {today:.3g}"
    )
    assert steps >= 300
    assert ours <= 5 * today + 1e-6


def test_the_same_update_twice_is_the_same_bits() -> None:
    one, _ = weights_after(1, shared_parts=True)
    again, _ = weights_after(1, shared_parts=True)
    assert torch.equal(one, again)


READY = {"micro_batch": 5, "shared_parts": True, "resident_bytes": 1 << 28}


def test_ready_slot_actions_change_no_bit_and_are_used(monkeypatch: pytest.MonkeyPatch) -> None:
    ready: list[bool] = []
    real = PolicyNetwork._shared_logits

    def spy(self: PolicyNetwork, batch: Any, trunk: Any) -> torch.Tensor:
        ready.append(batch.real is not None)
        return real(self, batch, trunk)

    monkeypatch.setattr(PolicyNetwork, "_shared_logits", spy)
    plain, steps = weights_after(3, **READY)
    assert not any(ready)
    passes = len(ready)
    ready.clear()
    found, steps_r = weights_after(3, **READY, ready_actions=True)
    assert all(ready)
    assert len(ready) == passes > steps // 2
    assert steps == steps_r
    assert torch.equal(plain, found)


def test_without_room_for_the_slot_actions_each_pass_finds_them(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def full(*_: Any) -> bool:
        raise torch.cuda.OutOfMemoryError

    plain, _ = weights_after(1, **READY)
    assert "do not fit" not in capsys.readouterr().err
    for share in (full, lambda *_: False):
        monkeypatch.setattr(ResidentQueries, "share", share)
        found, _ = weights_after(1, **READY, ready_actions=True)
        assert torch.equal(plain, found)
        assert "ready slot actions do not fit" in capsys.readouterr().err


def test_a_graph_of_it_cannot_be_captured() -> None:
    config = tiny_config()
    with pytest.raises(LearnerError, match="shared parts"):
        Learner(config, networks(config), CPU, micro_batch=4, cuda_graphs=True, shared_parts=True)
