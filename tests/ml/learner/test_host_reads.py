"""The learner's loss tallies stay on the device during the optimiser steps: the host reads them
once per epoch (the ``target_kl`` check) and once per update (the report), never once per
minibatch or micro-batch, so a GPU update does not stop the host at every step."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from typing import Any

import pytest
import torch
from areneon_ml.learner.config import RunConfig
from areneon_ml.learner.trainer import Learner

from tests.ml.learner.support import networks, tiny_config
from tests.ml.learner.test_shared_trunk import shared_config
from tests.ml.learner.test_trainer import trajs

CPU = torch.device("cpu")
#: The tensor methods that copy a value to the host.
READS = ("cpu", "item", "tolist", "__float__", "__int__", "__bool__")
#: A target_kl the tiny run never reaches: the check runs every epoch and never stops it.
NEVER = 10**9


@contextlib.contextmanager
def counted_reads() -> Iterator[list[int]]:
    """Count the host reads of tensors, outside the optimiser's own step and clip (Adam reads its
    step counter on the host; that is torch's, not the learner's)."""
    count = [0]
    paused = [0]
    saved: list[tuple[Any, str, Any]] = []

    def counting(original: Callable[..., Any]) -> Callable[..., Any]:
        def read(*args: Any, **kwargs: Any) -> Any:
            if not paused[0]:
                count[0] += 1
            return original(*args, **kwargs)

        return read

    def pausing(original: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            paused[0] += 1
            try:
                return original(*args, **kwargs)
            finally:
                paused[0] -= 1

        return call

    targets: list[tuple[Any, str, Callable[..., Any]]] = [
        (torch.Tensor, name, counting) for name in READS
    ]
    targets += [
        (torch.optim.Adam, "step", pausing),
        (torch.nn.utils, "clip_grad_norm_", pausing),
    ]
    try:
        for owner, name, wrap in targets:
            original = getattr(owner, name)
            saved.append((owner, name, original))
            setattr(owner, name, wrap(original))
        yield count
    finally:
        for owner, name, original in reversed(saved):
            setattr(owner, name, original)


def host_reads(config: RunConfig, micro_batch: int | None) -> tuple[int, int]:
    """Host reads of one update, and its optimiser steps (one scoring pass per role)."""
    student = Learner(config, networks(config), CPU, micro_batch=micro_batch, score_batch=1000)
    work = trajs(config)
    with counted_reads() as count:
        report = student.train(work)
    return count[0], report.roles["battle"].optimiser_steps


@pytest.mark.parametrize("make", [tiny_config, shared_config], ids=["per-role", "shared-trunk"])
@pytest.mark.parametrize("micro_batch", [None, 1], ids=["whole", "micro-1"])
def test_the_host_reads_do_not_grow_with_the_optimiser_steps(
    make: Callable[..., RunConfig], micro_batch: int | None
) -> None:
    few, few_steps = host_reads(make(minibatch_size=64, target_kl_micro=NEVER), micro_batch)
    many, many_steps = host_reads(make(minibatch_size=4, target_kl_micro=NEVER), micro_batch)
    assert many_steps > few_steps
    assert many == few
