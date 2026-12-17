"""Rings of the service tests are anonymous memfds: none ever appears in ``/dev/shm``."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.ml.native_play import support

SHM = Path("/dev/shm")


@pytest.fixture(autouse=True)
def no_ring_is_left_behind() -> Iterator[None]:
    """After a test, fail if an object named for a run id it made (``support.new_run_id``) is in
    ``/dev/shm`` (and remove it): a ring has no name, and an object of another process is never
    touched."""
    support.made_run_ids.clear()
    yield
    left = [p for run in support.made_run_ids for p in SHM.glob(f"areneon-ring-{run}-*")]
    for path in left:
        os.unlink(path)
    support.made_run_ids.clear()
    assert not left, f"the test left {len(left)} ring object(s) in /dev/shm"
