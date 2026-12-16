"""Ring objects of the service tests: none is left behind by a test."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

SHM = Path("/dev/shm")


def _rings() -> set[str]:
    return {p.name for p in SHM.glob("areneon-ring-*")} if SHM.is_dir() else set()


@pytest.fixture(autouse=True)
def no_ring_is_left_behind(request: pytest.FixtureRequest) -> Iterator[None]:
    """After a service test, unlink any ring its run made (so one failing test cannot leak 2 MB
    objects) and fail the test if there was one."""
    if not request.module.__name__.rsplit(".", 1)[-1].startswith("test_service"):
        yield
        return
    before = _rings()
    yield
    left = _rings() - before
    for name in left:
        os.unlink(SHM / name)
    assert not left, f"the test left {len(left)} ring object(s) in /dev/shm"
