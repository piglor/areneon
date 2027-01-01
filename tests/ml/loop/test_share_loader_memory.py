"""``--share-loader-memory``: the results of the early load workers are read where they wrote them.
What is trained and written is the same, and every round finds the room free again."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from tests.ml.loop import test_keep_loaders as keep
from tests.ml.loop import test_train_beside as beside
from tests.ml.loop.test_early_load import scratch
from tests.ml.loop.test_keep_loaders import kept_loop, pids
from tests.ml.loop.test_train_before_stream import early_loop
from tests.ml.loop.test_train_beside import files

plain = beside.plain
trained_by = beside.trained_by
crews = keep.crews


@pytest.mark.parametrize("kept", [True, False])
def test_rounds_with_shared_memory_are_the_same_bytes(  # noqa: PLR0913, PLR0917
    tmp_path: Path,
    plain: Path,
    trained_by: list[str],
    crews: list[list[Any]],
    kept: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    loop = kept_loop(tmp_path) if kept else early_loop(tmp_path)
    loop.share_loader_memory = True
    loop.run(3)
    assert trained_by == ["train-beside"] * 3
    assert files(tmp_path) == files(plain)
    assert scratch(tmp_path) == []
    assert (pids(crews[0]) == pids(crews[2])) is kept
    # All of them, also in the later rounds: nothing of the round before holds on to the room.
    line = r"early load: (\d+) of (\d+) Episodes .*, (\d+) results in shared memory"
    said = re.findall(line, capsys.readouterr().err)
    assert len(said) == 3
    assert all(used == episodes == shared != "0" for used, episodes, shared in said)
