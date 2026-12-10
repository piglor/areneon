"""The rebind verification of engine-data-2 (part two_b; see ``rebind_corpus``)."""

from __future__ import annotations

import pytest

from tests.scripts.rebind_corpus import check


@pytest.mark.parametrize("name", ["matchup-recent-history", "matchup-target-recent-history"])
def test_the_part_is_what_the_committed_record_declares(name: str) -> None:
    check("engine-data-2", name)
