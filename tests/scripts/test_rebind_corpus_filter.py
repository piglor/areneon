"""Which configurations the rebind corpus check holds to the Substitute change."""

from __future__ import annotations

import pytest

from scripts import verify_encoder_rebind as verify
from tests.scripts.rebind_corpus import SUBSTITUTE_RECORDS, holds_history_facts


@pytest.mark.parametrize(
    ("name", "holds"),
    [
        ("harness", False),
        ("outcome", False),
        ("matchup-target-recent", False),
        ("history", True),
        ("matchup-recent-history", True),
        ("matchup-target-recent-history-outcome", True),
        ("lineage", True),
    ],
)
def test_only_the_configurations_with_history_facts_may_differ_as_a_historical_cut(
    name: str, holds: bool
) -> None:
    assert holds_history_facts(name) is holds


def test_the_expected_substitute_counts_name_exactly_the_history_configurations() -> None:
    names = {c.name for c in verify.configs() if holds_history_facts(c.name)}
    assert set(SUBSTITUTE_RECORDS) == names
