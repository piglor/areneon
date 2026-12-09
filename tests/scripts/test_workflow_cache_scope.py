"""A workflow that builds a caller-chosen ref never writes a cache or runs an action from that ref.

`native-module.yml` is dispatched on main but checks out `inputs.ref`, which may be any
commit, a pull request head included. Code from that ref runs with main's cache scope: a
cache it saved would be restored by CI on main (cache poisoning), and a local action
(`uses: ./...`) is read from the ref itself. So such a workflow may only restore caches
(`actions/cache/restore`) and use pinned remote actions.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REF_BUILDERS = [ROOT / ".github/workflows/native-module.yml"]


def cache_scope_violations(text: str) -> list[str]:
    found: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        match = re.match(r"-?\s*uses:\s*(\S+)", stripped)
        if match is None:
            continue
        target = match.group(1)
        if target.startswith("./"):
            found.append(f"runs a local action {target}")
        elif re.match(r"actions/cache(/save)?@", target):
            found.append(f"can save a cache with {target.split('@')[0]}")
    return found


@pytest.mark.parametrize("path", REF_BUILDERS, ids=lambda p: p.name)
def test_a_ref_builder_only_restores_caches_and_runs_no_local_action(path: Path) -> None:
    assert cache_scope_violations(path.read_text(encoding="utf-8")) == []


def test_the_check_flags_a_saving_cache_and_a_local_action() -> None:
    text = """
    steps:
      - uses: actions/cache@0000000000000000000000000000000000000000 # v6
      - uses: actions/cache/save@0000000000000000000000000000000000000000 # v6
      - uses: ./.github/actions/pnpm-install
    """
    assert cache_scope_violations(text) == [
        "can save a cache with actions/cache",
        "can save a cache with actions/cache/save",
        "runs a local action ./.github/actions/pnpm-install",
    ]


def test_the_check_allows_a_restore_and_ignores_comments() -> None:
    text = """
    steps:
      # - uses: actions/cache@0000000000000000000000000000000000000000
      - uses: actions/cache/restore@0000000000000000000000000000000000000000 # v6
      - uses: actions/checkout@0000000000000000000000000000000000000000 # v7
    """
    assert cache_scope_violations(text) == []
