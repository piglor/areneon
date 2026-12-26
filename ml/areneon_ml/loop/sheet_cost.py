"""What the opponent sheet cost one generation: the ``sheet_cost`` value of the run metrics.

The play command prints what it timed itself (``packages/showdown-bridge/src/sheet-clock.ts``):
the blocks of the games played on Showdown, and the blocks of the training stream. The blocks of
natively played games are timed by their host while they play (``sheet_build_ns``) and by their
writers, which build each one again (``sheet_blocks``); both are in the native summary. Outside
every hash.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_NS_PER_MS = 1_000_000


def sheet_cost(
    printed: Mapping[str, int], summary: Mapping[str, Any] | None
) -> dict[str, int] | None:
    """The generation's cost, or None for a pair that reads no sheet.

    None as well when a part of a native run's cost was not timed (a generation put together from
    the shares of several play units, a host without the timer): a total that leaves a part out
    would read as a smaller cost. A voided native attempt's blocks count in ``play_ms`` even when
    the committed attempt played every game on Showdown.
    """
    if not printed:
        return None
    native_blocks = native_play_ms = writer_ms = 0
    if summary is not None:
        if "units" in summary:
            return None
        blocks = summary.get("sheet_blocks")
        build_ns = ((summary.get("wave") or {}).get("host_stats") or {}).get("sheet_build_ns")
        if (summary.get("native") or {}).get("native_games", 0) > 0:
            if blocks is None or build_ns is None:
                return None
            native_blocks, writer_ms = blocks["decisions"], blocks["ms"]
        native_play_ms = round((build_ns or 0) / _NS_PER_MS)
    play_ms = printed["play_ms"] + native_play_ms
    return {
        "blocks": printed["blocks"] + native_blocks,
        "play_ms": play_ms,
        "writer_ms": writer_ms,
        "load_ms": printed["load_ms"],
        "total_ms": play_ms + writer_ms + printed["load_ms"],
        "episodes": printed["episodes"],
        "rebuilt_episodes": printed["rebuilt_episodes"],
    }
