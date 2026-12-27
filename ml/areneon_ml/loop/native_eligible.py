"""The run-level native-eligible predicate of ``native-wave`` (ADR-032 section 7).

The batched native loop refuses the runs whose consumers need TypeScript belief, sheet or search
code that the native observation path does not port. A run with ``sheet_regimes`` is eligible: its
open-sheet games are played natively on the open format's export. So is a run with the
``opponent_sheet`` encoder option: the native rows build the block per request, and a game starts
natively only when the native routing ledger guarantees its blocks. The reasons are rule sentences,
never a value of the config. The TypeScript twin is ``nativeWaveRefusals``; both read
``fixtures/native-loop/native-eligible.json``.
"""

from __future__ import annotations

from typing import Any

#: The candidate feature sets the Rust worker builds (``FeatureServing::new``), in its order.
NATIVE_FEATURE_SETS = ("probe-damage/1", "probe-damage/4", "probe-damage-sheet/1")
_TAIL = " is refused for native-wave runs (ADR-032 section 7)"


_ABSENT: Any = object()


def _member(value: Any, key: str) -> Any:
    """The member or ``_ABSENT``; a JSON ``null`` is present (as in the TypeScript twin)."""
    return value.get(key, _ABSENT) if isinstance(value, dict) else _ABSENT


def native_wave_refusals(
    config: Any, *, search: bool = False, preview_solve: bool = False
) -> list[str]:
    """Why a run cannot play ``native-wave``, in a fixed order; an empty list means it can."""
    why: list[str] = []
    options = _member(_member(_member(config, "model"), "encoder"), "options")
    named = _member(_member(options, "candidate_features"), "feature_set")
    if named is not _ABSENT and named not in NATIVE_FEATURE_SETS:
        why.append("the candidate feature set is not served natively (ADR-032 section 7)")
    if _member(_member(config, "generation"), "search_labels") is not _ABSENT:
        why.append(f"generation.search_labels{_TAIL}")
    if search:
        why.append(f"a search candidate{_TAIL}")
    if preview_solve:
        why.append(f"a Team Preview solver{_TAIL}")
    return why
