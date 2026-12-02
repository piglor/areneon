"""The behaviour id of the games a native generation sent to Showdown (ADR-032 section 4), kept
apart from the native run module so readers of a run (the inspector) need not name the backend."""

from __future__ import annotations

from areneon_contracts.contracts import jcs, sha256_hex


def routed_policy_id_of(policy_id: str) -> str:
    """The behaviour id of the routed Showdown games (ADR-032 section 4): ``policy:`` + the
    SHA-256 of the JCS of ``{native_routed_of: <the pair's id>}``, a valid policy id that is
    another policy than the pair's own and than any baseline."""
    return f"policy:{sha256_hex(jcs({'native_routed_of': policy_id}))}"
