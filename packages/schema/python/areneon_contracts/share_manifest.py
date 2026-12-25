"""The ShareManifest reader (contract ``share-manifest``), the twin of ``share-manifest.ts``.

One finished share of a ShareOrder, as the machine that played it delivers it. The schema checks
the shape; the rules it cannot say are checked here with the TS reader's words, which quote no
path or value.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from typing import Any

from areneon_contracts.contracts import ContractError, jcs, sha256_hex, validate

_SEGMENT = re.compile(r"[A-Za-z0-9._-]+")


class ShareManifestError(ValueError):
    """The value is not a ShareManifest this code may accept."""


def _rule(holds: bool, message: str) -> None:
    if not holds:
        raise ShareManifestError(message)


def _check_paths(paths: Sequence[str]) -> None:
    _rule(
        all(
            segment not in (".", "..") and _SEGMENT.fullmatch(segment) is not None
            for path in paths
            for segment in path.split("/")
        ),
        "paths must be safe relative paths: no absolute path, "
        "no empty, dot or dot-dot segment and no backslash",
    )
    _rule(list(paths) == sorted(set(paths)), "files must be sorted by path, each once")
    lowered = {path.lower() for path in paths}
    _rule(
        len(lowered) == len(paths),
        "paths must differ ignoring case: a case-insensitive disk would merge them",
    )
    directories = {
        "/".join(parts[:end])
        for parts in (path.split("/") for path in lowered)
        for end in range(1, len(parts))
    }
    _rule(not lowered & directories, "a path cannot be both a file and a directory")


def _check_games(*lists: list[int]) -> None:
    """Lists of which no two may hold one game, each sorted."""
    _rule(all(games == sorted(games) for games in lists), "a list of games must be sorted")
    every = [game for games in lists for game in games]
    _rule(len(set(every)) == len(every), "a game is listed twice")


def _check_native(play: dict[str, Any], played: set[int]) -> None:
    audit, shadow = play["audit"], play["shadow"]
    extra = play.get("extra_audit", {"checked": 0, "mismatched": 0})
    _rule(
        audit["checked"] + extra["checked"] <= audit["eligible"]
        and audit["mismatched"] <= audit["checked"]
        and extra["mismatched"] <= extra["checked"],
        "an audit compares no more decisions than there are "
        "and finds no more differences than it compares",
    )
    _check_games(shadow["replayed"], shadow["reference_limit"])
    _check_games(shadow["differing"])
    _rule(
        played.issuperset(shadow["replayed"] + shadow["reference_limit"])
        and set(shadow["replayed"]).issuperset(shadow["differing"]),
        "the shadow replays games that were played to an end, and only those can differ",
    )


def read_share_manifest(value: object) -> dict[str, Any]:
    """Read a ShareManifest: the schema, then the reader's rules. Returns a copy."""
    try:
        validate("share-manifest", value)
    except ContractError as exc:
        raise ShareManifestError(str(exc)) from exc
    assert isinstance(value, dict)  # validate() accepted an object
    manifest = copy.deepcopy(value)
    games, environment, play = manifest["games"], manifest["environment"], manifest["play"]
    _rule(
        manifest["pair"]["of_generation"] < manifest["generation"],
        "the pair that played must be of an earlier generation",
    )
    _check_paths([part["path"] for part in manifest["parts"]])
    _rule(
        any(part["kind"] == "games" for part in manifest["parts"]),
        "a share holds at least one part of kind games",
    )
    _check_games(games["played"], games["forfeited"], games["skipped"])
    sets = environment["processor"]["instruction_sets"]
    _rule(sets == sorted(set(sets)), "instruction_sets must be sorted, each once")
    native = play["kind"] == "native"
    _rule(
        all((field in environment) == native for field in ("graph_config_hash", "r_inv")),
        "graph_config_hash and r_inv are given for native play and only then",
    )
    if native:
        _check_native(play, set(games["played"]))
    return manifest


def share_manifest_hash(manifest: dict[str, Any]) -> str:
    """SHA-256 of the manifest's JCS bytes."""
    return sha256_hex(jcs(manifest))
