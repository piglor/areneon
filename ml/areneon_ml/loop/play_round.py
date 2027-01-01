"""One round of a run, from the standing it is played on to its commit.

Everything that belongs to one round and not to the run is here, so that the driver keeps no
"current round" beside it: what the games are played by and on, what the audit of this round was
asked for, and what watches its files. ``standing`` is the mark (``native_run.standing_mark``) of
what decided how its games are played. A round is taken over only while that still holds: the
games of a round that was played on a ledger, a routing or a mode that an event has changed since
are not this run's games.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the driver reads this module
    from areneon_ml.loop.audit_schedule import Programs
    from areneon_ml.loop.driver import Frozen, Timing
    from areneon_ml.loop.native_run import NativeRequest
    from areneon_ml.loop.tree_hash import TreeHash


@dataclass
class PlayRound:
    """A round that is played, checked, trained on or being committed."""

    generation: int
    #: The pair that plays, which is an older one with ``ppo.rounds_behind``.
    plays: Frozen
    work: Path
    timing: Timing
    #: The newest committed generation when the round was started: its games are played on the
    #: standing after that one.
    last_committed: int
    #: The training teams file the games are played with (None: generated teams).
    teams: str | None = None
    #: What the play side was asked for, and the mark of the standing it was given; None for a run
    #: with no native backend.
    request: NativeRequest | None = None
    standing: str | None = None
    #: The audit setting and the programs of this round (``loop.audit_schedule``), and whether the
    #: checkout changed while it was played.
    audit: str | None = None
    programs: Programs | None = None
    changed_during_play: bool = False
    #: The play side's summary, once the round is taken over.
    summary: dict[str, Any] | None = None
    #: The process that hashes the round's files beside the training (``--hash-beside-training``).
    hashing: TreeHash | None = None

    @property
    def pair(self) -> str:
        return self.plays.policy_id

    def close(self) -> None:
        """End what still watches the round's files. Safe at any time, and twice."""
        if self.hashing is not None:
            self.hashing.close()
            self.hashing = None
