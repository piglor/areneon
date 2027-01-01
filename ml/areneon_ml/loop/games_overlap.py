"""The run's own switches for what the games phase does at the same time: plain settings."""

from __future__ import annotations

from dataclasses import dataclass

CALLS_AHEAD = (1, 2)  # what ``--calls-ahead`` may say, as the inference service's own


@dataclass(frozen=True)
class GamesOverlap:
    """What a run's game workers and inference service do at the same time that they do one after
    the other by default. The same questions get the same answers, and every game has the same
    record, so nothing of it enters a hash."""

    #: A worker has all its games in flight, up to its slots, and not half of them
    #: (``--all-games-at-once``).
    all_games: bool = False
    #: Half of a worker's games goes on to its next questions without waiting for its turn
    #: (``--halves-go-on``).
    halves_go_on: bool = False
    #: How many calls are on their way to the GPU at once (``--calls-ahead``).
    calls_ahead: int = 1

    @property
    def flags(self) -> dict[str, str]:
        """The inference service's arguments for what differs from its defaults."""
        return {
            **({"--in-flight": "all"} if self.all_games else {}),
            **({"--halves": "go-on"} if self.halves_go_on else {}),
            **({"--calls-ahead": str(self.calls_ahead)} if self.calls_ahead > 1 else {}),
        }


NO_OVERLAP = GamesOverlap()
