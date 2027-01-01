"""The scorer seam: what turns an encoder input into one probability per candidate.

The implementation is ``areneon_ml.model.scorer.NetworkScorer`` (ADR-010 §3),
which loads the Preview and Battle checkpoints. The seam stays a protocol so
the session, the sampler and the failure rules can be tested with scorers that
return chosen values.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol


class Scorer(Protocol):
    """One probability per candidate, in the candidates' order, for one query at a time.

    Evaluation and sealed runs call it with a single query per pass (batch
    invariance, ADR-010 §2): the result must not depend on what was scored before.
    """

    encoder_version: str

    def probabilities(self, view: dict[str, Any], temperature_ppm: int = ...) -> list[float]:
        """``softmax(logits * 10^6 / temperature_ppm)`` in float32 (ADR-023 §1).

        The worker passes ``temperature_ppm`` only when a query carries one; without it the
        call is ``probabilities(view)``, temperature 1.
        """
        ...

    def evaluate(self, view: dict[str, Any]) -> tuple[list[float], float]:
        """The probabilities (temperature 1) and the value head's output for one query (ADR-026 §5).

        One forward pass, batch of one, so the pair is as independent of what was scored before as
        ``probabilities`` is.
        """
        ...


class ValueScorer(Scorer, Protocol):
    """A scorer that also answers value-only queries (ADR-026 erratum E2 decision 7)."""

    def value(self, view: dict[str, Any]) -> float:
        """The value head's output for one state with no candidates and no rows.

        Batch of one, like ``evaluate``. The worker offers it (``ready.value_query``) only for a
        scorer whose encoders read nothing of the candidates in the trunk.
        """
        ...

    def values(self, views: Sequence[dict[str, Any]]) -> list[float | Exception]:
        """The value of each state from one padded pass, or the error that refused that state alone.

        Only for queries that state their batch: a value can differ from ``value`` by rounding.
        """
        ...
