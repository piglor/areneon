"""When alarms of the collapse check end a run (standard library only).

The check (:mod:`areneon_ml.inspector.checkpoint_health`) says of one generation which network has
an alarm. This says what follows from the alarms of several. The watchdog stops a run by it, and
the learning-rate pilot judges a setting by it; the pilot loads this file by its path, before
anything of the project is installed, so it imports nothing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

#: The alarm that ends a run at once.
NOT_FINITE = ": non_finite"


def collapsed(rows: Sequence[Mapping[str, Any]], alarms_in_a_row: int, last: int) -> str | None:
    """Why a run is out for its networks, or None.

    ``rows`` are consecutive generations, oldest first, each with its ``generation`` and its
    ``alarms`` as ``role: check``. The same network has to have an alarm in ``alarms_in_a_row``
    generations in a row, whichever alarm it is, or to have one at the ``last`` generation. A
    network with numbers that are not finite is out at once.
    """
    streak: dict[str, int] = {}
    for row in rows:
        alarmed = {alarm.split(":")[0] for alarm in row["alarms"]}
        streak = {role: streak.get(role, 0) + 1 for role in alarmed}
        at = f"generation {row['generation']} ({', '.join(row['alarms'])})"
        if any(alarm.endswith(NOT_FINITE) for alarm in row["alarms"]):
            return f"not finite at {at}"
        if any(n >= alarms_in_a_row for n in streak.values()):
            return f"collapse, in a row up to {at}"
        if alarmed and row["generation"] == last:
            return f"collapse at the last {at}"
    return None
