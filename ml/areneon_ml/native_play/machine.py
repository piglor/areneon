"""This machine without an inference service: ``python -m areneon_ml.native_play.machine``.

Prints the fields of ``inference-env.json`` that do not come from the service, as one JSON line. A
share of a generation that is played on Showdown reports them: no service runs for it, and its
policy workers are on the processor.
"""

from __future__ import annotations

from typing import Any

from areneon_contracts.contracts import jcs

from areneon_ml.native_play import fingerprint as fp

_NONE = "0" * fp.HASH_LENGTH


def machine() -> dict[str, Any]:
    """The fingerprint of this process, without the graph and the row-invariance result."""
    found = fp.fingerprint(_NONE, fp.r_inv_entry(False, 0, _NONE))
    return {k: v for k, v in found.items() if k not in ("graph_config_hash", "r_inv")}


if __name__ == "__main__":
    print(jcs(machine()).decode())
