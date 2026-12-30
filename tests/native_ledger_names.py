"""The suffix of the native ledgers of the live pins, named in one place for the Python tests.

A ledger binds the Showdown commit and the fork commit, and the readers refuse another pin,
so the ledgers of the live pins are committed under `<showdown8>-<fork8>`. A pin bump moves
this one line (the TypeScript test `native-ledger-names.test.ts` holds it to the pins) and the
ledgers are rebuilt at the new pins; the files of the pins before stay beside them as history.
"""

from __future__ import annotations

NATIVE_LEDGER_SUFFIX = "a2eddd7d-aec85fc1"
# The live battle routing form and report: a ledger rebuilt at the live pins
# adds its admission hash's first twelve digits.
NATIVE_BATTLE_LEDGER_SUFFIX = "a2eddd7d-aec85fc1-44ad8558bd3a"

_FILES = {
    "probe-ledger": ("native-probe.admission", "jsonl"),
    "probe-report": ("native-probe.admission-report", "json"),
    "battle-form": ("native-battle.routing", "jsonl"),
    "battle-report": ("native-battle.admission-report", "json"),
}


def native_ledger_name(format_id: str, file: str) -> str:
    """The file name of a native ledger file of the live pins, under `config/backends/`."""
    name, extension = _FILES[file]
    suffix = NATIVE_BATTLE_LEDGER_SUFFIX if file.startswith("battle-") else NATIVE_LEDGER_SUFFIX
    return f"{format_id}.{name}.{suffix}.{extension}"
