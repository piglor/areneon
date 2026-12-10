"""One part of the rebind verification: a configuration read on one table (#1636).

The corpus run is split by table and configuration over several test files, so CI runs the parts
in parallel shards; each part is read fresh and equals what the committed record declares for it
(its versions, jobs, records, digest and differing records, every difference a history-facts one
in a revived Pokemon's token)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts import verify_encoder_rebind as verify

ROOT = Path(__file__).resolve().parents[2]


def committed() -> dict[str, Any]:
    (path,) = sorted((ROOT / "config" / "identity").glob("encoder-rebind-*.json"))
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def check(table: str, name: str) -> None:
    assert verify.part_problems(committed(), table, name) == []
