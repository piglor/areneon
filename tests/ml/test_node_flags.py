"""Every Node process that plays games gets the reviewed flags, before the script's name."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from areneon_ml.loop import pair_campaign, play
from areneon_ml.node_flags import NODE_FLAGS
from areneon_ml.private import private_test
from areneon_ml.progress import best_response, scripted

ROOT = Path(__file__).resolve().parents[2]


def test_the_flags_are_the_records() -> None:
    record = json.loads((ROOT / "config/node/flags.json").read_text(encoding="utf-8"))
    assert record["flags"] == ["--no-wasm-code-gc"] == [*NODE_FLAGS]
    assert "nodejs/node/issues/66366" in record["why"]


@pytest.mark.parametrize("module", [play, pair_campaign, scripted, best_response, private_test])
def test_every_module_that_starts_play_uses_them(module: object) -> None:
    assert getattr(module, "NODE_FLAGS", None) is NODE_FLAGS


def test_node_takes_them_and_a_thread_starts() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("no Node here")
    script = "new (require('node:worker_threads').Worker)('process.exit(0)', { eval: true })"
    subprocess.run([node, *NODE_FLAGS, "-e", script], check=True, timeout=60)
