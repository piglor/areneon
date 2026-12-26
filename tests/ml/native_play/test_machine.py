"""What a machine without an inference service says it is."""

from __future__ import annotations

import json
import subprocess
import sys

from areneon_ml.native_play import fingerprint as fp
from areneon_ml.native_play.machine import machine


def test_it_holds_what_the_service_would_say_but_its_own_results() -> None:
    found = machine()
    assert set(found) == set(fp.FIELDS) - {"graph_config_hash", "r_inv"}
    whole = fp.fingerprint("a" * 64, fp.r_inv_entry(True, 1, "b" * 64))
    assert found == {k: whole[k] for k in found}


def test_it_prints_one_line() -> None:
    command = [sys.executable, "-I", "-m", "areneon_ml.native_play.machine"]
    out = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    assert out.count("\n") == 1
    assert json.loads(out)["processor"] == fp.processor()
