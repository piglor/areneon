"""A contradiction of the trapping rule, found by the real sheet threads, through the real watchdog.

Needs Node, the workspace's packages and the built Showdown. It is skipped where those are absent
(the ordinary Python job) and required where ``ARENEON_REQUIRE_NINJASK=1`` (the ``ninjask`` job).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
from areneon_ml.checkpoint.rebind import REPO
from areneon_ml.loop import watchdog

from tests.ml.loop.test_watchdog import host, replace_loop, start

PLAY = "packages/team-dataset/test/trap-contradiction-play.ts"
BUILT = ("node_modules/.bin/vitest", "vendor/pokemon-showdown/dist/sim/index.js")
HAVE = shutil.which("node") is not None and all((REPO / path).exists() for path in BUILT)
if not HAVE and os.environ.get("ARENEON_REQUIRE_NINJASK") == "1":
    raise RuntimeError("ARENEON_REQUIRE_NINJASK=1: Node, its packages and Showdown are needed")
pytestmark = pytest.mark.skipif(not HAVE, reason="needs Node, its packages and Showdown")

__all__ = ["host"]

#: A run whose play builds one Episode's sheet blocks in the worker threads, with a planted fault.
LOOP = f"""
import subprocess, sys
from pathlib import Path

args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
root = Path(args["--run-dir"]).parent
with (root / "starts").open("a") as handle:
    handle.write("x")
if (root / "kind").exists():
    kind = (root / "kind").read_text()
    sys.exit(4 if subprocess.run(["node", {PLAY!r}, kind], cwd={str(REPO)!r}).returncode == 1 else 9)
"""  # noqa: E501


@pytest.mark.parametrize("kind", ["first", "share"])
def test_a_contradiction_ends_the_run_until_it_is_accepted(
    host: Path, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    """At a candidate's first scenario, which a new process might not meet again, and in the share
    of the blocks that is replayed."""
    replace_loop(host, LOOP)
    (host / "kind").write_text(kind)
    folder = host / "run.watch"
    assert start(host) == watchdog.EXIT_STOPPED, (folder / watchdog.RUN_LOG).read_text()
    assert (host / "starts").read_text() == "x", "it is not tried again"
    assert json.loads((folder / watchdog.STOP).read_text())["cause"] == "trap_contradiction"
    assert start(host) == watchdog.EXIT_REFUSED
    assert "refused: run_stopped" in capsys.readouterr().err
    (folder / watchdog.STOP).rename(folder / "accepted-stop-1.json")
    (host / "kind").unlink()
    assert start(host) == 0
    assert (host / "starts").read_text() == "xx"


def test_another_fault_of_the_rebuild_is_still_tried_again(host: Path) -> None:
    replace_loop(host, LOOP)
    (host / "kind").write_text("fault")
    assert start(host) == watchdog.EXIT_STOPPED
    assert (host / "starts").read_text() == "x" * watchdog.MAX_TRIES
    stop = json.loads((host / "run.watch/stop.json").read_text())
    assert stop["cause"] == "no_progress"
    said = (host / "run.watch" / watchdog.RUN_LOG).read_text()
    assert said.count("could not be built (SheetInputError)") == watchdog.MAX_TRIES
