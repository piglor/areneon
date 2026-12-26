"""The watchdog's plateau match with the real ``progress`` command, on a run that is there already.

The ``run-host`` workflow runs it with the watchdog's own options after a small run: it needs the
built engine, which the Python tests do not have. The run command is a stand-in that waits until
the match has ended; the match itself is the loop's. Fails unless a score reaches ``watch.json``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from areneon_ml.loop import watchdog

STAND_IN = "--stand-in"
LIMIT_SECONDS = 600


def plateau_of(words: list[str]) -> dict[str, object]:
    run_dir = Path(words[words.index("--run-dir") + 1]).resolve()
    state = json.loads((watchdog.watch_dir(run_dir) / watchdog.WATCH).read_text())
    return dict(state["plateau"])


def stand_in(words: list[str]) -> int:
    if words[0] != "run":
        os.execv(sys.executable, [sys.executable, "-m", "areneon_ml.loop", *words])
    until = time.monotonic() + LIMIT_SECONDS
    while plateau_of(words)["done"] == 0 and time.monotonic() < until:
        time.sleep(1)
    return 0


def forget_the_end(words: list[str]) -> None:
    """The state as a crash leaves it: the watchdog starts nothing of a run that has finished."""
    run_dir = Path(words[words.index("--run-dir") + 1]).resolve()
    path = watchdog.watch_dir(run_dir) / watchdog.WATCH
    path.write_text(json.dumps(json.loads(path.read_text()) | {"exit_code": None}))


def main(words: list[str]) -> int:
    if words[0] == STAND_IN:
        return stand_in(words[1:])
    forget_the_end(words)
    code = watchdog.main(words, command=(sys.executable, __file__, STAND_IN))
    plateau = plateau_of(words)
    print(json.dumps(plateau))
    return code or int(not plateau["results"])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
