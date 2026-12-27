"""Kills a game process of the real driver in mid-run and checks that finished games are kept.

    python tests/scripts/games_kept_after_a_failure.py RUNTIME

RUNTIME is the folder where `notebooks/preview-practice.ipynb` ran in smoke mode: its installed
older checkout and its tiny random network are used again, with the driver of THIS clone in place of
the pinned one, so a change that the older checkout cannot run fails here. A first machine plays
until one of its game processes is killed. A second one, which has only the results folder, goes on
and must play the rest and nothing twice. Last, the same games are played with a schedule that drops
half of the choices after the first round.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2])]

from scripts import preview_practice as pp  # noqa: E402
from scripts import preview_practice_analysis as pa  # noqa: E402
from scripts import speed_test as st  # noqa: E402

#: Lines in the file, the first of which names the design, before the process is killed.
ENOUGH = 2


def children(parent: int) -> list[int]:
    found = Path(f"/proc/{parent}/task/{parent}/children").read_text().split()
    return [int(pid) for pid in found]


class Breaks(pp.Keeper):
    """Copies as always, and once enough is finished kills a game process, a child of the driver."""

    broken = False

    def tick_while_playing(self) -> None:
        super().tick_while_playing()
        if (
            not self.broken
            and self.local.is_file()
            and self.local.read_bytes().count(b"\n") > ENOUGH
        ):
            [driver] = children(os.getpid())
            os.kill(children(driver)[0], signal.SIGKILL)
            self.broken = True


def main(runtime: Path) -> None:
    code, folder = runtime / "areneon-frozen", runtime / "kept-after-a-failure"
    shutil.rmtree(folder, ignore_errors=True)
    pp.place_driver(pp.ROOT, code)
    smoke = runtime / "preview-practice-smoke"
    results = pp.Results(folder / "results")
    steps = pp.Steps(folder / "session.log", {".": runtime}, results)
    stage = pp.Stage(
        code=code,
        node_bin=Path(pp.read_json(code / ".tmp/preview-practice-installed.json")["node_bin"]),
        design=smoke / "design.json",
        run_dir=smoke / "run",
        datasets=code
        / "fixtures/teams"
        / pp.read_json(smoke / "design.json")["format_id"]
        / "datasets",
        out=folder / "one/lines.jsonl",
        processes=pp.SMOKE_PROCESSES,
        machine="one",
    )
    results.restore(stage.out)
    first = Breaks(results, stage.out, "one", time.monotonic(), 1.0)
    error = pp.play_session(stage, 30, first, steps, every=0.2)
    assert isinstance(error, st.CommandFailed), f"the driver did not fail: {error}"
    facts = pp.keep_failure("the games", error, steps)
    assert "a game process ended" in facts["last_output"].splitlines()[-1], facts
    assert facts["exit_status"] == 1
    assert (results.folder.parent / facts["log"]).is_file()
    here, kept = pa.whole_lines(stage.out), pa.whole_lines(results.folder / "lines.jsonl")
    assert kept == here
    assert len(kept) > ENOUGH

    second = replace(stage, out=folder / "two/lines.jsonl", machine="two")
    results.restore(second.out)
    keeper = pp.Keeper(results, second.out, "two", time.monotonic(), 1.0)
    assert pp.play_session(second, 30, keeper, steps) is None
    lines = pa.whole_lines(results.folder / "lines.jsonl")
    assert lines[: len(kept)] == kept, "a finished game was changed or played again"
    pp.check_smoke(pa.analyse(pp.read_json(stage.design), lines))
    print(
        f"{len(kept) - 1} finished units were kept after the failure; {len(lines) - 1} in the end"
    )

    design = pp.read_json(stage.design)
    design["games"]["schedule"] = [{"rounds": 1, "choices": 8}, {"rounds": 1, "choices": 4}]
    dropping = replace(
        stage, design=folder / "schedule.json", out=folder / "three/lines.jsonl", machine="three"
    )
    pp.write_whole(dropping.design, json.dumps(design))
    dropping.out.parent.mkdir()
    pp.play(dropping, 30, lambda: None, steps)
    pp.check_smoke(pa.analyse(design, pa.whole_lines(dropping.out)))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
