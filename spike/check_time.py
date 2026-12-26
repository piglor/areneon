"""How long the collapse check of one generation takes on full-size networks (random weights)."""

from __future__ import annotations

import json
import os
import random
import resource
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from areneon_ml.checkpoint.files import checkpoint_bytes, checkpoint_id
from areneon_ml.inspector import checkpoint_health as health
from areneon_ml.loop import layout
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import init_network
from areneon_ml.regulation import ACTIVE_FORMAT, engine_data_path

from scripts import learner_benchmark as base
from tests.ml.learner.support import RANDOM, episode_lines, stream_of

PARTS = ("read_decisions", "_encode", "score", "_swapped", "_checkpoint")
LEAST_LINES = 1800


def networks(run: Path, game: GameData) -> None:
    config = base.benchmark_config("production-md", 256, 1, "cpu", source=base.MD_CONFIG)
    print("model", json.dumps(config.raw["model"]))
    (run / "checkpoints").mkdir(parents=True)
    layout.write_json(run / layout.CONFIG, {"warm_start": None})
    for generation in (0, 1):
        for i, role in enumerate(health.ROLES):
            net = init_network(role, game, config.model, seed=10 * generation + i + 1)
            data = checkpoint_bytes(net, game)
            ident = checkpoint_id(data)
            (run / "checkpoints" / f"{ident}.safetensors").write_bytes(data)
            layout.write_json(
                layout.generation_dir(run, generation) / "records" / f"{role}.json",
                {"checkpoint_id": ident, "manifest": {"format_id": ACTIVE_FORMAT}},
            )
            print(role, generation, sum(p.numel() for p in net.parameters()), "parameters")


def corpus(game: GameData) -> list[str]:
    picker = random.Random(0)
    examples = [
        example
        for index in range(len(RANDOM))
        for player in ("p1", "p2")
        for example in episode_lines(index, player, picker)
    ]
    text, _ = stream_of(base.with_sheets(game, examples))
    lines = text.splitlines(keepends=True)
    count = {role: sum(f'"kind":"{role}"' in line for line in lines) for role in health.ROLES}
    print("corpus", len(lines), "lines", count, len(text), "characters")
    return lines


def once(run: Path, what: str) -> None:
    marks: dict[str, float] = {}

    def timed(name: str, call: Callable[..., Any]) -> Callable[..., Any]:
        def measured(*args: Any, **options: Any) -> Any:
            began = time.perf_counter()
            try:
                return call(*args, **options)
            finally:
                marks[name] = marks.get(name, 0.0) + time.perf_counter() - began

        return measured

    kept = {name: getattr(health, name) for name in PARTS}
    for name, call in kept.items():
        setattr(health, name, timed(name, call))
    wall, cpu = time.perf_counter(), time.process_time()
    report = health.check_run(run, 1)
    wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    for name, call in kept.items():
        setattr(health, name, call)
    found = {
        "what": what,
        "wall_s": round(wall, 2),
        "cpu_s": round(cpu, 2),
        "parts_s": {name: round(value, 2) for name, value in marks.items()},
        "decisions": [r.decisions for r in report.roles],
        "swaps_left_out": report.roles[1].swap_left_out,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    }
    print("RESULT", json.dumps(found), flush=True)


def main() -> None:
    torch.set_num_threads(1)  # as in the watchdog
    run = Path(sys.argv[1]) / "run"
    game = GameData.from_table(json.loads(engine_data_path(ACTIVE_FORMAT).read_text()))
    networks(run, game)
    lines = corpus(game)
    # Enough Preview decisions for a whole sample of 256.
    block = lines + [line for line in lines if '"kind":"preview"' in line] * 3
    stream = layout.generation_dir(run, 1) / "stream.jsonl"
    for megabytes in (0, 300, 1000):
        size = count = 0
        with stream.open("w", encoding="utf-8") as out:
            while count < LEAST_LINES * 5 or size < megabytes * 1_000_000:
                out.writelines(block)
                size += sum(map(len, block))
                count += len(block)
        for k in range(3):
            once(run, f"stream of {size // 1_000_000} MB, {count} decisions, round {k}")
    cpu = Path("/proc/cpuinfo").read_text().split("model name")[1].split("\n")[0]
    print(cpu, os.cpu_count(), torch.__version__)


if __name__ == "__main__":
    main()
