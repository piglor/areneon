"""What the inference service's batches need on this GPU, and whether the order in which they are set up changes an answer.

    python -m scripts.service_memory OUT.json --config RUN-CONFIG.json --engine-data DATA.json [--largest-first]

The service sets up one graph for each network and size of a batch, once, before it plays. This does the same with untrained
networks of the run config's shape, in the usual order or with the largest batches first, and writes to OUT.json how much of the
card each batch leaves in use and needs while it is set up. Then every graph answers the same made-up queries twice, the second
time in the opposite order, and OUT.json gets the SHA-256 of all answers. One order in one process: run it once for each and
compare. Without a GPU it does everything but the memory.
"""

# ruff: noqa: E501  (prose reads better unwrapped)
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from areneon_ml.model.encoder import EncodedQuery, Encoder
from areneon_ml.native_play import queries, setup
from areneon_ml.native_play.inference import BucketedInference, configure_native_inference
from areneon_ml.native_play.rinv import tensor_bytes

from scripts.learner_memory_check import MIB, widened


def on_the_card(device: torch.device) -> dict[str, int]:
    """What every process holds on the card now, and the most this one needed since the last look; nothing without a GPU."""
    if device.type != "cuda":
        return {}
    free, total = torch.cuda.mem_get_info(device)
    held = total - free
    more = torch.cuda.max_memory_reserved(device) - torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    return {"held_mib": held // MIB, "peak_mib": (held + more) // MIB, "total_mib": total // MIB}


class Measured(BucketedInference):
    """The service's batches, with a look at the card after each."""

    def __init__(self, *args: Any, **options: Any) -> None:
        self.batches: list[dict[str, Any]] = []
        super().__init__(*args, **options)

    def _build(self, role: str, index: int, pool: Any) -> Any:
        slot = super()._build(role, index, pool)
        bucket = self.buckets[index]
        self.batches.append({"role": role, **bucket.as_dict(), **on_the_card(self.device)})
        return slot


def answers(inference: BucketedInference, asked: dict[str, list[EncodedQuery]]) -> list[str]:
    """The hash of what every graph answers, from the first to the last and then back."""
    keys = [(role, index) for role in sorted(asked) for index in range(len(inference.buckets))]
    out = []
    for order in (keys, keys[::-1]):
        found = {}
        for role, index in order:
            bucket, width = inference.buckets[index], inference.buckets[index].max_candidates
            digest = hashlib.sha256()
            for count in sorted({1, (bucket.rows + 1) // 2, bucket.rows}):
                rows = []
                for n in range(count):
                    query = asked[role][n % len(asked[role])]
                    # every second row is as wide as it can be; the others have their own candidates, as far as they fit
                    own = min(width, int(query.pending.shape[0]))
                    rows.append(widened(query, width if n % 2 else own))
                for tensor in inference.forward_rows(role, index, rows):
                    digest.update(tensor_bytes(tensor))
            found[f"{role} {index}"] = digest.hexdigest()
        out.append(hashlib.sha256(json.dumps(found, sort_keys=True).encode()).hexdigest())
    return out


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--engine-data", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rows", type=int)
    parser.add_argument("--largest-first", action="store_true")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    configure_native_inference(device)
    game = setup.load_game(args.engine_data)
    networks = setup.seeded_pair(args.config, game)
    before = on_the_card(device)
    inference = Measured(
        networks,
        setup.fillers(networks, game),
        device,
        rows=args.rows,
        largest_first=args.largest_first,
    )
    views = queries.sample_views()
    asked = {
        role: queries.encode_pool(
            Encoder(game, net.config.encoder),
            [v for v in views if v["observation"]["kind"] == role],
            seed=1,
        )
        for role, net in networks.items()
    }
    there, back = answers(inference, asked)
    facts: dict[str, Any] = {
        "largest_first": args.largest_first,
        "before": before,
        "batches": inference.batches,
        "answers": there,
        "repeats": there == back,
    }
    if last := on_the_card(device):
        peaks = [batch["peak_mib"] for batch in inference.batches]
        facts |= last | {"peak_mib": max(last["peak_mib"], *peaks)}
    args.out.write_text(json.dumps(facts))
    print(json.dumps({key: value for key, value in facts.items() if key != "batches"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
