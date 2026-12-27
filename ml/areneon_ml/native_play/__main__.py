"""``python -m areneon_ml.native_play``: R-inv, the fingerprint and the gate measurements (L1).

Run from the ``ml/gpu-env`` Python for the CUDA numbers; with a CPU torch the same commands run the
CPU twin. Output is one JSON document on stdout (or ``--out``); nothing here is training data.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from areneon_ml.model.encoder import EncodedQuery, Encoder
from areneon_ml.native_play import fingerprint as fp
from areneon_ml.native_play import gates, queries, rinv, setup
from areneon_ml.native_play.fake_host import FakeHost, PoolQuerySource
from areneon_ml.native_play.host import DriverError, NativeDriver
from areneon_ml.native_play.inference import BucketedInference
from areneon_ml.native_play.wave_host import fitting


def _inference(args: argparse.Namespace) -> tuple[BucketedInference, Any, Any]:
    device = torch.device(args.device)
    game = setup.load_game(Path(args.engine_data))
    networks = setup.seeded_pair(Path(args.config), game)
    inference = BucketedInference(
        networks,
        setup.fillers(networks, game),
        device,
        rows=args.rows,
        temperature_ppm=args.temperature_ppm,
    )
    return inference, networks, game


def _emit(document: dict[str, Any], out: str | None) -> None:
    text = json.dumps(document, indent=1, sort_keys=True)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    print(text)


def _pool(args: argparse.Namespace, networks: Any, game: Any) -> list[EncodedQuery]:
    """The committed and fresh queries of both roles, encoded for the networks' own encoders."""
    views = queries.sample_views() + queries.corpus_views(args.views)
    pool: list[EncodedQuery] = []
    for role, net in networks.items():
        encoder = Encoder(game, net.config.encoder)
        pool += queries.encode_pool(
            encoder, [v for v in views if v["observation"]["kind"] == role], args.seed
        )
    return pool


def _mixed(
    inference: BucketedInference, asked: Sequence[EncodedQuery], checks: int, seed: int
) -> dict[str, dict[str, int]]:
    """``checks`` placements of two workers' rows in every graph, and how many differed."""
    rng = random.Random(seed)
    found = {}
    for (role, index), pool in sorted(rinv.by_graph(inference, asked).items()):
        if inference.buckets[index].rows < rinv.MIN_MIXED_ROWS:
            continue
        same = [rinv.mixed_placement(inference, role, index, pool, rng) for _ in range(checks)]
        found[rinv.graph_name(inference, role, index)] = {
            "checks": checks,
            "mismatches": same.count(False),
        }
    return found


def cmd_rinv(args: argparse.Namespace) -> int:
    """The start checks of the inference service on every graph, as often as asked.

    The answer is ``no`` when one bit differs, and ``no_in`` names the graphs. It is also ``no``
    when a graph was not checked: ``not_checked`` names those.
    """
    start = time.perf_counter()
    inference, networks, game = _inference(args)
    startup = time.perf_counter() - start
    widths = [bucket.max_candidates for bucket in inference.buckets]
    encoders = {role: Encoder(game, net.config.encoder) for role, net in networks.items()}
    asked = queries.graph_queries(encoders, widths, args.graph_queries, args.seed)
    pool = fitting(_pool(args, networks, game), networks) + asked
    start = time.perf_counter()
    report = rinv.run_rinv(inference, pool, args.checks, args.seed)
    rinv_s = time.perf_counter() - start
    start = time.perf_counter()
    mixed = _mixed(inference, asked, args.mixed_checks, args.seed) if args.mixed_checks else {}
    mixed_s = time.perf_counter() - start
    every = set(rinv.graph_names(inference, networks))
    missed = every - set(report.graphs) | (every - set(mixed) if args.mixed_checks else set())
    wrong = {n for part in (report.graphs, mixed) for n, c in part.items() if c["mismatches"]}
    same = report.passed and not wrong and not missed
    document = report.as_dict()
    document["answer"] = "yes" if same else "no"
    document["no_in"] = sorted(wrong)
    document["not_checked"] = sorted(missed)
    document["mixed_workers"] = mixed
    document["rinv_s"], document["mixed_s"] = round(rinv_s, 1), round(mixed_s, 1)
    document["report_sha256"] = report.sha256()
    document["startup_s"] = round(startup, 2)
    document["fingerprint"] = fp.fingerprint(
        inference.config_hash, fp.r_inv_entry(report.passed, report.queries, report.sha256())
    )
    if args.out:
        Path(args.out).write_text(
            json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
    summary = {k: v for k, v in document.items() if k != "digests"}
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0 if same else 1


def cmd_compare(args: argparse.Namespace) -> int:
    a, b = (json.loads(Path(p).read_text()) for p in (args.first, args.second))
    problems = rinv.compare_reports(a, b)
    _emit({"identical_across_runs": not problems, "problems": problems}, None)
    return 0 if not problems else 1


def cmd_g0(args: argparse.Namespace) -> int:  # pragma: no cover
    if args.part == "pinned":
        _emit(gates.pinned_memory(args.size_mb), args.out)
    else:
        _emit(gates.blocking_wait(args.part), args.out)
    return 0


def cmd_gb(args: argparse.Namespace) -> int:  # pragma: no cover
    inference, networks, game = _inference(args)
    mix = gates.median_mix()
    views = queries.sample_views() + queries.corpus_views(40)
    sample: dict[tuple[str, int], Any] = {}
    for role, n in set(mix):
        encoder = Encoder(game, networks[role].config.encoder)
        view = next(v for v in views if v["observation"]["kind"] == role)
        cands = view["candidates"]
        pool = (cands * (n // len(cands) + 1)) if role == "battle" else cands
        sample[(role, n)] = queries.encode_view(encoder, {**view, "candidates": pool[:n]})
    result = gates.graph_rate(inference, sample, mix, args.seconds, args.seed)
    result["mix"] = sorted({f"{r}:{n}" for r, n in mix})
    result["rows"] = [b.rows for b in inference.buckets]
    result["fingerprint"] = fp.fingerprint(
        inference.config_hash, fp.r_inv_entry(False, 0, "0" * 64)
    )
    _emit(result, args.out)
    return 0


def cmd_host_smoke(args: argparse.Namespace) -> int:
    """The issuing driver on the fake host: two attempts must give identical records.

    On a CUDA device this registers the fake host's real answer buffers with ``cudaHostRegister``
    and replays the captured graphs; the pass criterion is the identical rerun and a passed R-inv.
    """
    inference, networks, game = _inference(args)
    widest = inference.buckets[-1].max_candidates
    pool = [q for q in _pool(args, networks, game) if q.pending.shape[0] <= widest]
    widths = [b.max_candidates for b in inference.buckets]
    driver = NativeDriver(inference, PoolQuerySource(pool))

    def make() -> FakeHost:
        return FakeHost.from_pool(
            pool, args.games, args.decisions, args.slots, args.seed, buckets=widths
        )

    try:
        with tempfile.TemporaryDirectory() as tmp:
            environment = driver.ensure_environment(Path(tmp), pool, args.checks, args.seed)
        first, second = (driver.run_attempt(make) for _ in range(2))
    except DriverError as exc:
        _emit({"device": args.device, "failed": str(exc)}, args.out)
        return 1
    identical = sorted(first.records, key=lambda r: r["plan_index"]) == sorted(
        second.records, key=lambda r: r["plan_index"]
    )
    document = {
        "device": args.device,
        "games": len(first.records),
        "rows": first.rows,
        "replays": first.replays,
        "identical_rerun": identical,
        "fingerprint": environment,
    }
    _emit(document, args.out)
    return 0 if identical and len(first.records) == args.games else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="areneon_ml.native_play")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    common.add_argument("--config", default=str(setup.MAIN_CONFIG))
    common.add_argument("--engine-data", default=str(setup.ENGINE_DATA))
    common.add_argument("--rows", type=int, default=None)
    common.add_argument("--temperature-ppm", type=int, default=1_000_000)
    common.add_argument("--seed", type=int, default=1)
    common.add_argument("--out")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("rinv", parents=[common])
    r.add_argument("--checks", type=int, default=10_000)
    r.add_argument("--views", type=int, default=None, help="corpus requests to use (default all)")
    r.add_argument(
        "--graph-queries",
        type=int,
        default=queries.GRAPH_QUERIES,
        help="queries made for each graph, beside the corpus' own",
    )
    r.add_argument(
        "--mixed-checks",
        type=int,
        default=0,
        help="also place the rows of two workers in one replay, this often in each graph",
    )
    r.set_defaults(run=cmd_rinv)
    c = sub.add_parser("rinv-compare")
    c.add_argument("first")
    c.add_argument("second")
    c.set_defaults(run=cmd_compare)
    g0 = sub.add_parser("g0", parents=[common])
    g0.add_argument(
        "part", choices=["pinned", "default", "device-flag", "event-blocking", "poll-sleep"]
    )
    g0.add_argument("--size-mb", type=int, default=256)
    g0.set_defaults(run=cmd_g0)
    hs = sub.add_parser("host-smoke", parents=[common])
    hs.add_argument("--views", type=int, default=None)
    hs.add_argument("--games", type=int, default=64)
    hs.add_argument("--decisions", type=int, default=6)
    hs.add_argument("--slots", type=int, default=16)
    hs.add_argument("--checks", type=int, default=2_000)
    hs.set_defaults(run=cmd_host_smoke)
    gb = sub.add_parser("gb", parents=[common])
    gb.add_argument("--seconds", type=float, default=10.0)
    gb.set_defaults(run=cmd_gb)
    args = parser.parse_args(argv)
    return int(args.run(args))


if __name__ == "__main__":
    sys.exit(main())
