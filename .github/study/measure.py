# ruff: noqa
"""THROWAWAY (study branch only): what one learner minibatch costs on real M-D games, for today's code and for variants that give the
same gradient up to rounding. Everything counted here (padding, FLOPs, bytes kept for the backward pass) is the same on any device; the CPU
seconds are only a hint for a GPU.

    python measure.py CONFIG ENGINE_DATA corpus | GENERATION_DIR...
"""

import json, math, random, resource, statistics as S, sys, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import torch
from torch.utils.flop_counter import FlopCounterMode

from areneon_ml.learner.config import read_run_config
from areneon_ml.learner.data import trajectories
from areneon_ml.model.batch import ResidentQueries, collate
from areneon_ml.model.candidates import EVENTS, SLOTS
from areneon_ml.model.encoder import Encoder
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import BASE_CAND_COLUMNS, BASE_CAND_TOKENS, ROLES, init_network

torch.set_num_threads(4)
raw = json.loads(Path(sys.argv[1]).read_text())
raw["learner"]["device"] = "cpu"
config = read_run_config(raw)
game = GameData.from_table(json.loads(Path(sys.argv[2]).read_text()))
encoders = {r: Encoder(game, config.model.encoder) for r in ROLES}
if sys.argv[3] == "corpus":
    from scripts import learner_benchmark as bench

    found, _ = bench.synthetic_set(config, game, 1)
else:
    found = []
    for d in map(Path, sys.argv[3:]):
        ts = json.loads((d / "training-set.json").read_text())
        t0 = time.time()
        got = trajectories(
            d / "stream.jsonl",
            ts,
            encoders,
            ts["behaviour_policy_id"],
            4,
            routed_behaviour_policy_id=ts.get("routed_behaviour_policy_id"),
        )
        print(
            "LOAD",
            d.name,
            sum(len(t.steps) for t in got),
            "decisions",
            (d / "stream.jsonl").stat().st_size >> 20,
            "MiB",
            round(time.time() - t0, 1),
            "s, 4 processes",
        )
        found += got
        from collections import defaultdict
        from areneon_ml.learner.data import Collected
        from areneon_ml.learner.parallel import _Piece, pack_piece, unpack_piece

        games = defaultdict(list)
        for t in got:
            games[t.episode].append(t)
        blobs = [
            pack_piece(
                _Piece(
                    Collected([e], {e: ts_[0].score}, {(e, t.role): list(t.steps) for t in ts_}),
                    {e},
                    set(),
                )
            )
            for e, ts_ in games.items()
        ]
        t0 = time.time()
        for b in blobs:
            unpack_piece(b)
        print(
            "EARLY",
            json.dumps(
                {
                    "episodes": len(blobs),
                    "kept_mib": sum(map(len, blobs)) >> 20,
                    "largest_kib": max(map(len, blobs)) >> 10,
                    "unpack_s": round(time.time() - t0, 2),
                }
            ),
        )
steps = {r: [s.query for t in found if t.role == r for s in t.steps] for r in ROLES}
nets = {r: init_network(r, game, config.model, 1) for r in ROLES}
MB = config.ppo.minibatch_size


def quant(c, p):
    return c[min(len(c) - 1, int(p * len(c)))]


def policy(net, batch, mode):
    """The network's logits and value; `packed`: the candidate head runs on real candidates only; `shared`: and each slot's part
    once per different slot action of a decision."""
    x, mask, state, mons, _ = net._trunk(batch)
    value = net._value(batch, state)
    keep = batch.cand_mask
    b, n = keep.shape
    d = x.shape[-1]
    own, col = keep.nonzero(as_tuple=True)
    padded = torch.cat([torch.zeros_like(mons[:, :1]), mons], 1)
    if net.role == "battle":

        def part(s, cat, tok, num, who):
            extra = [
                net.embed(k, cat[:, BASE_CAND_COLUMNS + i])
                for i, (_, k) in enumerate(net.layout.cand_cat[BASE_CAND_COLUMNS:])
            ]
            parts = [
                net.embed("action", cat[:, 0]),
                net.embed("move", cat[:, 1]),
                net.embed("move_slot", cat[:, 2]),
                net.embed("target", cat[:, 3]),
                net.embed("event", cat[:, 4]),
                padded[who, tok[:, 0] + 1],
                padded[who, tok[:, 1] + 1],
                *extra,
            ]
            if net.targeted:
                parts.append(padded[who, tok[:, BASE_CAND_TOKENS] + 1])
            assert num is None and not net.probing
            return net.slot_parts[s](torch.cat(parts, -1))

        halves = []
        for s in range(SLOTS):
            cat, tok = batch.cand_cat[own, col, s], batch.cand_tok[own, col, s]
            if mode == "packed":
                halves.append(part(s, cat, tok, None, own))
            else:
                rows, back = torch.unique(
                    torch.cat([own[:, None], cat.long(), tok.long()], 1), dim=0, return_inverse=True
                )
                w = cat.shape[1]
                h = part(s, rows[:, 1 : 1 + w], rows[:, 1 + w :], None, rows[:, 0])
                h = torch.nn.functional.linear(h, net.candidate.weight[:, s * d : (s + 1) * d])
                halves.append(h[back])
        c = (
            net.candidate(torch.cat(halves, -1))
            if mode == "packed"
            else halves[0] + halves[1] + net.candidate.bias
        )
    else:
        picked = padded[own[:, None], batch.team_tok[own, col] + 1]
        c = net.candidate(torch.cat([net.place.weight.expand_as(picked), picked], -1).flatten(1))
    c = c + net.pending(batch.pending[own, col][:, None])
    att, mem = net.cross, net.norm_memory(x)
    q = x.new_zeros(b, n, d).index_put((own, col), att.query(net.norm_candidate(c)))
    k, v = att._split(att.key(mem)), att._split(att.value(mem))
    scores = (att._split(q) @ k.transpose(-1, -2)) / math.sqrt(k.shape[-1])
    scores = scores.masked_fill(~mask[:, None, None, :], torch.finfo(scores.dtype).min)
    mixed = (torch.softmax(scores, -1) @ v).transpose(1, 2).reshape(b, n, d)[own, col]
    c = c + att.out(mixed)
    agg = state[own]
    flat = net.score(torch.cat([c, agg, c * agg], -1)).squeeze(-1)
    logits = torch.full((b, n), torch.finfo(flat.dtype).min).index_put((own, col), flat)
    return logits, value


def once(net, queries, wide, mode, chunks=None):
    """One forward and backward of `queries` padded to `wide` candidates, in `chunks` (lists of positions) when given."""
    net.zero_grad(set_to_none=True)
    peak, total = 0, 0.0
    for part in chunks or [range(len(queries))]:
        qs = [queries[i] for i in part]
        batch = collate(qs, candidates=None if chunks else wide)
        kept = {}

        def pack(t):
            st = t.untyped_storage()
            kept[st.data_ptr()] = (st.nbytes(), t)
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            t0 = time.perf_counter()
            if mode == "today":
                out = net(batch)
                logits, value = out.logits, out.value
            else:
                logits, value = policy(net, batch, mode)
            logp = torch.log_softmax(logits, -1)[:, 0]
            loss = ((logp * 0.3).sum() + (value**2).sum()) / len(queries)
            t1 = time.perf_counter()
        own = {p.untyped_storage().data_ptr() for p in net.parameters()} | {
            p.untyped_storage().data_ptr() for p in net.buffers()
        }
        peak = max(peak, sum(n for p, (n, _) in kept.items() if p not in own))
        kept.clear()
        t2 = time.perf_counter()
        loss.backward()
        total += t1 - t0 + time.perf_counter() - t2
    return peak, total, {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}


rng = random.Random(1)
work = {}
for role in ("battle", "preview"):
    q = steps[role]
    if not q:
        continue
    c = sorted(x.pending.shape[0] for x in q)
    rows = [x.mon_cat.shape[0] for x in q]
    order = list(range(len(q)))
    widest, narrow = [], {64: [], 128: []}
    for _ in range(4):
        rng.shuffle(order)
        for s in range(0, len(order), MB):
            w = sorted(q[i].pending.shape[0] for i in order[s : s + MB])
            widest.append((w[-1] * len(w), sum(w)))
            for size in narrow:
                narrow[size].append(
                    sum(
                        w[min(a + size, len(w)) - 1] * len(w[a : a + size])
                        for a in range(0, len(w), size)
                    )
                )
    real = sum(b for _, b in widest)
    print(
        "WIDTH",
        role,
        json.dumps(
            {
                "decisions": len(c),
                "mean": round(S.fmean(c), 1),
                "p50": quant(c, 0.5),
                "p90": quant(c, 0.9),
                "p99": quant(c, 0.99),
                "max": c[-1],
                "token_rows": [min(rows), max(rows)],
                "padded_over_real": round(sum(a for a, _ in widest) / real, 2),
                "grouped_64_over_real": round(sum(narrow[64]) / real, 2),
                "grouped_128_over_real": round(sum(narrow[128]) / real, 2),
                "store_bytes_per_decision": ResidentQueries.estimate(q) // len(q),
            }
        ),
    )
    if role == "battle":
        uniq = [
            len(
                {
                    (tuple(a), tuple(b))
                    for a, b in zip(x.cand_cat[:, s].tolist(), x.cand_tok[:, s].tolist())
                }
            )
            for x in rng.sample(q, min(400, len(q)))
            for s in range(SLOTS)
        ]
        print(
            "SLOTS different slot actions per decision and slot: mean",
            round(S.fmean(uniq), 1),
            "max",
            max(uniq),
        )
    net = nets[role]
    size = min(64, len(q))
    seen = {}
    for trial in range(4):
        pick = rng.sample(range(len(q)), min(MB, len(q)))
        wide = max(q[i].pending.shape[0] for i in pick)
        qs = [q[i] for i in pick[:size]]
        by = sorted(range(size), key=lambda i: qs[i].pending.shape[0])
        cases = {
            "today": ("today", None),
            "grouped": ("today", [by[a : a + size // 4] for a in range(0, size, size // 4)]),
            "packed": ("packed", None),
        }
        if role == "battle":
            cases["shared"] = ("shared", None)
        base = None
        for name, (mode, chunks) in cases.items():
            once(net, qs[:8], wide, mode)
            peak, sec, grads = once(net, qs, wide, mode, chunks)
            with FlopCounterMode(display=False) as fc:
                once(net, qs, wide, mode, chunks)
            if base is None:
                base = grads
            num = math.sqrt(sum(float(((grads[k] - base[k]) ** 2).sum()) for k in base))
            den = math.sqrt(sum(float((base[k] ** 2).sum()) for k in base))
            seen.setdefault(name, []).append(
                (
                    fc.get_total_flops() / size / 1e9,
                    peak / size / 2**20,
                    sec / size * 1000,
                    num / den,
                )
            )
    for name, r in seen.items():
        g, m, s, e = (S.fmean(x) for x in zip(*r))
        a = [S.fmean(x) for x in zip(*seen["today"])]
        print(
            "COST",
            role,
            name,
            json.dumps(
                {
                    "gflop_per_decision": round(g, 3),
                    "of_today": round(g / a[0], 3),
                    "kept_mib_per_decision": round(m, 2),
                    "kept_of_today": round(m / a[1], 3),
                    "cpu_ms_per_decision": round(s, 2),
                    "cpu_of_today": round(s / a[2], 3),
                    "gradient_difference": f"{e:.1e}",
                }
            ),
            "(grouped keeps one chunk of 16)" if name == "grouped" else "",
        )
print("RSS MiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 10)
