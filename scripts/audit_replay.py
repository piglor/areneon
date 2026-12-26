# ruff: noqa
"""Plays games of a dumped wave request again on the installed native module, with the choices that were made then, and
compares what every decision was played over: `played` (the digests of the first play) with `replayed`. No network and no GPU:
the recorded choice gets the whole probability. Then, for one decision, both sides' tensors, value by value.

    python audit_replay.py DUMP OUT --wave W --dex F --open-dex F --root R --config C --engine-data D
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from areneon_ml.learner.config import read_run_config
from areneon_ml.model.encoder import Encoder
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.query_digest import query_digest
from areneon_ml.native_play import rust_host
from areneon_ml.native_play.arena import ArenaQuerySource
from areneon_ml.native_play.buckets import make_buckets

SEATS = ("p1", "p2")
MOST = 400  # values that are listed for one decision


class Differs(Exception):
    """The game took another way than the first play."""


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def host_over(share, entry, args):
    import areneon_loop_py as native  # noqa: PLC0415

    dense = {team["index"]: i for i, team in enumerate(share["teams"])}
    hashes = {team["index"]: team["hash"] for team in share["teams"]}
    plan = []
    for e in [entry]:
        indices, seats = [e["teams"][s] for s in SEATS], [e["seats"][s] for s in SEATS]
        plan.append(rust_host.plan_row(rust_host.PlanEntry(
            index=e["game"], seed=e["seed"], attempt=share["attempt"], ledger_hash=share["ledger_hash"],
            team_indices=[dense[i] for i in indices], team_hashes=[hashes[i] for i in indices], seats=seats,
            baseline_seed=e["baseline_seed"] if rust_host.SEAT_RANDOM_LEGAL in seats else None,
        )))  # fmt: skip
    regime = entry.get("regime", "closed")
    sampling, buckets = share["sampling"], make_buckets()
    host = native.Host(
        args.open_dex if regime == "open" else args.dex, [t["packed"] for t in share["teams"]], plan, 1,
        share["threads"], share.get("max_turns", 100), share["policy_id"], regime, sampling["mode"] == "argmax",
        sampling["truncation_min_ppm"] or None, [(b.max_candidates, b.rows) for b in buckets],
        (args.root, (args.dump / "encoder-config.json").read_text(), json.dumps([t["sets"] for t in share["teams"]]),
         2 * buckets[-1].max_candidates),
    )  # fmt: skip
    return rust_host.RustHostPort(host)


def play(share, entry, args, picks, want=None, layout=None):
    """The records of one game (a row names a slot, not a game, so it is alone in its host), and the tensors of the decision `want` (game, seat, request) when it is parked."""
    port = host_over(share, entry, args)
    source = ArenaQuerySource(port.row_tensors, layout, args.max_picks) if want else None
    found, records = None, []
    live = {half for half in (0, 1) if port.advance(half)}
    turn = 0
    asked = defaultdict(int)
    while live:
        half = turn % 2
        turn += 1
        if half not in live:
            continue
        waited = port.wait(half)
        records += port.take_records()
        if waited.rows == 0:
            if not port.advance(half):
                live.discard(half)
            continue
        answers = torch.frombuffer(port.answers(half), dtype=torch.float32, count=waited.answer_len)
        answers.zero_()
        for row in port.rows(half):
            key = (entry["game"], SEATS[row.seat], row.request_seq)
            made = picks[key]
            nth = min(asked[key], len(made) - 1)
            asked[key] += 1
            index, count = made[nth]
            if want == key and found is None:
                found = {k: v.clone() for k, v in source.queries(half, [row])[0].tensors().items()}
            if count != row.candidates or not 0 <= index < count:
                raise Differs(
                    f"{key}: {row.candidates} candidates now, {count} by the written game"
                )
            answers[row.offset + index] = 1.0
        port.apply(half)
    records += port.take_records()
    return [json.loads(r) if isinstance(r, str) else r for r in records], found


def values(native, written, layout):
    """Where two rows of tensors differ: the field, the position, the column's name and both values."""
    names = {n: getattr(layout, n, ()) for n in native}
    out = {
        "shapes": {
            n: [list(native[n].shape), list(written[n].shape)]
            for n in native
            if native[n].shape != written[n].shape
        }
    }
    out["values"] = []
    for name in native:
        if name in out["shapes"]:
            continue
        for at in torch.nonzero(native[name] != written[name]).tolist():
            column = names[name][at[-1]] if names[name] else ""
            column = column if isinstance(column, str) else column[0]
            pair = [native[name][tuple(at)].item(), written[name][tuple(at)].item()]
            out["values"].append(
                {
                    "field": name,
                    "position": at,
                    "column": column,
                    "native": pair[0],
                    "written": pair[1],
                }
            )
    out["how_many"] = len(out["values"])
    out["values"] = out["values"][:MOST]
    return out


def one_decision(kept, share, entry, args, picks, encoder):
    """What a dumped decision looks like on both sides: the native rows of a fresh play, and those of the written game."""
    at = kept["decisions"][0]
    want = (kept["plan_index"], kept["player"], at["request_seq"])
    layout = encoder.layout
    records, native = play(share, entry, args, picks, want, layout)
    told = {"decision": at, "comparison": kept["comparison"], "game": want[0], "player": want[1]}
    again = [
        d for r in records for d in r["decisions"] if (d["player"], d["request_seq"]) == want[1:]
    ]
    told["replayed"] = (
        {k: again[0].get(k) for k in ("tensor_sha256", "sheet_sha256")} if again else None
    )
    if native is not None and kept["queries"]:
        written = encoder.encode(kept["queries"][0])
        told["written_digest"] = query_digest(written)
        told["tensors"] = values(native, written.tensors(), layout)
    return told


def main():
    parser = argparse.ArgumentParser()
    for name in ("dump", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--wave", required=True)
    for name in ("--dex", "--open-dex", "--root", "--config", "--engine-data"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    config = read_run_config(json.loads(Path(args.config).read_text())).model.encoder
    encoder = Encoder(GameData.from_table(json.loads(Path(args.engine_data).read_text())), config)
    args.max_picks = config.max_picks
    shares = json.loads((args.dump / f"request-{args.wave}.json").read_text())
    played, picks = {}, defaultdict(list)
    for line in lines(args.dump / f"played-{args.wave}.jsonl"):
        for seq, index, count in line["picks"]:
            picks[line["plan_index"], line["player"], seq].append((index, count))
        for seq, tensor, sheet in line["digests"]:
            played[line["plan_index"], line["player"], seq] = (tensor, sheet)
    games = {game for game, _, _ in picks}
    told = {"wave": args.wave, "games": 0, "decisions": 0, "other": [], "another_way": []}
    home = {}
    for share in shares:
        for entry in share["entries"]:
            home[entry["game"]] = (share, entry)
            if entry["game"] not in games:
                continue
            try:
                records, _ = play(share, entry, args, picks)
            except Exception as why:  # one game's trouble is written down, the others go on
                told["another_way"].append(
                    {"game": entry["game"], "why": f"{type(why).__name__}: {why}"[:300]}
                )
                continue
            told["games"] += 1
            for d in (d for r in records for d in r["decisions"]):
                key = (entry["game"], d["player"], d["request_seq"])
                now, then = (d["tensor_sha256"], d.get("sheet_sha256")), played.get(key)
                told["decisions"] += 1
                if then != now:
                    told["other"].append({"decision": key, "played": then, "replayed": now})
    told["decisions_seen"] = []
    for path in sorted(args.dump.glob(f"*-{args.wave}-*.json")):
        if path.name.startswith(("request", "played")):
            continue
        kept = json.loads(path.read_text())
        share, entry = home[kept["plan_index"]]
        try:
            told["decisions_seen"].append(one_decision(kept, share, entry, args, picks, encoder))
        except Exception as why:
            told["decisions_seen"].append(
                {"game": kept["plan_index"], "why": f"{type(why).__name__}: {why}"[:300]}
            )
    args.out.write_text(json.dumps(told))
    print(json.dumps({k: v if isinstance(v, int | str) else len(v) for k, v in told.items()}))


if __name__ == "__main__":
    main()
