# ruff: noqa
"""THROWAWAY: plays the games of OUT/request.json one at a time with seeded random picks; one record a line."""

import argparse, json, os, random, sys, zlib
from pathlib import Path

import torch

sys.path.insert(0, os.environ["REPLAY"])
import audit_replay as r

out = Path(sys.argv[1])
root = Path(__file__).resolve().parent.parent
data = root / ".tmp/ninjask/data/format/gen9championsvgc2026regmd"
args = argparse.Namespace(
    dump=out / "service", dex=f"{data}.json", open_dex=f"{data}bo3.json", root=str(root)
)
share = json.loads((out / "request.json").read_text())
index = {i: t["index"] for i, t in enumerate(share["teams"])}
for entry in share["entries"]:
    draw = random.Random(zlib.crc32(entry["seed"].encode()))
    try:
        port = r.host_over(share, entry, args)
        live = {h for h in (0, 1) if port.advance(h)}
        records, turn = [], 0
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
            answers = torch.frombuffer(
                port.answers(half), dtype=torch.float32, count=waited.answer_len
            )
            answers.zero_()
            for row in port.rows(half):
                answers[row.offset + draw.randrange(row.candidates)] = 1.0
            port.apply(half)
        records += port.take_records()
    except Exception as why:
        print(f"game {entry['game']}: {type(why).__name__}: {why}"[:300], file=sys.stderr)
        continue
    for text in records:
        one = json.loads(text)
        one["team_indices"] = {s: index[i] for s, i in one["team_indices"].items()}
        name = os.environ.get(
            "TAMPER"
        )  # a digest of the first game's third decision, to see that the whole chain finds it
        if name and entry is share["entries"][0]:
            one["decisions"][2][name] = "0" * 64
        with (out / "records.jsonl").open("a") as log:
            log.write(json.dumps(one) + "\n")
        print(json.dumps(one), flush=True)
