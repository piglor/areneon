# ruff: noqa
"""THROWAWAY: OUT: for each differing decision, whether a foe had transformed before it. It only sorts the list; it does not say why a decision differs."""

import json, sys
from pathlib import Path

out = Path(sys.argv[1])
games = {r["plan_index"]: r for r in map(json.loads, (out / "records.jsonl").open())}
for text in (out / "dump/differences.jsonl").open():
    d = json.loads(text)
    me, seq, k, seen = d["player"], d["request_seq"], 0, []
    foe = "p2" if me == "p1" else "p1"
    for line in games[d["plan_index"]]["channels"][me]:
        if line.startswith("|request|"):
            k += 1
            if k == seq:
                break
        elif line.startswith(f"|-transform|{foe}"):
            seen.append(k + 1)
    told = f"a foe transformed before request {seen}" if seen else "NO FOE TRANSFORMED BEFORE IT"
    print("  DIFFERS", d["comparison"], "game", d["plan_index"], me, "request", seq, told)
