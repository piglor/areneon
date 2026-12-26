# ruff: noqa
"""THROWAWAY: the requests whose block was refused before, in the same games again: the block the module played with is another one now."""

import collections, gzip, json, hashlib, sys

tally, bad, cache = collections.Counter(), 0, {}
for f in json.load(open("scripts/refused_blocks.json")):
    if f["dir"] not in cache:
        cache[f["dir"]] = {
            r["plan_index"]: r
            for r in map(json.loads, gzip.open(f"out/{f['dir']}/records.jsonl.gz", "rt"))
        }
    r = cache[f["dir"]].get(f["plan"])
    if r is None:
        state = "GAME MISSING"
    elif (
        hashlib.sha256("\n".join(r["channels"][f["player"]][: f["lines"]]).encode()).hexdigest()
        != f["shown"]
    ):
        state = "ANOTHER GAME"
    else:
        d = [
            x for x in r["decisions"] if x["player"] == f["player"] and x["request_seq"] == f["seq"]
        ]
        state = (
            "NO DECISION"
            if len(d) != 1
            else "STILL THE REFUSED BLOCK"
            if d[0]["sheet_sha256"] == f["refused"]
            else "another block now"
        )
    tally[(state, f["what"])] += 1
    bad |= state != "another block now"
for k, n in tally.items():
    print(n, *k, sep=" | ")
sys.exit(int(bad))
