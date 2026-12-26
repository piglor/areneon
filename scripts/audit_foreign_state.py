# ruff: noqa
"""THROWAWAY: RECORDS.jsonl: how often a seat's request meets the states the trapping checks are about."""

import collections, json, re, sys

voc = {
    r["id"]: r["abilities"]
    for r in json.load(open("fixtures/showdown/gen9championsvgc2026regmd/team-vocabulary.json"))[
        "roster"
    ]
}
ident = lambda s: re.sub("[^a-z0-9]", "", s.lower())
n = collections.Counter()
from pathlib import Path

no = Path(sys.argv[1]).parent / "dump/refused.jsonl"
refused = {tuple(json.loads(l)) for l in no.open()} if no.exists() else set()

hit = lambda l: l.split("|")
sheets = {"open": collections.Counter(), "closed": collections.Counter()}
for text in open(sys.argv[1]):
    r = json.loads(text)
    n = sheets["open" if any("(Bo3)" in l for l in r["channels"]["p1"][:12]) else "closed"]
    n["games"] += 1
    games = set()
    for me in ("p1", "p2"):
        foe = "p2" if me == "p1" else "p1"
        slots, lost = {}, {}
        seqs, k = {}, 0
        for line in r["channels"][me]:
            if line.startswith("|request|"):
                k += 1
                seqs[id(line)] = k
        for line in r["channels"][me]:
            a = hit(line)
            if len(a) < 3:
                continue
            if a[1] in ("switch", "drag", "replace"):
                slots[a[2][:3]] = ident(a[3].split(",")[0])
                lost.pop(a[2][:3], None)
            elif a[1] == "detailschange":
                slots[a[2][:3]] = ident(a[3].split(",")[0])
            elif (
                a[1] == "-ability"
                and a[2][:2] == foe
                and lost.get(a[2][:3])
                and "[from]" not in line
            ):
                n["handed-over ability of a foe shown without a source"] += 1
            elif a[1] == "faint":
                slots.pop(a[2][:3], None)
            elif (
                a[1] == "-activate"
                and len(a) > 5
                and a[3]
                in ("ability: Mummy", "ability: Wandering Spirit", "ability: Lingering Aroma")
            ):
                lost[a[4][:3]] = a[3]
                lost[a[2][:3]] = a[3] if "Wander" in a[3] else lost.get(a[2][:3])
            elif a[1] == "-activate" and len(a) > 3 and a[3] in ("Skill Swap", "move: Skill Swap"):
                lost[a[2][:3]] = a[3]
                for t in a:
                    if t.startswith("[of] "):
                        lost[t[5:8]] = a[3]
            elif a[1] == "request" and '"active":[{' in line:
                q = json.loads(line[9:])
                seq = seqs[id(line)]
                n["refused blocks, all"] += (r["plan_index"], me, seq) in refused
                n["requests"] += 1
                seen = [p for p, s in slots.items() if p.startswith(foe) and s == "gengarmega"]
                if not seen:
                    continue
                n["foe Gengar-Mega active"] += 1
                bad = (r["plan_index"], me, seq) in refused
                n["  refused then"] += bad
                if bad:
                    n[
                        "  refused with "
                        + (next((lost[p] for p in seen if lost.get(p)), "no such line"))
                    ] += 1
                if any(lost.get(p) for p in seen):
                    n["  its ability changed by a line the reader does not take as a change"] += 1
                own = [
                    (m["details"].split(",")[0], m["ability"])
                    for m in q["side"]["pokemon"]
                    if m["condition"] != "0 fnt"
                ]
                if any("-Mega" in s and ident(b) not in voc.get(ident(s), [b]) for s, b in own):
                    n["  own living Mega with a foreign ability"] += 1
                    games.add(1)
    n["games with that own Mega"] += bool(games)
for kind, n in sheets.items():
    print(" ", kind, dict(n))
