"""Spike (never merged): diff two exports. diff.py OLD_DIR NEW_DIR OUT.md OUT.json"""

import json
import sys
from pathlib import Path
from typing import Any

old, new, md, js = (Path(a) for a in sys.argv[1:5])
KEYS = ("species", "moves", "items", "abilities", "types", "natures", "roster")


def short(v: object) -> str:
    return json.dumps(v)[:80]


def dd(a: object, b: object, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[str] = []
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append(f"{path}{k}: +{short(b[k])}")
            elif k not in b:
                out.append(f"{path}{k}: -{short(a[k])}")
            else:
                out += dd(a[k], b[k], f"{path}{k}.")
        return out
    return [] if a == b else [f"{path[:-1]}: {short(a)} -> {short(b)}"]


def table(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    o: dict[str, Any] = {}
    for key in KEYS:
        x, y = a.get(key), b.get(key)
        if not (isinstance(x, list) and isinstance(y, list)):
            continue
        if x and isinstance(x[0], dict):
            xi = {r["id"]: r for r in x}
            yi = {r["id"]: r for r in y}
            ch = {i: dd(xi[i], yi[i]) for i in sorted(set(xi) & set(yi)) if xi[i] != yi[i]}
            o[key] = {
                "added": sorted(set(yi) - set(xi)),
                "removed": sorted(set(xi) - set(yi)),
                "changed": ch,
                "n_old": len(xi),
                "n_new": len(yi),
            }
        else:
            o[key] = {
                "added": sorted(set(y) - set(x)),
                "removed": sorted(set(x) - set(y)),
                "n_old": len(x),
                "n_new": len(y),
            }
    o["top_level_changed"] = [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    if "rules" in a:
        o["rules"] = dd(a["rules"], b.get("rules", {}))
    return o


rep: dict[str, Any] = {}
lines: list[str] = []
for kind in ("engine-data", "team-vocabulary"):
    try:
        a = json.loads((old / f"{kind}.json").read_text())
        b = json.loads((new / f"{kind}.json").read_text())
    except FileNotFoundError as e:
        rep[kind] = {"error": str(e)}
        lines.append(f"{kind}: missing export ({e})")
        continue
    t = table(a, b)
    rep[kind] = t
    lines.append(f"### {kind}")
    for k, v in t.items():
        if isinstance(v, dict) and "added" in v:
            ch = v.get("changed", {})
            extra = f", changed {len(ch)}" if ch else ""
            lines.append(
                f"- {k}: {v['n_old']} -> {v['n_new']}; added {len(v['added'])}, "
                f"removed {len(v['removed'])}{extra}"
            )
            if v["added"]:
                lines.append(f"  - added: {', '.join(v['added'][:60])}")
            if v["removed"]:
                lines.append(f"  - removed: {', '.join(v['removed'][:60])}")
            for i, c in list(ch.items())[:25]:
                lines.append(f"  - changed {i}: {'; '.join(c[:4])}")
        elif k == "rules" and v:
            lines.append(f"- rules: {'; '.join(v)}")
        elif k == "top_level_changed":
            lines.append(f"- top-level keys that differ: {', '.join(v)}")
md.write_text("\n".join(lines) + "\n")
js.write_text(json.dumps(rep, indent=1))
print("\n".join(lines))
