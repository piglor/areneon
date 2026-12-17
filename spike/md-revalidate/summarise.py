"""Spike (never merged): job summary from the result files. summarise.py OUT_DIR"""

import json
import sys
from pathlib import Path

out = Path(sys.argv[1])


def rd(p: str, default: str = "") -> str:
    f = out / p
    return f.read_text() if f.exists() else default


L = [
    "# M-D revalidation spike (#1103 P3)",
    "",
    "## Revival Blessing patch",
    rd("patch/verdict.md", "(missing)"),
    "",
    "## Refusals by build, format and dataset",
    "",
]
for f in sorted(out.glob("validate.*.json")):
    d = json.loads(f.read_text())
    L.append(f"### {f.name[9:-5]} (engine {d['engine_commit'][:9]})")
    L.append("| format | dataset | refused / total | top reasons |")
    L.append("|---|---|---|---|")
    for fmt, srcs in d["formats"].items():
        for s, c in sorted(srcs.items()):
            top = sorted(c["reasons"].items(), key=lambda kv: -kv[1])[:3]
            why = "; ".join(f"{r[:70]} x{n}" for r, n in top).replace("|", "/")
            L.append(f"| {fmt} | {s} | {c['refused']} / {c['total']} | {why} |")
    L.append("")
L.append("## Engine data and vocabulary diffs")
L.append("")
for f in sorted(out.glob("diff.*.md")):
    L.append(f"#### {f.name[5:-3]}")
    L.append(f.read_text()[:6000])
    L.append("")
L.append("## Notes")
L.append(rd("notes.txt"))
(out / "SUMMARY.md").write_text("\n".join(L))
print("\n".join(L))
