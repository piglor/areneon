"""Training code that steps the native batch must read nothing but the deciding player's own view.

`Batch.observe` gives each player only what it knows. The same module also offers calls that
answer from the whole battle (a copy of it, the legality that counts hidden traps, the full log,
the random draws). This check refuses their names in training code. It also keeps the `who` buffer
(which player decides) out of the files that build the network's input, because a missing row
tells that the other player has nothing to choose.

    python scripts/check_one_player_reads.py model.py --routing envs.py --routing workers.py
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

HIDDEN = {
    "battle": "a copy of the whole battle",
    "projection": "the whole battle as data",
    "candidates": "verdicts on choices, with hidden traps",
    "joint_choices": "true legality, with hidden traps",
    "sample_joint_choice": "true legality, with hidden traps",
    "random_choice": "true legality, with hidden traps",
    "channel": "a stream that can be the other player's or the full log",
    "take_draws": "the battle's random draws",
    "set_forced_draws": "the battle's random draws",
}
ROUTING = "who"


def problems(source: str, name: str, routing: bool) -> list[str]:
    """One line for each forbidden read in `source`."""
    found = []
    for node in ast.walk(ast.parse(source, name)):
        if isinstance(node, ast.Attribute) and node.attr in HIDDEN:
            found.append((node.lineno, f".{node.attr}: {HIDDEN[node.attr]}"))
        elif isinstance(node, ast.ImportFrom):
            found += [
                (node.lineno, f"import {a.name}: {HIDDEN[a.name]}")
                for a in node.names
                if a.name in HIDDEN
            ]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in HIDDEN:
                found.append((node.lineno, f'"{node.value}": {HIDDEN[node.value]}'))
            elif node.value == ROUTING and not routing:
                found.append(
                    (
                        node.lineno,
                        f'"{ROUTING}" in a file that is not for routing: not an input',
                    )
                )
    return [f"{name}:{line}: {text}" for line, text in sorted(found)]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Refuse reads of the whole battle.")
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument(
        "--routing",
        type=Path,
        action="append",
        default=[],
        help="a file that sorts samples by player, so it may read `who`",
    )
    args = parser.parse_args(argv)
    found: list[str] = []
    for file, routing in [(f, False) for f in args.files] + [(f, True) for f in args.routing]:
        found += problems(file.read_text(encoding="utf-8"), file.name, routing)
    print("\n".join(found) if found else "every file reads one player's view only")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
