"""The same position told from the other side of the mirror, at the level of what a player is sent:
the game log, the request, the choices and the damage rows. A test input only."""

from __future__ import annotations

import copy
import json
from typing import Any


def _traded(line: str, player: str) -> str:
    a, b, hold = f"{player}a:", f"{player}b:", "\0"
    return line.replace(a, hold).replace(b, a).replace(hold, b)


def _place_named(line: str, player: str) -> str:
    """``|swap|`` (Ally Switch) also says as a number which place the Pokemon goes to."""
    parts = line.split("|")
    if parts[1] == "swap" and parts[2].startswith(player) and parts[3] in {"0", "1"}:
        parts[3] = {"0": "1", "1": "0"}[parts[3]]
    return "|".join(parts)


def _request(line: str) -> str:
    body = json.loads(line.removeprefix("|request|"))
    for key in ("active", "forceSwitch"):
        if len(body.get(key, [])) == 2:
            body[key].reverse()
    if not body.get("teamPreview"):
        team = body["side"]["pokemon"]
        team[0], team[1] = team[1], team[0]
    return "|request|" + json.dumps(body, separators=(",", ":"))


def _part(text: str, foes: bool, own: bool) -> str:
    words = text.split(" ")
    if words[0] == "move" and len(words) > 2:
        names = {"1": "2", "2": "1"} if foes else {}
        if own:
            names |= {"-1": "-2", "-2": "-1"}
        words[2] = names.get(words[2], words[2])
    return " ".join(words)


def mirrored_example(example: dict[str, Any], foes: bool, own: bool) -> dict[str, Any]:
    """``example`` with the foes' two places, the player's own two, or both traded; candidate i is
    the same action as candidate i of ``example``."""
    out = copy.deepcopy(example)
    observation = out["observation"]
    me = observation["player"]
    sides = [side for side, wanted in ((me, own), ({"p1": "p2", "p2": "p1"}[me], foes)) if wanted]
    log = []
    for line in observation["log"]:
        if line.startswith("|request|"):
            log.append(_request(line) if own else line)
            continue
        told = line
        for side in sides:
            told = _place_named(_traded(told, side), side)
        log.append(told)
    observation["log"] = log
    for candidate in out["candidates"]:
        parts = [_part(part, foes, own) for part in candidate["choice"].split(", ")]
        candidate["choice"] = ", ".join(reversed(parts) if own else parts)
    if "candidate_features" in out:
        rows = out["candidate_features"]["rows"]
        for row in rows:
            row["slot"] = 1 - row["slot"] if own else row["slot"]
            if row["target"] > 0:
                row["target"] = 3 - row["target"] if foes else row["target"]
            elif own:
                row["target"] = -3 - row["target"]
        rows.sort(key=lambda r: (r["slot"], r["move"], r["target"], r["mega"]))
    return out
