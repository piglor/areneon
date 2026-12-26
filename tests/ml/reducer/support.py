"""Shared fixtures for the reducer tests: the committed golden format and a small battle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from areneon_ml.reducer import BattleState, PokemonState, Vocabulary, reduce_channel
from areneon_ml.reducer.vocab import to_id
from areneon_ml.regulation import ACTIVE_FORMAT, engine_data_path

ROOT = Path(__file__).resolve().parents[3]
FORMAT_DIR = ROOT / "fixtures" / "showdown" / ACTIVE_FORMAT
VOCAB = Vocabulary.from_engine_data(json.loads((engine_data_path(ACTIVE_FORMAT)).read_text()))
TEAM: list[dict[str, Any]] = json.loads((FORMAT_DIR / "synthetic-team.json").read_text())

_SPECIES = ("Venusaur", "Charizard", "Blastoise", "Pikachu", "Snorlax", "Gengar")

HEADER = [
    "|gametype|doubles",
    "|player|p1|Alice||",
    "|player|p2|Bob||",
    "|gen|9",
    "|tier|[Gen 9 Champions] VGC 2026 Reg M-C",
    "|clearpoke",
    *(f"|poke|p1|{name}, L50, F|" for name in _SPECIES),
    *(f"|poke|p2|{name}, L50, M|" for name in _SPECIES),
    "|teampreview|4",
    "|teamsize|p1|4",
    "|teamsize|p2|4",
    "|start",
    "|switch|p1a: Venusaur|Venusaur, L50, F|159/159",
    "|switch|p1b: Charizard|Charizard, L50, F|157/157",
    "|switch|p2a: Venusaur|Venusaur, L50, M|100/100",
    "|switch|p2b: Charizard|Charizard, L50, F|100/100",
    "|turn|1",
]
# The same battle as p2 sees it: its own Pokemon exact, Alice's as percentages.
HEADER_P2 = [
    "|switch|p1a: Venusaur|Venusaur, L50, F|100/100"
    if line.startswith("|switch|p1a")
    else "|switch|p1b: Charizard|Charizard, L50, F|100/100"
    if line.startswith("|switch|p1b")
    else "|switch|p2a: Venusaur|Venusaur, L50, M|159/159"
    if line.startswith("|switch|p2a")
    else "|switch|p2b: Charizard|Charizard, L50, F|157/157"
    if line.startswith("|switch|p2b")
    else line
    for line in HEADER
]


def run(*lines: str, player: str = "p1", header: bool = True) -> BattleState:
    """Reduce the shared header and `lines` for `player` (p1 sees Alice's side as own)."""
    base = (HEADER if player == "p1" else HEADER_P2) if header else []
    return reduce_channel(player, [*base, *lines], TEAM, VOCAB)


def opp(state: BattleState, name: str) -> PokemonState:
    return next(mon for mon in state.opponent.roster if mon.name == name)


def own(state: BattleState, name: str) -> PokemonState:
    return next(mon for mon in state.own.roster if mon.name == name)


PERCENT = 100


def integers(value: Any) -> list[int]:
    if isinstance(value, bool):
        return []
    if isinstance(value, int):
        return [value]
    if isinstance(value, dict):
        return [n for item in value.values() for n in integers(item)]
    if isinstance(value, list):
        return [n for item in value for n in integers(item)]
    return []


def unrevealed_ids(team: list[dict[str, Any]], channel_text: str) -> set[str]:
    """Item, ability and move ids of `team` whose names the channel never prints."""
    text = channel_text.lower()
    secrets: set[str] = set()
    for pokemon_set in team:
        for name in [pokemon_set["item"], pokemon_set["ability"], *pokemon_set["moves"]]:
            if name.lower() not in text:
                secrets.add(name.replace(" ", "").lower())
    return secrets


def mega_abilities_shown(lines: list[str], opponent_id: str) -> dict[str, str]:
    """By name, the ability of the Mega form that the lines showed that Pokemon to take: the line of
    its change of form and then its ``-mega`` line. What the state says is no evidence."""
    forms: dict[str, str] = {}
    shown: dict[str, str] = {}
    for line in lines:
        kind, who, what = [*line.split("|"), "", "", ""][1:4]
        name = who.partition(": ")[2]
        if not who.startswith(opponent_id):
            continue
        if kind == "detailschange":
            forms[name] = to_id(what.split(",")[0])
        elif kind == "-mega" and forms.get(name) in VOCAB.form_abilities:
            shown[name] = VOCAB.form_abilities[forms[name]]
    return shown


def unattributed(opponent: dict[str, Any], lines: list[str], opponent_id: str) -> list[str]:
    """Revealed opponent items, abilities and moves that no line about the opponent names.

    A value must come from a line that mentions one of the opponent's Pokemon; a value
    only the opponent's team holds and no such line prints is a leak. A Mega Evolution is a line
    about its Pokemon that names the form, and the form's ability is public engine data: it counts
    as named by that line, and only that Pokemon's own ability may come from it.
    """
    mentions = [
        line
        for line in lines
        if any(f"{opponent_id}{slot}: " in line for slot in ("a", "b", "c", ""))
    ]
    about = "\n".join(to_id(line) for line in mentions)
    megas = mega_abilities_shown(lines, opponent_id)
    found = []
    for mon in opponent["roster"]:
        for value in {mon["item"], mon["ability"], *mon["moves_revealed"]} - {None}:
            if value not in about and not (value == mon["ability"] == megas.get(mon["name"])):
                found.append(f"{value} on {mon['name']}")
    return found


def _percent_of(token: str) -> int:
    """The percentage a public condition token (``82/100``, ``15/100 slp``, ``0 fnt``) states."""
    return int(token.split(maxsplit=1)[0].split("/", maxsplit=1)[0])


def public_hp_taken(lines: list[str], opponent_id: str) -> dict[str, tuple[int, int]]:
    """Per opponent Pokemon, the percentage points of damage the channel's own public lines show
    in the previous turn and in the current one.

    A sum of public percentages can pass 100 when the Pokemon healed in between (Rest), so a value
    above 100 in ``hp_taken_*`` is not by itself an exact-unit leak: it is one only when no public
    sequence of ``|-damage|`` and ``|-heal|`` lines gives it."""
    health: dict[str, int] = {}
    taken: dict[str, list[int]] = {}
    turn = 0
    for line in lines:
        parts = line.split("|")
        kind = parts[1] if len(parts) > 1 else ""
        if kind == "turn":
            turn += 1
            continue
        if kind in ("switch", "drag", "replace") and len(parts) > 4:
            ident, condition = parts[2], parts[4]
        elif kind in ("-damage", "-heal", "-sethp") and len(parts) > 3:
            ident, condition = parts[2], parts[3]
        else:
            continue
        if not ident.startswith(opponent_id) or ": " not in ident:
            continue
        name = ident.split(": ", 1)[1]
        now = _percent_of(condition)
        before = health.get(name, now)
        if kind == "-damage" and now < before:
            taken.setdefault(name, [])
            buckets = taken[name]
            buckets.extend([0] * (turn + 1 - len(buckets)))
            buckets[turn] += before - now
        health[name] = now
    result = {}
    for name, buckets in taken.items():
        buckets.extend([0] * (turn + 1 - len(buckets)))
        result[name] = (buckets[turn - 1] if turn >= 1 else 0, buckets[turn])
    return result


def leaks(
    opponent: dict[str, Any],
    secret_ids: set[str],
    public_taken: dict[str, tuple[int, int]] | None = None,
    megas: dict[str, str] | None = None,
) -> list[str]:
    """What in the opponent half of a state is an exact value or an unrevealed id.

    ``public_taken`` (from :func:`public_hp_taken`) names the ``hp_taken_*`` values the channel's
    public lines give; only those are left out of the integer scan. ``megas`` (from
    :func:`mega_abilities_shown`) names the ability of the Mega form the lines showed a Pokemon to
    take: public engine data, for that Pokemon's ability only."""
    found = []
    for mon in opponent["roster"]:
        if mon["stats"] is not None or mon["moves_own"] is not None or mon["pp"]:
            found.append(f"exact own-side fields on {mon['name']}")
        ability = None if mon["ability"] == (megas or {}).get(mon["name"]) else mon["ability"]
        known = {mon["item"], ability, *mon["moves_revealed"], *mon["volatiles"]}
        found.extend(f"secret {name}" for name in known & secret_ids)
    # `recent.hp_dealt_*` of an opponent Pokemon is damage to an OWN Pokemon, in the player's own
    # exact units (known to the player), so it is not scanned; its `hp_taken_*` is.
    scanned = json.loads(json.dumps(opponent))
    for mon in scanned["roster"]:
        for key in [k for k in mon.get("recent", {}) if k.startswith("hp_dealt")]:
            del mon["recent"][key]
        public = (public_taken or {}).get(mon["name"])
        if public is not None:
            for key, value in zip(
                ("hp_taken_last_turn", "hp_taken_this_turn"), public, strict=True
            ):
                if mon.get("recent", {}).get(key) == value:
                    del mon["recent"][key]
    found.extend(f"integer {n}" for n in integers(scanned) if n > PERCENT)
    return found


#: The live format's version 1 table: no condition list, so any volatile's name is kept as it is.
VOCAB_1 = Vocabulary.from_engine_data(json.loads((FORMAT_DIR / "engine-data.json").read_text()))
