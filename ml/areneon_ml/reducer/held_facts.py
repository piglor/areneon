"""What each opposing Pokemon holds now, which ability is in force on it, what its set began with.

The Python twin of `packages/public-state/src/held-facts.ts` (`held-facts/1`), which defines every
fact: read ONE player's own channel, follow items and abilities by whose the line says they are and
by how they came there, and say nothing of that player's own Pokemon (their request states them).
`fixtures/held-facts/cases.json` holds the lines and the facts every implementation gives.

The rule for doubt: a fact no line settles is unknown (``None``), never a guess. The module names no
item, form or ability of the game beyond the protocol's own wire tokens; the abilities of the Mega
forms are engine data the caller passes.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

HELD_FACTS_FORMAT = "held-facts/1"

_NON_ID = re.compile(r"[^a-z0-9]")
_REF = re.compile(r"(p[12])([a-c])?: (.*)")
_ITEM = "item: "
_ABILITY = "ability: "
_SWAPS = frozenset({"movetrick", "moveswitcheroo"})
# The sources of an `-ability` line whose `[of]` Pokemon has the same ability in force.
_COPIES = frozenset({"abilitytrace", "moveroleplay", "moveentrainment"})
_ILLUSION = "illusion"
_POSITIONS = {"0": "a", "1": "b", "2": "c"}


class HeldFactsError(ValueError):
    """The tracker is asked for an unknown player or fed the other player's half."""


@dataclass(frozen=True, slots=True)
class HeldFact:
    """The facts of one opposing Pokemon that has been named."""

    name: str
    position: str | None  # None on the bench
    # A second entry under a name that is on the field already (one of the two is an Illusion user).
    phantom: bool
    item: str | None  # held now; None with `item_known` is none, without it unknown
    item_known: bool
    item_lost: bool  # it has lost an item and holds none since
    ability: str | None  # in force now; None is unknown
    own_item: str | None  # what the set was built with; None is unknown
    own_ability: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(eq=False, slots=True)
class _Entry:
    item: str | None = None
    known: bool = False
    lost: bool = False
    received: bool = (
        False  # it got an item from elsewhere: the one it holds says nothing of its set
    )
    # The last item that ended, and the last one it ate that was not in its hands (another's, or one
    # eaten again): their effect lines come after.
    ended: str | None = None
    ate: str | None = None
    ability: str | None = None
    borrowed: bool = False
    evolved: bool = False
    form: str | None = None  # the Mega form's ability
    species: str | None = None
    own_item: str | None = None
    own_ability: str | None = None
    fainted: bool = False


@dataclass(frozen=True, slots=True)
class _Change:
    do: str
    value: str | None = None
    effect: bool = False
    replaced: str | None = None


@dataclass(eq=False, slots=True)
class _Occupant:
    name: str
    entry: _Entry
    phantom: bool
    # What was known of the name before this appearance, and what the lines said since.
    before: _Entry
    changes: list[_Change] = field(default_factory=list)


def _tag(parts: Sequence[str], name: str) -> str | None:
    prefix = f"[{name}] "
    return next((part[len(prefix) :] for part in parts if part.startswith(prefix)), None)


class _Line:
    __slots__ = ("_args", "kind", "of", "parts", "source")

    def __init__(self, kind: str, parts: Sequence[str]) -> None:
        self.kind, self.parts = kind, parts
        self._args = [part for part in parts if not part.startswith("[")]
        self.source, self.of = _tag(parts, "from"), _tag(parts, "of")

    def arg(self, index: int) -> str:
        """A positional field, or an empty text when the line has none there."""
        return self._args[index] if index < len(self._args) else ""

    @property
    def who(self) -> str:
        return self.arg(0)

    @property
    def species(self) -> str:
        return _to_id(self.arg(1).split(",", maxsplit=1)[0])


def _to_id(text: str) -> str:
    return _NON_ID.sub("", text.lower())


class HeldFacts:
    """Follow the opposing side of ``player`` through that player's own channel.

    ``mega_abilities`` gives the ability id of each Mega form by species id; a form that is not in
    it has an unknown ability. More forms than the Mega ones may be there: only a Mega Evolution
    reads it."""

    def __init__(self, player: str, mega_abilities: Mapping[str, str]) -> None:
        if player not in ("p1", "p2"):
            raise HeldFactsError("held-facts: no such player")
        self._side = "p2" if player == "p1" else "p1"
        self._mega = mega_abilities
        self._named: dict[str, _Entry] = {}
        self._field: dict[str, _Occupant] = {}
        # The two Pokemon of the last item swap: who, and whether each had got an item before it.
        self._swap: list[tuple[str, bool]] = []
        # Set by a line that may have changed a fact; a reader that keeps copies clears it.
        self.changed = False

    # -- what a change does to an entry ----------------------------------------------------------

    def _apply(self, entry: _Entry, change: _Change) -> None:
        self.changed = True
        match change.do:
            case "faint":
                entry.fainted = True
            case "revive":
                entry.fainted = False
            case "species":
                entry.species = change.value
            case "mega":
                entry.evolved, entry.borrowed = True, False
                entry.form = entry.ability = self._mega.get(entry.species or "")
                entry.item, entry.known, entry.lost = change.value, True, False
                entry.own_item = change.value
            case "enter" | "leave" | "shows" | "borrows":
                self._change_ability(entry, change)
            case _:
                self._change_item(entry, change)

    def _change_ability(self, entry: _Entry, change: _Change) -> None:
        if change.do in ("enter", "leave"):
            entry.borrowed = False
            entry.ability = entry.form if entry.evolved else entry.own_ability
            return
        if change.do == "borrows":
            if not entry.borrowed and change.replaced is not None:
                self._change_ability(entry, _Change("shows", change.replaced))
            entry.borrowed = True
        entry.ability = change.value
        if entry.borrowed:
            return
        if entry.evolved:
            entry.form = change.value
        else:
            entry.own_ability = change.value

    def _change_item(self, entry: _Entry, change: _Change) -> None:
        match change.do:
            case "holds":
                self._holds(entry, change)
            case "ends":
                self._ends(entry, change.value)
            case "gets":
                entry.item, entry.known, entry.lost = change.value, True, False
                entry.received, entry.ended = True, None
            case "had":
                self._built_with(entry, change.value)
            case _:  # "ate"
                entry.ate = change.value

    @staticmethod
    def _built_with(entry: _Entry, item: str | None) -> None:
        if entry.own_item is None:
            entry.own_item = item

    def _holds(self, entry: _Entry, change: _Change) -> None:
        item = change.value
        used_up = entry.known and entry.item is None and entry.ended == item
        if change.effect and (entry.ate == item or used_up):
            return
        if entry.known and entry.item != item:
            # It holds something no line gave it: where it came from is not known.
            entry.received = True
        entry.item, entry.known, entry.lost = item, True, False
        if not entry.received:
            self._built_with(entry, item)

    def _ends(self, entry: _Entry, item: str | None) -> None:
        if entry.item is not None and item and entry.item != item:
            entry.ate = item
            return
        if not entry.known and not entry.received and item:
            self._built_with(entry, item)
        entry.item, entry.known, entry.lost = None, True, True
        if item:
            entry.ended = item

    # -- who a reference names -------------------------------------------------------------------

    def _ref(self, text: str | None) -> tuple[str | None, str] | None:
        """(position, name) of an opposing Pokemon; None for anything else."""
        found = None if text is None else _REF.fullmatch(text)
        if found is None or found.group(1) != self._side:
            return None
        return found.group(2), found.group(3)

    def _by_name(self, name: str) -> _Entry:
        return self._named.setdefault(name, _Entry())

    def _find(self, text: str | None) -> tuple[_Entry, _Occupant | None] | None:
        """The entry a reference names: the Pokemon in that position, else the one of that name."""
        who = self._ref(text)
        if who is None:
            return None
        letter, name = who
        there = None if letter is None else self._field.get(letter)
        if there is not None and there.name == name:
            return there.entry, there
        entry = self._by_name(name)
        return entry, next((one for one in self._field.values() if one.entry is entry), None)

    def _entry(self, text: str | None) -> _Entry | None:
        found = self._find(text)
        return None if found is None else found[0]

    def _say(self, text: str | None, change: _Change) -> None:
        found = self._find(text)
        if found is None:
            return
        entry, occupant = found
        self._apply(entry, change)
        if occupant is not None:
            occupant.changes.append(change)

    # -- the field -------------------------------------------------------------------------------

    def _enter(self, text: str, species: str) -> None:
        who = self._ref(text)
        if who is None or who[0] is None:
            return
        letter, name = who
        previous = self._field.pop(letter, None)
        if previous is not None:
            self._apply(previous.entry, _Change("leave"))
        entry = self._by_name(name)
        phantom = any(one.entry is entry for one in self._field.values())
        if phantom:
            entry = _Entry()
        elif entry.fainted:
            entry = self._named[name] = _Entry()
        self._field[letter] = _Occupant(name, entry, phantom, replace(entry))
        self._say(text, _Change("enter"))
        self._say(text, _Change("species", species))

    def _unmask(self, text: str, species: str) -> None:
        who = self._ref(text)
        if who is None or who[0] is None or who[0] not in self._field:
            return
        letter, name = who
        shown = self._field[letter]
        if shown.name != name:
            if not shown.phantom:
                self._named[shown.name] = shown.before
            entry = self._by_name(name)
            before = replace(entry)
            for change in shown.changes:
                self._apply(entry, change)
            self._field[letter] = _Occupant(name, entry, False, before, shown.changes)
        self._say(text, _Change("species", species))
        self._say(text, _Change("shows", _ILLUSION))

    def _swap_positions(self, text: str, target: str) -> None:
        who = self._ref(text)
        other = _POSITIONS.get(target)
        if who is None or who[0] is None or other is None:
            return
        one = who[0]
        self.changed = True
        here, there = self._field.pop(one, None), self._field.pop(other, None)
        if there is not None:
            self._field[one] = there
        if here is not None:
            self._field[other] = here

    # -- what a line says ------------------------------------------------------------------------

    def _item_effect(self, line: _Line) -> None:
        """What a line says of who holds an item because of its effect."""
        what = line.arg(1)
        if line.kind == "-activate" and _to_id(what) == "movepoltergeist" and line.arg(2):
            self._say(line.who, _Change("holds", _to_id(line.arg(2))))
        if line.kind in ("-activate", "-block") and what.startswith(_ITEM):
            self._say(line.who, _Change("holds", _to_id(what[len(_ITEM) :]), effect=True))
        # The `[of]` Pokemon of a healing is the one that was hit, not the holder.
        healed = line.kind == "-heal" and line.of is not None
        if line.source is not None and line.source.startswith(_ITEM) and not healed:
            item = _to_id(line.source[len(_ITEM) :])
            self._say(line.who if line.of is None else line.of, _Change("holds", item, effect=True))

    def _item(self, line: _Line) -> None:
        item, cause = _to_id(line.arg(1)), _to_id(line.source or "")
        if line.source is None or cause == "abilityfrisk":
            self._say(line.who, _Change("holds", item))
            return
        if cause in _SWAPS:
            other = next((one for one in self._swap if one[0] != line.who), None)
            if other is not None and not other[1]:
                self._say(other[0], _Change("had", item))
        else:
            self._say(line.of, _Change("ends", item))
        self._say(line.who, _Change("gets", item))

    def _ability(self, line: _Line) -> None:
        """What a line says of abilities."""
        what = line.arg(1)
        if line.kind == "-ability":
            shown = _to_id(what)
            if line.source is None and line.of is None:
                self._say(line.who, _Change("shows", shown))
                return
            if _to_id(line.source or "") in _COPIES:
                self._say(line.of, _Change("shows", shown))
            self._say(line.who, _Change("borrows", shown, replaced=_to_id(line.arg(2)) or None))
        elif (
            line.kind == "-activate" and line.of is not None and _to_id(what).endswith("skillswap")
        ):
            self._skill_swap(line)
        elif what.startswith(_ABILITY):
            if line.kind == "-end":
                return
            shown = _to_id(what[len(_ABILITY) :])
            blocked = line.kind == "-block" and line.of is not None
            self._say(line.of if blocked else line.who, _Change("shows", shown))
            replaced = _tag(line.parts, "ability")
            if replaced is not None and line.kind not in ("-item", "-transform"):
                self._say(line.arg(2), _Change("borrows", shown, replaced=_to_id(replaced)))
        elif line.source is not None and line.source.startswith(_ABILITY):
            self._ability_effect(line, _to_id(line.source[len(_ABILITY) :]))

    def _skill_swap(self, line: _Line) -> None:
        first, second = self._entry(line.who), self._entry(line.of)
        # Between two opposing Pokemon the line names neither ability: each has what the other had,
        # as far as that is known.
        got = _to_id(line.arg(2)) or (None if second is None else second.ability)
        gave = _to_id(line.arg(3)) or (None if first is None else first.ability)
        self._say(line.who, _Change("borrows", got, replaced=gave))
        self._say(line.of, _Change("borrows", gave, replaced=got))

    def _ability_effect(self, line: _Line, shown: str) -> None:
        # An item line names the taker first, but Frisk's names the one it looked at. A healing's
        # `[of]` may be either of the two.
        if line.kind == "-item":
            self._say(line.of if shown == "frisk" else line.who, _Change("shows", shown))
        elif line.kind != "-enditem" and not (line.kind == "-heal" and line.of is not None):
            self._say(line.who if line.of is None else line.of, _Change("shows", shown))

    def feed(self, raw: str) -> None:
        """Read one line of the player's own channel."""
        parts = raw.split("|")
        kind = parts[1] if len(parts) > 1 else ""
        if kind == "split":
            raise HeldFactsError("held-facts: a |split| marker holds the other player's half")
        if kind.startswith("-") or kind in _KINDS:
            self._read(_Line(kind, parts[2:]))

    def _read(self, line: _Line) -> None:
        match line.kind:
            case "switch" | "drag":
                self._enter(line.who, line.species)
            case "replace":
                self._unmask(line.who, line.species)
            case "detailschange":
                self._say(line.who, _Change("species", line.species))
            case "swap":
                self._swap_positions(line.who, line.arg(1))
            case "faint":
                self._say(line.who, _Change("faint"))
            case "-mega":
                self._say(line.who, _Change("mega", _to_id(line.arg(2))))
            case "-item":
                self._ability(line)
                self._item(line)
            case "-enditem":
                self._say(line.who, _Change("ends", _to_id(line.arg(1))))
                if line.source == "stealeat":
                    self._say(line.of, _Change("ate", _to_id(line.arg(1))))
            case "-transform":
                self._ability(line)
                copied = self._entry(line.arg(1))
                self._say(line.who, _Change("borrows", None if copied is None else copied.ability))
            case _:
                self._effect(line)

    def _effect(self, line: _Line) -> None:
        if line.kind == "-heal":
            healed = self._entry(line.who)
            if healed is not None and healed.fainted:
                self._say(line.who, _Change("revive"))
        if line.kind == "-activate":
            cause = _to_id(line.arg(1))
            if cause in _SWAPS and line.of is not None:
                pair = [(one, self._entry(one)) for one in (line.who, line.of)]
                self._swap = [(one, held is None or held.received) for one, held in pair]
            if cause == "abilitysymbiosis" and line.arg(2):
                self._say(line.who, _Change("ends", _to_id(line.arg(2))))
                self._say(line.of, _Change("gets", _to_id(line.arg(2))))
        self._item_effect(line)
        self._ability(line)

    # -- what is known ---------------------------------------------------------------------------

    def at(self, position: str) -> HeldFact | None:
        """The Pokemon shown in ``position`` (a phantom too)."""
        one = self._field.get(position)
        return None if one is None else _fact(one.name, one.entry, position, one.phantom)

    def named(self, name: str) -> HeldFact | None:
        """The Pokemon of that name, wherever it is (never a phantom)."""
        entry = self._named.get(name)
        if entry is None:
            return None
        where = next((letter for letter, one in self._field.items() if one.entry is entry), None)
        return _fact(name, entry, where, False)

    def snapshot(self) -> list[HeldFact]:
        """The opposing Pokemon named so far, in the order they were first named, then the phantoms
        by position."""
        on = sorted(self._field.items())
        where = {id(one.entry): letter for letter, one in on}
        return [
            *(
                _fact(name, entry, where.get(id(entry)), False)
                for name, entry in self._named.items()
            ),
            *(_fact(one.name, one.entry, letter, True) for letter, one in on if one.phantom),
        ]


# The lines without a leading `-` that are read.
_KINDS = frozenset({"switch", "drag", "replace", "detailschange", "swap", "faint", "move", "cant"})


def _fact(name: str, entry: _Entry, position: str | None, phantom: bool) -> HeldFact:
    return HeldFact(
        name=name,
        position=position,
        phantom=phantom,
        item=entry.item,
        item_known=entry.known,
        item_lost=entry.lost,
        ability=entry.ability,
        own_item=entry.own_item,
        own_ability=entry.own_ability,
    )
