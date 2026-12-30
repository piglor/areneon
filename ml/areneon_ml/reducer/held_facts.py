"""What each opposing Pokemon holds now, which ability is in force on it, what its set began with.

The Python twin of `packages/public-state/src/held-facts.ts` (`held-facts/2`), which defines every
fact: read ONE player's own channel, follow items and abilities by whose the line says they are and
by how they came there, and say nothing of that player's own Pokemon (their request states them).
`fixtures/held-facts/cases.json` holds the lines and the facts every implementation gives. One fact
is not here: the moves of the set (`own_moves`) are the reducer's `moves_revealed`, which it puts
back when a copy ends, without Struggle; it follows a called move by the same rule.

The rule for doubt: a fact no line settles is unknown (``None``), never a guess. The module names no
item, form or ability of the game beyond the protocol's own wire tokens; the abilities of the Mega
forms are engine data the caller passes.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

HELD_FACTS_FORMAT = "held-facts/2"
# The Illusion rule corrected: the reveal of a disguise gives the Pokemon it was shown as what the
# lines said of that Pokemon while both were out. It has to be asked for.
HELD_FACTS_CORRECTED = "held-facts/3"

_NON_ID = re.compile(r"[^a-z0-9]")
_REF = re.compile(r"(p[12])([a-c])?: (.*)")
_ITEM = "item: "
_ABILITY = "ability: "
_SWAPS = frozenset({"movetrick", "moveswitcheroo"})
# The sources of an `-ability` line whose `[of]` Pokemon has the same ability in force.
_COPIES = frozenset({"abilitytrace", "moveroleplay", "moveentrainment"})
# The lines that begin something new: an item handed over names one that acted since the last one.
_ACTIONS = frozenset({"move", "switch", "drag", "cant", "upkeep", "turn"})
_ILLUSION = "illusion"
_POSITIONS = {"0": "a", "1": "b", "2": "c"}


class HeldFactsError(ValueError):
    """The tracker is asked for an unknown player or format, or fed the other player's half."""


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
    # The ability in force was handed over or copied: not its set's, nor its Mega form's.
    ability_borrowed: bool
    own_item: str | None  # what the set was built with; None is unknown
    own_ability: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class _Act:
    """An item that acted in an action, which a line may still say was handed over before."""

    item: str | None
    ended: bool
    nothing: bool  # it was known to hold nothing before
    own_item: str | None  # what was known of the set's item before


@dataclass(eq=False, slots=True)
class _Entry:
    item: str | None = None
    known: bool = False
    lost: bool = False
    received: bool = (
        False  # it got an item from elsewhere: the one it holds says nothing of its set
    )
    # In an item swap, before the line that says what it got: what is said of its item in between is
    # said of the received one.
    swapping: bool = False
    # It had got an item from elsewhere before its last item swap: what it gave away says nothing of
    # its set.
    given: bool = False
    # The items that acted, and in which action.
    early: tuple[int, tuple[_Act, ...]] = (0, ())
    chewing: bool = False  # the next item that ends is a berry eaten again
    # The last item that ended, and the last one it ate that was not in its hands (another's, or one
    # eaten again): their effect lines come after.
    ended: str | None = None
    ate: str | None = None
    ability: str | None = None
    borrowed: bool = False
    # The ability it gave up last, and in which action: its effect may still be shown after the line
    # that replaced it. Where it is not known which one, it may be any that is shown in that action.
    gave: tuple[int, str | None] | None = None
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
    # How an item came: "swap", "theft", "symbiosis" or "return".
    by: str | None = None
    action: int = 0  # the number of the action (move, entry, end of turn) it was said in


@dataclass(eq=False, slots=True)
class _Occupant:
    name: str
    entry: _Entry
    phantom: bool
    # What was known of the name before this appearance (corrected: with what was said since of a
    # phantom beside it that has left), and what the lines said since.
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
    reads it. ``form`` is `HELD_FACTS_FORMAT` or `HELD_FACTS_CORRECTED`."""

    def __init__(
        self, player: str, mega_abilities: Mapping[str, str], form: str = HELD_FACTS_FORMAT
    ) -> None:
        if player not in ("p1", "p2"):
            raise HeldFactsError("held-facts: no such player")
        if form not in (HELD_FACTS_FORMAT, HELD_FACTS_CORRECTED):
            raise HeldFactsError("held-facts: no such format")
        self.corrected = form == HELD_FACTS_CORRECTED
        self._side = "p2" if player == "p1" else "p1"
        self._mega = mega_abilities
        self._named: dict[str, _Entry] = {}
        self._field: dict[str, _Occupant] = {}
        # The two Pokemon of the last item swap: who, and whether each had got an item before it.
        self._swap: list[tuple[str, bool]] = []
        self._action = 0
        self._flying = False  # a Fling whose item has not ended yet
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
            given_up = entry.ability if change.replaced is None else change.replaced
            entry.gave = (change.action, given_up)
            entry.borrowed = True
        elif (
            entry.borrowed
            and entry.gave is not None
            and entry.gave[0] == change.action
            and entry.gave[1] in (None, change.value)
        ):
            return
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
            case "ends":  # used up or destroyed
                self._ends(entry, change)
            case "loses":  # another Pokemon has it now
                self._held_first(entry, change.value)
                entry.item, entry.known, entry.lost = None, True, True
            case "gets":
                self._gets(entry, change)
            case "swaps":
                entry.given = entry.received
                entry.item, entry.known, entry.lost = None, False, False
                entry.received, entry.swapping, entry.ended = True, True, None
            case "chews":
                entry.chewing = True
            case "had":
                self._built_with(entry, change.value)
            case (
                "traded"
            ):  # corrected: this entry may have got an item before, not only the one shown
                if not entry.given:
                    self._built_with(entry, change.value)
            case _:  # "ate"
                entry.ate = change.value

    @staticmethod
    def _built_with(entry: _Entry, item: str | None) -> None:
        if entry.own_item is None:
            entry.own_item = item

    def _held_first(self, entry: _Entry, item: str | None) -> None:
        """An item it is seen to have had before any other: what its set was built with."""
        if not entry.known and not entry.received and item:
            self._built_with(entry, item)

    @staticmethod
    def _take_act(entry: _Entry, item: str | None, action: int) -> _Act | None:
        """Take the item's act in this action out of the list, now of this action."""
        acts = entry.early[1] if entry.early[0] == action else ()
        entry.early = (action, tuple(one for one in acts if one.item != item))
        return next((one for one in acts if one.item == item), None)

    def _acts(self, entry: _Entry, change: _Change, *, ended: bool) -> None:
        """Note that an item acted, with what is known before it."""
        act = _Act(change.value, ended, entry.known and entry.item is None, entry.own_item)
        entry.early = (change.action, (*entry.early[1], act))

    def _holds(self, entry: _Entry, change: _Change) -> None:
        item = change.value
        other = entry.known and entry.item != item
        if change.effect and (entry.ate == item or (other and entry.ended == item)):
            return
        self._take_act(entry, item, change.action)
        self._acts(entry, change, ended=False)
        if other:
            # It holds something no line gave it: where it came from is not known.
            entry.received = True
        entry.item, entry.known, entry.lost = item, True, False
        if not entry.received:
            self._built_with(entry, item)

    def _ends(self, entry: _Entry, change: _Change) -> None:
        item = change.value
        if entry.chewing:
            entry.chewing, entry.ate = False, item
            return
        if entry.item is not None and item and entry.item != item:
            entry.ate = item
            return
        self._take_act(entry, item, change.action)
        if entry.item is None:
            self._acts(entry, change, ended=True)
        self._held_first(entry, item)
        entry.item, entry.known, entry.lost = None, True, True
        if item:
            entry.ended = item

    def _gets(self, entry: _Entry, change: _Change) -> None:
        """An item handed over by another Pokemon, which may have acted before the line says so."""
        early = self._take_act(entry, change.value, change.action)
        entry.received = True
        if change.by == "swap" and entry.swapping:
            entry.swapping = False
            if entry.known:
                return
        if early is not None and change.by == "symbiosis" and early.ended and early.nothing:
            return
        if early is not None and change.by == "theft":
            entry.own_item = early.own_item
            if early.ended:
                # Only empty hands steal. It held nothing before, or holds another item since: the
                # stolen one is used up. Else its own may have been used up in the same move, and it
                # holds the stolen one.
                if not early.nothing and entry.item is None:
                    entry.known, entry.lost = False, False
                return
        entry.item, entry.known, entry.lost = change.value, True, False
        if change.by != "symbiosis":
            # Symbiosis answers a used item, whose effect may be shown after it.
            entry.ended = None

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
        change = replace(change, action=self._action)
        self._apply(entry, change)
        if occupant is not None:
            occupant.changes.append(change)

    # -- the field -------------------------------------------------------------------------------

    def _beside(self, one: _Occupant) -> _Occupant | None:
        """The other Pokemon on the field that is shown under the name of ``one``, if either of the
        two is a phantom."""
        return next(
            (
                other
                for other in self._field.values()
                if other is not one and other.name == one.name and other.phantom != one.phantom
            ),
            None,
        )

    def _revive_real(self, text: str) -> None:
        """A revival names a Pokemon off the field, so never the disguise: the real one may be the
        phantom, or have left while the disguise was out."""
        who = self._ref(text)
        if who is None or who[0] is not None:
            return
        for one in self._field.values():
            if one.name == who[1]:
                one.before.fainted = False
                if one.phantom:
                    one.changes.append(_Change("revive", action=self._action))
                    self._apply(one.entry, one.changes[-1])

    def _enter(self, text: str, species: str) -> None:
        letter, name = self._ref(text) or (None, "")
        if letter is None:
            return
        previous = self._field.pop(letter, None)
        if previous is not None:
            self._apply(previous.entry, _Change("leave"))
            first = self._beside(previous) if self.corrected and previous.phantom else None
            if first is not None:
                # It was the real one if the first turns out to be the disguise: that is when
                # `before` is read.
                for change in (*previous.changes, _Change("leave")):
                    self._apply(first.before, change)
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
        letter, name = self._ref(text) or (None, "")
        if letter is None or letter not in self._field:
            return
        shown = self._field[letter]
        if shown.name != name:
            if not shown.phantom:
                self._named[shown.name] = shown.before
                twin = self._beside(shown) if self.corrected else None
                if twin is not None:  # the phantom was the real one
                    twin.entry, twin.phantom = shown.before, False
                    twin.before = replace(shown.before)
                    for change in twin.changes:
                        self._apply(twin.entry, change)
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
        if line.kind == "-activate" and _to_id(what) == "abilitycudchew":
            self._say(line.who, _Change("chews"))
        if line.kind == "-activate" and _to_id(what) == "movepoltergeist" and line.arg(2):
            self._say(line.who, _Change("holds", _to_id(line.arg(2))))
        if self._flying:  # the effect may be the thrown item's
            return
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
                self._say(other[0], _Change("traded" if self.corrected else "had", item))
            self._say(line.who, _Change("gets", item, by="swap"))
            return
        self._say(line.of, _Change("loses", item))
        by = "return" if line.of is None else "theft"
        self._say(line.who, _Change("gets", item, by=by))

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
        if kind == "":  # before the end of the turn: a Fling that failed has thrown nothing
            self._flying = False
        if not (kind.startswith("-") or kind in _KINDS):
            return
        line = _Line(kind, parts[2:])
        if kind in _ACTIONS:
            self._action += 1
            self._flying = kind == "move" and _to_id(line.arg(1)) == "fling"
        self._read(line)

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
                self._end_item(line)
            case "-transform":
                self._ability(line)
                copied = self._entry(line.arg(1))
                self._say(line.who, _Change("borrows", None if copied is None else copied.ability))
            case _:
                self._effect(line)

    def _end_item(self, line: _Line) -> None:
        if "[weaken]" in line.parts:
            # The effect of a berry whose end an earlier line has told; the partner may have handed
            # over another one since.
            return
        if _to_id(line.source or "") == "movefling":
            self._flying = False
        item = _to_id(line.arg(1))
        self._say(line.who, _Change("loses" if "[silent]" in line.parts else "ends", item))
        if line.source == "stealeat":
            self._say(line.of, _Change("ate", item))

    def _effect(self, line: _Line) -> None:
        if line.kind == "-heal":
            healed = self._entry(line.who)
            if healed is not None and healed.fainted:
                self._say(line.who, _Change("revive"))
            if self.corrected:
                self._revive_real(line.who)
        if line.kind == "-activate":
            cause = _to_id(line.arg(1))
            if cause in _SWAPS and line.of is not None:
                pair = [(one, self._entry(one)) for one in (line.who, line.of)]
                self._swap = [(one, held is None or held.received) for one, held in pair]
                self._say(line.who, _Change("swaps"))
                self._say(line.of, _Change("swaps"))
            if cause == "abilitysymbiosis" and line.arg(2):
                self._say(line.who, _Change("loses", _to_id(line.arg(2))))
                self._say(line.of, _Change("gets", _to_id(line.arg(2)), by="symbiosis"))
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
        # Of two positions (only lines no battle prints put one entry on both), the first by letter.
        where = next((one for one in sorted(self._field) if self._field[one].entry is entry), None)
        return _fact(name, entry, where, False)

    def snapshot(self) -> list[HeldFact]:
        """The opposing Pokemon named so far, in the order they were first named, then the phantoms
        by position."""
        named = (self.named(name) for name in self._named)
        shown = (self.at(position) for position in sorted(self._field))
        return [
            *(one for one in named if one is not None),
            *(one for one in shown if one is not None and one.phantom),
        ]


# The lines without a leading `-` that are read.
_KINDS = _ACTIONS | {"replace", "detailschange", "swap", "faint"}


def _fact(name: str, entry: _Entry, position: str | None, phantom: bool) -> HeldFact:
    return HeldFact(
        name=name,
        position=position,
        phantom=phantom,
        item=entry.item,
        item_known=entry.known,
        item_lost=entry.lost,
        ability=entry.ability,
        ability_borrowed=entry.borrowed,
        own_item=entry.own_item,
        own_ability=entry.own_ability,
    )
