//! What each opposing Pokemon holds now, which ability is in force on it, and the item and ability its set was built
//! with: the native twin of `packages/public-state/src/held-facts.ts` (`held-facts/2`), which defines every fact. One
//! player's own channel goes in line by line. `fixtures/held-facts/cases.json` holds the lines and the facts every
//! implementation gives. One fact is not here, as in the Python twin: the moves of the set (`own_moves`) are the
//! reducer's.
//!
//! A fact no line settles is unknown (`None`), never a guess. The module names no item, form or ability of the game
//! beyond the protocol's own wire tokens; the abilities of the Mega forms are engine data the caller passes.
//!
//! The capacities are fixed. What a line said of a Pokemon is kept while it is on the field, because a `|replace|`
//! gives it to another one; a line that repeats itself takes no further room (`Occupant::keep`). More than fits is a
//! capacity refusal, never a truncation.

#![allow(
    clippy::result_large_err,
    clippy::struct_excessive_bools,
    clippy::large_stack_arrays,
    clippy::large_types_passed_by_value
)]

use crate::error::Field;
use crate::fixed::FixedVec;
use crate::reducer::text::{Class, Fail, Id, Name, Res, Text, name_of, put, refuse, to_id};

/// The format of the derivation, as the reference states it.
pub const FORMAT: &str = "held-facts/2";
/// The format after [`HeldFacts::correct_illusion`].
pub const CORRECTED_FORMAT: &str = "held-facts/3";
/// Positions a side holds (`a` to `c`).
pub const LETTERS: usize = 3;
/// Names of the opposing side (the six, and the shown names an Illusion adds).
pub const ROSTER: usize = 16;
/// What the lines said of one Pokemon while it is on the field, repetitions left out.
pub const CHANGES: usize = 48;
/// Different items that act on one Pokemon in one action (its own, one it stole, one its partner handed over).
pub const ACTS: usize = 6;

const ITEM: &str = "item: ";
const ABILITY: &str = "ability: ";
const SWAPS: [&str; 2] = ["movetrick", "moveswitcheroo"];
/// The sources of an `-ability` line whose `[of]` Pokemon has the same ability in force.
const COPIES: [&str; 3] = ["abilitytrace", "moveroleplay", "moveentrainment"];
/// The lines that begin something new: an item handed over names one that acted since the last of them.
const ACTIONS: [&str; 6] = ["move", "switch", "drag", "cant", "upkeep", "turn"];
/// The other lines without a leading `-` that are read.
const KINDS: [&str; 4] = ["replace", "detailschange", "swap", "faint"];
const ILLUSION: &str = "illusion";

/// The facts of one opposing Pokemon that has been named.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldFact<'f> {
    pub name: &'f str,
    /// The position as an index (`a` is 0); `None` on the bench.
    pub position: Option<usize>,
    /// A second entry under a name that is on the field already (one of the two is an Illusion user).
    pub phantom: bool,
    /// Held now; `None` with `item_known` is none, without it unknown.
    pub item: Option<&'f str>,
    pub item_known: bool,
    /// It has lost an item and holds none since.
    pub item_lost: bool,
    /// In force now; `None` is unknown.
    pub ability: Option<&'f str>,
    /// The ability in force was handed over or copied: not its set's, nor its Mega form's.
    pub ability_borrowed: bool,
    /// What the set was built with; `None` is unknown.
    pub own_item: Option<&'f str>,
    pub own_ability: Option<&'f str>,
}

/// An item that acted in the running action, which a line may still say was handed over before.
#[derive(Clone, Copy, Debug, Default)]
struct Act {
    item: Id,
    ended: bool,
    /// It was known to hold nothing before.
    nothing: bool,
    /// What was known of the set's item before.
    own_item: Option<Id>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Entry {
    item: Option<Id>,
    known: bool,
    lost: bool,
    /// It got an item from elsewhere: the one it holds says nothing of its set.
    received: bool,
    /// In an item swap, before the line that says what it got: what is said of its item in between is said of the
    /// received one.
    swapping: bool,
    /// It had got an item from elsewhere before its last item swap: what it gave away says nothing of its set.
    given: bool,
    /// The items that acted, and in which action.
    early: (u32, FixedVec<Act, ACTS>),
    /// The next item that ends is a berry eaten again.
    chewing: bool,
    /// The last item that ended.
    ended: Option<Id>,
    /// The last item it ate that was not in its hands (another's, or one eaten again).
    ate: Option<Id>,
    ability: Option<Id>,
    borrowed: bool,
    /// The ability it gave up last, and in which action: its effect may still be shown after the line that replaced it.
    gave: Option<(u32, Option<Id>)>,
    evolved: bool,
    /// The Mega form's ability.
    form: Option<Id>,
    species: Option<Id>,
    own_item: Option<Id>,
    own_ability: Option<Id>,
    fainted: bool,
}

/// How an item came: a used item is followed by Symbiosis, a thief holds nothing, the rest name what is held from then on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum By {
    Swap,
    Theft,
    Symbiosis,
    Return,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Change {
    #[default]
    Enter,
    Leave,
    Faint,
    Revive,
    Species(Id),
    Shows(Id),
    Borrows {
        ability: Option<Id>,
        replaced: Option<Id>,
    },
    /// The stone.
    Mega(Id),
    Holds {
        item: Id,
        effect: bool,
    },
    /// Used up or destroyed.
    Ends(Id),
    /// Another Pokemon has it now.
    Loses(Id),
    Swaps,
    Chews,
    Gets {
        item: Id,
        by: By,
    },
    Had(Id),
    /// Corrected, for `Had`: the entry it is applied to has a say too, not only the one shown then: it may have got an
    /// item before.
    Traded(Id),
    Ate(Id),
}

/// Which facts of an entry a change reads and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Item,
    Ability,
    Both,
}

impl Change {
    const fn part(&self) -> Part {
        match self {
            Change::Mega(_) => Part::Both,
            Change::Holds { .. }
            | Change::Ends(_)
            | Change::Loses(_)
            | Change::Swaps
            | Change::Chews
            | Change::Gets { .. }
            | Change::Had(_)
            | Change::Traded(_)
            | Change::Ate(_) => Part::Item,
            _ => Part::Ability,
        }
    }

    /// Whether saying it a third time in a row does no more than the second time, but for the action it was said in.
    const fn settles(&self) -> bool {
        matches!(
            self,
            Change::Species(_) | Change::Shows(_) | Change::Borrows { .. } | Change::Holds { .. }
        )
    }
}

/// A change and the number of the action (move, entry, end of turn) it was said in.
#[derive(Clone, Copy, Debug, Default)]
struct Said {
    change: Change,
    action: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Named {
    name: Name,
    entry: Entry,
}

#[derive(Clone, Copy, Debug, Default)]
struct Occupant {
    letter: usize,
    name: Name,
    /// Its entry among the named ones; `None` for a phantom, whose entry is `own`.
    named: Option<usize>,
    own: Entry,
    /// What was known of the name before this appearance (corrected: with what was said since of a phantom beside it that
    /// has left), and what the lines said since.
    before: Entry,
    changes: FixedVec<Said, CHANGES>,
}

impl Occupant {
    /// Keep what a line said. The same thing said again and again (an item that heals each turn) is kept twice, the
    /// second time with its latest action: a change of the other part in between has no effect on it.
    fn keep(&mut self, said: Said) -> Res {
        let part = said.change.part();
        if said.change.settles() {
            let mut same = self
                .changes
                .as_mut_slice()
                .iter_mut()
                .rev()
                .filter(|one| one.change.part() == part || one.change.part() == Part::Both);
            if let (Some(last), Some(earlier)) = (same.next(), same.next())
                && last.change == said.change
                && earlier.change == said.change
            {
                last.action = said.action;
                return Ok(());
            }
        }
        self.changes
            .push(Field::Lines, said)
            .map_err(|_| Fail::Cap(Field::Lines))
    }
}

/// Where a reference leads: an entry and, when it is on the field, its place in the list of occupants.
#[derive(Clone, Copy, Debug)]
struct Found {
    named: Option<usize>,
    occupant: Option<usize>,
}

/// An id, or nothing when it is empty.
fn some_id(text: &str) -> Res<Option<Id>> {
    let id = to_id(text)?;
    Ok((!id.is_empty()).then_some(id))
}

/// One line's kind, positional fields and tags.
#[derive(Clone, Copy)]
struct Line<'l> {
    raw: &'l str,
    kind: &'l str,
    source: Option<&'l str>,
    of: Option<&'l str>,
}

impl<'l> Line<'l> {
    fn new(raw: &'l str) -> Self {
        let mut line = Line {
            raw,
            kind: raw.split('|').nth(1).unwrap_or(""),
            source: None,
            of: None,
        };
        line.source = line.tag("[from] ");
        line.of = line.tag("[of] ");
        line
    }

    fn parts(&self) -> impl Iterator<Item = &'l str> + use<'l> {
        self.raw.split('|').skip(2)
    }

    fn tag(&self, prefix: &str) -> Option<&'l str> {
        self.parts().find_map(|part| part.strip_prefix(prefix))
    }

    /// A positional field, or an empty text when the line has none there.
    fn arg(&self, index: usize) -> &'l str {
        self.parts()
            .filter(|part| !part.starts_with('['))
            .nth(index)
            .unwrap_or("")
    }

    fn who(&self) -> &'l str {
        self.arg(0)
    }

    /// The `[of]` reference, or an empty text, which names nobody.
    fn other(&self) -> &'l str {
        self.of.unwrap_or("")
    }

    fn species(&self) -> Res<Id> {
        to_id(self.arg(1).split(',').next().unwrap_or(""))
    }

    /// The id of the `[from]` text, empty without one.
    fn cause(&self) -> Res<Id> {
        to_id(self.source.unwrap_or(""))
    }
}

impl Entry {
    fn apply(&mut self, said: &Said, mega: &[(&str, &str)]) -> Res {
        match said.change {
            Change::Enter | Change::Leave => {
                self.borrowed = false;
                self.ability = if self.evolved {
                    self.form
                } else {
                    self.own_ability
                };
            }
            Change::Faint => self.fainted = true,
            Change::Revive => self.fainted = false,
            Change::Species(species) => self.species = Some(species),
            Change::Shows(ability) => {
                // Where it is not known which one it gave up, it may be any that is shown in that action.
                let given_up = self.gave.is_some_and(|(action, gave)| {
                    action == said.action && gave.is_none_or(|one| one == ability)
                });
                if !(self.borrowed && given_up) {
                    self.shows(Some(ability));
                }
            }
            Change::Borrows { ability, replaced } => {
                if !self.borrowed && replaced.is_some() {
                    self.shows(replaced);
                }
                self.gave = Some((said.action, replaced.or(self.ability)));
                self.borrowed = true;
                self.shows(ability);
            }
            Change::Mega(stone) => {
                (self.evolved, self.borrowed) = (true, false);
                self.form = self.form_ability(mega)?;
                self.ability = self.form;
                (self.item, self.known, self.lost) = (Some(stone), true, false);
                self.own_item = Some(stone);
            }
            Change::Holds { item, effect } => self.holds(item, effect, said.action)?,
            Change::Ends(item) => self.ends(item, said.action)?,
            Change::Loses(item) => {
                self.held_first(item);
                (self.item, self.known, self.lost) = (None, true, true);
            }
            Change::Swaps => {
                self.given = self.received;
                (self.item, self.known, self.lost) = (None, false, false);
                (self.received, self.swapping, self.ended) = (true, true, None);
            }
            Change::Chews => self.chewing = true,
            Change::Gets { item, by } => self.gets(item, by, said.action),
            Change::Had(item) => self.built_with(item),
            Change::Traded(item) => {
                if !self.given {
                    self.built_with(item);
                }
            }
            Change::Ate(item) => self.ate = Some(item),
        }
        Ok(())
    }

    fn form_ability(&self, mega: &[(&str, &str)]) -> Res<Option<Id>> {
        let species = self.species.unwrap_or_default();
        mega.binary_search_by(|(form, _)| (*form).cmp(species.as_str()))
            .ok()
            .and_then(|at| mega.get(at))
            .map(|(_, ability)| put(ability, Field::Id))
            .transpose()
    }

    /// The ability in force; its own or its form's unless it is borrowed.
    fn shows(&mut self, ability: Option<Id>) {
        self.ability = ability;
        if self.borrowed {
            return;
        }
        if self.evolved {
            self.form = ability;
        } else {
            self.own_ability = ability;
        }
    }

    fn built_with(&mut self, item: Id) {
        if self.own_item.is_none() {
            self.own_item = Some(item);
        }
    }

    /// An item it is seen to have had before any other: what its set was built with.
    fn held_first(&mut self, item: Id) {
        if !self.known && !self.received && !item.is_empty() {
            self.built_with(item);
        }
    }

    /// Take the item's act in this action out of the list, which afterwards is of this action.
    fn take_act(&mut self, item: Id, action: u32) -> Option<Act> {
        if self.early.0 != action {
            self.early = (action, FixedVec::new());
        }
        let acts = &mut self.early.1;
        let at = acts.as_slice().iter().position(|one| one.item == item)?;
        acts.remove_at(at)
    }

    /// Note that an item acted, with what is known before it.
    fn acts(&mut self, item: Id, ended: bool) -> Res {
        let act = Act {
            item,
            ended,
            nothing: self.known && self.item.is_none(),
            own_item: self.own_item,
        };
        let acts = &mut self.early.1;
        acts.push(Field::Lines, act)
            .map_err(|_| Fail::Cap(Field::Lines))
    }

    fn holds(&mut self, item: Id, effect: bool, action: u32) -> Res {
        let other = self.known && self.item != Some(item);
        if effect && (self.ate == Some(item) || (other && self.ended == Some(item))) {
            return Ok(());
        }
        self.take_act(item, action);
        self.acts(item, false)?;
        if other {
            // It holds something no line gave it: where it came from is not known.
            self.received = true;
        }
        (self.item, self.known, self.lost) = (Some(item), true, false);
        if !self.received {
            self.built_with(item);
        }
        Ok(())
    }

    fn ends(&mut self, item: Id, action: u32) -> Res {
        if self.chewing {
            (self.chewing, self.ate) = (false, Some(item));
            return Ok(());
        }
        let named = !item.is_empty();
        if named && self.item.is_some_and(|held| held != item) {
            self.ate = Some(item);
            return Ok(());
        }
        self.take_act(item, action);
        if self.item.is_none() {
            self.acts(item, true)?;
        }
        self.held_first(item);
        (self.item, self.known, self.lost) = (None, true, true);
        if named {
            self.ended = Some(item);
        }
        Ok(())
    }

    /// An item handed over by another Pokemon, which may have acted before the line says so.
    fn gets(&mut self, item: Id, by: By, action: u32) {
        let early = self.take_act(item, action);
        self.received = true;
        if by == By::Swap && self.swapping {
            self.swapping = false;
            if self.known {
                return;
            }
        }
        if let Some(early) = early {
            if by == By::Symbiosis && early.ended && early.nothing {
                return;
            }
            if by == By::Theft {
                self.own_item = early.own_item;
                if early.ended {
                    // Only empty hands steal. It held nothing before, or holds another item since: the stolen one is
                    // used up. Else its own may have been used up in the same move, and it holds the stolen one.
                    if !early.nothing && self.item.is_none() {
                        (self.known, self.lost) = (false, false);
                    }
                    return;
                }
            }
        }
        (self.item, self.known, self.lost) = (Some(item), true, false);
        if by != By::Symbiosis {
            // Symbiosis answers a used item, whose effect may be shown after it.
            self.ended = None;
        }
    }
}

/// Follow the opposing side of a player through that player's own channel.
#[derive(Clone, Copy, Debug)]
pub struct HeldFacts<'a> {
    /// The opposing side (`p1` or `p2`).
    side: &'static str,
    /// The ability id of each Mega form by species id, sorted by species id.
    mega: &'a [(&'a str, &'a str)],
    named: FixedVec<Named, ROSTER>,
    /// In the order they came to their positions.
    field: FixedVec<Occupant, LETTERS>,
    /// The two Pokemon of the last item swap: who, and whether each had got an item before it.
    swap: [(Text, bool); 2],
    action: u32,
    /// A Fling whose item has not ended yet.
    flying: bool,
    changed: bool,
    /// [`HeldFacts::correct_illusion`].
    corrected: bool,
}

impl<'a> HeldFacts<'a> {
    /// A tracker for `player` (`p1` or `p2`). `mega_abilities` is sorted by species id; a form that is not in it has an
    /// unknown ability, and more forms than the Mega ones may be there: only a Mega Evolution reads it.
    ///
    /// # Errors
    /// A refusal for any other player.
    pub fn new(player: &str, mega_abilities: &'a [(&'a str, &'a str)]) -> Res<Self> {
        let side = match player {
            "p1" => "p2",
            "p2" => "p1",
            _ => {
                return refuse(Class::Malformed, format_args!("held-facts: no such player"));
            }
        };
        Ok(HeldFacts {
            side,
            mega: mega_abilities,
            named: FixedVec::new(),
            field: FixedVec::new(),
            swap: [(Text::new(), false); 2],
            action: 0,
            flying: false,
            changed: false,
            corrected: false,
        })
    }

    /// Follow [`CORRECTED_FORMAT`] from here on, before the first line: the reveal of a disguise gives the Pokemon it was
    /// shown as what the lines said of that Pokemon while both were out.
    pub const fn correct_illusion(&mut self) {
        self.corrected = true;
    }

    /// Whether the tracker follows [`CORRECTED_FORMAT`].
    #[must_use]
    pub const fn corrected(&self) -> bool {
        self.corrected
    }

    // -- who a reference names ---------------------------------------------------------------------------------------

    /// The position and the name of an opposing Pokemon; `None` for anything else.
    fn refer<'t>(&self, text: &'t str) -> Option<(Option<usize>, &'t str)> {
        let rest = text.strip_prefix(self.side)?;
        if let Some(name) = rest.strip_prefix(": ") {
            return Some((None, name));
        }
        ["a: ", "b: ", "c: "]
            .into_iter()
            .enumerate()
            .find_map(|(at, letter)| Some((Some(at), rest.strip_prefix(letter)?)))
    }

    fn by_name(&mut self, name: &str) -> Res<usize> {
        let known = self
            .named
            .as_slice()
            .iter()
            .position(|one| one.name.as_str() == name);
        if let Some(at) = known {
            return Ok(at);
        }
        let one = Named {
            name: name_of(name)?,
            entry: Entry::default(),
        };
        self.named
            .push(Field::Roster, one)
            .map_err(|_| Fail::Cap(Field::Roster))?;
        Ok(self.named.len() - 1)
    }

    fn at_letter(&self, letter: usize) -> Option<usize> {
        self.field
            .as_slice()
            .iter()
            .position(|one| one.letter == letter)
    }

    fn occupant_of(&self, named: usize) -> Option<usize> {
        self.field
            .as_slice()
            .iter()
            .position(|one| one.named == Some(named))
    }

    /// The Pokemon in that position when it has that name, else the one of that name.
    fn find(&mut self, text: &str) -> Res<Option<Found>> {
        let Some((letter, name)) = self.refer(text) else {
            return Ok(None);
        };
        let there = letter.and_then(|one| self.at_letter(one));
        if let Some(one) = there.and_then(|at| self.field.get(at))
            && one.name.as_str() == name
        {
            return Ok(Some(Found {
                named: one.named,
                occupant: there,
            }));
        }
        let at = self.by_name(name)?;
        Ok(Some(Found {
            named: Some(at),
            occupant: self.occupant_of(at),
        }))
    }

    /// A copy of the entry a reference names.
    fn entry(&mut self, text: &str) -> Res<Option<Entry>> {
        let Some(found) = self.find(text)? else {
            return Ok(None);
        };
        Ok(match found.named {
            Some(at) => self.named.get(at).map(|one| one.entry),
            None => found
                .occupant
                .and_then(|at| self.field.get(at))
                .map(|one| one.own),
        })
    }

    fn apply(&mut self, found: Found, said: &Said) -> Res {
        self.changed = true;
        let entry = match found.named {
            Some(at) => self.named.get_mut(at).map(|one| &mut one.entry),
            None => found
                .occupant
                .and_then(|at| self.field.get_mut(at))
                .map(|one| &mut one.own),
        };
        entry.map_or(Ok(()), |one| one.apply(said, self.mega))
    }

    fn say(&mut self, text: &str, change: Change) -> Res {
        let Some(found) = self.find(text)? else {
            return Ok(());
        };
        let said = Said {
            change,
            action: self.action,
        };
        self.apply(found, &said)?;
        found
            .occupant
            .and_then(|at| self.field.get_mut(at))
            .map_or(Ok(()), |one| one.keep(said))
    }

    // -- the field ---------------------------------------------------------------------------------------------------

    fn put_on(&mut self, one: Occupant) -> Res {
        self.field
            .push(Field::Actives, one)
            .map_err(|_| Fail::Cap(Field::Actives))
    }

    /// The place of the other Pokemon that is shown under the name of `one`, if either of the two is a phantom.
    fn beside(&self, one: &Occupant) -> Option<usize> {
        self.field.as_slice().iter().position(|other| {
            other.letter != one.letter
                && other.name == one.name
                && other.named.is_none() != one.named.is_none()
        })
    }

    /// The phantom that leaves was the real one if the Pokemon shown first turns out to be the disguise: that is when
    /// `before` is read.
    fn phantom_leaves(&mut self, one: &Occupant, leave: &Said) -> Res {
        let mega = self.mega;
        let first = self.beside(one).and_then(|at| self.field.get_mut(at));
        let Some(first) = first else {
            return Ok(());
        };
        for said in one.changes.as_slice() {
            first.before.apply(said, mega)?;
        }
        first.before.apply(leave, mega)
    }

    /// The Pokemon shown first, the named one `at`, was the disguise: the phantom beside it is the real one.
    fn phantom_is_real(&mut self, shown: &Occupant, at: usize) -> Res {
        let Some(place) = self.beside(shown) else {
            return Ok(());
        };
        let Some(twin) = self.field.get_mut(place) else {
            return Ok(());
        };
        twin.named = Some(at);
        twin.before = shown.before;
        let changes = twin.changes;
        let real = Found {
            named: Some(at),
            occupant: Some(place),
        };
        for said in changes.as_slice() {
            self.apply(real, said)?;
        }
        Ok(())
    }

    /// A revival names a Pokemon off the field, so never the disguise: the real one may be the phantom, or have left while
    /// the disguise was out.
    fn revive_real(&mut self, text: &str) -> Res {
        let Some((None, name)) = self.refer(text) else {
            return Ok(());
        };
        let said = Said {
            change: Change::Revive,
            action: self.action,
        };
        let mega = self.mega;
        for one in self.field.as_mut_slice() {
            if one.name.as_str() != name {
                continue;
            }
            one.before.fainted = false;
            if one.named.is_none() {
                one.own.apply(&said, mega)?;
                one.keep(said)?;
            }
        }
        Ok(())
    }

    fn enter(&mut self, text: &str, species: Id) -> Res {
        let Some((Some(letter), name)) = self.refer(text) else {
            return Ok(());
        };
        if let Some(at) = self.at_letter(letter) {
            let previous = Found {
                named: self.field.get(at).and_then(|one| one.named),
                occupant: Some(at),
            };
            let leave = Said {
                change: Change::Leave,
                action: self.action,
            };
            self.apply(previous, &leave)?;
            let left = self.field.remove_at(at);
            if let Some(one) = left.filter(|one| self.corrected && one.named.is_none()) {
                self.phantom_leaves(&one, &leave)?;
            }
        }
        let at = self.by_name(name)?;
        let phantom = self.occupant_of(at).is_some();
        let mut before = Entry::default();
        if let Some(one) = self.named.get_mut(at).filter(|_| !phantom) {
            if one.entry.fainted {
                one.entry = Entry::default();
            }
            before = one.entry;
        }
        self.put_on(Occupant {
            letter,
            name: name_of(name)?,
            named: (!phantom).then_some(at),
            before,
            ..Occupant::default()
        })?;
        self.say(text, Change::Enter)?;
        self.say(text, Change::Species(species))
    }

    fn unmask(&mut self, text: &str, species: Id) -> Res {
        let Some((Some(letter), name)) = self.refer(text) else {
            return Ok(());
        };
        let Some(place) = self.at_letter(letter) else {
            return Ok(());
        };
        let shown = self.field.get(place).copied().unwrap_or_default();
        if shown.name.as_str() != name {
            if let Some(first) = shown.named {
                if let Some(one) = self.named.get_mut(first) {
                    one.entry = shown.before;
                }
                if self.corrected {
                    self.phantom_is_real(&shown, first)?;
                }
            }
            let at = self.by_name(name)?;
            let real = Found {
                named: Some(at),
                occupant: Some(place),
            };
            let before = self.named.get(at).map(|one| one.entry).unwrap_or_default();
            for said in shown.changes.as_slice() {
                self.apply(real, said)?;
            }
            if let Some(one) = self.field.get_mut(place) {
                one.name = name_of(name)?;
                one.named = Some(at);
                one.before = before;
            }
        }
        self.say(text, Change::Species(species))?;
        self.say(text, Change::Shows(to_id(ILLUSION)?))
    }

    fn swap_positions(&mut self, text: &str, target: &str) -> Res {
        let Some((Some(one), _)) = self.refer(text) else {
            return Ok(());
        };
        let other = match target {
            "0" => 0,
            "1" => 1,
            "2" => 2,
            _ => return Ok(()),
        };
        self.changed = true;
        let here = self.at_letter(one).and_then(|at| self.field.remove_at(at));
        let there = self
            .at_letter(other)
            .and_then(|at| self.field.remove_at(at));
        if let Some(moved) = there {
            self.put_on(Occupant {
                letter: one,
                ..moved
            })?;
        }
        if let Some(moved) = here {
            self.put_on(Occupant {
                letter: other,
                ..moved
            })?;
        }
        Ok(())
    }

    // -- what a line says --------------------------------------------------------------------------------------------

    /// What a line says of who holds an item because of its effect.
    fn item_effect(&mut self, line: &Line<'_>) -> Res {
        let what = line.arg(1);
        if line.kind == "-activate" {
            let cause = to_id(what)?;
            if cause.as_str() == "abilitycudchew" {
                self.say(line.who(), Change::Chews)?;
            }
            if cause.as_str() == "movepoltergeist" && !line.arg(2).is_empty() {
                let (item, effect) = (to_id(line.arg(2))?, false);
                self.say(line.who(), Change::Holds { item, effect })?;
            }
        }
        if self.flying {
            // The effect may be the thrown item's.
            return Ok(());
        }
        let effect = true;
        if matches!(line.kind, "-activate" | "-block")
            && let Some(item) = what.strip_prefix(ITEM)
        {
            let item = to_id(item)?;
            self.say(line.who(), Change::Holds { item, effect })?;
        }
        // The `[of]` Pokemon of a healing is the one that was hit, not the holder.
        let healed = line.kind == "-heal" && line.of.is_some();
        if let Some(item) = line.source.and_then(|source| source.strip_prefix(ITEM))
            && !healed
        {
            let item = to_id(item)?;
            let holder = line.of.unwrap_or(line.who());
            self.say(holder, Change::Holds { item, effect })?;
        }
        Ok(())
    }

    fn item(&mut self, line: &Line<'_>) -> Res {
        let (item, cause) = (to_id(line.arg(1))?, line.cause()?);
        if line.source.is_none() || cause.as_str() == "abilityfrisk" {
            let effect = false;
            return self.say(line.who(), Change::Holds { item, effect });
        }
        if SWAPS.contains(&cause.as_str()) {
            let [first, second] = self.swap;
            let (other, received) = if first.0.as_str() == line.who() {
                second
            } else {
                first
            };
            if !received && other.as_str() != line.who() {
                let gave = if self.corrected {
                    Change::Traded
                } else {
                    Change::Had
                };
                self.say(other.as_str(), gave(item))?;
            }
            let by = By::Swap;
            return self.say(line.who(), Change::Gets { item, by });
        }
        self.say(line.other(), Change::Loses(item))?;
        let by = if line.of.is_none() {
            By::Return
        } else {
            By::Theft
        };
        self.say(line.who(), Change::Gets { item, by })
    }

    /// What a line says of abilities.
    fn ability(&mut self, line: &Line<'_>) -> Res {
        let what = line.arg(1);
        if line.kind == "-ability" {
            let shown = to_id(what)?;
            if line.source.is_none() && line.of.is_none() {
                return self.say(line.who(), Change::Shows(shown));
            }
            if COPIES.contains(&line.cause()?.as_str()) {
                self.say(line.other(), Change::Shows(shown))?;
            }
            let (ability, replaced) = (Some(shown), some_id(line.arg(2))?);
            return self.say(line.who(), Change::Borrows { ability, replaced });
        }
        if line.kind == "-activate"
            && line.of.is_some()
            && to_id(what)?.as_str().ends_with("skillswap")
        {
            return self.skill_swap(line);
        }
        if let Some(shown) = what.strip_prefix(ABILITY) {
            if line.kind == "-end" {
                return Ok(());
            }
            let shown = to_id(shown)?;
            let blocked = line.kind == "-block" && line.of.is_some();
            let holder = if blocked { line.other() } else { line.who() };
            self.say(holder, Change::Shows(shown))?;
            if !matches!(line.kind, "-item" | "-transform")
                && let Some(replaced) = line.tag("[ability] ")
            {
                let (ability, replaced) = (Some(shown), Some(to_id(replaced)?));
                self.say(line.arg(2), Change::Borrows { ability, replaced })?;
            }
            return Ok(());
        }
        match line.source.and_then(|source| source.strip_prefix(ABILITY)) {
            Some(shown) => self.ability_effect(line, to_id(shown)?),
            None => Ok(()),
        }
    }

    fn skill_swap(&mut self, line: &Line<'_>) -> Res {
        let first = self.entry(line.who())?.and_then(|one| one.ability);
        let second = self.entry(line.other())?.and_then(|one| one.ability);
        // Between two opposing Pokemon the line names neither ability: each has what the other had, as far as that is
        // known.
        let got = some_id(line.arg(2))?.or(second);
        let gave = some_id(line.arg(3))?.or(first);
        let (one, two) = (
            Change::Borrows {
                ability: got,
                replaced: gave,
            },
            Change::Borrows {
                ability: gave,
                replaced: got,
            },
        );
        self.say(line.who(), one)?;
        self.say(line.other(), two)
    }

    fn ability_effect(&mut self, line: &Line<'_>, shown: Id) -> Res {
        // An item line names the taker first, but Frisk's names the one it looked at. A healing's `[of]` may be either
        // of the two.
        let holder = match line.kind {
            "-item" if shown.as_str() == "frisk" => line.other(),
            "-item" => line.who(),
            "-enditem" => return Ok(()),
            "-heal" if line.of.is_some() => return Ok(()),
            _ => line.of.unwrap_or(line.who()),
        };
        self.say(holder, Change::Shows(shown))
    }

    /// Read one line of the player's own channel.
    ///
    /// # Errors
    /// A refusal for a `|split|` marker, which holds the other player's half, and for a line that does not fit the
    /// fixed capacities.
    pub fn feed(&mut self, raw: &str) -> Res {
        let line = Line::new(raw);
        if line.kind == "split" {
            return refuse(
                Class::OpponentSecret,
                format_args!("held-facts: a |split| marker holds the other player's half"),
            );
        }
        // The blank line before the end of the turn: a Fling that failed has thrown nothing.
        if line.kind.is_empty() {
            self.flying = false;
        }
        let begins = ACTIONS.contains(&line.kind);
        if !(begins || line.kind.starts_with('-') || KINDS.contains(&line.kind)) {
            return Ok(());
        }
        if begins {
            self.action = self.action.saturating_add(1);
            self.flying = line.kind == "move" && to_id(line.arg(1))?.as_str() == "fling";
        }
        match line.kind {
            "switch" | "drag" => self.enter(line.who(), line.species()?),
            "replace" => self.unmask(line.who(), line.species()?),
            "detailschange" => self.say(line.who(), Change::Species(line.species()?)),
            "swap" => self.swap_positions(line.who(), line.arg(1)),
            "faint" => self.say(line.who(), Change::Faint),
            "-mega" => self.say(line.who(), Change::Mega(to_id(line.arg(2))?)),
            "-item" => {
                self.ability(&line)?;
                self.item(&line)
            }
            "-enditem" => self.end_item(&line),
            "-transform" => {
                self.ability(&line)?;
                let ability = self.entry(line.arg(1))?.and_then(|one| one.ability);
                let replaced = None;
                self.say(line.who(), Change::Borrows { ability, replaced })
            }
            _ => self.effect(&line),
        }
    }

    fn end_item(&mut self, line: &Line<'_>) -> Res {
        // The effect of a berry whose end an earlier line has told; the partner may have handed over another one since.
        if line.parts().any(|part| part == "[weaken]") {
            return Ok(());
        }
        if line.cause()?.as_str() == "movefling" {
            self.flying = false;
        }
        let item = to_id(line.arg(1))?;
        let taken = line.parts().any(|part| part == "[silent]");
        let end = if taken { Change::Loses } else { Change::Ends };
        self.say(line.who(), end(item))?;
        if line.source == Some("stealeat") {
            self.say(line.other(), Change::Ate(item))?;
        }
        Ok(())
    }

    fn effect(&mut self, line: &Line<'_>) -> Res {
        if line.kind == "-heal" && self.entry(line.who())?.is_some_and(|one| one.fainted) {
            self.say(line.who(), Change::Revive)?;
        }
        if self.corrected && line.kind == "-heal" {
            self.revive_real(line.who())?;
        }
        if line.kind == "-activate" {
            let cause = to_id(line.arg(1))?;
            if let Some(of) = line.of
                && SWAPS.contains(&cause.as_str())
            {
                let mut pair = [(Text::new(), true); 2];
                for (slot, who) in pair.iter_mut().zip([line.who(), of]) {
                    let received = self.entry(who)?.is_none_or(|one| one.received);
                    *slot = (put(who, Field::Text)?, received);
                }
                self.swap = pair;
                self.say(line.who(), Change::Swaps)?;
                self.say(of, Change::Swaps)?;
            }
            if cause.as_str() == "abilitysymbiosis" && !line.arg(2).is_empty() {
                let (item, by) = (to_id(line.arg(2))?, By::Symbiosis);
                self.say(line.who(), Change::Loses(item))?;
                self.say(line.other(), Change::Gets { item, by })?;
            }
        }
        self.item_effect(line)?;
        self.ability(line)
    }

    // -- what is known -----------------------------------------------------------------------------------------------

    /// Whether a line may have changed a fact since the last call: a reader that keeps copies asks after each line.
    pub fn take_changed(&mut self) -> bool {
        core::mem::take(&mut self.changed)
    }

    /// The Pokemon shown in the position `letter` (`a` is 0), a phantom too.
    #[must_use]
    pub fn at(&self, letter: usize) -> Option<HeldFact<'_>> {
        let one = self.field.get(self.at_letter(letter)?)?;
        let entry = match one.named {
            Some(at) => &self.named.get(at)?.entry,
            None => &one.own,
        };
        Some(fact(&one.name, entry, Some(letter), one.named.is_none()))
    }

    /// The Pokemon of that name, wherever it is (never a phantom).
    #[must_use]
    pub fn named(&self, name: &str) -> Option<HeldFact<'_>> {
        let mut all = self.named.as_slice().iter();
        self.nth(all.position(|one| one.name.as_str() == name)?)
    }

    fn nth(&self, at: usize) -> Option<HeldFact<'_>> {
        let one = self.named.get(at)?;
        // Of two positions (only lines no battle prints put one entry on both), the first by letter.
        let on_field = self.field.as_slice().iter();
        let position = on_field
            .filter(|occupant| occupant.named == Some(at))
            .map(|occupant| occupant.letter)
            .min();
        Some(fact(&one.name, &one.entry, position, false))
    }

    /// The opposing Pokemon named so far, in the order they were first named, then the phantoms by position.
    pub fn snapshot(&self) -> impl Iterator<Item = HeldFact<'_>> {
        let phantoms = (0..LETTERS)
            .filter_map(|letter| self.at(letter))
            .filter(|one| one.phantom);
        (0..self.named.len())
            .filter_map(|at| self.nth(at))
            .chain(phantoms)
    }
}

fn fact<'f>(
    name: &'f Name,
    entry: &'f Entry,
    position: Option<usize>,
    phantom: bool,
) -> HeldFact<'f> {
    HeldFact {
        name: name.as_str(),
        position,
        phantom,
        item: entry.item.as_ref().map(Id::as_str),
        item_known: entry.known,
        item_lost: entry.lost,
        ability: entry.ability.as_ref().map(Id::as_str),
        ability_borrowed: entry.borrowed,
        own_item: entry.own_item.as_ref().map(Id::as_str),
        own_ability: entry.own_ability.as_ref().map(Id::as_str),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fed(lines: &[&str]) -> HeldFacts<'static> {
        let mut tracker = HeldFacts::new("p1", &[]).unwrap();
        for line in lines {
            tracker.feed(line).unwrap();
        }
        tracker
    }

    #[test]
    fn only_a_player_of_the_battle_and_only_the_own_half() {
        assert!(matches!(
            HeldFacts::new("p3", &[]),
            Err(Fail::Refuse(Class::Malformed, _))
        ));
        let mut tracker = HeldFacts::new("p2", &[]).unwrap();
        assert!(matches!(
            tracker.feed("|split|p1"),
            Err(Fail::Refuse(Class::OpponentSecret, _))
        ));
    }

    #[test]
    fn a_line_that_says_nothing_of_the_foe_changes_nothing() {
        let mut tracker = fed(&["|switch|p2a: A|Snorlax, L50|100/100"]);
        assert!(tracker.take_changed());
        assert!(!tracker.take_changed());
        for line in [
            "",
            "plain",
            "|turn|2",
            "|-damage|p1a: B|50/100|[from] item: Life Orb",
            "|chat|p2|p2a: A",
            "|swap|p2a: A|9|",
            "|replace|p2c: A|Snorlax, L50",
        ] {
            tracker.feed(line).unwrap();
        }
        assert!(!tracker.take_changed());
        assert_eq!(tracker.at(0), tracker.named("A"));
        assert_eq!((tracker.at(1), tracker.named("B")), (None, None));
    }

    #[test]
    fn a_line_said_every_turn_takes_no_more_room() {
        let mut tracker = fed(&["|switch|p2a: A|Snorlax, L50|100/100"]);
        for _ in 0..CHANGES * 2 {
            for line in [
                "|-heal|p2a: A|90/100|[from] item: Leftovers",
                "|-damage|p1a: B|50/100|[from] ability: Rough Skin|[of] p2a: A",
                "|upkeep",
            ] {
                tracker.feed(line).unwrap();
            }
        }
        // The one shown was another Pokemon: all of it goes there.
        tracker.feed("|replace|p2a: Z|Zoroark, L50").unwrap();
        let real = tracker.named("Z").unwrap();
        assert_eq!(
            (real.item, real.own_item),
            (Some("leftovers"), Some("leftovers"))
        );
        let shown = tracker.named("A").unwrap();
        assert_eq!(
            (shown.item, shown.item_known, shown.ability),
            (None, false, None)
        );
    }

    #[test]
    fn more_changes_than_fit_are_a_capacity_refusal() {
        let mut tracker = fed(&["|switch|p2a: A|Snorlax, L50|100/100"]);
        let mut refused = None;
        for at in 0..=CHANGES {
            let line = ["|-ability|p2a: A|Frisk", "|-ability|p2a: A|Stall"][at % 2];
            if let Err(fail) = tracker.feed(line) {
                refused = Some(fail);
            }
        }
        assert!(matches!(refused, Some(Fail::Cap(Field::Lines))));
    }

    #[test]
    fn more_acting_items_than_fit_are_a_capacity_refusal() {
        let act = |tracker: &mut HeldFacts<'_>, at: usize| {
            let item = ["a", "b", "c", "d", "e", "f", "g"][at];
            let mut line = Text::new();
            core::fmt::Write::write_fmt(&mut line, format_args!("|-item|p2a: A|{item}")).unwrap();
            tracker.feed(line.as_str())
        };
        let mut tracker = fed(&["|switch|p2a: A|Snorlax, L50|100/100"]);
        for at in 0..ACTS {
            act(&mut tracker, at).unwrap();
        }
        // One that acted already takes no more room, and the next action begins a new list.
        act(&mut tracker, 0).unwrap();
        let mut next = tracker;
        assert!(matches!(
            act(&mut tracker, ACTS),
            Err(Fail::Cap(Field::Lines))
        ));
        next.feed("|upkeep").unwrap();
        act(&mut next, ACTS).unwrap();
    }

    #[test]
    fn more_names_than_fit_are_a_capacity_refusal() {
        let mut tracker = fed(&[]);
        for letter in 'a'..='p' {
            let mut line = Text::new();
            core::fmt::Write::write_fmt(&mut line, format_args!("|faint|p2: {letter}")).unwrap();
            tracker.feed(line.as_str()).unwrap();
        }
        assert!(matches!(
            tracker.feed("|faint|p2: q"),
            Err(Fail::Cap(Field::Roster))
        ));
    }
}
