//! What each opposing Pokemon holds and which ability is in force on it, from one player's own channel: the native twin of
//! `packages/public-state/src/held-facts.ts` (`held-facts/1`), whose header states the rules. Both, and every other twin, give
//! exactly the facts of `fixtures/held-facts/cases.json`.
//!
//! The names and the order of the steps follow the reference. No move, item or ability of a game list is held here: the ids below
//! are words of the protocol's own lines.

use std::collections::BTreeMap;
use std::fmt;

use crate::routing::to_id;

/// The format of the derivation, as the reference states it.
pub const FORMAT: &str = "held-facts/1";

/// Why a tracker was not made or a line not read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeldFactsError {
    /// Neither `p1` nor `p2`.
    Player,
    /// A `|split|` marker holds the other player's half.
    Split,
}

impl fmt::Display for HeldFactsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Player => "held-facts: no such player",
            Self::Split => "held-facts: a |split| marker holds the other player's half",
        })
    }
}

impl std::error::Error for HeldFactsError {}

/// The facts of one opposing Pokemon. `None` is unknown, but for an item that is known to be none (`item_known`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct HeldFacts {
    pub name: String,
    /// The letter of its position, or `None` on the bench.
    pub position: Option<char>,
    /// A second Pokemon under a name that is on the field already (an Illusion).
    pub phantom: bool,
    pub item: Option<String>,
    pub item_known: bool,
    pub item_lost: bool,
    pub ability: Option<String>,
    pub ability_borrowed: bool,
    pub own_item: Option<String>,
    pub own_ability: Option<String>,
    pub own_moves: Vec<String>,
}

/// An item that acted in an action, which a line may still say was handed over before.
#[derive(Clone)]
struct Act {
    item: String,
    ended: bool,
    /// It was known to hold nothing.
    nothing: bool,
    own_item: Option<String>,
}

#[derive(Clone, Default)]
#[allow(clippy::struct_excessive_bools)]
struct Entry {
    item: Option<String>,
    known: bool,
    lost: bool,
    received: bool,
    swapping: bool,
    /// The action of `acts`, and the items that acted in it.
    acted: u32,
    acts: Vec<Act>,
    chewing: bool,
    ended: Option<String>,
    ate: Option<String>,
    ability: Option<String>,
    borrowed: bool,
    /// The action it gave an ability up in, and that ability: its effect may still be shown after the line that replaced it.
    gave: Option<(u32, Option<String>)>,
    evolved: bool,
    form: Option<String>,
    species: Option<String>,
    own_item: Option<String>,
    own_ability: Option<String>,
    copying: bool,
    /// The moves other effects called since it entered or last chose one: one may go on in the turns after, on a line that names
    /// no caller.
    called: Vec<String>,
    own_moves: Vec<String>,
    fainted: bool,
}

/// How an item came.
#[derive(Clone, Copy, PartialEq, Eq)]
enum By {
    Swap,
    Theft,
    Symbiosis,
    Return,
}

#[derive(Clone)]
enum Change {
    /// It enters or leaves the field.
    Moves,
    Faint,
    Revive,
    Species(String),
    Mega(String),
    Holds {
        item: String,
        effect: bool,
    },
    /// Used up or destroyed.
    Ends(String),
    /// Another Pokemon has it now.
    Loses(String),
    Swaps,
    Chews,
    Copies,
    /// `still`: the line shows no animation, as when a choice item forbids a move that goes on.
    Uses {
        id: String,
        still: bool,
    },
    Called(String),
    Gets {
        item: String,
        by: By,
    },
    Had(String),
    Ate(String),
    Shows(String),
    Borrows {
        ability: Option<String>,
        replaced: Option<String>,
    },
}

/// A Pokemon on the field: the entry its lines go to, what was known of the name before this appearance, and what was said since.
struct Occupant {
    name: String,
    entry: usize,
    phantom: bool,
    before: Entry,
    changes: Vec<(u32, Change)>,
}

const ITEM: &str = "item: ";
const ABILITY: &str = "ability: ";
const SWAPS: [&str; 2] = ["movetrick", "moveswitcheroo"];
/// The sources of an `-ability` line whose `[of]` Pokemon has the same ability in force.
const COPIES: [&str; 3] = ["abilitytrace", "moveroleplay", "moveentrainment"];
/// The lines that begin something new: an item handed over names one that acted since the last of them.
const ACTIONS: [&str; 6] = ["move", "switch", "drag", "cant", "upkeep", "turn"];

fn some(id: String) -> Option<String> {
    (!id.is_empty()).then_some(id)
}

impl Entry {
    /// The items that acted in this action are kept, without `item`; that one is given back.
    fn take_act(&mut self, item: &str, now: u32) -> Option<Act> {
        if self.acted != now {
            self.acts.clear();
            self.acted = now;
        }
        let at = self.acts.iter().position(|one| one.item == item)?;
        Some(self.acts.remove(at))
    }

    fn act(&mut self, item: &str, ended: bool) {
        self.acts.push(Act {
            item: item.to_owned(),
            ended,
            nothing: self.known && self.item.is_none(),
            own_item: self.own_item.clone(),
        });
    }

    /// An item that was handed over, by another Pokemon, and may have acted before the line that says so.
    fn got(&mut self, item: &str, by: By, now: u32) {
        let early = self.take_act(item, now);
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
                    // Only empty hands steal. It held nothing before, or holds another item since: the stolen one is used up.
                    // Else its own may have been used up in the same move, and it holds the stolen one.
                    if !early.nothing && self.item.is_none() {
                        self.known = false;
                        self.lost = false;
                    }
                    return;
                }
            }
        }
        self.item = Some(item.to_owned());
        self.known = true;
        self.lost = false;
        // Symbiosis answers a used item, whose effect may be shown after it.
        if by != By::Symbiosis {
            self.ended = None;
        }
    }

    fn holds(&mut self, item: &str, effect: bool, now: u32) {
        if effect
            && (self.ate.as_deref() == Some(item)
                || (self.known
                    && self.item.as_deref() != Some(item)
                    && self.ended.as_deref() == Some(item)))
        {
            return;
        }
        self.take_act(item, now);
        self.act(item, false);
        // It holds something no line gave it: where it came from is not known.
        if self.known && self.item.as_deref() != Some(item) {
            self.received = true;
        }
        self.item = Some(item.to_owned());
        self.known = true;
        self.lost = false;
        if !self.received && self.own_item.is_none() {
            self.own_item = Some(item.to_owned());
        }
    }

    fn ends(&mut self, item: &str, now: u32) {
        if self.chewing {
            self.chewing = false;
            self.ate = Some(item.to_owned());
            return;
        }
        if !item.is_empty() && self.item.as_deref().is_some_and(|held| held != item) {
            self.ate = Some(item.to_owned());
            return;
        }
        self.take_act(item, now);
        if self.item.is_none() {
            self.act(item, true);
        }
        self.loses(item);
        if !item.is_empty() {
            self.ended = Some(item.to_owned());
        }
    }

    fn loses(&mut self, item: &str) {
        if !self.known && !self.received && !item.is_empty() && self.own_item.is_none() {
            self.own_item = Some(item.to_owned());
        }
        self.item = None;
        self.known = true;
        self.lost = true;
    }

    fn uses(&mut self, id: &str, still: bool) {
        if still && self.called.iter().any(|one| one == id) {
            return;
        }
        self.called.clear();
        if !self.copying && !self.own_moves.iter().any(|one| one == id) {
            self.own_moves.push(id.to_owned());
        }
    }

    fn shows(&mut self, ability: &str) {
        self.ability = Some(ability.to_owned());
        if self.borrowed {
            return;
        }
        if self.evolved {
            self.form = Some(ability.to_owned());
        } else {
            self.own_ability = Some(ability.to_owned());
        }
    }

    fn apply(&mut self, change: &Change, now: u32, mega_abilities: &BTreeMap<String, String>) {
        match change {
            Change::Moves => {
                self.borrowed = false;
                self.copying = false;
                self.called.clear();
                self.ability = if self.evolved {
                    self.form.clone()
                } else {
                    self.own_ability.clone()
                };
            }
            Change::Faint => self.fainted = true,
            Change::Revive => self.fainted = false,
            Change::Species(species) => self.species = Some(species.clone()),
            Change::Mega(stone) => {
                self.evolved = true;
                self.borrowed = false;
                self.form = self
                    .species
                    .as_ref()
                    .and_then(|species| mega_abilities.get(species).cloned());
                self.ability.clone_from(&self.form);
                self.item = Some(stone.clone());
                self.known = true;
                self.lost = false;
                self.own_item = Some(stone.clone());
            }
            Change::Holds { item, effect } => self.holds(item, *effect, now),
            Change::Ends(item) => self.ends(item, now),
            Change::Loses(item) => self.loses(item),
            Change::Swaps => {
                self.item = None;
                self.known = false;
                self.lost = false;
                self.received = true;
                self.swapping = true;
                self.ended = None;
            }
            Change::Copies => self.copying = true,
            Change::Uses { id, still } => self.uses(id, *still),
            Change::Called(id) => self.called.push(id.clone()),
            Change::Chews => self.chewing = true,
            Change::Gets { item, by } => self.got(item, *by, now),
            Change::Had(item) => {
                self.own_item.get_or_insert_with(|| item.clone());
            }
            Change::Ate(item) => self.ate = Some(item.clone()),
            Change::Shows(ability) => {
                let given_up = self.gave.as_ref().is_some_and(|(action, gave)| {
                    *action == now && gave.as_ref().is_none_or(|gave| gave == ability)
                });
                if !(self.borrowed && given_up) {
                    self.shows(ability);
                }
            }
            Change::Borrows { ability, replaced } => {
                if let (false, Some(replaced)) = (self.borrowed, replaced) {
                    self.shows(replaced);
                }
                self.gave = Some((now, replaced.clone().or_else(|| self.ability.clone())));
                self.borrowed = true;
                self.ability.clone_from(ability);
            }
        }
    }
}

/// The parts of one line: what is not a tag, and the tags that name a source and a second Pokemon.
struct Line<'a> {
    kind: &'a str,
    args: Vec<&'a str>,
    from: Option<&'a str>,
    of: Option<&'a str>,
    old: Option<&'a str>,
    /// The tags without a value.
    silent: bool,
    still: bool,
    weaken: bool,
}

impl<'a> Line<'a> {
    fn read(raw: &'a str) -> Self {
        let mut parts = raw.split('|').skip(1);
        let kind = parts.next().unwrap_or("");
        let parts: Vec<&str> = parts.collect();
        let tag = |name: &str| parts.iter().find_map(|part| part.strip_prefix(name));
        Self {
            kind,
            args: parts
                .iter()
                .copied()
                .filter(|part| !part.starts_with('['))
                .collect(),
            from: tag("[from] "),
            of: tag("[of] "),
            old: tag("[ability] "),
            silent: parts.contains(&"[silent]"),
            still: parts.contains(&"[still]"),
            weaken: parts.contains(&"[weaken]"),
        }
    }

    fn arg(&self, at: usize) -> &'a str {
        self.args.get(at).copied().unwrap_or("")
    }

    fn id(&self, at: usize) -> String {
        to_id(self.arg(at))
    }
}

/// Follows the opposing side of one player through that player's own channel.
pub struct HeldFactsTracker {
    side: &'static str,
    /// The ability of each Mega form, by the form's id: engine data, or empty where the reader works it out itself.
    mega_abilities: BTreeMap<String, String>,
    entries: Vec<Entry>,
    /// The names in the order they were first named.
    named: Vec<(String, usize)>,
    field: BTreeMap<char, Occupant>,
    /// The two Pokemon of the last item swap: who they are and whether each had got an item before it.
    swap: Option<[(String, bool); 2]>,
    action: u32,
    /// A Fling whose item has not ended yet.
    flying: bool,
}

impl HeldFactsTracker {
    /// A tracker for the channel of `player` (`p1` or `p2`).
    ///
    /// # Errors
    /// There is no such player.
    pub fn new(
        player: &str,
        mega_abilities: BTreeMap<String, String>,
    ) -> Result<Self, HeldFactsError> {
        Ok(Self {
            side: match player {
                "p1" => "p2",
                "p2" => "p1",
                _ => return Err(HeldFactsError::Player),
            },
            mega_abilities,
            entries: Vec::new(),
            named: Vec::new(),
            field: BTreeMap::new(),
            swap: None,
            action: 0,
            flying: false,
        })
    }

    /// The opposing Pokemon named so far, in the order they were first named, then the phantoms by position.
    #[must_use]
    pub fn snapshot(&self) -> Vec<HeldFacts> {
        let facts = |name: &str, entry: usize, position: Option<char>, phantom: bool| {
            self.entries.get(entry).map(|found| HeldFacts {
                name: name.to_owned(),
                position,
                phantom,
                item: found.item.clone(),
                item_known: found.known,
                item_lost: found.lost,
                ability: found.ability.clone(),
                ability_borrowed: found.borrowed,
                own_item: found.own_item.clone(),
                own_ability: found.own_ability.clone(),
                own_moves: found.own_moves.clone(),
            })
        };
        let position = |entry: usize| {
            self.field
                .iter()
                .find(|(_, one)| one.entry == entry)
                .map(|(letter, _)| *letter)
        };
        let known = self
            .named
            .iter()
            .filter_map(|(name, entry)| facts(name, *entry, position(*entry), false));
        let phantoms = self
            .field
            .iter()
            .filter(|(_, one)| one.phantom)
            .filter_map(|(letter, one)| facts(&one.name, one.entry, Some(*letter), true));
        known.chain(phantoms).collect()
    }

    /// The position letter and name a reference to an opposing Pokemon gives.
    fn reference<'a>(&self, text: &'a str) -> Option<(Option<char>, &'a str)> {
        let rest = text.strip_prefix(self.side)?;
        if let Some(name) = rest.strip_prefix(": ") {
            return Some((None, name));
        }
        let letter = rest.chars().next().filter(|c| matches!(c, 'a'..='c'))?;
        Some((Some(letter), rest.get(1..)?.strip_prefix(": ")?))
    }

    fn put(&mut self, entry: Entry) -> usize {
        self.entries.push(entry);
        self.entries.len() - 1
    }

    fn name(&mut self, name: &str, entry: usize) {
        match self.named.iter_mut().find(|(known, _)| known == name) {
            Some(found) => found.1 = entry,
            None => self.named.push((name.to_owned(), entry)),
        }
    }

    fn by_name(&mut self, name: &str) -> usize {
        if let Some((_, entry)) = self.named.iter().find(|(known, _)| known == name) {
            return *entry;
        }
        let entry = self.put(Entry::default());
        self.name(name, entry);
        entry
    }

    /// The entry a reference names: the Pokemon in that position, else the one of that name. `None` for the player's own.
    fn find(&mut self, text: Option<&str>) -> Option<usize> {
        let (letter, name) = self.reference(text?)?;
        let there = letter
            .and_then(|letter| self.field.get(&letter))
            .filter(|one| one.name == name)
            .map(|one| one.entry);
        Some(there.unwrap_or_else(|| self.by_name(name)))
    }

    fn apply(&mut self, entry: usize, change: &Change, action: u32) {
        if let Some(found) = self.entries.get_mut(entry) {
            found.apply(change, action, &self.mega_abilities);
        }
    }

    fn say(&mut self, text: Option<&str>, change: Change) {
        let Some(entry) = self.find(text) else {
            return;
        };
        self.apply(entry, &change, self.action);
        if let Some(one) = self.field.values_mut().find(|one| one.entry == entry) {
            one.changes.push((self.action, change));
        }
    }

    fn enter(&mut self, text: &str, species: String) {
        let Some((Some(letter), name)) = self.reference(text) else {
            return;
        };
        if let Some(previous) = self.field.remove(&letter) {
            self.apply(previous.entry, &Change::Moves, self.action);
        }
        let mut entry = self.by_name(name);
        let phantom = self.field.values().any(|one| one.entry == entry);
        let fainted = self.entries.get(entry).is_some_and(|one| one.fainted);
        if phantom || fainted {
            entry = self.put(Entry::default());
            if !phantom {
                self.name(name, entry);
            }
        }
        let before = self.entries.get(entry).cloned().unwrap_or_default();
        self.field.insert(
            letter,
            Occupant {
                name: name.to_owned(),
                entry,
                phantom,
                before,
                changes: Vec::new(),
            },
        );
        self.say(Some(text), Change::Moves);
        self.say(Some(text), Change::Species(species));
    }

    fn unmask(&mut self, text: &str, species: String) {
        let Some((Some(letter), name)) = self.reference(text) else {
            return;
        };
        let Some(shown) = self.field.remove(&letter) else {
            return;
        };
        let now = if shown.name == name {
            shown
        } else {
            if !shown.phantom {
                let before = self.put(shown.before);
                self.name(&shown.name, before);
            }
            let entry = self.by_name(name);
            let before = self.entries.get(entry).cloned().unwrap_or_default();
            for (action, change) in &shown.changes {
                self.apply(entry, change, *action);
            }
            Occupant {
                name: name.to_owned(),
                entry,
                phantom: false,
                before,
                changes: shown.changes,
            }
        };
        self.field.insert(letter, now);
        self.say(Some(text), Change::Species(species));
        self.say(Some(text), Change::Shows("illusion".to_owned()));
    }

    /// What a line says of who holds an item because of its effect.
    fn item_effect(&mut self, line: &Line) {
        let who = Some(line.arg(0));
        let what = line.arg(1);
        if line.kind == "-activate" {
            match to_id(what).as_str() {
                "abilitycudchew" => self.say(who, Change::Chews),
                "movepoltergeist" if line.args.len() > 2 => self.say(
                    who,
                    Change::Holds {
                        item: line.id(2),
                        effect: false,
                    },
                ),
                _ => {}
            }
        }
        if self.flying {
            return;
        }
        if let ("-activate" | "-block", Some(item)) = (line.kind, what.strip_prefix(ITEM)) {
            self.say(
                who,
                Change::Holds {
                    item: to_id(item),
                    effect: true,
                },
            );
        }
        // The `[of]` Pokemon of a healing is the one that was hit, not the holder.
        if let Some(item) = line.from.and_then(|from| from.strip_prefix(ITEM))
            && !(line.kind == "-heal" && line.of.is_some())
        {
            self.say(
                line.of.or(who),
                Change::Holds {
                    item: to_id(item),
                    effect: true,
                },
            );
        }
    }

    fn item(&mut self, line: &Line) {
        let who = line.arg(0);
        let item = line.id(1);
        let source = to_id(line.from.unwrap_or(""));
        if line.from.is_none() || source == "abilityfrisk" {
            let effect = false;
            return self.say(Some(who), Change::Holds { item, effect });
        }
        if SWAPS.contains(&source.as_str()) {
            let other = self
                .swap
                .as_ref()
                .and_then(|pair| pair.iter().find(|(one, _)| one != who))
                .filter(|(_, received)| !received)
                .map(|(one, _)| one.clone());
            if let Some(other) = other {
                self.say(Some(other.as_str()), Change::Had(item.clone()));
            }
            let by = By::Swap;
            return self.say(Some(who), Change::Gets { item, by });
        }
        self.say(line.of, Change::Loses(item.clone()));
        let by = if line.of.is_none() {
            By::Return
        } else {
            By::Theft
        };
        self.say(Some(who), Change::Gets { item, by });
    }

    /// What a line says of abilities.
    fn ability(&mut self, line: &Line) {
        let who = Some(line.arg(0));
        let what = line.arg(1);
        if line.kind == "-ability" {
            let id = to_id(what);
            if line.from.is_none() && line.of.is_none() {
                return self.say(who, Change::Shows(id));
            }
            if COPIES.contains(&to_id(line.from.unwrap_or("")).as_str()) {
                self.say(line.of, Change::Shows(id.clone()));
            }
            return self.say(
                who,
                Change::Borrows {
                    ability: Some(id),
                    replaced: some(line.id(2)),
                },
            );
        }
        if line.kind == "-activate" && line.of.is_some() && to_id(what).ends_with("skillswap") {
            let mut held = |text| {
                let entry = self.find(text)?;
                self.entries.get(entry)?.ability.clone()
            };
            let (first, second) = (held(who), held(line.of));
            // Between two opposing Pokemon the line names neither ability: each has what the other had, as far as that is known.
            let got = some(line.id(2)).or(second);
            let gave = some(line.id(3)).or(first);
            self.say(
                who,
                Change::Borrows {
                    ability: got.clone(),
                    replaced: gave.clone(),
                },
            );
            return self.say(
                line.of,
                Change::Borrows {
                    ability: gave,
                    replaced: got,
                },
            );
        }
        if let Some(ability) = what.strip_prefix(ABILITY) {
            if line.kind == "-end" {
                return;
            }
            let id = to_id(ability);
            let holder = if line.kind == "-block" {
                line.of.or(who)
            } else {
                who
            };
            self.say(holder, Change::Shows(id.clone()));
            if let Some(old) = line.old {
                self.say(
                    line.args.get(2).copied(),
                    Change::Borrows {
                        ability: Some(id),
                        replaced: Some(to_id(old)),
                    },
                );
            }
            return;
        }
        let Some(ability) = line.from.and_then(|from| from.strip_prefix(ABILITY)) else {
            return;
        };
        let id = to_id(ability);
        // An item line names the taker first, but Frisk's names the one it looked at. A healing's `[of]` may be either of the two.
        let holder = match line.kind {
            "-item" if id == "frisk" => line.of,
            "-item" => who,
            "-enditem" => return,
            "-heal" if line.of.is_some() => return,
            _ => line.of.or(who),
        };
        self.say(holder, Change::Shows(id));
    }

    /// Two Pokemon of one side change places.
    fn change_places(&mut self, line: &Line) {
        let Some((Some(one), _)) = self.reference(line.arg(0)) else {
            return;
        };
        let other = match line.arg(1).trim() {
            "0" | "" => 'a',
            "1" => 'b',
            "2" => 'c',
            _ => return,
        };
        let (here, there) = (self.field.remove(&one), self.field.remove(&other));
        for (letter, occupant) in [(one, there), (other, here)] {
            if let Some(occupant) = occupant {
                self.field.insert(letter, occupant);
            }
        }
    }

    /// Read one line of the player's own channel.
    ///
    /// # Errors
    /// The line is a `|split|` marker.
    pub fn feed(&mut self, raw: &str) -> Result<(), HeldFactsError> {
        let line = Line::read(raw);
        let who = Some(line.arg(0));
        let species = || to_id(line.arg(1).split(',').next().unwrap_or(""));
        if ACTIONS.contains(&line.kind) {
            self.action += 1;
            self.flying = line.kind == "move" && line.id(1) == "fling";
        }
        match line.kind {
            "split" => return Err(HeldFactsError::Split),
            "switch" | "drag" => self.enter(line.arg(0), species()),
            "replace" => self.unmask(line.arg(0), species()),
            "detailschange" => self.say(who, Change::Species(species())),
            "swap" => self.change_places(&line),
            "faint" => self.say(who, Change::Faint),
            "-mega" => self.say(who, Change::Mega(line.id(2))),
            "-item" => {
                self.ability(&line);
                self.item(&line);
            }
            // The effect of a berry whose end an earlier line has told; the partner may have handed over another one since.
            "-enditem" if line.weaken => {}
            "-enditem" => {
                if to_id(line.from.unwrap_or("")) == "movefling" {
                    self.flying = false;
                }
                let item = line.id(1);
                let change = if line.silent {
                    Change::Loses(item)
                } else {
                    Change::Ends(item)
                };
                self.say(who, change);
                if line.from == Some("stealeat") {
                    self.say(line.of, Change::Ate(line.id(1)));
                }
            }
            "-transform" => {
                self.ability(&line);
                self.say(who, Change::Copies);
                let ability = self
                    .find(line.args.get(1).copied())
                    .and_then(|entry| self.entries.get(entry)?.ability.clone());
                let replaced = None;
                self.say(who, Change::Borrows { ability, replaced });
            }
            kind if kind.starts_with('-') || kind == "move" || kind == "cant" => self.rest(&line),
            _ => {}
        }
        Ok(())
    }

    /// The lines without a rule of their own.
    fn rest(&mut self, line: &Line) {
        let who = Some(line.arg(0));
        let what = line.id(1);
        if line.kind == "move" {
            // Struggle is the move of a Pokemon with no move left: no set holds it.
            if line.from.is_some() {
                self.say(who, Change::Called(what.clone()));
            } else if what != "struggle" {
                let (id, still) = (what.clone(), line.still);
                self.say(who, Change::Uses { id, still });
            }
        }
        if line.kind == "-heal"
            && let Some(entry) = self.find(who)
            && self.entries.get(entry).is_some_and(|one| one.fainted)
        {
            self.say(who, Change::Revive);
        }
        if line.kind == "-activate"
            && let Some(of) = line.of
            && SWAPS.contains(&what.as_str())
        {
            let pair = [line.arg(0), of].map(|one| {
                let received = self
                    .find(Some(one))
                    .and_then(|entry| self.entries.get(entry))
                    .is_none_or(|found| found.received);
                (one.to_owned(), received)
            });
            self.swap = Some(pair);
            self.say(who, Change::Swaps);
            self.say(line.of, Change::Swaps);
        }
        if line.kind == "-activate" && what == "abilitysymbiosis" && line.args.len() > 2 {
            self.say(who, Change::Loses(line.id(2)));
            let (item, by) = (line.id(2), By::Symbiosis);
            self.say(line.of, Change::Gets { item, by });
        }
        self.item_effect(line);
        self.ability(line);
    }
}
