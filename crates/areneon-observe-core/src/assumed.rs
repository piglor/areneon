//! The assumed-set round machine (ADR-033 section 5, step A4, core half): a port of `buildAssumedSet` and `assumedForG`
//! (`packages/showdown-bridge/src/damage-aware-assumed-set.ts`, `damage-aware-view.ts`).
//!
//! The reference builds the set the damage-aware baseline assumes for one opposing Pokemon of the player's own view from what
//! the channel revealed plus the reviewed record's field rules, asks the engine whether it is legal, and, for a public status
//! with no revealed ability, asks the engine whether that ability blocks the status and tries the next one if it does. The
//! machine does exactly those steps and nothing else: it never decides legality. Each step that needs the engine is a typed
//! question ([`Ask::Legality`], [`Ask::Declared`]) answered by the caller through the `LegalityCache` and the declared oracle
//! of the std crate; the machine holds its state between answers, so a caller may park it for any number of cycles and run
//! the machines of both opposing actives in the same rounds. The answer never depends on when it comes.
//!
//! Every capacity refuses with [`Fail::Overflow`] and never truncates. A name the exported tables lack is a typed refusal
//! ([`Reason::UnknownName`], the one place the languages differ: the reference's dex would answer the id itself) or
//! [`Fail::Data`]; nothing is guessed. The writers emit the reference's JSON values in JCS key order, so a digest over their
//! bytes is the reference's digest.
#![allow(
    clippy::pedantic,
    clippy::result_large_err,
    clippy::large_stack_arrays,
    clippy::large_types_passed_by_value
)]

use core::fmt::{Display, Formatter, Write};

use crate::error::{CoreError, Field};
use crate::fixed::{FixedStr, FixedVec};
use crate::json::{JsonWriter, WriteError};
use crate::public::{ID_BYTES, MOVES_REVEALED, NAME_BYTES};

/// The most moves a set holds (the reader keeps at most this many revealed moves).
pub const MOVES: usize = MOVES_REVEALED;
/// The most abilities ruled out for one Pokemon: at least the roster's longest ability list (3 at this pin; a test ties it to the
/// golden vocabulary).
pub const RULED_OUT: usize = 8;
/// The longest canonical paste of one set.
pub const PASTE_BYTES: usize = 2048;

type Id = FixedStr<ID_BYTES>;
type Name = FixedStr<NAME_BYTES>;
type Paste = FixedStr<PASTE_BYTES>;

/// An id and the engine's display name of it.
#[derive(Clone, Copy, Debug)]
pub struct Named<'a> {
    pub id: &'a str,
    pub name: &'a str,
}

/// One roster entry of the team vocabulary: the abilities and move pool the format allows for the species, in vocabulary order.
#[derive(Clone, Copy, Debug)]
pub struct Entry<'a> {
    pub id: &'a str,
    pub abilities: &'a [&'a str],
    pub moves: &'a [&'a str],
}

/// The reviewed record's field rules (`assumed_set` of `damage-aware.v1.json`).
#[derive(Clone, Copy, Debug)]
pub struct Rule<'a> {
    /// The nature's id.
    pub nature: &'a str,
    /// `last_in_vocabulary_order` for the ability rule (else `first_in_vocabulary_order`).
    pub ability_last: bool,
    /// `last_in_vocabulary_order` for the filler-move rule.
    pub filler_last: bool,
    /// The fixed item's id; none for the rule `none`.
    pub item: Option<&'a str>,
    /// Stat Points in the order hp, atk, def, spa, spd, spe.
    pub stat_points: [i64; 6],
}

/// Everything the machine reads besides the Pokemon: the vocabulary, the names and the record.
#[derive(Clone, Copy, Debug)]
pub struct Data<'a> {
    pub roster: &'a [Entry<'a>],
    pub species: &'a [Named<'a>],
    pub abilities: &'a [Named<'a>],
    pub moves: &'a [Named<'a>],
    pub items: &'a [Named<'a>],
    pub natures: &'a [Named<'a>],
    /// The IVs of every set, in the order hp, atk, def, spa, spd, spe.
    pub ivs: [i64; 6],
    /// The rule table's level (`adjustLevel`), for a Pokemon whose level was not shown.
    pub adjust_level: i64,
    pub rule: Rule<'a>,
}

fn name_of<'a>(table: &'a [Named<'a>], id: &str) -> Option<&'a str> {
    table.iter().find(|n| n.id == id).map(|n| n.name)
}

fn has(list: &[&str], id: &str) -> bool {
    list.contains(&id)
}

/// What the machine reads of one opposing Pokemon of the reader's state (the reference's `PublicMon` fields it names).
#[derive(Clone, Copy, Debug, Default)]
pub struct MonFacts {
    pub own: bool,
    pub name: Option<Name>,
    pub base_species: Id,
    pub species: Option<Id>,
    pub level: Option<i64>,
    pub gender: Option<char>,
    pub hp_num: Option<i64>,
    pub hp_den: Option<i64>,
    pub status: Option<Id>,
    pub fainted: bool,
    /// The stages in the reader's order (atk, def, spa, spd, spe, accuracy, evasion).
    pub boosts: [i64; 7],
    pub moves_revealed: FixedVec<Id, MOVES>,
    pub item: Option<Id>,
    pub item_known: bool,
    pub ability: Option<Id>,
    pub mega: bool,
    pub mega_stone: Option<Id>,
}

/// Why no set was built: the reference's `AssumedSetError`, with its words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    NotOpponent,
    NotInRoster,
    NoAbility,
    NoMove,
    NoNature,
    /// The item the Pokemon holds is not in the exported names (the reference's dex would give the id back).
    UnknownName,
    /// The validator refused the set; its words come with the answer, not from here.
    NoLegalSet,
    NotCanonical,
    ShownDenominator,
}

impl Reason {
    /// The error class both sides write.
    pub const CLASS: &'static str = "AssumedSetError";

    /// The reference's message. For [`Reason::NoLegalSet`] only its fixed prefix: the validator's words follow it.
    #[must_use]
    pub const fn message(self) -> &'static str {
        match self {
            Reason::NotOpponent => "an assumed set is for an opponent's Pokemon",
            Reason::NotInRoster => "the species is not in the team vocabulary's roster",
            Reason::NoAbility => "the species has no ability in the team vocabulary",
            Reason::NoMove => "the species has no move in the team vocabulary",
            Reason::NoNature => "the record's nature is not in the team vocabulary",
            Reason::UnknownName => "assumed: an item outside the exported names",
            Reason::NoLegalSet => "no legal set holds what was revealed: ",
            Reason::NotCanonical => "the assumed set is not in the engine's canonical paste form",
            Reason::ShownDenominator => "an opponent's hit points are shown out of 100",
        }
    }
}

/// A failure that is not a reference refusal: a capacity, missing data, or a caller that answered out of turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fail {
    Refused(Reason),
    /// A fixed capacity was exceeded: an observation fallback for the game, never a truncation.
    Overflow(Field),
    /// A name the engine would give is missing from the tables: the tables are not the vocabulary's.
    Data,
    /// An answer that is not the one the machine asked for.
    Sequence,
}

impl From<Reason> for Fail {
    fn from(reason: Reason) -> Self {
        Fail::Refused(reason)
    }
}

impl Display for Fail {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Fail::Refused(reason) => f.write_str(reason.message()),
            Fail::Overflow(field) => write!(f, "a fixed capacity was exceeded ({})", field.name()),
            Fail::Data => f.write_str("a name is missing from the assumed-set tables"),
            Fail::Sequence => f.write_str("an answer out of turn"),
        }
    }
}

fn over(error: CoreError) -> Fail {
    match error {
        CoreError::Overflow(field) => Fail::Overflow(field),
        CoreError::NotPorted(_) => Fail::Data,
    }
}

fn put<const N: usize>(text: &str) -> Result<FixedStr<N>, Fail> {
    let mut out = FixedStr::<N>::new();
    out.write_str(text)
        .map_err(|_| Fail::Overflow(Field::Text))?;
    Ok(out)
}

fn id_of(text: &str) -> Result<Id, Fail> {
    put(text)
}

/// The pre-validation `PokemonSet` the legality cache keys, with what was revealed.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pre {
    species: Name,
    item: Name,
    ability: Name,
    nature: Name,
    gender: FixedStr<4>,
    moves: FixedVec<Name, MOVES>,
    evs: [i64; 6],
    ivs: [i64; 6],
    level: i64,
    revealed: FixedVec<Id, MOVES>,
    unplaceable: FixedVec<Id, MOVES>,
    filler: Option<Id>,
    first_move: Id,
}

/// What `Machine::resume` is given.
#[derive(Clone, Copy, Debug)]
pub enum Answer<'a> {
    /// The first call.
    Start,
    /// The engine's outcome for the set of [`Machine::pre`].
    Legality {
        legal: bool,
        round_trip_ok: bool,
        /// The canonical paste; read only when `legal`.
        paste: &'a str,
    },
    /// Whether the engine refused the Pokemon's public status on the set of the last legality answer.
    Declared(bool),
}

/// What the machine asks next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ask {
    /// The legality outcome of [`Machine::pre`].
    Legality,
    /// The declared-status question of [`Machine::write_declared`].
    Declared,
    /// Finished: [`Machine::refusal`] and [`Machine::write_result`].
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Start,
    Legality,
    Declared,
    Done,
}

/// `assumedForG` for one opposing Pokemon.
#[derive(Debug)]
pub struct Machine<'d> {
    data: &'d Data<'d>,
    mon: MonFacts,
    ruled: FixedVec<Name, RULED_OUT>,
    phase: Phase,
    pre: Pre,
    paste: Paste,
    shown: Option<i64>,
    refusal: Option<Reason>,
}

/// The reference's `shownPercent`.
fn shown_percent(mon: &MonFacts) -> Result<Option<i64>, Reason> {
    if mon.fainted {
        return Ok(Some(0));
    }
    let Some(number) = mon.hp_num else {
        return Ok(None);
    };
    if mon.hp_den != Some(100) {
        return Err(Reason::ShownDenominator);
    }
    Ok(Some(number))
}

fn id_list<W: Write>(w: &mut JsonWriter<'_, W>, list: &[Id]) -> Result<(), WriteError> {
    w.begin_array()?;
    for id in list {
        w.string(id.as_str())?;
    }
    w.end_array()
}

/// `{atk, def, hp, spa, spd, spe}` from `[hp, atk, def, spa, spd, spe]`.
fn stat_table<W: Write>(w: &mut JsonWriter<'_, W>, table: &[i64; 6]) -> Result<(), WriteError> {
    w.begin_object()?;
    for (key, at) in [
        ("atk", 1),
        ("def", 2),
        ("hp", 0),
        ("spa", 3),
        ("spd", 4),
        ("spe", 5),
    ] {
        w.key(key)?;
        w.integer(table.get(at).copied().unwrap_or(0))?;
    }
    w.end_object()
}

impl<'d> Machine<'d> {
    /// A machine for `mon`; its first call is `resume(Answer::Start)`.
    #[must_use]
    pub fn new(data: &'d Data<'d>, mon: &MonFacts) -> Self {
        Machine {
            data,
            mon: *mon,
            ruled: FixedVec::new(),
            phase: Phase::Start,
            pre: Pre::default(),
            paste: Paste::new(),
            shown: None,
            refusal: None,
        }
    }

    /// The pre-validation set the last [`Ask::Legality`] is about.
    #[must_use]
    pub const fn pre(&self) -> &Pre {
        &self.pre
    }

    /// The reference's refusal, once the machine is done and no set was built.
    #[must_use]
    pub const fn refusal(&self) -> Option<Reason> {
        self.refusal
    }

    /// Whether the machine has finished.
    #[must_use]
    pub fn is_done(&self) -> bool {
        self.phase == Phase::Done
    }

    /// Advance with the answer to the last question.
    ///
    /// # Errors
    /// [`Fail::Overflow`] for a full capacity, [`Fail::Data`] for a name the tables lack, [`Fail::Sequence`] for an answer that is
    /// not the one asked for. A reference refusal is not an error: it finishes the machine ([`Machine::refusal`]).
    pub fn resume(&mut self, answer: Answer<'_>) -> Result<Ask, Fail> {
        match (self.phase, answer) {
            (Phase::Start, Answer::Start) => self.ask_legality(),
            (
                Phase::Legality,
                Answer::Legality {
                    legal,
                    round_trip_ok,
                    paste,
                },
            ) => self.legality(legal, round_trip_ok, paste),
            (Phase::Declared, Answer::Declared(blocked)) => self.declared(blocked),
            _ => Err(Fail::Sequence),
        }
    }

    fn refuse(&mut self, reason: Reason) -> Ask {
        self.refusal = Some(reason);
        self.phase = Phase::Done;
        Ask::Done
    }

    fn ask_legality(&mut self) -> Result<Ask, Fail> {
        match self.build_pre() {
            Ok(pre) => {
                self.pre = pre;
                self.phase = Phase::Legality;
                Ok(Ask::Legality)
            }
            Err(Fail::Refused(reason)) => Ok(self.refuse(reason)),
            Err(other) => Err(other),
        }
    }

    fn legality(&mut self, legal: bool, round_trip_ok: bool, paste: &str) -> Result<Ask, Fail> {
        if !legal {
            return Ok(self.refuse(Reason::NoLegalSet));
        }
        if !round_trip_ok {
            return Ok(self.refuse(Reason::NotCanonical));
        }
        self.paste = put(paste)?;
        match shown_percent(&self.mon) {
            Ok(shown) => self.shown = shown,
            Err(reason) => return Ok(self.refuse(reason)),
        }
        if self.mon.status.is_none() || self.mon.ability.is_some() {
            self.phase = Phase::Done;
            return Ok(Ask::Done);
        }
        self.phase = Phase::Declared;
        Ok(Ask::Declared)
    }

    fn declared(&mut self, blocked: bool) -> Result<Ask, Fail> {
        if !blocked {
            self.phase = Phase::Done;
            return Ok(Ask::Done);
        }
        self.ruled
            .push(Field::Abilities, self.pre.ability)
            .map_err(over)?;
        self.ask_legality()
    }

    /// The ability of the roster entry the rule picks among those not ruled out: the first or the last, in vocabulary order.
    fn pick_ability(&self, entry: &Entry<'d>) -> Result<Option<&'d str>, Fail> {
        let mut first = None;
        let mut last = None;
        for id in entry.abilities {
            let name = name_of(self.data.abilities, id).ok_or(Fail::Data)?;
            if self.ruled.as_slice().iter().any(|r| r.as_str() == name) {
                continue;
            }
            if first.is_none() {
                first = Some(*id);
            }
            last = Some(*id);
        }
        Ok(if self.data.rule.ability_last {
            last
        } else {
            first
        })
    }

    /// `preValidationSet`: the set exactly as the reference builds it, in the same order of checks.
    fn build_pre(&self) -> Result<Pre, Fail> {
        let data = self.data;
        let mon = &self.mon;
        if mon.own {
            return Err(Reason::NotOpponent.into());
        }
        // The forme shown comes first; a forme the roster does not list falls back to its base species. A Mega Evolved Pokemon is
        // its base species.
        let shown = if mon.mega { None } else { mon.species.as_ref() };
        let entry = [shown, Some(&mon.base_species)]
            .into_iter()
            .flatten()
            .find_map(|id| data.roster.iter().find(|r| r.id == id.as_str()))
            .ok_or(Reason::NotInRoster)?;
        let revealed_ability = mon
            .ability
            .as_ref()
            .map(FixedStr::as_str)
            .filter(|a| has(entry.abilities, a));
        let ability_id = match revealed_ability {
            Some(id) => id,
            None => self.pick_ability(entry)?.ok_or(Reason::NoAbility)?,
        };
        let item_id = if mon.mega {
            mon.mega_stone.as_ref().map_or("", FixedStr::as_str)
        } else if mon.item_known {
            mon.item.as_ref().map_or("", FixedStr::as_str)
        } else {
            data.rule.item.unwrap_or("")
        };
        let mut revealed: FixedVec<Id, MOVES> = FixedVec::new();
        let mut unplaceable: FixedVec<Id, MOVES> = FixedVec::new();
        for id in mon.moves_revealed.as_slice() {
            let list = if has(entry.moves, id.as_str()) {
                &mut revealed
            } else {
                &mut unplaceable
            };
            list.push(Field::Moves, *id).map_err(over)?;
        }
        let filler = if revealed.is_empty() {
            let pool = entry.moves;
            let pick = if data.rule.filler_last {
                pool.last()
            } else {
                pool.first()
            };
            Some(*pick.ok_or(Reason::NoMove)?)
        } else {
            None
        };
        let nature = name_of(data.natures, data.rule.nature).ok_or(Reason::NoNature)?;

        let mut pre = Pre {
            species: put(name_of(data.species, entry.id).ok_or(Fail::Data)?)?,
            item: if item_id.is_empty() {
                Name::new()
            } else {
                put(name_of(data.items, item_id).ok_or(Reason::UnknownName)?)?
            },
            ability: put(name_of(data.abilities, ability_id).ok_or(Fail::Data)?)?,
            nature: put(nature)?,
            gender: FixedStr::new(),
            moves: FixedVec::new(),
            evs: data.rule.stat_points,
            ivs: data.ivs,
            level: mon.level.unwrap_or(data.adjust_level),
            revealed,
            unplaceable,
            filler: filler.map(id_of).transpose()?,
            first_move: Id::new(),
        };
        if let Some(letter) = mon.gender {
            pre.gender
                .write_char(letter)
                .map_err(|_| Fail::Overflow(Field::Text))?;
        }
        for id in pre.revealed.as_slice() {
            let name = name_of(data.moves, id.as_str()).ok_or(Fail::Data)?;
            pre.moves.push(Field::Moves, put(name)?).map_err(over)?;
        }
        if let Some(id) = filler {
            let name = name_of(data.moves, id).ok_or(Fail::Data)?;
            pre.moves.push(Field::Moves, put(name)?).map_err(over)?;
        }
        pre.first_move = match pre.revealed.as_slice().first() {
            Some(first) => *first,
            None => filler.map(id_of).transpose()?.unwrap_or_default(),
        };
        Ok(pre)
    }

    /// The pre-validation set as the reference's `PokemonSet` JSON.
    ///
    /// # Errors
    /// [`WriteError`] when the writer refuses.
    pub fn write_pre<W: Write>(&self, w: &mut JsonWriter<'_, W>) -> Result<(), WriteError> {
        let pre = &self.pre;
        w.begin_object()?;
        w.key("ability")?;
        w.string(pre.ability.as_str())?;
        w.key("evs")?;
        stat_table(w, &pre.evs)?;
        w.key("gender")?;
        w.string(pre.gender.as_str())?;
        w.key("item")?;
        w.string(pre.item.as_str())?;
        w.key("ivs")?;
        stat_table(w, &pre.ivs)?;
        w.key("level")?;
        w.integer(pre.level)?;
        w.key("moves")?;
        w.begin_array()?;
        for name in pre.moves.as_slice() {
            w.string(name.as_str())?;
        }
        w.end_array()?;
        w.key("name")?;
        w.string("")?;
        w.key("nature")?;
        w.string(pre.nature.as_str())?;
        w.key("species")?;
        w.string(pre.species.as_str())?;
        w.end_object()
    }

    /// The declared-status question: the set's paste, the Pokemon's public status, its stages, the Mega flag and the id of the set's
    /// first move (the move the reference's probe query uses), as the reference's trace writes them.
    ///
    /// # Errors
    /// [`WriteError`] when the writer refuses.
    pub fn write_declared<W: Write>(&self, w: &mut JsonWriter<'_, W>) -> Result<(), WriteError> {
        w.begin_object()?;
        w.key("boosts")?;
        w.begin_object()?;
        for (at, key) in ["atk", "def", "spa", "spd", "spe"].into_iter().enumerate() {
            w.key(key)?;
            w.integer(self.mon.boosts.get(at).copied().unwrap_or(0))?;
        }
        w.end_object()?;
        w.key("mega")?;
        w.boolean(self.mon.mega)?;
        w.key("move")?;
        w.string(self.pre.first_move.as_str())?;
        w.key("paste")?;
        w.string(self.paste.as_str())?;
        w.key("status")?;
        match self.mon.status.as_ref() {
            Some(status) => w.string(status.as_str())?,
            None => w.null()?,
        }
        w.end_object()
    }

    /// The reference's result: the `AssumedSet` JSON, or `{"refusal": {"class", "message"}}`. For a [`Reason::NoLegalSet`]
    /// refusal `legal_message` is the whole message (the fixed prefix and the validator's words, which the std shell holds).
    ///
    /// # Errors
    /// [`WriteError`] when the writer refuses, [`WriteError::State`] when the machine is not done.
    pub fn write_result<W: Write>(
        &self,
        legal_message: &str,
        w: &mut JsonWriter<'_, W>,
    ) -> Result<(), WriteError> {
        if self.phase != Phase::Done {
            return Err(WriteError::State);
        }
        if let Some(reason) = self.refusal {
            w.begin_object()?;
            w.key("refusal")?;
            w.begin_object()?;
            w.key("class")?;
            w.string(Reason::CLASS)?;
            w.key("message")?;
            w.string(if reason == Reason::NoLegalSet {
                legal_message
            } else {
                reason.message()
            })?;
            w.end_object()?;
            return w.end_object();
        }
        w.begin_object()?;
        w.key("filler_moves")?;
        w.begin_array()?;
        if let Some(filler) = self.pre.filler.as_ref() {
            w.string(filler.as_str())?;
        }
        w.end_array()?;
        w.key("mega")?;
        w.boolean(self.mon.mega)?;
        w.key("paste")?;
        w.string(self.paste.as_str())?;
        w.key("revealed_moves")?;
        id_list(w, self.pre.revealed.as_slice())?;
        w.key("set")?;
        self.write_pre(w)?;
        w.key("shown_hp_percent")?;
        match self.shown {
            Some(percent) => w.integer(percent)?,
            None => w.null()?,
        }
        w.key("unplaceable_moves")?;
        id_list(w, self.pre.unplaceable.as_slice())?;
        w.end_object()
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod tests {
    extern crate std;
    use super::*;
    use std::format;
    use std::string::{String, ToString};

    static ABILITIES: [&str; 3] = ["overgrow", "limber", "insomnia"];
    static NINE: [&str; 9] = ["a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9"];
    static MOVES_POOL: [&str; 3] = ["tackle", "leafage", "growl"];
    static ROSTER: [Entry<'static>; 6] = [
        Entry {
            id: "rowlet",
            abilities: &ABILITIES,
            moves: &MOVES_POOL,
        },
        Entry {
            id: "rowletmega",
            abilities: &ABILITIES,
            moves: &MOVES_POOL,
        },
        Entry {
            id: "blank",
            abilities: &["overgrow"],
            moves: &[],
        },
        Entry {
            id: "abless",
            abilities: &[],
            moves: &MOVES_POOL,
        },
        Entry {
            id: "nine",
            abilities: &NINE,
            moves: &MOVES_POOL,
        },
        Entry {
            id: "nameless",
            abilities: &["overgrow"],
            moves: &MOVES_POOL,
        },
    ];
    const fn n(id: &'static str, name: &'static str) -> Named<'static> {
        Named { id, name }
    }
    static SPECIES: [Named<'static>; 5] = [
        n("rowlet", "Rowlet"),
        n("rowletmega", "Rowlet-Mega"),
        n("blank", "Blank"),
        n("abless", "Abless"),
        n("nine", "Nine"),
    ];
    static ABILITY_NAMES: [Named<'static>; 12] = [
        n("overgrow", "Overgrow"),
        n("limber", "Limber"),
        n("insomnia", "Insomnia"),
        n("a1", "A1"),
        n("a2", "A2"),
        n("a3", "A3"),
        n("a4", "A4"),
        n("a5", "A5"),
        n("a6", "A6"),
        n("a7", "A7"),
        n("a8", "A8"),
        n("a9", "A9"),
    ];
    static MOVE_NAMES: [Named<'static>; 3] = [
        n("tackle", "Tackle"),
        n("leafage", "Leafage"),
        n("growl", "Growl"),
    ];
    static ITEM_NAMES: [Named<'static>; 2] =
        [n("leftovers", "Leftovers"), n("rowletite", "Rowletite")];
    static NATURES: [Named<'static>; 1] = [n("hardy", "Hardy")];

    fn rule() -> Rule<'static> {
        Rule {
            nature: "hardy",
            ability_last: false,
            filler_last: false,
            item: None,
            stat_points: [11; 6],
        }
    }

    fn data(rule: Rule<'static>) -> Data<'static> {
        Data {
            roster: &ROSTER,
            species: &SPECIES,
            abilities: &ABILITY_NAMES,
            moves: &MOVE_NAMES,
            items: &ITEM_NAMES,
            natures: &NATURES,
            ivs: [31; 6],
            adjust_level: 50,
            rule,
        }
    }

    fn id(text: &str) -> Id {
        id_of(text).unwrap()
    }

    fn mon(species: &str) -> MonFacts {
        MonFacts {
            base_species: id(species),
            hp_num: Some(80),
            hp_den: Some(100),
            ..MonFacts::default()
        }
    }

    /// Answer every question: legal, canonical, a fixed paste, and the given declared verdicts in order.
    fn drive(machine: &mut Machine<'_>, blocked: &[bool]) -> Result<(usize, usize), Fail> {
        let mut ask = machine.resume(Answer::Start)?;
        let (mut legalities, mut declared) = (0, 0);
        loop {
            ask = match ask {
                Ask::Legality => {
                    legalities += 1;
                    machine.resume(Answer::Legality {
                        legal: true,
                        round_trip_ok: true,
                        paste: "PASTE",
                    })?
                }
                Ask::Declared => {
                    let verdict = blocked.get(declared).copied().unwrap_or(false);
                    declared += 1;
                    machine.resume(Answer::Declared(verdict))?
                }
                Ask::Done => return Ok((legalities, declared)),
            };
        }
    }

    fn result(machine: &Machine<'_>) -> String {
        let mut out = String::new();
        let mut w = JsonWriter::new(&mut out);
        machine.write_result("legal words", &mut w).unwrap();
        w.finish().unwrap();
        out
    }

    fn pre_json(machine: &Machine<'_>) -> String {
        let mut out = String::new();
        let mut w = JsonWriter::new(&mut out);
        machine.write_pre(&mut w).unwrap();
        w.finish().unwrap();
        out
    }

    fn built(data: &Data<'_>, facts: &MonFacts) -> String {
        let mut machine = Machine::new(data, facts);
        drive(&mut machine, &[]).unwrap();
        assert_eq!(machine.refusal(), None);
        pre_json(&machine)
    }

    fn refused(data: &Data<'_>, facts: &MonFacts) -> Reason {
        let mut machine = Machine::new(data, facts);
        drive(&mut machine, &[]).unwrap();
        assert!(machine.is_done());
        machine.refusal().unwrap()
    }

    #[test]
    fn the_default_set_is_the_records_fields_and_the_first_filler_move() {
        let d = data(rule());
        let expected = "{\"ability\":\"Overgrow\",\"evs\":{\"atk\":11,\"def\":11,\"hp\":11,\"spa\":11,\"spd\":11,\"spe\":11},\"gender\":\"\",\"item\":\"\",\"ivs\":{\"atk\":31,\"def\":31,\"hp\":31,\"spa\":31,\"spd\":31,\"spe\":31},\"level\":50,\"moves\":[\"Tackle\"],\"name\":\"\",\"nature\":\"Hardy\",\"species\":\"Rowlet\"}";
        assert_eq!(built(&d, &mon("rowlet")), expected);
        let mut machine = Machine::new(&d, &mon("rowlet"));
        drive(&mut machine, &[]).unwrap();
        assert_eq!(
            result(&machine),
            format!(
                "{{\"filler_moves\":[\"tackle\"],\"mega\":false,\"paste\":\"PASTE\",\"revealed_moves\":[],\"set\":{expected},\"shown_hp_percent\":80,\"unplaceable_moves\":[]}}"
            )
        );
    }

    #[test]
    fn an_own_pokemon_and_an_unknown_species_are_refused() {
        let d = data(rule());
        let mut own = mon("rowlet");
        own.own = true;
        assert_eq!(refused(&d, &own), Reason::NotOpponent);
        assert_eq!(refused(&d, &mon("missingno")), Reason::NotInRoster);
        // a forme the roster lacks falls back to the base species
        let mut forme = mon("rowlet");
        forme.species = Some(id("rowletx"));
        assert!(built(&d, &forme).contains("\"species\":\"Rowlet\""));
        forme.species = Some(id("rowletmega"));
        assert!(built(&d, &forme).contains("\"species\":\"Rowlet-Mega\""));
        // a Mega Evolved Pokemon is its base species
        forme.mega = true;
        assert!(built(&d, &forme).contains("\"species\":\"Rowlet\""));
    }

    #[test]
    fn the_ability_is_the_revealed_one_when_the_roster_lists_it_else_the_rules_pick() {
        let d = data(rule());
        let mut m = mon("rowlet");
        m.ability = Some(id("insomnia"));
        assert!(built(&d, &m).contains("\"ability\":\"Insomnia\""));
        m.ability = Some(id("notlisted"));
        assert!(built(&d, &m).contains("\"ability\":\"Overgrow\""));
        let last = data(Rule {
            ability_last: true,
            ..rule()
        });
        assert!(built(&last, &mon("rowlet")).contains("\"ability\":\"Insomnia\""));
        assert_eq!(refused(&d, &mon("abless")), Reason::NoAbility);
    }

    #[test]
    fn the_item_is_the_stone_the_known_item_or_the_records_rule() {
        let d = data(rule());
        let mut m = mon("rowlet");
        m.item_known = true;
        assert!(built(&d, &m).contains("\"item\":\"\""));
        m.item = Some(id("leftovers"));
        assert!(built(&d, &m).contains("\"item\":\"Leftovers\""));
        m.item = Some(id("mystery"));
        assert_eq!(refused(&d, &m), Reason::UnknownName);
        let mut stone = mon("rowlet");
        stone.mega = true;
        stone.mega_stone = Some(id("rowletite"));
        stone.item = Some(id("leftovers"));
        stone.item_known = true;
        assert!(built(&d, &stone).contains("\"item\":\"Rowletite\""));
        stone.mega_stone = None;
        assert!(built(&d, &stone).contains("\"item\":\"\""));
        let fixed = data(Rule {
            item: Some("leftovers"),
            ..rule()
        });
        assert!(built(&fixed, &mon("rowlet")).contains("\"item\":\"Leftovers\""));
        // an unrevealed item that the rule fixes but the names lack
        let bad = data(Rule {
            item: Some("mystery"),
            ..rule()
        });
        assert_eq!(refused(&bad, &mon("rowlet")), Reason::UnknownName);
    }

    #[test]
    fn revealed_moves_in_the_pool_go_on_the_set_the_rest_are_unplaceable_and_a_filler_is_the_last_resort()
     {
        let d = data(rule());
        let mut m = mon("rowlet");
        m.moves_revealed.push(Field::Moves, id("growl")).unwrap();
        m.moves_revealed.push(Field::Moves, id("splash")).unwrap();
        m.moves_revealed.push(Field::Moves, id("tackle")).unwrap();
        let mut machine = Machine::new(&d, &m);
        drive(&mut machine, &[]).unwrap();
        let text = result(&machine);
        assert!(text.contains("\"moves\":[\"Growl\",\"Tackle\"]"));
        assert!(text.contains("\"revealed_moves\":[\"growl\",\"tackle\"]"));
        assert!(text.contains("\"unplaceable_moves\":[\"splash\"]"));
        assert!(text.contains("\"filler_moves\":[]"));
        // only an unplaceable move: the filler stands in, last in vocabulary order with that rule
        let last = data(Rule {
            filler_last: true,
            ..rule()
        });
        let mut only = mon("rowlet");
        only.moves_revealed
            .push(Field::Moves, id("splash"))
            .unwrap();
        let mut machine = Machine::new(&last, &only);
        drive(&mut machine, &[]).unwrap();
        let text = result(&machine);
        assert!(text.contains("\"moves\":[\"Growl\"]"));
        assert!(text.contains("\"filler_moves\":[\"growl\"]"));
        assert_eq!(refused(&d, &mon("blank")), Reason::NoMove);
    }

    #[test]
    fn the_nature_gender_and_level_are_written_as_shown_or_ruled() {
        let mut m = mon("rowlet");
        m.gender = Some('F');
        m.level = Some(37);
        let text = built(&data(rule()), &m);
        assert!(text.contains("\"gender\":\"F\"") && text.contains("\"level\":37"));
        let bad = data(Rule {
            nature: "serious",
            ..rule()
        });
        assert_eq!(refused(&bad, &mon("rowlet")), Reason::NoNature);
    }

    #[test]
    fn a_missing_name_is_a_data_failure_and_a_long_one_overflows() {
        let mut d: Data<'_> = data(rule());
        let no_species: [Named<'static>; 0] = [];
        d.species = &no_species;
        let mut machine = Machine::new(&d, &mon("rowlet"));
        assert_eq!(machine.resume(Answer::Start), Err(Fail::Data));
        let mut d: Data<'_> = data(rule());
        d.abilities = &[];
        let mut machine = Machine::new(&d, &mon("rowlet"));
        assert_eq!(machine.resume(Answer::Start), Err(Fail::Data));
        // a revealed ability skips the pick, then the name lookup fails alone
        let mut named = mon("rowlet");
        named.ability = Some(id("overgrow"));
        let mut machine = Machine::new(&d, &named);
        assert_eq!(machine.resume(Answer::Start), Err(Fail::Data));
        let mut d: Data<'_> = data(rule());
        d.moves = &[];
        let mut machine = Machine::new(&d, &mon("rowlet"));
        assert_eq!(machine.resume(Answer::Start), Err(Fail::Data));
        let mut revealed = mon("rowlet");
        revealed
            .moves_revealed
            .push(Field::Moves, id("tackle"))
            .unwrap();
        let mut machine = Machine::new(&d, &revealed);
        assert_eq!(machine.resume(Answer::Start), Err(Fail::Data));
        let long: &'static str =
            std::boxed::Box::leak(String::from("x").repeat(65).into_boxed_str());
        let names = [n("rowlet", long)];
        let mut d: Data<'_> = data(rule());
        d.species = &names;
        let mut machine = Machine::new(&d, &mon("rowlet"));
        assert_eq!(
            machine.resume(Answer::Start),
            Err(Fail::Overflow(Field::Text))
        );
    }

    #[test]
    fn a_refused_or_non_canonical_set_and_a_bad_percentage_finish_with_their_reason() {
        let d = data(rule());
        let facts = mon("rowlet");
        let mut machine = Machine::new(&d, &facts);
        assert_eq!(machine.resume(Answer::Start), Ok(Ask::Legality));
        let ask = machine.resume(Answer::Legality {
            legal: false,
            round_trip_ok: false,
            paste: "",
        });
        assert_eq!(ask, Ok(Ask::Done));
        assert_eq!(machine.refusal(), Some(Reason::NoLegalSet));
        assert_eq!(
            result(&machine),
            "{\"refusal\":{\"class\":\"AssumedSetError\",\"message\":\"legal words\"}}"
        );
        let mut machine = Machine::new(&d, &facts);
        machine.resume(Answer::Start).unwrap();
        machine
            .resume(Answer::Legality {
                legal: true,
                round_trip_ok: false,
                paste: "P",
            })
            .unwrap();
        assert_eq!(machine.refusal(), Some(Reason::NotCanonical));
        assert!(result(&machine).contains("canonical paste form"));
        let mut wide = mon("rowlet");
        wide.hp_den = Some(48);
        assert_eq!(refused(&d, &wide), Reason::ShownDenominator);
        wide.hp_den = None;
        assert_eq!(refused(&d, &wide), Reason::ShownDenominator);
        let mut unseen = mon("rowlet");
        unseen.hp_num = None;
        let mut machine = Machine::new(&d, &unseen);
        drive(&mut machine, &[]).unwrap();
        assert!(result(&machine).contains("\"shown_hp_percent\":null"));
        let mut fainted = mon("rowlet");
        fainted.fainted = true;
        fainted.hp_den = None;
        let mut machine = Machine::new(&d, &fainted);
        drive(&mut machine, &[]).unwrap();
        assert!(result(&machine).contains("\"shown_hp_percent\":0"));
        // the paste must fit its capacity
        let huge = String::from("p").repeat(PASTE_BYTES + 1);
        let mut machine = Machine::new(&d, &facts);
        machine.resume(Answer::Start).unwrap();
        let ask = machine.resume(Answer::Legality {
            legal: true,
            round_trip_ok: true,
            paste: &huge,
        });
        assert_eq!(ask, Err(Fail::Overflow(Field::Text)));
    }

    #[test]
    fn a_public_status_with_no_revealed_ability_asks_the_declared_question_and_rules_out_what_blocks()
     {
        let d = data(rule());
        let mut m = mon("rowlet");
        m.status = Some(id("par"));
        m.mega = false;
        m.boosts = [1, -2, 3, -4, 5, 0, 0];
        let mut machine = Machine::new(&d, &m);
        assert_eq!(drive(&mut machine, &[false]).unwrap(), (1, 1));
        assert_eq!(machine.refusal(), None);
        let mut machine = Machine::new(&d, &m);
        assert_eq!(drive(&mut machine, &[true, false]).unwrap(), (2, 2));
        assert!(pre_json(&machine).contains("\"ability\":\"Limber\""));
        // every ability blocks the status: no ability is left
        let mut machine = Machine::new(&d, &m);
        assert_eq!(drive(&mut machine, &[true, true, true]).unwrap(), (3, 3));
        assert_eq!(machine.refusal(), Some(Reason::NoAbility));
        // a revealed ability, or no status, asks nothing
        let mut known = m;
        known.ability = Some(id("limber"));
        let mut machine = Machine::new(&d, &known);
        assert_eq!(drive(&mut machine, &[true]).unwrap(), (1, 0));
        // the question
        let mut machine = Machine::new(&d, &m);
        machine.resume(Answer::Start).unwrap();
        let ask = machine.resume(Answer::Legality {
            legal: true,
            round_trip_ok: true,
            paste: "PASTE",
        });
        assert_eq!(ask, Ok(Ask::Declared));
        let mut out = String::new();
        let mut w = JsonWriter::new(&mut out);
        machine.write_declared(&mut w).unwrap();
        assert_eq!(
            out,
            "{\"boosts\":{\"atk\":1,\"def\":-2,\"spa\":3,\"spd\":-4,\"spe\":5},\"mega\":false,\"move\":\"tackle\",\"paste\":\"PASTE\",\"status\":\"par\"}"
        );
        // no status: the field is null
        let mut idle = Machine::new(&d, &mon("rowlet"));
        idle.resume(Answer::Start).unwrap();
        let mut out = String::new();
        let mut w = JsonWriter::new(&mut out);
        idle.write_declared(&mut w).unwrap();
        assert!(out.ends_with("\"status\":null}"));
    }

    #[test]
    fn more_ruled_out_abilities_than_the_capacity_overflow() {
        let d = data(rule());
        let mut m = mon("nine");
        m.status = Some(id("slp"));
        let mut machine = Machine::new(&d, &m);
        let all = [true; 9];
        assert_eq!(
            drive(&mut machine, &all),
            Err(Fail::Overflow(Field::Abilities))
        );
    }

    #[test]
    fn answers_out_of_turn_are_refused_and_the_result_waits_for_the_end() {
        let d = data(rule());
        let facts = mon("rowlet");
        let mut machine = Machine::new(&d, &facts);
        assert_eq!(machine.resume(Answer::Declared(false)), Err(Fail::Sequence));
        assert!(!machine.is_done());
        let mut out = String::new();
        let mut w = JsonWriter::new(&mut out);
        assert_eq!(machine.write_result("", &mut w), Err(WriteError::State));
        drive(&mut machine, &[]).unwrap();
        assert_eq!(machine.resume(Answer::Start), Err(Fail::Sequence));
    }

    #[test]
    fn the_ruled_out_capacity_covers_the_roster_s_longest_ability_list() {
        // RULED_OUT bounds the abilities one Pokemon can have ruled out; a status rules out at most all but one of a roster
        // entry's abilities, so the longest list of the golden vocabulary must fit (a pin bump that lengthens one fails here).
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let active: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(root.join("config/regulation/active.json")).unwrap(),
        )
        .unwrap();
        let path = root.join(format!(
            "fixtures/showdown/{}/team-vocabulary.json",
            active["format_id"].as_str().unwrap()
        ));
        let value: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let longest = value["roster"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["abilities"].as_array().unwrap().len())
            .max()
            .unwrap();
        assert!(
            (1..=RULED_OUT).contains(&longest),
            "{longest} > {RULED_OUT}"
        );
    }

    #[test]
    fn failures_and_reasons_have_fixed_words() {
        assert_eq!(
            Fail::Refused(Reason::NoMove).to_string(),
            "the species has no move in the team vocabulary"
        );
        assert_eq!(
            Fail::Overflow(Field::Abilities).to_string(),
            "a fixed capacity was exceeded (abilities)"
        );
        assert_eq!(
            Fail::Data.to_string(),
            "a name is missing from the assumed-set tables"
        );
        assert_eq!(Fail::Sequence.to_string(), "an answer out of turn");
        for reason in [
            Reason::NotOpponent,
            Reason::NotInRoster,
            Reason::NoAbility,
            Reason::NoMove,
            Reason::NoNature,
            Reason::UnknownName,
            Reason::NoLegalSet,
            Reason::NotCanonical,
            Reason::ShownDenominator,
        ] {
            assert!(!reason.message().is_empty());
        }
        assert_eq!(
            over(CoreError::Overflow(Field::Moves)),
            Fail::Overflow(Field::Moves)
        );
        assert_eq!(
            over(CoreError::NotPorted(crate::view::View::Rows)),
            Fail::Data
        );
    }
}
