//! The world facts reader (ADR-033 section 3, step A2c): a port of `packages/public-state/src/world-facts.ts`
//! (`world-facts/5`). One player's own channel goes in line by line; the facts the scenario world writers need and the
//! shared reader does not track come out as the reference's JSON document.
//!
//! Like the history reader this is the third definition, with the reference's names and step order, the JS text rules
//! shared with [`crate::history`], and fixed capacities that refuse with a typed `CapacityOverflow` (a fallback to the
//! references, never a truncation). The side-condition and field-condition capacities are the sizes of the pinned
//! engine's tables (`field-conditions.<format>.json`, #1592); a test in the std crate ties the constants to the table.
#![allow(
    clippy::struct_excessive_bools,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::collapsible_if,
    clippy::large_enum_variant,
    clippy::large_stack_arrays,
    clippy::large_types_passed_by_value,
    clippy::unused_self,
    clippy::match_same_arms,
    clippy::single_match_else,
    clippy::result_large_err
)]

use core::fmt::Write;

use crate::error::Field;
use crate::fixed::{FixedStr, FixedVec};
pub use crate::history::SeatError;
use crate::history::{
    BOUNDARY, Fail, Id, Name, called_tag, effect_id, ident, js_integer, js_number, key_letter,
    listed, names_position, sort_by, tag, to_id,
};
use crate::json::{JsonWriter, WriteError};
use crate::refusal::Refusal;
use crate::view::View;

/// The format of the derivation, as the reference states it.
pub const FORMAT: &str = "world-facts/5";
/// Positions a side holds.
pub const LETTERS: usize = 3;
/// Side conditions a side holds at once: the engine's table has 23 (`field-conditions`, #1592).
pub const SIDE_CONDITIONS: usize = 23;
/// Pseudo-weathers on the field at once: the engine's table has 9.
pub const FIELD_CONDITIONS: usize = 9;
/// Volatiles a Pokemon holds at once.
pub const VOLATILES: usize = 16;
/// Pokemon names a side's status and move-use tables hold.
pub const ROSTER: usize = 16;
/// Distinct (nickname, move) pairs of a side.
pub const USES: usize = 64;
/// Tags on one line.
pub const TAGS: usize = 8;
/// Side-condition stall guards in one turn.
pub const GUARDS: usize = 8;
/// Turns of one side that saw a faint.
pub const FAINT_TURNS: usize = 16;
/// Partners of one trap.
pub const PARTNERS: usize = 8;

/// The reviewed engine data (`WorldFactsData`); `action_source_ids` hold ids already normalised by `toId`.
#[derive(Clone, Copy, Debug)]
pub struct WorldData<'a> {
    pub stall_moves: &'a [&'a str],
    pub terrains: &'a [&'a str],
    pub swap_side_conditions: &'a [&'a str],
    pub toxic_stage_max: i64,
    pub action_source_ids: &'a [&'a str],
    pub partial_trap_moves: &'a [&'a str],
    pub ally_side_moves: &'a [&'a str],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Code {
    Malformed,
    Unattributable,
    IllusionReplace,
    StallUnresolved,
    ToxicTickUnobserved,
}

impl Code {
    const fn name(self) -> &'static str {
        match self {
            Code::Malformed => "malformed_line",
            Code::Unattributable => "unattributable_line",
            Code::IllusionReplace => "illusion_replace",
            Code::StallUnresolved => "stall_unresolved",
            Code::ToxicTickUnobserved => "toxic_tick_unobserved",
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Bad {
    Code(Code),
    Cap(Field),
}

impl From<Fail> for Bad {
    fn from(fail: Fail) -> Self {
        match fail {
            Fail::Cap(field) => Bad::Cap(field),
            Fail::Code(_) => Bad::Code(Code::Malformed),
        }
    }
}

impl From<crate::error::CoreError> for Bad {
    fn from(error: crate::error::CoreError) -> Self {
        match error {
            crate::error::CoreError::Overflow(field) => Bad::Cap(field),
            crate::error::CoreError::NotPorted(_) => Bad::Code(Code::Malformed),
        }
    }
}

type Res<T = ()> = Result<T, Bad>;

const fn malformed() -> Bad {
    Bad::Code(Code::Malformed)
}

const fn unattributable() -> Bad {
    Bad::Code(Code::Unattributable)
}

fn refusal(bad: Bad, index: usize) -> Refusal {
    match bad {
        Bad::Code(code) => Refusal::new(
            View::WorldFacts,
            "WorldFactsError",
            index,
            format_args!("world-facts: {} at line {}", code.name(), index),
        ),
        Bad::Cap(field) => Refusal::new(
            View::WorldFacts,
            "CapacityOverflow",
            index,
            format_args!("world-facts: capacity {} at line {}", field.name(), index),
        ),
    }
}

/// A line split as the reference does (a `|request|` body is not read: the reader ignores the kind).
struct Parsed<'a> {
    kind: &'a str,
    args: [Option<&'a str>; 4],
    tags: FixedVec<(&'a str, &'a str), TAGS>,
}

impl<'a> Parsed<'a> {
    fn parse(raw: &'a str) -> Res<Self> {
        let body = raw.strip_prefix('|').ok_or_else(malformed)?;
        let (kind, rest) = body
            .split_once('|')
            .map_or((body, None), |(k, r)| (k, Some(r)));
        let mut parsed = Parsed {
            kind,
            args: [None; 4],
            tags: FixedVec::new(),
        };
        if kind == "request" {
            return Ok(parsed);
        }
        let mut count = 0;
        for part in rest.into_iter().flat_map(|r| r.split('|')) {
            if let Some((key, value)) = tag(part) {
                parsed.tags.push(Field::Lines, (key, value))?;
            } else {
                if let Some(slot) = parsed.args.get_mut(count) {
                    *slot = Some(part);
                }
                count += 1;
            }
        }
        Ok(parsed)
    }

    fn arg(&self, index: usize) -> Option<&'a str> {
        self.args.get(index).copied().flatten()
    }

    fn tag(&self, key: &str) -> Option<&'a str> {
        self.tags
            .as_slice()
            .iter()
            .rev()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| *v)
    }

    fn has_tag(&self, key: &str) -> bool {
        self.tags.as_slice().iter().any(|(k, _)| *k == key)
    }
}

// ---- the state ----

/// A source as the channel names it.
#[derive(Clone, Copy, Debug, Default)]
struct Source {
    side: usize,
    name: Name,
}

#[derive(Clone, Copy, Debug, Default)]
struct Began {
    started_turn: i64,
    after_residual: bool,
    source: Option<Source>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Volatile {
    id: Id,
    started_turn: i64,
    after_residual: bool,
    moved_before: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum LockKind {
    #[default]
    MustRecharge,
    TwoTurnMove,
    PartiallyTrapped,
    Trapped,
    Trapper,
}

impl LockKind {
    const fn name(self) -> &'static str {
        match self {
            LockKind::MustRecharge => "mustrecharge",
            LockKind::TwoTurnMove => "twoturnmove",
            LockKind::PartiallyTrapped => "partiallytrapped",
            LockKind::Trapped => "trapped",
            LockKind::Trapper => "trapper",
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Lock {
    kind: LockKind,
    /// The partners of a trap (uids); `None` for a state that has none.
    partners: Option<FixedVec<u32, PARTNERS>>,
}

#[derive(Clone, Copy, Debug)]
struct Occupant {
    uid: u32,
    name: Name,
    switch_turn: i64,
    last_move: Option<Id>,
    stall_count: i64,
    stall_turn: i64,
    volatiles: FixedVec<Volatile, VOLATILES>,
    locks: FixedVec<Lock, 5>,
    move_actions: u32,
    acted_turn: i64,
}

#[derive(Clone, Copy, Debug, Default)]
enum Active {
    #[default]
    Never,
    Empty,
    Held(Occupant),
}

#[derive(Clone, Copy, Debug, Default)]
struct Condition {
    id: Id,
    began: Began,
    layers: i64,
}

#[derive(Clone, Copy, Debug, Default)]
struct Faint {
    turn: i64,
    count: i64,
}

#[derive(Clone, Copy, Debug, Default)]
struct Use {
    name: Name,
    mv: Id,
    count: i64,
}

#[derive(Clone, Copy, Debug)]
struct SideState {
    active: [Active; LETTERS],
    /// The letters in the order they were first set (the reference's `Map` order).
    order: FixedVec<u8, LETTERS>,
    conditions: FixedVec<Condition, SIDE_CONDITIONS>,
    total_fainted: i64,
    faints: FixedVec<Faint, FAINT_TURNS>,
    uses: FixedVec<Use, USES>,
}

impl SideState {
    fn new() -> Self {
        SideState {
            active: [Active::Never; LETTERS],
            order: FixedVec::new(),
            conditions: FixedVec::new(),
            total_fainted: 0,
            faints: FixedVec::new(),
            uses: FixedVec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct MonStatus {
    side: usize,
    name: Name,
    status: FixedStr<16>,
    ticks: i64,
    since: i64,
    tick_at: i64,
}

#[derive(Clone, Copy, Debug, Default)]
struct Pending {
    side: usize,
    letter: usize,
    mv: Id,
}

#[derive(Clone, Copy, Debug, Default)]
struct Guard {
    side: usize,
    id: Id,
}

#[derive(Clone, Copy, Debug, Default)]
struct Field_ {
    id: Id,
    began: Began,
}

/// The reader.
#[derive(Debug)]
pub struct WorldReader<'a> {
    player: usize,
    data: &'a WorldData<'a>,
    guards: FixedVec<Guard, GUARDS>,
    sides: [SideState; 2],
    mons: FixedVec<MonStatus, { 2 * ROSTER }>,
    turn: i64,
    fed: usize,
    blank: i64,
    weather: Option<Field_>,
    terrain: Option<Field_>,
    pseudo: FixedVec<Field_, FIELD_CONDITIONS>,
    mover: Option<Source>,
    upkeep_at: i64,
    pending: Option<Pending>,
    failure: Option<Refusal>,
    next_uid: u32,
}

/// Why a snapshot was not written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactsError {
    /// The reader refused a line (or has a stall unresolved).
    Refused(Refusal),
    /// The writer refused.
    Write(WriteError),
}

impl From<WriteError> for FactsError {
    fn from(error: WriteError) -> Self {
        FactsError::Write(error)
    }
}

fn name_of(text: &str) -> Res<Name> {
    let mut name = Name::new();
    name.write_str(text)
        .map_err(|_| Bad::Cap(Field::Nickname))?;
    Ok(name)
}

impl<'a> WorldReader<'a> {
    /// A reader for `player` (`0` is p1, `1` is p2).
    ///
    /// # Errors
    /// [`SeatError`] for any other seat.
    pub fn new(player: usize, data: &'a WorldData<'a>) -> Result<Self, SeatError> {
        if player > 1 {
            return Err(SeatError);
        }
        Ok(WorldReader {
            player,
            data,
            guards: FixedVec::new(),
            sides: [SideState::new(), SideState::new()],
            mons: FixedVec::new(),
            turn: 0,
            fed: 0,
            blank: -1,
            weather: None,
            terrain: None,
            pseudo: FixedVec::new(),
            mover: None,
            upkeep_at: -1,
            pending: None,
            failure: None,
            next_uid: 0,
        })
    }

    fn index(&self) -> i64 {
        i64::try_from(self.fed).map_or(i64::MAX, |n| n - 1)
    }

    /// Lines fed so far.
    #[must_use]
    pub const fn fed(&self) -> usize {
        self.fed
    }

    /// Read one line. Never fails: a refusal is kept for [`WorldReader::write_facts`].
    pub fn feed(&mut self, raw: &str) {
        let index = self.fed;
        self.fed += 1;
        if self.failure.is_some() {
            return;
        }
        let result = Parsed::parse(raw).and_then(|line| self.line(&line));
        if let Err(bad) = result {
            self.failure = Some(refusal(bad, index));
        }
    }

    // ---- accessors (no indexing: the core is panic-free) ----

    fn active(&self, side: usize, letter: usize) -> Option<&Active> {
        self.sides.get(side)?.active.get(letter)
    }

    fn occupant(&self, side: usize, letter: usize) -> Option<&Occupant> {
        match self.active(side, letter)? {
            Active::Held(o) => Some(o),
            _ => None,
        }
    }

    fn occupant_mut(&mut self, side: usize, letter: usize) -> Option<&mut Occupant> {
        match self.sides.get_mut(side)?.active.get_mut(letter)? {
            Active::Held(o) => Some(o),
            _ => None,
        }
    }

    fn has_position(&self, side: usize, letter: usize) -> bool {
        !matches!(self.active(side, letter), None | Some(Active::Never))
    }

    fn set_active(&mut self, side: usize, letter: usize, value: Active) -> Res {
        let known = self.has_position(side, letter);
        if let Some(state) = self.sides.get_mut(side) {
            if !known {
                state
                    .order
                    .push(Field::Roster, u8::try_from(letter).unwrap_or(0))?;
            }
            if let Some(slot) = state.active.get_mut(letter) {
                *slot = value;
            }
        }
        Ok(())
    }

    fn find_uid(&self, uid: u32) -> Option<(usize, usize)> {
        for side in 0..2 {
            for letter in 0..LETTERS {
                if self.occupant(side, letter).is_some_and(|o| o.uid == uid) {
                    return Some((side, letter));
                }
            }
        }
        None
    }

    fn ident_checked<'t>(&self, text: Option<&'t str>) -> Res<crate::history::Ident<'t>> {
        text.and_then(ident).ok_or_else(unattributable)
    }

    /// `#occupant`: the Pokemon at the position a field names, or the reference's refusal.
    fn occupant_at(&self, text: Option<&str>) -> Res<(usize, usize)> {
        let found = self.ident_checked(text)?;
        let letter = found.letter.ok_or_else(unattributable)?;
        self.occupant(found.side, letter)
            .ok_or_else(unattributable)?;
        Ok((found.side, letter))
    }

    /// The occupant a `|cant|`-style field names, `None` when it names none (no refusal).
    fn quiet_at(&self, text: Option<&str>) -> Option<(usize, usize)> {
        let found = ident(text?)?;
        let letter = found.letter?;
        self.occupant(found.side, letter)?;
        Some((found.side, letter))
    }

    fn residual_ran(&self) -> bool {
        self.turn == 0 || self.upkeep_at == self.turn
    }

    fn mon_index(&self, side: usize, name: &str) -> Option<usize> {
        self.mons
            .as_slice()
            .iter()
            .position(|m| m.side == side && m.name.as_str() == name)
    }

    fn source_of(&self, line: &Parsed<'_>) -> Res<Option<Source>> {
        let Some(of) = line.tag("of") else {
            return Ok(self.mover);
        };
        match ident(of) {
            None => Ok(self.mover),
            Some(found) => Ok(Some(Source {
                side: found.side,
                name: name_of(found.name)?,
            })),
        }
    }

    fn in_play(&self, uid: u32) -> bool {
        self.find_uid(uid).is_some()
    }

    // ---- the line ----

    fn line(&mut self, line: &Parsed<'_>) -> Res {
        self.resolve_stall(line)?;
        match line.kind {
            "" => self.blank = self.index(),
            "turn" => {
                let n = line
                    .arg(0)
                    .and_then(js_number)
                    .and_then(js_integer)
                    .ok_or_else(malformed)?;
                if n < self.turn {
                    return Err(malformed());
                }
                self.turn = n;
                self.guards.clear();
            }
            "switch" | "drag" => self.switch_in(line.arg(0))?,
            "swap" => self.swap(line.arg(0), line.arg(1))?,
            "replace" => return Err(Bad::Code(Code::IllusionReplace)),
            "faint" => self.faint(line.arg(0))?,
            "move" => self.move_line(line)?,
            "cant" => {
                self.cant(line.arg(0));
                let kind = if line.arg(1) == Some("recharge") {
                    LockKind::MustRecharge
                } else {
                    LockKind::TwoTurnMove
                };
                self.unlock(line.arg(0), kind);
            }
            "-mustrecharge" => self.lock(line.arg(0), LockKind::MustRecharge)?,
            "-prepare" => {
                if !line.has_tag("premajor") {
                    self.lock(line.arg(0), LockKind::TwoTurnMove)?;
                }
            }
            "-activate" => self.activate(line)?,
            "-start" => self.volatile_start(line.arg(0), line.arg(1))?,
            "-end" => {
                self.volatile_end(line.arg(0), line.arg(1))?;
                if line.has_tag("partiallytrapped") {
                    self.unlock(line.arg(0), LockKind::PartiallyTrapped);
                }
            }
            "-status" => self.status(line.arg(0), line.arg(1))?,
            "-curestatus" => self.cure(line.arg(0))?,
            "-cureteam" => self.cure_team(line.arg(0))?,
            "-damage" | "-heal" => self.hp(line)?,
            "upkeep" => self.upkeep()?,
            "-weather" => self.set_weather(line)?,
            "-fieldstart" => self.field_start(line.arg(0), line)?,
            "-fieldend" => self.field_end(line.arg(0))?,
            "-sidestart" => self.side_start(line.arg(0), line.arg(1), line)?,
            "-sideend" => {
                let side = self.ident_checked(line.arg(0))?.side;
                let id = effect_id(line.arg(1).unwrap_or(""))?;
                if let Some(state) = self.sides.get_mut(side) {
                    state.conditions.remove_where(|c| c.id == id);
                }
            }
            "-swapsideconditions" => self.swap_side_conditions()?,
            _ => {}
        }
        Ok(())
    }

    fn swap_side_conditions(&mut self) -> Res {
        for id in self.data.swap_side_conditions {
            let mut key = Id::new();
            key.write_str(id)
                .map_err(|_| Bad::Cap(Field::SideConditions))?;
            let one = self.find_condition(0, &key);
            let two = self.find_condition(1, &key);
            for side in 0..2 {
                if let Some(state) = self.sides.get_mut(side) {
                    state.conditions.remove_where(|c| c.id == key);
                }
            }
            if let (Some(b), Some(state)) = (two, self.sides.get_mut(0)) {
                state.conditions.push(Field::SideConditions, b)?;
            }
            if let (Some(a), Some(state)) = (one, self.sides.get_mut(1)) {
                state.conditions.push(Field::SideConditions, a)?;
            }
        }
        Ok(())
    }

    fn find_condition(&self, side: usize, id: &Id) -> Option<Condition> {
        self.sides
            .get(side)?
            .conditions
            .as_slice()
            .iter()
            .find(|c| c.id == *id)
            .copied()
    }

    // ---- stalling ----

    fn resolve_stall(&mut self, line: &Parsed<'_>) -> Res {
        if line.kind == "-singleturn" {
            let side = line.arg(0).and_then(ident).map(|i| i.side);
            let second = line.arg(1).unwrap_or("");
            let shown = to_id(second.strip_prefix("move: ").unwrap_or(second))?;
            if let Some(side) = side {
                // The reference's `Set` of `side:move`: a repeated guard is one.
                let known = self
                    .guards
                    .as_slice()
                    .iter()
                    .any(|g| g.side == side && g.id == shown);
                if listed(self.data.ally_side_moves, shown.as_str()) && !known {
                    self.guards.push(Field::Moves, Guard { side, id: shown })?;
                }
            }
        }
        let Some(pending) = self.pending else {
            return Ok(());
        };
        let mine = line
            .arg(0)
            .is_some_and(|t| names_position(t, pending.side, Some(pending.letter)));
        let present = self.occupant(pending.side, pending.letter).is_some();
        if (line.kind == "-singleturn" || line.kind == "-fail") && mine && present {
            self.pending = None;
            if line.kind == "-fail" {
                if let Some(o) = self.occupant_mut(pending.side, pending.letter) {
                    o.stall_count = 0;
                    o.stall_turn = -1;
                }
            } else {
                self.stall_succeeded(pending.side, pending.letter);
            }
        } else if BOUNDARY.contains(&line.kind) {
            let guarded = listed(self.data.ally_side_moves, pending.mv.as_str())
                && self
                    .guards
                    .as_slice()
                    .iter()
                    .any(|g| g.side == pending.side && g.id == pending.mv);
            let silent = self
                .occupant(pending.side, pending.letter)
                .is_some_and(|o| o.stall_turn == self.turn || guarded);
            if silent {
                self.pending = None;
                self.stall_succeeded(pending.side, pending.letter);
            } else {
                return Err(Bad::Code(Code::StallUnresolved));
            }
        }
        Ok(())
    }

    fn stall_succeeded(&mut self, side: usize, letter: usize) {
        let turn = self.turn;
        if let Some(o) = self.occupant_mut(side, letter) {
            o.stall_count = if o.stall_turn >= turn - 1 {
                o.stall_count + 1
            } else {
                1
            };
            o.stall_turn = turn;
        }
    }

    // ---- positions and moves ----

    fn switch_in(&mut self, text: Option<&str>) -> Res {
        let reference = self.ident_checked(text)?;
        let letter = reference.letter.ok_or_else(unattributable)?;
        let name = name_of(reference.name)?;
        let uid = self.next_uid;
        self.next_uid += 1;
        let occupant = Occupant {
            uid,
            name,
            switch_turn: self.turn,
            last_move: None,
            stall_count: 0,
            stall_turn: -1,
            volatiles: FixedVec::new(),
            locks: FixedVec::new(),
            move_actions: 0,
            acted_turn: -1,
        };
        self.set_active(reference.side, letter, Active::Held(occupant))?;
        if let Some(at) = self.mon_index(reference.side, reference.name) {
            if let Some(status) = self.mons.get_mut(at) {
                if status.status.as_str() == "tox" {
                    status.ticks = 0;
                    status.tick_at = -1;
                }
            }
        }
        Ok(())
    }

    fn swap(&mut self, text: Option<&str>, target: Option<&str>) -> Res {
        let reference = self.ident_checked(text)?;
        let to = target
            .and_then(js_number)
            .and_then(js_integer)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| *n < LETTERS);
        let (Some(letter), Some(to)) = (reference.letter, to) else {
            return Err(unattributable());
        };
        if !self.has_position(reference.side, letter) || !self.has_position(reference.side, to) {
            return Err(unattributable());
        }
        let side = reference.side;
        let one = self.active(side, letter).copied().unwrap_or(Active::Empty);
        let other = self.active(side, to).copied().unwrap_or(Active::Empty);
        self.set_active(side, letter, other)?;
        self.set_active(side, to, one)?;
        Ok(())
    }

    fn faint(&mut self, text: Option<&str>) -> Res {
        let reference = self.ident_checked(text)?;
        let letter = reference.letter.ok_or_else(unattributable)?;
        if !self.has_position(reference.side, letter) {
            return Err(unattributable());
        }
        self.set_active(reference.side, letter, Active::Empty)?;
        let turn = self.turn;
        if let Some(state) = self.sides.get_mut(reference.side) {
            state.total_fainted += 1;
            match state
                .faints
                .as_mut_slice()
                .iter_mut()
                .find(|f| f.turn == turn)
            {
                Some(f) => f.count += 1,
                None => state.faints.push(Field::Roster, Faint { turn, count: 1 })?,
            }
        }
        let gone = reference.name;
        self.mons
            .remove_where(|m| m.side == reference.side && m.name.as_str() == gone);
        Ok(())
    }

    fn move_line(&mut self, line: &Parsed<'_>) -> Res {
        let (side, letter) = self.occupant_at(line.arg(0))?;
        let mv = to_id(line.arg(1).unwrap_or(""))?;
        if mv.is_empty() {
            return Err(malformed());
        }
        let name = self
            .occupant(side, letter)
            .map(|o| o.name)
            .unwrap_or_default();
        self.mover = Some(Source { side, name });
        let from = line.tag("from");
        let turn = self.turn;
        if from.is_none() || from == Some("lockedmove") {
            if let Some(o) = self.occupant_mut(side, letter) {
                o.locks.remove_where(|l| l.kind == LockKind::TwoTurnMove);
            }
        }
        if let Some(f) = from.filter(|f| called_tag(f)) {
            if listed(self.data.action_source_ids, to_id(f)?.as_str()) {
                if let Some(o) = self.occupant_mut(side, letter) {
                    o.move_actions += 1;
                    o.acted_turn = turn;
                    o.last_move = Some(mv);
                }
            }
            return Ok(());
        }
        if let Some(o) = self.occupant_mut(side, letter) {
            o.last_move = Some(mv);
            o.move_actions += 1;
            o.acted_turn = turn;
        }
        if let Some(state) = self.sides.get_mut(side) {
            match state
                .uses
                .as_mut_slice()
                .iter_mut()
                .find(|u| u.name == name && u.mv == mv)
            {
                Some(u) => u.count += 1,
                None => state.uses.push(Field::Moves, Use { name, mv, count: 1 })?,
            }
        }
        if listed(self.data.stall_moves, mv.as_str()) {
            self.pending = Some(Pending { side, letter, mv });
        }
        Ok(())
    }

    /// A move action that ended in a `cant` or a confusion self-hit (the engine counted it as run).
    fn cant(&mut self, text: Option<&str>) {
        let turn = self.turn;
        if let Some((side, letter)) = self.quiet_at(text) {
            if let Some(o) = self.occupant_mut(side, letter) {
                o.move_actions += 1;
                o.acted_turn = turn;
            }
        }
    }

    fn lock(&mut self, text: Option<&str>, kind: LockKind) -> Res {
        let (side, letter) = self.occupant_at(text)?;
        if let Some(o) = self.occupant_mut(side, letter) {
            set_lock(&mut o.locks, kind, None)?;
        }
        Ok(())
    }

    fn unlock(&mut self, text: Option<&str>, kind: LockKind) {
        if let Some((side, letter)) = self.quiet_at(text) {
            if let Some(o) = self.occupant_mut(side, letter) {
                o.locks.remove_where(|l| l.kind == kind);
            }
        }
    }

    fn trap(&mut self, holder: (usize, usize), kind: LockKind, partner: u32) -> Res {
        if let Some(o) = self.occupant_mut(holder.0, holder.1) {
            let mut partners = o
                .locks
                .as_slice()
                .iter()
                .find(|l| l.kind == kind)
                .and_then(|l| l.partners)
                .unwrap_or_default();
            // `-activate|trapped` repeats on every refused switch: the same partner is one partner.
            if !partners.as_slice().contains(&partner) {
                partners.push(Field::Volatiles, partner)?;
            }
            set_lock(&mut o.locks, kind, Some(partners))?;
        }
        Ok(())
    }

    fn activate(&mut self, line: &Parsed<'_>) -> Res {
        let second = line.arg(1);
        let effect = effect_id(second.unwrap_or(""))?;
        let trapped = effect.as_str() == "trapped";
        let partial = second.is_some_and(|t| t.starts_with("move: "))
            && listed(self.data.partial_trap_moves, effect.as_str());
        if !trapped && !partial {
            return Ok(());
        }
        let holder = self.occupant_at(line.arg(0))?;
        let reference = match line.tag("of") {
            None => self.mover,
            Some(of) => match ident(of) {
                None => None,
                Some(found) => Some(Source {
                    side: found.side,
                    name: name_of(found.name)?,
                }),
            },
        };
        let trapper = reference.and_then(|r| self.first_named(r.side, r.name));
        let Some(trapper) = trapper else {
            return Err(unattributable());
        };
        let holder_uid = self.occupant(holder.0, holder.1).map_or(0, |o| o.uid);
        let trapper_uid = self.occupant(trapper.0, trapper.1).map_or(0, |o| o.uid);
        if trapped {
            self.trap(holder, LockKind::Trapped, trapper_uid)?;
            self.trap(trapper, LockKind::Trapper, holder_uid)?;
        } else {
            self.trap(holder, LockKind::PartiallyTrapped, trapper_uid)?;
        }
        Ok(())
    }

    /// The first occupant of a side (in the order the positions were first set) with this nickname.
    fn first_named(&self, side: usize, name: Name) -> Option<(usize, usize)> {
        let state = self.sides.get(side)?;
        for letter in state.order.as_slice() {
            let letter = usize::from(*letter);
            if self.occupant(side, letter).is_some_and(|o| o.name == name) {
                return Some((side, letter));
            }
        }
        None
    }

    fn volatile_start(&mut self, text: Option<&str>, name: Option<&str>) -> Res {
        let reference = self.ident_checked(text)?;
        let id = effect_id(name.unwrap_or(""))?;
        if id.is_empty() {
            return Err(malformed());
        }
        let started = (self.turn, self.residual_ran());
        let turn = self.turn;
        if let Some(letter) = reference.letter {
            if let Some(o) = self.occupant_mut(reference.side, letter) {
                if !o.volatiles.as_slice().iter().any(|v| v.id == id) {
                    let moved_before = o.acted_turn == turn;
                    o.volatiles.push(
                        Field::Volatiles,
                        Volatile {
                            id,
                            started_turn: started.0,
                            after_residual: started.1,
                            moved_before,
                        },
                    )?;
                }
            }
        }
        Ok(())
    }

    fn volatile_end(&mut self, text: Option<&str>, name: Option<&str>) -> Res {
        let reference = self.ident_checked(text)?;
        let id = effect_id(name.unwrap_or(""))?;
        if let Some(letter) = reference.letter {
            if let Some(o) = self.occupant_mut(reference.side, letter) {
                o.volatiles.remove_where(|v| v.id == id);
            }
        }
        Ok(())
    }

    // ---- status and residual ----

    fn status(&mut self, text: Option<&str>, status: Option<&str>) -> Res {
        let reference = self.ident_checked(text)?;
        let name = name_of(reference.name)?;
        let mut text = FixedStr::<16>::new();
        text.write_str(status.unwrap_or(""))
            .map_err(|_| Bad::Cap(Field::Derived))?;
        let entry = MonStatus {
            side: reference.side,
            name,
            status: text,
            ticks: 0,
            since: self.index(),
            tick_at: -1,
        };
        match self.mon_index(reference.side, reference.name) {
            Some(at) => {
                if let Some(slot) = self.mons.get_mut(at) {
                    *slot = entry;
                }
            }
            None => self.mons.push(Field::Roster, entry)?,
        }
        Ok(())
    }

    fn cure(&mut self, text: Option<&str>) -> Res {
        let reference = self.ident_checked(text)?;
        let name = name_of(reference.name).unwrap_or_default();
        self.mons
            .remove_where(|m| m.side == reference.side && m.name == name);
        Ok(())
    }

    fn cure_team(&mut self, text: Option<&str>) -> Res {
        let side = self.ident_checked(text)?.side;
        self.mons.remove_where(|m| m.side == side);
        Ok(())
    }

    fn hp(&mut self, line: &Parsed<'_>) -> Res {
        let from = line.tag("from");
        if line.kind == "-damage" && from == Some("confusion") {
            self.cant(line.arg(0));
        }
        let poison = if line.kind == "-damage" {
            from == Some("psn")
        } else {
            from == Some("ability: Poison Heal")
        };
        if !poison {
            return Ok(());
        }
        let reference = self.ident_checked(line.arg(0))?;
        let index = self.index();
        let max = self.data.toxic_stage_max;
        if let Some(at) = self.mon_index(reference.side, reference.name) {
            if let Some(status) = self.mons.get_mut(at) {
                if status.status.as_str() == "tox" {
                    status.ticks = max.min(status.ticks + 1);
                    status.tick_at = index;
                }
            }
        }
        Ok(())
    }

    fn upkeep(&mut self) -> Res {
        self.upkeep_at = self.turn;
        for side in 0..2 {
            for letter in 0..LETTERS {
                let Some(o) = self.occupant(side, letter) else {
                    continue;
                };
                let found = self.mon_index(side, o.name.as_str());
                let Some(status) = found.and_then(|at| self.mons.get(at)) else {
                    continue;
                };
                if status.status.as_str() == "tox"
                    && status.since < self.blank
                    && status.tick_at < self.blank
                {
                    return Err(Bad::Code(Code::ToxicTickUnobserved));
                }
            }
        }
        Ok(())
    }

    // ---- the field ----

    fn began(&self, line: &Parsed<'_>) -> Res<Began> {
        Ok(Began {
            started_turn: self.turn,
            after_residual: self.residual_ran(),
            source: self.source_of(line)?,
        })
    }

    fn set_weather(&mut self, line: &Parsed<'_>) -> Res {
        if line.has_tag("upkeep") {
            return Ok(());
        }
        let id = to_id(line.arg(0).unwrap_or(""))?;
        self.weather = if id.as_str() == "none" || id.is_empty() {
            None
        } else {
            Some(Field_ {
                id,
                began: self.began(line)?,
            })
        };
        Ok(())
    }

    fn field_start(&mut self, text: Option<&str>, line: &Parsed<'_>) -> Res {
        let id = effect_id(text.unwrap_or(""))?;
        if id.is_empty() {
            return Err(malformed());
        }
        let entry = Field_ {
            id,
            began: self.began(line)?,
        };
        if listed(self.data.terrains, id.as_str()) {
            self.terrain = Some(entry);
        } else if let Some(slot) = self.pseudo.as_mut_slice().iter_mut().find(|f| f.id == id) {
            *slot = entry;
        } else {
            self.pseudo.push(Field::FieldConditions, entry)?;
        }
        Ok(())
    }

    fn field_end(&mut self, text: Option<&str>) -> Res {
        let id = effect_id(text.unwrap_or(""))?;
        if listed(self.data.terrains, id.as_str()) {
            if self.terrain.as_ref().is_some_and(|t| t.id == id) {
                self.terrain = None;
            }
        } else {
            self.pseudo.remove_where(|f| f.id == id);
        }
        Ok(())
    }

    fn side_start(&mut self, text: Option<&str>, name: Option<&str>, line: &Parsed<'_>) -> Res {
        let id = effect_id(name.unwrap_or(""))?;
        if id.is_empty() {
            return Err(malformed());
        }
        let side = self.ident_checked(text)?.side;
        let known = self.sides.get_mut(side).and_then(|state| {
            state
                .conditions
                .as_mut_slice()
                .iter_mut()
                .find(|c| c.id == id)
        });
        if let Some(known) = known {
            known.layers += 1;
            return Ok(());
        }
        // The source is read only for a condition that is new, as the reference does.
        let began = self.began(line)?;
        if let Some(state) = self.sides.get_mut(side) {
            state.conditions.push(
                Field::SideConditions,
                Condition {
                    id,
                    began,
                    layers: 1,
                },
            )?;
        }
        Ok(())
    }

    // ---- the facts ----

    /// The facts after the lines fed so far, as the reference's JSON document.
    ///
    /// # Errors
    /// [`FactsError::Refused`] with the reference's refusal (the first refusal, or an unresolved stall), or the
    /// writer's error.
    pub fn write_facts<W: Write>(&self, w: &mut JsonWriter<'_, W>) -> Result<(), FactsError> {
        if let Some(refusal) = self.failure {
            return Err(FactsError::Refused(refusal));
        }
        if self.pending.is_some() {
            let at = usize::try_from(self.index()).unwrap_or(0);
            return Err(FactsError::Refused(refusal(
                Bad::Code(Code::StallUnresolved),
                at,
            )));
        }
        let opposing = 1 - self.player;
        w.begin_object()?;
        w.key("field_conditions")?;
        w.begin_object()?;
        let mut order = [0_usize; FIELD_CONDITIONS];
        let n = self.pseudo.len();
        for (k, cell) in order.iter_mut().enumerate().take(n) {
            *cell = k;
        }
        sort_by(order.get_mut(..n).unwrap_or(&mut []), |a, b| {
            let id = |at: &usize| self.pseudo.get(*at).map_or("", |f| f.id.as_str());
            id(a).encode_utf16().cmp(id(b).encode_utf16())
        });
        for at in order.iter().take(n) {
            let Some(f) = self.pseudo.get(*at) else {
                continue;
            };
            w.key(f.id.as_str())?;
            w.begin_object()?;
            w.key("after_residual")?;
            w.boolean(f.began.after_residual)?;
            w.key("source")?;
            self.write_source(w, f.began.source.as_ref())?;
            w.key("started_turn")?;
            w.integer(f.began.started_turn)?;
            w.end_object()?;
        }
        w.end_object()?;
        w.key("opponent")?;
        self.write_side(w, opposing)?;
        w.key("own")?;
        self.write_side(w, self.player)?;
        w.key("terrain")?;
        self.write_field(w, self.terrain.as_ref())?;
        w.key("turn")?;
        w.integer(self.turn)?;
        w.key("weather")?;
        self.write_field(w, self.weather.as_ref())?;
        w.key("world_facts_format")?;
        w.string(FORMAT)?;
        w.end_object()?;
        Ok(())
    }

    fn write_field<W: Write>(
        &self,
        w: &mut JsonWriter<'_, W>,
        field: Option<&Field_>,
    ) -> Result<(), FactsError> {
        let Some(f) = field else {
            w.null()?;
            return Ok(());
        };
        w.begin_object()?;
        w.key("after_residual")?;
        w.boolean(f.began.after_residual)?;
        w.key("id")?;
        w.string(f.id.as_str())?;
        w.key("source")?;
        self.write_source(w, f.began.source.as_ref())?;
        w.key("started_turn")?;
        w.integer(f.began.started_turn)?;
        w.end_object()?;
        Ok(())
    }

    fn write_source<W: Write>(
        &self,
        w: &mut JsonWriter<'_, W>,
        source: Option<&Source>,
    ) -> Result<(), FactsError> {
        let Some(s) = source else {
            w.null()?;
            return Ok(());
        };
        w.begin_object()?;
        w.key("name")?;
        w.string(s.name.as_str())?;
        w.key("side")?;
        w.string(if s.side == self.player {
            "own"
        } else {
            "opponent"
        })?;
        w.end_object()?;
        Ok(())
    }

    fn write_side<W: Write>(
        &self,
        w: &mut JsonWriter<'_, W>,
        side: usize,
    ) -> Result<(), FactsError> {
        let Some(state) = self.sides.get(side) else {
            return Err(FactsError::Write(WriteError::State));
        };
        w.begin_object()?;
        w.key("active")?;
        w.begin_object()?;
        for (letter, active) in state.active.iter().enumerate() {
            let key = key_letter(letter);
            match active {
                Active::Never => {}
                Active::Empty => {
                    w.key(key.as_str())?;
                    w.null()?;
                }
                Active::Held(o) => {
                    w.key(key.as_str())?;
                    self.write_occupant(w, side, o)?;
                }
            }
        }
        w.end_object()?;
        w.key("conditions")?;
        w.begin_object()?;
        let mut order = [0_usize; SIDE_CONDITIONS];
        let n = state.conditions.len();
        for (k, cell) in order.iter_mut().enumerate().take(n) {
            *cell = k;
        }
        sort_by(order.get_mut(..n).unwrap_or(&mut []), |a, b| {
            let id = |at: &usize| state.conditions.get(*at).map_or("", |c| c.id.as_str());
            id(a).encode_utf16().cmp(id(b).encode_utf16())
        });
        for at in order.iter().take(n) {
            let Some(c) = state.conditions.get(*at) else {
                continue;
            };
            w.key(c.id.as_str())?;
            w.begin_object()?;
            w.key("after_residual")?;
            w.boolean(c.began.after_residual)?;
            w.key("layers")?;
            w.integer(c.layers)?;
            w.key("source")?;
            self.write_source(w, c.began.source.as_ref())?;
            w.key("started_turn")?;
            w.integer(c.began.started_turn)?;
            w.end_object()?;
        }
        w.end_object()?;
        let fainted = |turn: i64| {
            state
                .faints
                .as_slice()
                .iter()
                .any(|f| f.turn == turn && f.count > 0)
        };
        w.key("fainted_last_turn")?;
        w.boolean(fainted(self.turn - 1))?;
        w.key("fainted_this_turn")?;
        w.boolean(fainted(self.turn))?;
        w.key("move_uses")?;
        w.begin_object()?;
        // names, then each name's moves, both in UTF-16 order
        let mut names = [0_usize; USES];
        let mut count = 0;
        for (k, u) in state.uses.as_slice().iter().enumerate() {
            let seen = state
                .uses
                .as_slice()
                .iter()
                .take(k)
                .any(|p| p.name == u.name);
            if !seen {
                if let Some(cell) = names.get_mut(count) {
                    *cell = k;
                }
                count += 1;
            }
        }
        sort_by(names.get_mut(..count).unwrap_or(&mut []), |a, b| {
            let name = |at: &usize| state.uses.get(*at).map_or("", |u| u.name.as_str());
            name(a).encode_utf16().cmp(name(b).encode_utf16())
        });
        for first in names.iter().take(count) {
            let Some(head) = state.uses.get(*first) else {
                continue;
            };
            w.key(head.name.as_str())?;
            w.begin_object()?;
            let mut moves = [0_usize; USES];
            let mut m = 0;
            for (k, u) in state.uses.as_slice().iter().enumerate() {
                if u.name == head.name {
                    if let Some(cell) = moves.get_mut(m) {
                        *cell = k;
                    }
                    m += 1;
                }
            }
            sort_by(moves.get_mut(..m).unwrap_or(&mut []), |a, b| {
                let id = |at: &usize| state.uses.get(*at).map_or("", |u| u.mv.as_str());
                id(a).encode_utf16().cmp(id(b).encode_utf16())
            });
            for at in moves.iter().take(m) {
                let Some(u) = state.uses.get(*at) else {
                    continue;
                };
                w.key(u.mv.as_str())?;
                w.integer(u.count)?;
            }
            w.end_object()?;
        }
        w.end_object()?;
        w.key("total_fainted")?;
        w.integer(state.total_fainted)?;
        w.end_object()?;
        Ok(())
    }

    fn write_occupant<W: Write>(
        &self,
        w: &mut JsonWriter<'_, W>,
        side: usize,
        o: &Occupant,
    ) -> Result<(), FactsError> {
        w.begin_object()?;
        w.key("active_turns")?;
        w.integer(self.turn - o.switch_turn)?;
        w.key("last_move")?;
        match &o.last_move {
            Some(m) => w.string(m.as_str())?,
            None => w.null()?,
        }
        w.key("locks")?;
        w.begin_array()?;
        let mut live = [0_usize; 5];
        let mut n = 0;
        for (k, lock) in o.locks.as_slice().iter().enumerate() {
            let holds = match &lock.partners {
                None => true,
                Some(partners) => partners.as_slice().iter().any(|uid| self.in_play(*uid)),
            };
            if holds {
                if let Some(cell) = live.get_mut(n) {
                    *cell = k;
                }
                n += 1;
            }
        }
        sort_by(live.get_mut(..n).unwrap_or(&mut []), |a, b| {
            let name = |at: &usize| o.locks.get(*at).map_or("", |l| l.kind.name());
            name(a).encode_utf16().cmp(name(b).encode_utf16())
        });
        for at in live.iter().take(n) {
            if let Some(lock) = o.locks.get(*at) {
                w.string(lock.kind.name())?;
            }
        }
        w.end_array()?;
        w.key("move_actions")?;
        w.integer(i64::from(o.move_actions))?;
        w.key("name")?;
        w.string(o.name.as_str())?;
        w.key("protect_streak")?;
        w.integer(if o.stall_turn >= self.turn - 1 {
            o.stall_count
        } else {
            0
        })?;
        w.key("toxic_ticks")?;
        let status = self
            .mon_index(side, o.name.as_str())
            .and_then(|at| self.mons.get(at))
            .filter(|s| s.status.as_str() == "tox");
        match status {
            Some(s) => w.integer(s.ticks)?,
            None => w.null()?,
        }
        w.key("volatiles")?;
        w.begin_object()?;
        let mut order = [0_usize; VOLATILES];
        let n = o.volatiles.len();
        for (k, cell) in order.iter_mut().enumerate().take(n) {
            *cell = k;
        }
        sort_by(order.get_mut(..n).unwrap_or(&mut []), |a, b| {
            let id = |at: &usize| o.volatiles.get(*at).map_or("", |v| v.id.as_str());
            id(a).encode_utf16().cmp(id(b).encode_utf16())
        });
        for at in order.iter().take(n) {
            let Some(v) = o.volatiles.get(*at) else {
                continue;
            };
            w.key(v.id.as_str())?;
            w.begin_object()?;
            w.key("after_residual")?;
            w.boolean(v.after_residual)?;
            w.key("moved_before")?;
            w.boolean(v.moved_before)?;
            w.key("started_turn")?;
            w.integer(v.started_turn)?;
            w.end_object()?;
        }
        w.end_object()?;
        w.end_object()?;
        Ok(())
    }
}

/// Set (or replace) the lock of `kind`.
fn set_lock(
    locks: &mut FixedVec<Lock, 5>,
    kind: LockKind,
    partners: Option<FixedVec<u32, PARTNERS>>,
) -> Res {
    let entry = Lock { kind, partners };
    match locks.as_mut_slice().iter_mut().find(|l| l.kind == kind) {
        Some(slot) => *slot = entry,
        None => locks.push(Field::Volatiles, entry)?,
    }
    Ok(())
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
    use std::string::String;
    use std::vec::Vec;

    const DATA: WorldData<'static> = WorldData {
        stall_moves: &["protect"],
        terrains: &["grassyterrain"],
        swap_side_conditions: &["spikes"],
        toxic_stage_max: 15,
        action_source_ids: &[],
        partial_trap_moves: &["firespin"],
        ally_side_moves: &["quickguard", "wideguard"],
    };

    fn lines(list: &[&str]) -> Vec<String> {
        list.iter().map(|l| String::from(*l)).collect()
    }

    /// The facts JSON after `list`, or the reader's refusal.
    fn facts(data: &WorldData<'_>, list: &[String]) -> Result<String, Refusal> {
        let mut reader = WorldReader::new(0, data).unwrap();
        for line in list {
            reader.feed(line);
        }
        let mut out = String::new();
        let result = {
            let mut writer = JsonWriter::new(&mut out);
            reader
                .write_facts(&mut writer)
                .and_then(|()| writer.finish().map_err(FactsError::Write))
        };
        match result {
            Ok(()) => Ok(out),
            Err(FactsError::Refused(refusal)) => Err(refusal),
            Err(FactsError::Write(error)) => panic!("writer: {error:?}"),
        }
    }

    /// The reader refuses with a `CapacityOverflow` at line `at`.
    fn overflows(data: &WorldData<'_>, list: &[String], at: usize) {
        let refusal = facts(data, list).unwrap_err();
        assert_eq!(refusal.class, "CapacityOverflow", "{refusal}");
        assert_eq!(refusal.line, at, "{refusal}");
    }

    #[test]
    fn a_seat_beyond_p2_is_refused() {
        assert!(matches!(WorldReader::new(2, &DATA), Err(SeatError)));
        assert!(WorldReader::new(1, &DATA).is_ok());
    }

    #[test]
    fn nine_tags_on_one_line_overflow() {
        let tagged = "|-weather|Rain|[a]1|[b]2|[c]3|[d]4|[e]5|[f]6|[g]7|[h]8|[i]9";
        let mut list = lines(&["|switch|p1a: A|x"]);
        list.push(String::from(tagged));
        overflow_at(&list, 1);
    }

    fn overflow_at(list: &[String], at: usize) {
        overflows(&DATA, list, at);
    }

    #[test]
    fn a_nickname_beyond_the_capacity_overflows() {
        let list = [format!("|switch|p1a: {}|x", "n".repeat(65))];
        overflow_at(&list, 0);
    }

    #[test]
    fn a_status_text_beyond_the_capacity_overflows() {
        let list = [format!("|-status|p1a: A|{}", "s".repeat(17))];
        overflow_at(&list, 0);
    }

    #[test]
    fn seventeen_turns_of_faints_overflow() {
        let mut list = lines(&["|switch|p1a: A|x"]);
        for turn in 1..=17 {
            list.push(format!("|turn|{turn}"));
            list.push(String::from("|faint|p1a: A"));
            list.push(String::from("|switch|p1a: A|x"));
        }
        overflow_at(&list, 50);
    }

    #[test]
    fn sixty_five_distinct_moves_overflow_the_use_table() {
        let mut list = lines(&["|switch|p1a: A|x"]);
        for k in 0..65 {
            list.push(format!("|move|p1a: A|m{k}|p2a: B"));
        }
        overflow_at(&list, 65);
    }

    #[test]
    fn seventeen_volatiles_overflow() {
        let mut list = lines(&["|switch|p1a: A|x"]);
        for k in 0..17 {
            list.push(format!("|-start|p1a: A|x{k}"));
        }
        overflow_at(&list, 17);
    }

    #[test]
    fn thirty_three_statuses_overflow_the_roster() {
        let mut list = Vec::new();
        for k in 0..33 {
            list.push(format!("|-status|p1a: N{k}|brn"));
        }
        overflow_at(&list, 32);
    }

    #[test]
    fn ten_pseudo_weathers_overflow() {
        let mut list = Vec::new();
        for k in 0..10 {
            list.push(format!("|-fieldstart|f{k}"));
        }
        overflow_at(&list, 9);
    }

    #[test]
    fn twenty_four_side_conditions_overflow() {
        let mut list = Vec::new();
        for k in 0..24 {
            list.push(format!("|-sidestart|p1: A|s{k}"));
        }
        overflow_at(&list, 23);
    }

    #[test]
    fn a_swap_into_a_full_side_overflows_either_way() {
        for (full, other) in [("p1", "p2"), ("p2", "p1")] {
            let mut list = Vec::new();
            for k in 0..23 {
                list.push(format!("|-sidestart|{full}: A|c{k}"));
            }
            list.push(format!("|-sidestart|{other}: A|spikes"));
            list.push(String::from("|-swapsideconditions"));
            overflow_at(&list, 24);
        }
    }

    #[test]
    fn a_swappable_id_beyond_the_capacity_overflows() {
        let long = WorldData {
            swap_side_conditions: &["xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"],
            ..DATA
        };
        overflows(&long, &lines(&["|-swapsideconditions"]), 0);
    }

    #[test]
    fn nine_different_trappers_overflow_the_partners() {
        let mut list = lines(&["|switch|p1a: H|x"]);
        for k in 0..9 {
            list.push(format!("|switch|p2a: T{k}|x"));
            list.push(format!("|move|p2a: T{k}|splash|p1a: H"));
            list.push(String::from("|-activate|p1a: H|trapped"));
        }
        overflow_at(&list, 27);
    }

    #[test]
    fn a_repeated_trap_by_one_partner_is_one_partner() {
        let mut list = lines(&[
            "|switch|p1a: H|x",
            "|switch|p2a: T|x",
            "|move|p2a: T|splash|p1a: H",
        ]);
        for _ in 0..12 {
            list.push(String::from("|-activate|p1a: H|trapped"));
        }
        list.push(String::from("|request|{}"));
        let out = facts(&DATA, &list).unwrap();
        assert!(out.contains("\"locks\":[\"trapped\"]"), "{out}");
        assert!(out.contains("\"locks\":[\"trapper\"]"), "{out}");
    }

    #[test]
    fn a_repeated_guard_is_one_guard() {
        let mut list = Vec::new();
        for _ in 0..12 {
            list.push(String::from("|-singleturn|p1a: H|move: Quick Guard"));
        }
        facts(&DATA, &list).unwrap();
    }

    #[test]
    fn nine_different_guards_overflow() {
        let many = WorldData {
            ally_side_moves: &["g0", "g1", "g2", "g3", "g4"],
            ..DATA
        };
        let mut list = Vec::new();
        for side in ["p1a", "p2a"] {
            for id in 0..5 {
                list.push(format!("|-singleturn|{side}: H|move: g{id}"));
            }
        }
        overflows(&many, &list, 8);
    }
}
