//! The reduced battle state of one player's channel (`state.py`) and its `to_dict` as the canonical JSON the
//! reference's record carries. Every collection has a fixed capacity; an overflow is a typed refusal, never a
//! truncation. Sets and dicts of the reference are deduplicated on insertion and written sorted.

use core::cmp::Ordering;
use core::fmt::Write;

use crate::capacity::{DERIVED, MOVES, MOVES_REVEALED, ROSTER, VOLATILES};
use crate::fixed::{FixedStr, FixedVec};
use crate::json::{JsonWriter, WriteError};

use super::text::{Id, Name, Text};

/// `STATE_SCHEMA_VERSION`.
pub const STATE_SCHEMA_VERSION: i64 = 3;
/// The stat keys, in the reference's tuple order (the index of a boost).
pub const STAT_KEYS: [&str; 7] = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"];
/// The stat indices in the order of the sorted keys.
const STAT_SORTED: [usize; 7] = [5, 0, 1, 6, 2, 3, 4];
/// The position letters.
pub const LETTERS: [&str; 4] = ["a", "b", "c", "d"];
/// Types a Pokemon holds after a type change.
pub const TYPES: usize = 4;
/// Move PP entries of an own Pokemon, one per distinct move id its requests ever listed (a Ditto that copied four
/// different foes holds four moves for each, plus its own Transform; one that copies many foes holds more). Equal to
/// the public reader's `PP`; see there for the bound.
pub const PP: usize = 64;
/// Entries of a request's `stats` object.
pub const STATS: usize = 8;
/// Side conditions held at once.
pub const SIDE_CONDITIONS: usize = 23;
/// Field conditions held at once.
pub const FIELD_CONDITIONS: usize = 9;

/// Pokemon of an engine-sent team sheet kept per side: the reference's own bound (`sheet.py` `MAX_POKEMON`, 24), not the
/// roster's capacity (a sheet is checked against the preview, never merged into the roster).
pub const SHEET: usize = super::sheet::MAX_POKEMON;

/// An id-keyed number (`dict[str, int]`).
pub type Counter = (Id, i64);

/// `Recent`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Recent {
    pub active_turns: i64,
    pub last_move: Option<Id>,
    pub last_target: Option<Id>,
    pub last_move_turn: Option<i64>,
    pub last_action_turn: Option<i64>,
    pub last_action_order: Option<i64>,
    pub hp_taken: i64,
    pub hp_dealt: i64,
    pub hp_taken_last_turn: i64,
    pub hp_dealt_last_turn: i64,
    pub protect_streak: i64,
    pub stall_turn: Option<i64>,
}

/// `PokemonState`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mon {
    pub own: bool,
    pub name: Option<Name>,
    pub base_species: Id,
    pub species: Option<Id>,
    pub temp_species: Option<Id>,
    pub level: Option<i64>,
    pub gender: Option<FixedStr<4>>,
    pub shiny: bool,
    pub hp_num: Option<i64>,
    pub hp_den: Option<i64>,
    pub status: Option<Id>,
    pub fainted: bool,
    pub brought: Option<bool>,
    /// The position letter's index.
    pub active_slot: Option<usize>,
    pub boosts: [i64; 7],
    pub volatiles: FixedVec<Id, VOLATILES>,
    pub derived: FixedVec<(Id, Id), DERIVED>,
    pub types: Option<FixedVec<Id, TYPES>>,
    pub moves_revealed: FixedVec<Id, MOVES_REVEALED>,
    pub moves_base: Option<FixedVec<Id, MOVES_REVEALED>>,
    /// Opposing side only: the moves other effects called since it entered or last chose one. One may go on in the turns
    /// after, on a line that names no caller (bookkeeping, not part of the state's JSON). Places in the vocabulary's list
    /// of moves, not ids, so that a roster stays small.
    pub called: FixedVec<u16, MOVES_REVEALED>,
    pub item: Option<Id>,
    pub item_known: bool,
    pub item_lost: bool,
    pub ability: Option<Id>,
    pub ability_suppressed: bool,
    pub mega: bool,
    pub mega_stone: Option<Id>,
    pub stats: Option<FixedVec<(FixedStr<24>, i64), STATS>>,
    pub moves_own: Option<FixedVec<Id, MOVES>>,
    pub pp: FixedVec<Counter, PP>,
    pub can_mega_evo: bool,
    pub phantom: bool,
    pub recent: Recent,
}

/// `SheetMon`: one Pokemon of an engine-sent team sheet, as built.
#[derive(Clone, Copy, Debug, Default)]
pub struct SheetMon {
    pub species: Id,
    pub item: Option<Id>,
    pub ability: Id,
    pub moves: FixedVec<Id, MOVES>,
    pub nature: Option<Id>,
    pub gender: Option<FixedStr<4>>,
    pub level: i64,
}

/// `SideState`.
#[derive(Clone, Debug)]
pub struct Side {
    /// `p1` or `p2`.
    pub player: [u8; 2],
    pub username: Option<Text>,
    pub teamsize: Option<i64>,
    pub roster: FixedVec<Mon, ROSTER>,
    /// How many position letters the format has (0 before `|gametype`).
    pub slot_count: usize,
    pub slots: [Option<usize>; 3],
    pub conditions: FixedVec<Counter, SIDE_CONDITIONS>,
    pub condition_started: FixedVec<Counter, SIDE_CONDITIONS>,
    /// The engine-sent team sheet of an open-format game, kept apart from what the battle reveals.
    pub sheet: Option<FixedVec<SheetMon, SHEET>>,
}

impl Side {
    /// A side of `player` (`p1`, `p2`).
    #[must_use]
    pub fn new(player: &str) -> Self {
        let bytes = if player == "p2" { *b"p2" } else { *b"p1" };
        Side {
            player: bytes,
            username: None,
            teamsize: None,
            roster: FixedVec::new(),
            slot_count: 0,
            slots: [None; 3],
            conditions: FixedVec::new(),
            condition_started: FixedVec::new(),
            sheet: None,
        }
    }

    /// The player id.
    #[must_use]
    pub fn player_id(&self) -> &str {
        core::str::from_utf8(&self.player).unwrap_or("")
    }

    /// The roster index at position letter `letter`, if the format has it and it is held.
    #[must_use]
    pub fn slot(&self, letter: usize) -> Option<usize> {
        if letter < self.slot_count {
            self.slots.get(letter).copied().flatten()
        } else {
            None
        }
    }
}

/// `BattleState` without the history.
#[derive(Clone, Copy, Debug)]
pub struct State {
    pub player: [u8; 2],
    pub format_name: Option<Text>,
    pub gametype: Option<&'static str>,
    pub turn: i64,
    pub started: bool,
    pub request_kind: Option<&'static str>,
    pub weather: Option<Id>,
    pub terrain: Option<Id>,
    pub field_conditions: FixedVec<Id, FIELD_CONDITIONS>,
    pub weather_started: Option<i64>,
    pub terrain_started: Option<i64>,
    pub field_started: FixedVec<Counter, FIELD_CONDITIONS>,
    /// `own`, `opponent`, `tie`.
    pub winner: Option<&'static str>,
}

/// An id-keyed list's entry for `id`.
#[must_use]
pub fn counter_get(list: &[Counter], id: &str) -> Option<i64> {
    list.iter().find(|(k, _)| k.as_str() == id).map(|(_, v)| *v)
}

fn text_cmp(a: &str, b: &str) -> Ordering {
    a.encode_utf16().cmp(b.encode_utf16())
}

fn opt<W: Write>(w: &mut JsonWriter<'_, W>, value: Option<&str>) -> Result<(), WriteError> {
    match value {
        Some(text) => w.string(text),
        None => w.null(),
    }
}

fn opt_int<W: Write>(w: &mut JsonWriter<'_, W>, value: Option<i64>) -> Result<(), WriteError> {
    match value {
        Some(n) => w.integer(n),
        None => w.null(),
    }
}

fn ids<W: Write>(w: &mut JsonWriter<'_, W>, list: &[Id], sorted: bool) -> Result<(), WriteError> {
    let mut copy: FixedVec<Id, 16> = FixedVec::new();
    let mut shown: &[Id] = list;
    if sorted {
        for id in list {
            if copy.push(crate::error::Field::Volatiles, *id).is_err() {
                return Err(WriteError::Depth);
            }
        }
        copy.as_mut_slice()
            .sort_unstable_by(|a, b| text_cmp(a.as_str(), b.as_str()));
        shown = copy.as_slice();
    }
    w.begin_array()?;
    for id in shown {
        w.string(id.as_str())?;
    }
    w.end_array()
}

/// `round(num / den, 6)` in millionths: the float is the division the reference makes, rounded half to even on its
/// exact binary value as `float.__round__` does.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn hp_millionths(num: i64, den: i64) -> i64 {
    let x = (num as f64) / (den as f64);
    let bits = x.to_bits();
    let exponent = i32::try_from((bits >> 52) & 0x7ff).unwrap_or(0);
    if exponent == 0 {
        return 0;
    }
    let mantissa = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
    let scaled = u128::from(mantissa) * 1_000_000u128;
    let shift = 1075 - exponent;
    if shift <= 0 {
        return i64::try_from(scaled).unwrap_or(i64::MAX);
    }
    let shift = u32::try_from(shift).unwrap_or(127);
    if shift >= 128 {
        return 0;
    }
    let whole = scaled >> shift;
    let rest = scaled & ((1u128 << shift) - 1);
    let half = 1u128 << (shift - 1);
    let up = rest > half || (rest == half && whole & 1 == 1);
    i64::try_from(whole + u128::from(up)).unwrap_or(i64::MAX)
}

fn write_boosts<W: Write>(w: &mut JsonWriter<'_, W>, boosts: &[i64; 7]) -> Result<(), WriteError> {
    w.begin_object()?;
    for at in STAT_SORTED {
        w.key(STAT_KEYS.get(at).copied().unwrap_or(""))?;
        w.integer(boosts.get(at).copied().unwrap_or(0))?;
    }
    w.end_object()
}

fn write_recent<W: Write>(w: &mut JsonWriter<'_, W>, r: &Recent) -> Result<(), WriteError> {
    w.begin_object()?;
    w.key("active_turns")?;
    w.integer(r.active_turns)?;
    w.key("hp_dealt_last_turn")?;
    w.integer(r.hp_dealt_last_turn)?;
    w.key("hp_dealt_this_turn")?;
    w.integer(r.hp_dealt)?;
    w.key("hp_taken_last_turn")?;
    w.integer(r.hp_taken_last_turn)?;
    w.key("hp_taken_this_turn")?;
    w.integer(r.hp_taken)?;
    w.key("last_action_order")?;
    opt_int(w, r.last_action_order)?;
    w.key("last_action_turn")?;
    opt_int(w, r.last_action_turn)?;
    w.key("last_move")?;
    opt(w, r.last_move.as_ref().map(Id::as_str))?;
    w.key("last_move_turn")?;
    opt_int(w, r.last_move_turn)?;
    w.key("last_target")?;
    opt(w, r.last_target.as_ref().map(Id::as_str))?;
    w.key("protect_streak")?;
    w.integer(r.protect_streak)?;
    w.end_object()
}

impl Mon {
    /// `PokemonState.to_dict`.
    ///
    /// # Errors
    /// The writer's refusal.
    pub fn write<W: Write>(&self, w: &mut JsonWriter<'_, W>) -> Result<(), WriteError> {
        w.begin_object()?;
        w.key("ability")?;
        opt(w, self.ability.as_ref().map(Id::as_str))?;
        w.key("ability_suppressed")?;
        w.boolean(self.ability_suppressed)?;
        w.key("active_slot")?;
        opt(w, self.active_slot.and_then(|i| LETTERS.get(i).copied()))?;
        w.key("base_species")?;
        w.string(self.base_species.as_str())?;
        w.key("boosts")?;
        write_boosts(w, &self.boosts)?;
        w.key("brought")?;
        match self.brought {
            Some(b) => w.boolean(b)?,
            None => w.null()?,
        }
        w.key("can_mega_evo")?;
        w.boolean(self.can_mega_evo)?;
        w.key("fainted")?;
        w.boolean(self.fainted)?;
        w.key("gender")?;
        opt(w, self.gender.as_ref().map(FixedStr::as_str))?;
        w.key("hp_den")?;
        opt_int(w, self.hp_den)?;
        w.key("hp_fraction")?;
        match (self.hp_num, self.hp_den) {
            (Some(num), Some(den)) if den != 0 => w.millionths(hp_millionths(num, den))?,
            _ => w.null()?,
        }
        w.key("hp_num")?;
        opt_int(w, self.hp_num)?;
        w.key("item")?;
        opt(w, self.item.as_ref().map(Id::as_str))?;
        w.key("item_known")?;
        w.boolean(self.item_known)?;
        w.key("item_lost")?;
        w.boolean(self.item_lost)?;
        w.key("level")?;
        opt_int(w, self.level)?;
        w.key("mega")?;
        w.boolean(self.mega)?;
        w.key("mega_stone")?;
        opt(w, self.mega_stone.as_ref().map(Id::as_str))?;
        w.key("moves_own")?;
        match &self.moves_own {
            Some(list) => ids(w, list.as_slice(), false)?,
            None => w.null()?,
        }
        w.key("moves_revealed")?;
        ids(w, self.moves_revealed.as_slice(), false)?;
        w.key("name")?;
        opt(w, self.name.as_ref().map(Name::as_str))?;
        if self.phantom {
            w.key("phantom")?;
            w.boolean(true)?;
        }
        w.key("pp")?;
        write_counters(w, self.pp.as_slice())?;
        w.key("recent")?;
        write_recent(w, &self.recent)?;
        w.key("shiny")?;
        w.boolean(self.shiny)?;
        w.key("species")?;
        opt(w, self.species.as_ref().map(Id::as_str))?;
        w.key("stats")?;
        match &self.stats {
            Some(list) => {
                let mut copy: FixedVec<(FixedStr<24>, i64), STATS> = FixedVec::new();
                for entry in list.as_slice() {
                    if copy.push(crate::error::Field::Stats, *entry).is_err() {
                        return Err(WriteError::Depth);
                    }
                }
                copy.as_mut_slice()
                    .sort_unstable_by(|a, b| text_cmp(a.0.as_str(), b.0.as_str()));
                w.begin_object()?;
                for (key, value) in copy.as_slice() {
                    w.key(key.as_str())?;
                    w.integer(*value)?;
                }
                w.end_object()?;
            }
            None => w.null()?,
        }
        w.key("status")?;
        opt(w, self.status.as_ref().map(Id::as_str))?;
        w.key("temp_species")?;
        opt(w, self.temp_species.as_ref().map(Id::as_str))?;
        if let Some(types) = &self.types {
            w.key("types")?;
            ids(w, types.as_slice(), false)?;
        }
        w.key("volatiles")?;
        ids(w, self.volatiles.as_slice(), true)?;
        w.end_object()
    }
}

/// The longest counter list `write_counters` sorts: the PP entries of a Pokemon or the side conditions of a side.
const COUNTERS: usize = if PP > SIDE_CONDITIONS {
    PP
} else {
    SIDE_CONDITIONS
};

/// A `dict[str, int]` written with its keys sorted.
fn write_counters<W: Write>(w: &mut JsonWriter<'_, W>, list: &[Counter]) -> Result<(), WriteError> {
    let mut copy: FixedVec<Counter, COUNTERS> = FixedVec::new();
    for entry in list {
        if copy.push(crate::error::Field::Pp, *entry).is_err() {
            return Err(WriteError::Depth);
        }
    }
    copy.as_mut_slice()
        .sort_unstable_by(|a, b| text_cmp(a.0.as_str(), b.0.as_str()));
    w.begin_object()?;
    for (key, value) in copy.as_slice() {
        w.key(key.as_str())?;
        w.integer(*value)?;
    }
    w.end_object()
}

impl SheetMon {
    /// `SheetMon.to_dict`.
    ///
    /// # Errors
    /// The writer's refusal.
    pub fn write<W: Write>(&self, w: &mut JsonWriter<'_, W>) -> Result<(), WriteError> {
        w.begin_object()?;
        w.key("ability")?;
        w.string(self.ability.as_str())?;
        w.key("gender")?;
        opt(w, self.gender.as_ref().map(FixedStr::as_str))?;
        w.key("item")?;
        opt(w, self.item.as_ref().map(Id::as_str))?;
        w.key("level")?;
        w.integer(self.level)?;
        w.key("moves")?;
        ids(w, self.moves.as_slice(), false)?;
        w.key("nature")?;
        opt(w, self.nature.as_ref().map(Id::as_str))?;
        w.key("species")?;
        w.string(self.species.as_str())?;
        w.end_object()
    }
}

impl Side {
    /// `SideState.to_dict(turn)`.
    ///
    /// # Errors
    /// The writer's refusal.
    pub fn write<W: Write>(&self, w: &mut JsonWriter<'_, W>, turn: i64) -> Result<(), WriteError> {
        w.begin_object()?;
        w.key("condition_turns")?;
        let mut turns: FixedVec<Counter, SIDE_CONDITIONS> = FixedVec::new();
        for (key, began) in self.condition_started.as_slice() {
            if turns
                .push(crate::error::Field::SideConditions, (*key, turn - *began))
                .is_err()
            {
                return Err(WriteError::Depth);
            }
        }
        write_counters(w, turns.as_slice())?;
        w.key("conditions")?;
        write_counters(w, self.conditions.as_slice())?;
        w.key("player")?;
        w.string(self.player_id())?;
        w.key("roster")?;
        w.begin_array()?;
        for mon in self.roster.as_slice() {
            mon.write(w)?;
        }
        w.end_array()?;
        if let Some(sheet) = &self.sheet {
            w.key("sheet")?;
            w.begin_array()?;
            for mon in sheet.as_slice() {
                mon.write(w)?;
            }
            w.end_array()?;
        }
        w.key("slots")?;
        w.begin_object()?;
        for (letter, held) in LETTERS.iter().zip(self.slots.iter()).take(self.slot_count) {
            w.key(letter)?;
            match held {
                Some(index) => w.integer(i64::try_from(*index).unwrap_or(-1))?,
                None => w.null()?,
            }
        }
        w.end_object()?;
        w.key("teamsize")?;
        opt_int(w, self.teamsize)?;
        w.key("username")?;
        opt(w, self.username.as_ref().map(Text::as_str))?;
        w.end_object()
    }
}

impl State {
    /// A state of `player`.
    #[must_use]
    pub fn new(player: &str) -> Self {
        State {
            player: if player == "p2" { *b"p2" } else { *b"p1" },
            format_name: None,
            gametype: None,
            turn: 0,
            started: false,
            request_kind: None,
            weather: None,
            terrain: None,
            field_conditions: FixedVec::new(),
            weather_started: None,
            terrain_started: None,
            field_started: FixedVec::new(),
            winner: None,
        }
    }

    /// The keys that sort before `history`: `elapsed`, `field_conditions`, `format_name`, `gametype`.
    ///
    /// # Errors
    /// The writer's refusal.
    pub fn write_head<W: Write>(&self, w: &mut JsonWriter<'_, W>) -> Result<(), WriteError> {
        w.key("elapsed")?;
        w.begin_object()?;
        w.key("field_conditions")?;
        let mut elapsed: FixedVec<Counter, FIELD_CONDITIONS> = FixedVec::new();
        for (key, began) in self.field_started.as_slice() {
            if elapsed
                .push(
                    crate::error::Field::FieldConditions,
                    (*key, self.turn - *began),
                )
                .is_err()
            {
                return Err(WriteError::Depth);
            }
        }
        write_counters(w, elapsed.as_slice())?;
        w.key("terrain")?;
        opt_int(w, self.terrain_started.map(|began| self.turn - began))?;
        w.key("weather")?;
        opt_int(w, self.weather_started.map(|began| self.turn - began))?;
        w.end_object()?;
        w.key("field_conditions")?;
        ids(w, self.field_conditions.as_slice(), true)?;
        w.key("format_name")?;
        opt(w, self.format_name.as_ref().map(Text::as_str))?;
        w.key("gametype")?;
        opt(w, self.gametype)
    }

    /// The keys that sort after `own`: `player`, `request_kind`, `schema_version`, `started`, `terrain`, `turn`,
    /// `weather`, `winner`.
    ///
    /// # Errors
    /// The writer's refusal.
    pub fn write_tail<W: Write>(&self, w: &mut JsonWriter<'_, W>) -> Result<(), WriteError> {
        w.key("player")?;
        w.string(core::str::from_utf8(&self.player).unwrap_or(""))?;
        w.key("request_kind")?;
        opt(w, self.request_kind)?;
        w.key("schema_version")?;
        w.integer(STATE_SCHEMA_VERSION)?;
        w.key("started")?;
        w.boolean(self.started)?;
        w.key("terrain")?;
        opt(w, self.terrain.as_ref().map(Id::as_str))?;
        w.key("turn")?;
        w.integer(self.turn)?;
        w.key("weather")?;
        opt(w, self.weather.as_ref().map(Id::as_str))?;
        w.key("winner")?;
        opt(w, self.winner)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use std::string::String;

    fn render(f: impl FnOnce(&mut JsonWriter<'_, String>) -> Result<(), WriteError>) -> String {
        let mut out = String::new();
        let mut w = JsonWriter::new(&mut out);
        f(&mut w).unwrap();
        w.finish().unwrap();
        out
    }

    #[test]
    fn the_hp_fraction_is_the_float_rounded_to_six_places_half_to_even() {
        for (num, den, want) in [
            (0, 100, 0),
            (1, 3, 333_333),
            (2, 3, 666_667),
            (1, 100, 10_000),
            (100, 100, 1_000_000),
            (1, 128, 7_812),
            (3, 128, 23_438),
            (5, 128, 39_062),
            (1, 640, 1_563),
            (7, 640, 10_937),
            (9, 640, 14_063),
            (1, 32, 31_250),
            (1, 7, 142_857),
            (6, 7, 857_143),
            (1, 1_000_000, 1),
            (1, 3_000_000, 0),
            (1, 2_000_000, 0),
            (3, 2_000_000, 2),
            (1, 999_999_999, 0),
            (999_999_999, 1_000_000_000, 1_000_000),
        ] {
            assert_eq!(hp_millionths(num, den), want, "{num}/{den}");
        }
    }

    #[test]
    fn a_default_pokemon_writes_the_reference_keys_in_canonical_order() {
        let mon = Mon::default();
        let text = render(|w| mon.write(w));
        assert!(
            text.starts_with(
                "{\"ability\":null,\"ability_suppressed\":false,\"active_slot\":null,"
            )
        );
        assert!(text.contains("\"boosts\":{\"accuracy\":0,\"atk\":0,\"def\":0,\"evasion\":0,\"spa\":0,\"spd\":0,\"spe\":0}"));
        assert!(text.contains("\"hp_fraction\":null"));
        assert!(text.ends_with("\"volatiles\":[]}"));
        assert!(!text.contains("phantom") && !text.contains("\"types\""));
        let set = Mon {
            phantom: true,
            types: Some(FixedVec::new()),
            hp_num: Some(1),
            hp_den: Some(3),
            ..Mon::default()
        };
        let text = render(|w| set.write(w));
        assert!(text.contains("\"hp_fraction\":0.333333"));
        assert!(text.contains("\"phantom\":true"));
        assert!(text.contains("\"temp_species\":null,\"types\":[],\"volatiles\":[]"));
    }

    #[test]
    fn a_side_and_the_state_write_sorted_dictionaries() {
        let mut side = Side::new("p2");
        side.slot_count = 2;
        side.slots = [Some(0), None, None];
        side.teamsize = Some(4);
        side.conditions
            .push(
                crate::error::Field::SideConditions,
                (crate::reducer::text::to_id("tailwind").unwrap(), 1),
            )
            .unwrap();
        side.condition_started
            .push(
                crate::error::Field::SideConditions,
                (crate::reducer::text::to_id("tailwind").unwrap(), 3),
            )
            .unwrap();
        let text = render(|w| side.write(w, 5));
        assert_eq!(
            text,
            "{\"condition_turns\":{\"tailwind\":2},\"conditions\":{\"tailwind\":1},\"player\":\"p2\",\"roster\":[],\"slots\":{\"a\":0,\"b\":null},\"teamsize\":4,\"username\":null}"
        );
        assert_eq!(side.slot(0), Some(0));
        assert_eq!(side.slot(1), None);
        assert_eq!(side.slot(2), None);
        let mut state = State::new("p1");
        state.turn = 4;
        state.weather_started = Some(1);
        let head = render(|w| {
            w.begin_object()?;
            state.write_head(w)?;
            w.end_object()
        });
        assert_eq!(
            head,
            "{\"elapsed\":{\"field_conditions\":{},\"terrain\":null,\"weather\":3},\"field_conditions\":[],\"format_name\":null,\"gametype\":null}"
        );
        let tail = render(|w| {
            w.begin_object()?;
            state.write_tail(w)?;
            w.end_object()
        });
        assert!(tail.starts_with("{\"player\":\"p1\",\"request_kind\":null,\"schema_version\":3"));
        assert!(counter_get(&[], "x").is_none());
    }
}
