//! The public-view reader (ADR-033 section 3, step A2d): a port of `packages/public-state/src/interpreter.cjs`
//! (`interpretChannel`) in PLAYER-VIEW mode only. One player's own channel goes in line by line; the state after each
//! line, the flags (the lines the grammar could not take, with their reason) and the frame fields come out as the
//! reference's JSON, written through [`JsonWriter`].
//!
//! The reference is the definition; this is the second implementation. The names and the order of the steps follow it,
//! a JS behaviour a channel can reach (`toId`, the tag, identity, HP, volatile and error regular expressions, `parseInt`
//! of digit runs) is reproduced, and a fixed capacity (documented below) refuses with a typed
//! [`CoreError::Overflow`] the reference never gives: that is a fallback to the references, never a truncation.
//!
//! Snapshot timing: the harness's record at a `|request|` line is the frame AFTER that line (`frames[index + 1]` of the
//! reference), with the flags whose line index is at most that line's; a final record at the end of the channel is the
//! last line's frame. [`PublicReader::write_record`] writes that record when called right after the line was fed.
//!
//! Not ported, stated as limits: the omniscient mode (`createInterpreter({omniscient})`), the `showteam` tracker of the
//! `@areneon/public-state` wrapper, and the reference's accidents with names that are properties of `Object.prototype`
//! (a line kind or an ability-copy source called `constructor`, `toString` and the like). The reviewed data the
//! reference takes in its `dex` is [`PublicData`]. The `|request|` JSON is parsed by the caller (the core has no JSON
//! parser) into a [`RequestInput`].

#![allow(
    clippy::pedantic,
    clippy::collapsible_if,
    clippy::collapsible_else_if,
    clippy::result_large_err,
    clippy::large_enum_variant,
    clippy::large_stack_arrays,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::type_complexity
)]

use core::fmt::{self, Write};

use crate::assumed::MonFacts;
use crate::error::{CoreError, Field};
use crate::fixed::{FixedStr, FixedVec};
use crate::json::{JsonWriter, WriteError};

/// The longest id (`toId` output) kept.
pub const ID_BYTES: usize = 40;
/// The longest Pokemon name kept (the validator's 18 UTF-16 units are at most 54 bytes).
pub const NAME_BYTES: usize = 64;
/// The longest free text kept (a label's display name, a username, the format name).
pub const TEXT_BYTES: usize = 64;
/// The longest stat key of a request.
pub const STAT_KEY_BYTES: usize = 16;
/// The longest flag reason kept (a reason quotes the field it refused).
pub const REASON_BYTES: usize = 256;
/// The longest caption kept.
pub const CAPTION_BYTES: usize = 384;
/// Roster entries per side, phantoms included (measured 8).
pub const ROSTER: usize = 16;
/// Volatiles per Pokemon (measured 3).
pub const VOLATILES: usize = 16;
/// Revealed moves per Pokemon (measured 9).
pub const MOVES_REVEALED: usize = 16;
/// Moves a request lists for a Pokemon (measured 4).
pub const MOVES_OWN: usize = 8;
/// PP entries per Pokemon, one per distinct move id its requests ever listed (measured 32 and more). The reference
/// never forgets a key, and a request lists the Pokemon's four moves, so every Transform (Imposter at a switch-in, or
/// the move) adds up to four new ids to a Ditto's entries: a Ditto that copied four different foes holds 17 with its own
/// Transform, and one that copies many foes over a long game holds more. 64 holds fifteen copies of four moves with its
/// own; past it the reader refuses with `Overflow(Pp)`, an observation fallback for the game. No smaller bound is a rule
/// of the game (the engine's move table is the only one, 510 ids, about 28 KB per roster entry), so this is a margin
/// over what the sweeps measure, as the other rows are, and it is kept small because the state lives on the stack of
/// every reader (about 2 KB more per roster entry than 32).
pub const PP: usize = 64;
/// Stat entries per Pokemon (measured 5).
pub const STATS: usize = 8;
/// Display labels: one per distinct id whose printed name is not the id (a move, ability, item or condition named
/// by a line). The corpora hold at most 36. A bound from the game, not from the corpora: a game runs at most 100
/// turns (`max_turns` of the committed run configs), and a turn names at most about ten ids it has not named before
/// (up to six actions and the moves, abilities and items they call or reveal; the pinned engine's whole condition
/// table is 148 ids), so 100 x 10 = 1,000 ids is the most a game can introduce; 1,024 keeps that with margin
/// (about 110 KB of reader state).
pub const LABELS: usize = 1024;
/// Side conditions per side (the engine table of #1592).
pub const SIDE_CONDITIONS: usize = 23;
/// Field conditions (the engine table of #1592).
pub const FIELD_CONDITIONS: usize = 9;
/// Flags per channel (measured 2).
pub const FLAGS: usize = 16;
/// Tags on one line.
pub const TAGS: usize = 8;
/// Positional fields of one line kept (the count is exact; the fields the reference reads are all among the first
/// five).
pub const ARGS: usize = 8;
/// The most digits of an integer field read as one (`parseInt` is exact below 2^53).
const MAX_DIGITS: usize = 15;
/// Positions of a side (`a` to `c`).
const LETTERS: usize = 3;
/// The positions an opponent's active Pokemon can hold ([`PublicReader::opponent_active`] takes one of `0..POSITIONS`).
pub const POSITIONS: usize = LETTERS;
/// `STAT_KEYS` of the reference, in its order.
const STAT_KEYS: [&str; 7] = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"];
/// The stat keys in the order JCS sorts them.
const STAT_SORTED: [usize; 7] = [5, 0, 1, 6, 2, 3, 4];
const MAX_BOOST: i64 = 6;

/// Lines that change no state: kept, shown, never flagged (`NO_STATE` of the reference).
const NO_STATE: [&str; 32] = [
    "",
    "gen",
    "rule",
    "rated",
    "upkeep",
    "uhtml",
    "uhtmlchange",
    "cant",
    "-crit",
    "-supereffective",
    "-resisted",
    "-immune",
    "-fail",
    "-anim",
    "-block",
    "-notarget",
    "-miss",
    "-hint",
    "-message",
    "-center",
    "-combine",
    "-waiting",
    "-prepare",
    "-mustrecharge",
    "-nothing",
    "-hitcount",
    "-singlemove",
    "-singleturn",
    "-fieldactivate",
    "-ohko",
    "-zbroken",
    "teampreview",
];
/// Kinds whose fields are free text (`FREE_TEXT`): no tags are taken from them.
const FREE_TEXT: [&str; 7] = [
    "uhtml",
    "uhtmlchange",
    "-message",
    "-hint",
    "rule",
    "tier",
    "error",
];

type Id = FixedStr<ID_BYTES>;
type Name = FixedStr<NAME_BYTES>;
type Text = FixedStr<TEXT_BYTES>;
type Reason = FixedStr<REASON_BYTES>;
type Caption = FixedStr<CAPTION_BYTES>;

// ---- failures ----

/// A line the grammar cannot take (a flag, the reference's `Flag`) or a capacity that was exceeded.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Fail {
    Flag(Reason),
    Cap(Field),
}

pub(crate) type Res<T = ()> = Result<T, Fail>;

fn flag_args<T>(args: fmt::Arguments<'_>) -> Res<T> {
    let mut reason = Reason::new();
    if fmt::write(&mut reason, args).is_err() {
        return Err(Fail::Cap(Field::Reason));
    }
    Err(Fail::Flag(reason))
}

macro_rules! fail {
    ($($arg:tt)*) => {
        flag_args(format_args!($($arg)*))
    };
}

macro_rules! need {
    ($ok:expr, $($arg:tt)*) => {
        if !($ok) {
            return flag_args(format_args!($($arg)*));
        }
    };
}

const fn cap<T>(field: Field) -> Res<T> {
    Err(Fail::Cap(field))
}

fn put<const N: usize>(text: &str, field: Field) -> Res<FixedStr<N>> {
    let mut out = FixedStr::<N>::new();
    out.write_str(text).map_err(|_| Fail::Cap(field))?;
    Ok(out)
}

// ---- JS text rules the reference's regular expressions and conversions imply ----

/// ECMAScript `WhiteSpace` and `LineTerminator`: what `\s` matches.
const fn js_space(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n' | '\u{b}' | '\u{c}' | '\r' | ' ' | '\u{a0}' | '\u{1680}' | '\u{2000}'
            ..='\u{200a}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202f}'
                | '\u{205f}'
                | '\u{3000}'
                | '\u{feff}'
    )
}

/// What `.` does not match.
const fn terminator(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}')
}

/// The reference's `toId`: lower case, everything but a-z and 0-9 dropped.
fn to_id(text: &str) -> Res<Id> {
    let mut out = Id::new();
    for c in text.chars() {
        for lower in c.to_lowercase() {
            if lower.is_ascii_lowercase() || lower.is_ascii_digit() {
                out.write_char(lower).map_err(|_| Fail::Cap(Field::Id))?;
            }
        }
    }
    Ok(out)
}

/// `^\[([a-z]+)\]\s*(.*)$` over one field.
fn tag(part: &str) -> Option<(&str, &str)> {
    let inner = part.strip_prefix('[')?;
    let end = inner
        .find(|c: char| !c.is_ascii_lowercase())
        .unwrap_or(inner.len());
    if end == 0 {
        return None;
    }
    let key = inner.get(..end)?;
    let rest = inner.get(end..)?.strip_prefix(']')?;
    let value = rest.trim_start_matches(js_space);
    if value.chars().any(terminator) {
        return None;
    }
    Some((key, value))
}

/// A parsed `^(p[1-4])([a-d])?: (.+)$`.
#[derive(Clone, Copy, Debug)]
struct RefParts<'a> {
    side: &'a str,
    letter: Option<usize>,
    name: &'a str,
}

fn parse_ref(text: &str) -> Option<RefParts<'_>> {
    let rest = text.strip_prefix('p')?;
    let digit = rest.chars().next()?;
    if !('1'..='4').contains(&digit) {
        return None;
    }
    let side = text.get(..2)?;
    let after = rest.get(1..)?;
    let (letter, after) = match after.chars().next() {
        Some(c @ 'a'..='d') => (Some(usize::from(c as u8 - b'a')), after.get(1..)?),
        _ => (None, after),
    };
    let name = after.strip_prefix(": ")?;
    if name.is_empty() || name.chars().any(terminator) {
        return None;
    }
    Some(RefParts { side, letter, name })
}

/// `^(p[1-4]): `: the side id of a side argument.
fn side_prefix(text: &str) -> Option<&str> {
    let rest = text.strip_prefix('p')?;
    let digit = rest.chars().next()?;
    if !('1'..='4').contains(&digit) {
        return None;
    }
    rest.get(1..)?.strip_prefix(": ")?;
    text.get(..2)
}

/// `^(move|ability|item): (.+)$`.
fn prefixed(text: &str) -> Option<(&str, &str)> {
    for kind in ["move", "ability", "item"] {
        if let Some(rest) = text.strip_prefix(kind).and_then(|r| r.strip_prefix(": ")) {
            if !rest.is_empty() && !rest.chars().any(terminator) {
                return Some((kind, rest));
            }
        }
    }
    None
}

/// `^(?:(move|ability|item): )?([A-Za-z][A-Za-z0-9 '.-]*)$`: the optional kind and the name.
fn volatile(text: &str) -> Option<(Option<&str>, &str)> {
    let (kind, name) = ["move", "ability", "item"]
        .iter()
        .find_map(|k| {
            text.strip_prefix(*k)
                .and_then(|r| r.strip_prefix(": "))
                .map(|r| (Some(*k), r))
        })
        .unwrap_or((None, text));
    let mut chars = name.chars();
    if !chars.next()?.is_ascii_alphabetic() {
        return None;
    }
    if chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, ' ' | '\'' | '.' | '-')) {
        Some((kind, name))
    } else {
        None
    }
}

/// `^\[(?:Unavailable|Invalid) choice\] \S[^\n\r]*$`.
fn error_text(text: &str) -> bool {
    let Some(rest) = text
        .strip_prefix("[Unavailable choice] ")
        .or_else(|| text.strip_prefix("[Invalid choice] "))
    else {
        return false;
    };
    let mut chars = rest.chars();
    match chars.next() {
        Some(c) if !js_space(c) => {}
        _ => return false,
    }
    !chars.any(|c| c == '\n' || c == '\r')
}

/// `v.replace(/(?:\d+|atk|def|spa|spd|spe)$/, "")`.
fn strip_derived(text: &str) -> &str {
    let digits = text.trim_end_matches(|c: char| c.is_ascii_digit());
    if digits.len() != text.len() {
        return digits;
    }
    for stat in ["atk", "def", "spa", "spd", "spe"] {
        if let Some(rest) = text.strip_suffix(stat) {
            return rest;
        }
    }
    text
}

/// The decimal digits of `text` as an integer, `None` when it is not all digits (and not empty).
fn digits(text: &str) -> Res<Option<i64>> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Ok(None);
    }
    if text.len() > MAX_DIGITS {
        return cap(Field::Number);
    }
    Ok(text.parse::<i64>().ok())
}

/// The reference's `integer`: `/^-?\d+$/` then `parseInt`.
fn integer(text: &str) -> Res<i64> {
    let body = text.strip_prefix('-').unwrap_or(text);
    let Some(value) = digits(body)? else {
        return fail!("'{}' is not an integer", text);
    };
    Ok(if text.starts_with('-') { -value } else { value })
}

fn stat_index(stat: &str) -> Option<usize> {
    STAT_KEYS.iter().position(|k| *k == stat)
}

// ---- one line ----

/// A line split as `parseLine` does: the kind, the positional fields (the first [`ARGS`] kept, all counted), the tags.
struct Parsed<'a> {
    kind: &'a str,
    args: [&'a str; ARGS],
    argc: usize,
    tags: FixedVec<(&'a str, &'a str), TAGS>,
    /// What `args.join("|")` is (the free-text kinds).
    free: &'a str,
}

impl<'a> Parsed<'a> {
    fn parse(raw: &'a str) -> Res<Self> {
        let Some(rest) = raw.strip_prefix('|') else {
            return fail!("a protocol line starts with '|'");
        };
        let (kind, tail) = match rest.split_once('|') {
            Some((kind, tail)) => (kind, Some(tail)),
            None => (rest, None),
        };
        let mut parsed = Parsed {
            kind,
            args: [""; ARGS],
            argc: 0,
            tags: FixedVec::new(),
            free: "",
        };
        if kind == "request" {
            parsed.push_arg(tail.unwrap_or(""));
            return Ok(parsed);
        }
        let free_text = FREE_TEXT.contains(&kind);
        if free_text {
            parsed.free = tail.unwrap_or("");
        }
        let mut seen_tag = false;
        for part in tail.into_iter().flat_map(|t| t.split('|')) {
            if !free_text {
                if let Some((key, value)) = tag(part) {
                    parsed.set_tag(key, value)?;
                    seen_tag = true;
                    continue;
                }
                if seen_tag {
                    return fail!("a positional field after a tag");
                }
            }
            parsed.push_arg(part);
        }
        Ok(parsed)
    }

    fn push_arg(&mut self, text: &'a str) {
        if let Some(slot) = self.args.get_mut(self.argc) {
            *slot = text;
        }
        self.argc += 1;
    }

    fn set_tag(&mut self, key: &'a str, value: &'a str) -> Res {
        if let Some(found) = self.tags.as_mut_slice().iter_mut().find(|t| t.0 == key) {
            found.1 = value;
            return Ok(());
        }
        self.tags
            .push(Field::Tags, (key, value))
            .map_err(|_| Fail::Cap(Field::Tags))
    }

    /// `args[i] || ""`.
    fn arg(&self, i: usize) -> &'a str {
        self.args.get(i).copied().unwrap_or("")
    }

    /// `args[i] !== undefined`.
    const fn has(&self, i: usize) -> bool {
        i < self.argc
    }

    /// `tags[key]`.
    fn tag(&self, key: &str) -> Option<&'a str> {
        self.tags
            .as_slice()
            .iter()
            .find(|t| t.0 == key)
            .map(|t| t.1)
    }

    fn arity(&self, low: usize, high: Option<usize>) -> Res {
        if self.argc < low {
            return fail!("{} needs at least {} fields", self.kind, low);
        }
        if let Some(high) = high {
            if self.argc > high {
                return fail!("{} carries more than {} fields", self.kind, high);
            }
        }
        Ok(())
    }
}

// ---- the reviewed data and the request the caller parsed ----

/// The engine's volatile-copy rule for a Baton Pass or Shed Tail switch (the reference's `dex.volatile_copy`).
#[derive(Clone, Copy, Debug)]
pub struct VolatileCopy<'a> {
    pub not_copied: &'a [&'a str],
    pub shed_tail_copies: &'a [&'a str],
}

/// What the reference takes as its `dex`: the species table (id and base species), the terrain ids and the
/// volatile-copy rule. A species with no entry is its own base species.
#[derive(Clone, Copy, Debug, Default)]
pub struct PublicData<'a> {
    pub species: &'a [(&'a str, &'a str)],
    pub terrains: &'a [&'a str],
    pub volatile_copy: Option<VolatileCopy<'a>>,
}

/// The phase a request asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReqKind {
    Wait,
    Preview,
    ForceSwitch,
    Move,
}

impl ReqKind {
    /// The name the state carries.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            ReqKind::Wait => "wait",
            ReqKind::Preview => "preview",
            ReqKind::ForceSwitch => "forceSwitch",
            ReqKind::Move => "move",
        }
    }
}

/// One entry of a request's `side.pokemon`, as the reference reads it.
#[derive(Clone, Copy, Debug)]
pub struct RequestEntry<'a> {
    /// `String(entry.ident)`.
    pub ident: &'a str,
    pub details: &'a str,
    pub condition: &'a str,
    /// `entry.item`, when it is truthy.
    pub item: Option<&'a str>,
    /// `entry.ability || entry.baseAbility || ""`.
    pub ability: &'a str,
    /// Whether `entry.active` is truthy.
    pub active: bool,
    /// The numeric `entry.stats`, in the request's order.
    pub stats: &'a [(&'a str, i64)],
    /// `entry.moves`.
    pub moves: &'a [&'a str],
}

/// One move of a request's `active[i].moves`.
#[derive(Clone, Copy, Debug)]
pub struct ActiveMove<'a> {
    /// `toId(move.id)` is taken by the reader (the reference gives `"undefined"` for a missing id: the caller does).
    pub id: &'a str,
    /// `move.pp`, when it is a number.
    pub pp: Option<i64>,
    /// `move.move`, when it is a string.
    pub name: Option<&'a str>,
}

/// One entry of a request's `active`.
#[derive(Clone, Copy, Debug)]
pub struct RequestActive<'a> {
    pub moves: &'a [ActiveMove<'a>],
    /// `canMegaEvo || canMegaEvoX || canMegaEvoY`.
    pub can_mega: bool,
}

/// A parsed request that passed the checks that need no state.
#[derive(Clone, Copy, Debug)]
pub struct RequestBody<'a> {
    pub kind: ReqKind,
    pub entries: &'a [RequestEntry<'a>],
    pub actives: &'a [RequestActive<'a>],
}

/// What the caller made of a `|request|` line's JSON, in the order the reference checks it.
#[derive(Clone, Copy, Debug)]
pub enum RequestInput<'a> {
    /// `JSON.parse` threw.
    NotJson,
    /// No `side` object.
    NoSide,
    /// `side.id` is not the seat.
    OtherPlayer,
    /// None of `wait`, `teamPreview`, `forceSwitch`, `active`.
    NoPhase,
    Parsed(RequestBody<'a>),
}

// ---- the state ----

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Slot {
    #[default]
    Absent,
    Empty,
    Held(usize),
}

#[derive(Clone, Copy, Debug, Default)]
struct Stat {
    key: FixedStr<STAT_KEY_BYTES>,
    value: i64,
}

#[derive(Clone, Copy, Debug, Default)]
struct PpEntry {
    id: Id,
    pp: i64,
}

#[derive(Clone, Copy, Debug, Default)]
struct Cond {
    id: Id,
    layers: i64,
}

#[derive(Clone, Copy, Debug, Default)]
struct Label {
    id: Id,
    name: Text,
}

#[derive(Clone, Copy, Debug, Default)]
struct Mon {
    own: bool,
    name: Option<Name>,
    base_species: Id,
    species: Option<Id>,
    temp_species: Option<Id>,
    level: Option<i64>,
    gender: Option<char>,
    shiny: bool,
    hp_num: Option<i64>,
    hp_den: Option<i64>,
    status: Option<Id>,
    fainted: bool,
    brought: Option<bool>,
    active_slot: Option<usize>,
    boosts: [i64; 7],
    volatiles: FixedVec<Id, VOLATILES>,
    moves_revealed: FixedVec<Id, MOVES_REVEALED>,
    item: Option<Id>,
    item_known: bool,
    item_lost: bool,
    item_received: bool,
    ability: Option<Id>,
    ability_received: bool,
    ability_suppressed: bool,
    mega: bool,
    mega_stone: Option<Id>,
    stats: Option<FixedVec<Stat, STATS>>,
    moves_own: Option<FixedVec<Id, MOVES_OWN>>,
    pp: FixedVec<PpEntry, PP>,
    can_mega_evo: bool,
    phantom: bool,
}

impl Mon {
    fn new(own: bool) -> Self {
        Mon {
            own,
            ..Mon::default()
        }
    }

    fn named(&self, name: &str) -> bool {
        self.name.as_ref().is_some_and(|n| n.as_str() == name)
    }

    /// The fields the assumed-set machine reads.
    fn facts(&self) -> MonFacts {
        MonFacts {
            own: self.own,
            name: self.name,
            base_species: self.base_species,
            species: self.species,
            level: self.level,
            gender: self.gender,
            hp_num: self.hp_num,
            hp_den: self.hp_den,
            status: self.status,
            fainted: self.fainted,
            boosts: self.boosts,
            moves_revealed: self.moves_revealed,
            item: self.item,
            item_known: self.item_known,
            ability: self.ability,
            mega: self.mega,
            mega_stone: self.mega_stone,
        }
    }

    /// `switchOut` of the reference.
    fn switch_out(&mut self) {
        self.active_slot = None;
        self.boosts = [0; 7];
        self.volatiles.clear();
        self.temp_species = None;
        self.ability_suppressed = false;
    }
}

#[derive(Debug, Default)]
struct SideState {
    username: Option<Text>,
    teamsize: Option<i64>,
    roster: FixedVec<Mon, ROSTER>,
    slots: [Slot; LETTERS],
    conditions: FixedVec<Cond, SIDE_CONDITIONS>,
}

#[derive(Clone, Copy, Debug)]
struct Disguise {
    index: usize,
    before: Option<Mon>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Winner {
    Own,
    Opponent,
    Tie,
}

#[derive(Clone, Copy, Debug, Default)]
struct FlagRecord {
    index: usize,
    reason: Reason,
}

/// What a Baton Pass or Shed Tail hands over.
struct Passed {
    boosts: [i64; 7],
    volatiles: FixedVec<Id, VOLATILES>,
    suppressed: bool,
}

/// `details()` of the reference.
struct Details {
    species: Id,
    base: Id,
    hidden: bool,
    level: i64,
    gender: Option<char>,
    shiny: bool,
}

/// `parseHp()` of the reference.
struct Hp {
    num: i64,
    den: Option<i64>,
    status: Option<Id>,
}

/// `^(\d+)(?:\/(\d+)([gyr])?)?$`.
fn hp_parts(text: &str) -> Option<(&str, Option<&str>, Option<char>)> {
    let whole = text
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(text.len());
    if whole == 0 {
        return None;
    }
    let num = text.get(..whole)?;
    let rest = text.get(whole..)?;
    if rest.is_empty() {
        return Some((num, None, None));
    }
    let rest = rest.strip_prefix('/')?;
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    let den = rest.get(..end)?;
    let tail = rest.get(end..)?;
    let mut chars = tail.chars();
    match (chars.next(), chars.next()) {
        (None, _) => Some((num, Some(den), None)),
        (Some(c @ ('g' | 'y' | 'r')), None) => Some((num, Some(den), Some(c))),
        _ => None,
    }
}

fn parse_hp(text: &str, own: bool) -> Res<Hp> {
    let (number, status_text) = match text.find(' ') {
        Some(at) => (
            text.get(..at).unwrap_or(""),
            text.get(at + 1..).unwrap_or(""),
        ),
        None => (text, ""),
    };
    let Some((num_text, den_text, class)) = hp_parts(number) else {
        return fail!("'{}' is not an HP", text);
    };
    let num = digits(num_text)?.unwrap_or(0);
    let Some(den_text) = den_text else {
        need!(status_text == "fnt" && num == 0, "'{}' is not an HP", text);
        return Ok(Hp {
            num: 0,
            den: None,
            status: None,
        });
    };
    let den = digits(den_text)?.unwrap_or(0);
    need!(
        own || den == 100,
        "an opponent HP that is not a percentage (refused: a secret half)"
    );
    need!(num <= den && den != 0, "'{}' is not an HP", text);
    if let Some(class) = class {
        let allowed = match num {
            50 => "gy",
            20 => "yr",
            _ => "",
        };
        if own || !allowed.contains(class) {
            return fail!("'{}' has a colour class an HP cannot carry", text);
        }
    }
    let status = if status_text == "fnt" {
        need!(num == 0, "'{}' is not an HP", text);
        None
    } else if status_text.is_empty() {
        None
    } else {
        let id = to_id(status_text)?;
        if id.is_empty() { None } else { Some(id) }
    };
    Ok(Hp {
        num,
        den: Some(den),
        status,
    })
}

/// `setHp` of the reference.
fn set_hp(m: &mut Mon, text: &str, with_status: bool) -> Res {
    let hp = parse_hp(text, m.own)?;
    m.hp_num = Some(hp.num);
    m.hp_den = match hp.den {
        Some(den) => Some(den),
        None => match m.hp_den {
            Some(den) if den != 0 => Some(den),
            _ => {
                if m.own {
                    None
                } else {
                    Some(100)
                }
            }
        },
    };
    if with_status {
        m.status = hp.status;
    }
    m.fainted = hp.num == 0;
    Ok(())
}

/// `addSorted` of the reference.
fn add_sorted<const N: usize>(list: &mut FixedVec<Id, N>, id: Id) -> Res {
    if list.as_slice().contains(&id) {
        return Ok(());
    }
    list.push(Field::Volatiles, id)
        .map_err(|_| Fail::Cap(Field::Volatiles))?;
    let items = list.as_mut_slice();
    let mut at = items.len();
    while at > 1 {
        let before = at - 1;
        let out_of_order = match (items.get(before - 1), items.get(before)) {
            (Some(a), Some(b)) => a.as_str() > b.as_str(),
            _ => false,
        };
        if !out_of_order {
            break;
        }
        items.swap(before - 1, before);
        at = before;
    }
    Ok(())
}

fn push_move(list: &mut FixedVec<Id, MOVES_REVEALED>, id: Id) -> Res {
    list.push(Field::Moves, id)
        .map_err(|_| Fail::Cap(Field::Moves))
}

// ---- the reader ----

/// The reader of one player's own channel.
#[derive(Debug)]
pub struct PublicReader<'a> {
    data: &'a PublicData<'a>,
    /// 1 or 2: the seat.
    player: u8,
    /// `[own, opponent]`.
    sides: [SideState; 2],
    shown: [[Option<Name>; LETTERS]; 2],
    disguise: [[Option<Disguise>; LETTERS]; 2],
    labels: FixedVec<Label, LABELS>,
    format_name: Option<Text>,
    gametype: Option<Id>,
    turn: i64,
    started: bool,
    request_kind: Option<ReqKind>,
    weather: Option<Id>,
    terrain: Option<Id>,
    field_conditions: FixedVec<Id, FIELD_CONDITIONS>,
    winner: Option<Winner>,
    requests: usize,
    fed: usize,
    flags: FixedVec<FlagRecord, FLAGS>,
    /// Whether the last line failed to parse (the reference's frame kind is then empty).
    parse_failed: bool,
}

/// A seat other than p1 or p2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeatError;

/// Why a record was not written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordError {
    /// The writer refused.
    Write(WriteError),
    /// A caption did not fit its capacity.
    Overflow(Field),
}

impl From<WriteError> for RecordError {
    fn from(error: WriteError) -> Self {
        RecordError::Write(error)
    }
}

fn side_name(number: u8) -> &'static str {
    match number {
        1 => "p1",
        2 => "p2",
        3 => "p3",
        _ => "p4",
    }
}

fn letter_name(letter: usize) -> &'static str {
    match letter {
        0 => "a",
        1 => "b",
        _ => "c",
    }
}

impl<'a> PublicReader<'a> {
    /// A reader for `player` (`0` is p1, `1` is p2), over the reviewed `data`.
    ///
    /// # Errors
    /// [`SeatError`] for any other seat.
    pub fn new(player: usize, data: &'a PublicData<'a>) -> Result<Self, SeatError> {
        let player = match player {
            0 => 1,
            1 => 2,
            _ => return Err(SeatError),
        };
        Ok(PublicReader {
            data,
            player,
            sides: [SideState::default(), SideState::default()],
            shown: [[None; LETTERS]; 2],
            disguise: [[None; LETTERS]; 2],
            labels: FixedVec::new(),
            format_name: None,
            gametype: None,
            turn: 0,
            started: false,
            request_kind: None,
            weather: None,
            terrain: None,
            field_conditions: FixedVec::new(),
            winner: None,
            requests: 0,
            fed: 0,
            flags: FixedVec::new(),
            parse_failed: false,
        })
    }

    /// Lines fed so far.
    #[must_use]
    pub const fn fed(&self) -> usize {
        self.fed
    }

    /// `|request|` lines taken (the frame's `request`).
    #[must_use]
    pub const fn requests(&self) -> usize {
        self.requests
    }

    /// What the assumed-set machine reads of the opponent's Pokemon at position `letter` (`0` is `a`): none when the position is
    /// empty, absent or out of range. A fainted Pokemon is returned as it is (`fainted`); the caller skips it, as the reference does.
    #[must_use]
    pub fn opponent_active(&self, letter: usize) -> Option<MonFacts> {
        let side = self.sides.get(1)?;
        let Some(Slot::Held(index)) = side.slots.get(letter).copied() else {
            return None;
        };
        side.roster.get(index).map(Mon::facts)
    }

    /// Whether the state shows any condition of the field: of a reader without the terrain ids that is a terrain too, one that another
    /// replaced included (no line ends it, and the reference keeps it).
    #[must_use]
    pub fn field_shown(&self) -> bool {
        !self.field_conditions.as_slice().is_empty()
    }

    /// Whether the state shows the player's own Pokemon called `name` standing and with no volatile condition.
    #[must_use]
    pub fn own_is_plain(&self, name: &str) -> bool {
        self.sides
            .first()
            .and_then(|own| own.roster.as_slice().iter().find(|mon| mon.named(name)))
            .is_some_and(|mon| !mon.fainted && mon.volatiles.as_slice().is_empty())
    }

    /// The flags so far: line index and reason.
    pub fn flags(&self) -> impl Iterator<Item = (usize, &str)> {
        self.flags
            .as_slice()
            .iter()
            .map(|f| (f.index, f.reason.as_str()))
    }

    /// Feed the next line. A line the grammar cannot take is a flag (kept, the state possibly part way changed, as in
    /// the reference); `input` is the caller's reading of the JSON of a `|request|` line (ignored for any other line).
    ///
    /// # Errors
    /// [`CoreError::Overflow`] when a fixed capacity was exceeded: the reader must not be used after it.
    pub fn feed(&mut self, raw: &str, input: Option<&RequestInput<'_>>) -> Result<(), CoreError> {
        let index = self.fed;
        self.fed += 1;
        match self.line(raw, input) {
            Ok(()) => Ok(()),
            Err(Fail::Cap(field)) => Err(CoreError::Overflow(field)),
            Err(Fail::Flag(reason)) => self
                .flags
                .push(Field::Flags, FlagRecord { index, reason })
                .map_err(|_| CoreError::Overflow(Field::Flags)),
        }
    }

    fn line(&mut self, raw: &str, input: Option<&RequestInput<'_>>) -> Res {
        self.parse_failed = false;
        if raw.starts_with("|split|") {
            return fail!("a |split| marker holds the opponent's secret half (refused)");
        }
        let line = match Parsed::parse(raw) {
            Ok(line) => line,
            Err(error) => {
                self.parse_failed = matches!(error, Fail::Flag(_));
                return Err(error);
            }
        };
        if NO_STATE.contains(&line.kind) {
            return Ok(());
        }
        self.handle(&line, input)
    }

    // ---- lookups ----

    fn side(&self, side: usize) -> Res<&SideState> {
        self.sides.get(side).map_or(cap(Field::Roster), Ok)
    }

    fn side_mut(&mut self, side: usize) -> Res<&mut SideState> {
        self.sides.get_mut(side).map_or(cap(Field::Roster), Ok)
    }

    fn mon(&self, side: usize, index: usize) -> Res<&Mon> {
        self.side(side)?
            .roster
            .get(index)
            .map_or(cap(Field::Roster), Ok)
    }

    fn mon_mut(&mut self, side: usize, index: usize) -> Res<&mut Mon> {
        self.side_mut(side)?
            .roster
            .get_mut(index)
            .map_or(cap(Field::Roster), Ok)
    }

    fn slot(&self, side: usize, letter: usize) -> Slot {
        self.sides
            .get(side)
            .and_then(|s| s.slots.get(letter))
            .copied()
            .unwrap_or(Slot::Absent)
    }

    fn set_slot(&mut self, side: usize, letter: usize, value: Slot) {
        if let Some(slot) = self
            .sides
            .get_mut(side)
            .and_then(|s| s.slots.get_mut(letter))
        {
            *slot = value;
        }
    }

    fn shown_name(&self, side: usize, letter: usize) -> Option<Name> {
        self.shown
            .get(side)
            .and_then(|s| s.get(letter))
            .copied()
            .flatten()
    }

    fn set_shown(&mut self, side: usize, letter: usize, value: Option<Name>) {
        if let Some(slot) = self.shown.get_mut(side).and_then(|s| s.get_mut(letter)) {
            *slot = value;
        }
    }

    fn disguise_at(&self, side: usize, letter: usize) -> Option<Disguise> {
        self.disguise
            .get(side)
            .and_then(|s| s.get(letter))
            .copied()
            .flatten()
    }

    fn set_disguise(&mut self, side: usize, letter: usize, value: Option<Disguise>) {
        if let Some(slot) = self.disguise.get_mut(side).and_then(|s| s.get_mut(letter)) {
            *slot = value;
        }
    }

    /// `sideOf`: the index of the side called `id` (`p1` to `p4`), or a flag.
    fn side_of(&self, id: &str, kind: &str) -> Res<usize> {
        if id == side_name(self.player) {
            Ok(0)
        } else if id == side_name(3 - self.player) {
            Ok(1)
        } else {
            fail!("unsupported side '{}' in {}", id, kind)
        }
    }

    /// `ref`: the side, the position and the name a Pokemon id spells.
    fn parse_r<'t>(&self, text: &'t str, kind: &str) -> Res<(usize, Option<usize>, &'t str)> {
        let Some(parts) = parse_ref(text) else {
            return fail!("'{}' is not a Pokemon id", text);
        };
        Ok((self.side_of(parts.side, kind)?, parts.letter, parts.name))
    }

    /// `mon`: the (side, roster index) a Pokemon id names.
    fn find(&self, text: &str, kind: &str) -> Res<(usize, usize)> {
        let (side, letter, name) = self.parse_r(text, kind)?;
        if let Some(letter) = letter {
            if let Slot::Held(index) = self.slot(side, letter) {
                if self
                    .shown_name(side, letter)
                    .is_some_and(|n| n.as_str() == name)
                {
                    return Ok((side, index));
                }
            }
        }
        let roster = &self.side(side)?.roster;
        if let Some(index) = roster.as_slice().iter().position(|m| m.named(name)) {
            return Ok((side, index));
        }
        fail!("'{}' names a Pokemon that has not been introduced", text)
    }

    /// `named`: the id of a name a line printed; a display name that is not its id is remembered.
    fn named(&mut self, text: &str) -> Res<Id> {
        let name = prefixed(text).map_or(text, |(_, name)| name);
        let id = to_id(name)?;
        if !id.is_empty() && name != id.as_str() {
            let label = put::<TEXT_BYTES>(name, Field::Text)?;
            if let Some(found) = self.labels.as_mut_slice().iter_mut().find(|l| l.id == id) {
                found.name = label;
            } else {
                self.labels
                    .push(Field::Labels, Label { id, name: label })
                    .map_err(|_| Fail::Cap(Field::Labels))?;
            }
        }
        Ok(id)
    }

    /// `effect(text).id`.
    fn effect_id(&mut self, text: &str) -> Res<Id> {
        self.named(text)
    }

    fn details(&self, text: &str) -> Res<Details> {
        let mut parts = text.split(", ");
        let name = parts.next().unwrap_or("");
        let hidden = name.ends_with("-*");
        let species = to_id(if hidden {
            name.get(..name.len() - 2).unwrap_or("")
        } else {
            name
        })?;
        let mut level = 100;
        let mut gender = None;
        let mut shiny = false;
        for part in parts {
            if let Some(digits_text) = part.strip_prefix('L') {
                if (1..=3).contains(&digits_text.len())
                    && digits_text.bytes().all(|b| b.is_ascii_digit())
                {
                    level = digits(digits_text)?.unwrap_or(100);
                    continue;
                }
            }
            if part == "M" || part == "F" {
                gender = part.chars().next();
            } else if part == "shiny" {
                shiny = true;
            } else {
                return fail!("unknown details field '{}'", part);
            }
        }
        let base = match self
            .data
            .species
            .iter()
            .find(|(id, _)| *id == species.as_str())
        {
            Some((_, base)) => put::<ID_BYTES>(base, Field::Id)?,
            None => species,
        };
        Ok(Details {
            species,
            base,
            hidden,
            level,
            gender,
            shiny,
        })
    }

    /// `revealFrom`: an item or ability a line says came from the Pokemon itself.
    fn reveal_from(&mut self, at: (usize, usize), line: &Parsed<'_>) -> Res {
        let Some(source) = line.tag("from") else {
            return Ok(());
        };
        if line.tag("of").is_some() {
            return Ok(());
        }
        let Some((kind, name)) = prefixed(source) else {
            return Ok(());
        };
        let id = to_id(name)?;
        let m = self.mon_mut(at.0, at.1)?;
        if kind == "item" {
            m.item = Some(id);
            m.item_known = true;
        } else if kind == "ability" {
            m.ability = Some(id);
        }
        Ok(())
    }

    /// `locate`: the roster index of the Pokemon a switch names.
    fn locate(&self, side: usize, name: &str, d: &Details) -> Res<Option<usize>> {
        let roster = &self.side(side)?.roster;
        if let Some(i) = roster.as_slice().iter().position(|m| m.named(name)) {
            return Ok(Some(i));
        }
        if roster.as_slice().first().is_some_and(|m| m.own) {
            return Ok(None);
        }
        Ok(roster.as_slice().iter().position(|m| {
            m.name.is_none()
                && m.base_species == d.base
                && (m.species.is_none() || m.species == Some(d.species))
        }))
    }

    /// `bind`: the roster entry of the Pokemon a switch names, made when it is a new foe.
    fn bind(&mut self, side: usize, name: &str, d: &Details) -> Res<usize> {
        if let Some(found) = self.locate(side, name, d)? {
            let held = self.mon_mut(side, found)?;
            if held.name.is_none() {
                held.name = Some(put::<NAME_BYTES>(name, Field::Nickname)?);
            }
            return Ok(found);
        }
        let state = self.side(side)?;
        need!(
            !state.roster.as_slice().first().is_some_and(|m| m.own),
            "'{}' is not in the own team",
            name
        );
        need!(
            !state
                .teamsize
                .is_some_and(|t| i64::try_from(state.roster.len()).is_ok_and(|n| n >= t)),
            "'{}' is more Pokemon than the team size",
            name
        );
        let mut created = Mon::new(false);
        created.name = Some(put::<NAME_BYTES>(name, Field::Nickname)?);
        created.base_species = d.base;
        self.push_mon(side, created)
    }

    fn push_mon(&mut self, side: usize, mon: Mon) -> Res<usize> {
        let state = self.side_mut(side)?;
        state
            .roster
            .push(Field::Roster, mon)
            .map_err(|_| Fail::Cap(Field::Roster))?;
        Ok(state.roster.len() - 1)
    }
}

// ---- handlers ----

impl PublicReader<'_> {
    fn handle(&mut self, line: &Parsed<'_>, input: Option<&RequestInput<'_>>) -> Res {
        match line.kind {
            "player" => self.on_player(line),
            "error" => {
                need!(
                    error_text(line.free),
                    "an |error| line that is not a choice refusal"
                );
                Ok(())
            }
            "tier" => self.on_tier(line),
            "gametype" => self.on_gametype(line),
            "clearpoke" => {
                self.on_clearpoke();
                Ok(())
            }
            "poke" => self.on_poke(line),
            "teamsize" => self.on_teamsize(line),
            "start" => {
                self.started = true;
                Ok(())
            }
            "turn" => {
                line.arity(1, Some(1))?;
                self.turn = integer(line.arg(0))?;
                Ok(())
            }
            "win" => self.on_win(line),
            "tie" => {
                self.winner = Some(Winner::Tie);
                Ok(())
            }
            "request" => self.on_request(input),
            "switch" | "drag" => self.on_switch(line),
            "detailschange" => self.on_detailschange(line),
            "-formechange" => self.on_formechange(line),
            "swap" => self.on_swap(line),
            "replace" => self.on_replace(line),
            "-activate" => self.on_activate(line),
            "move" => self.on_move(line),
            "faint" => self.on_faint(line),
            "-damage" | "-heal" => self.on_hp(line, true),
            "-sethp" => self.on_hp(line, false),
            "-status" => self.on_status(line),
            "-curestatus" => {
                line.arity(2, Some(2))?;
                let at = self.find(line.arg(0), line.kind)?;
                self.mon_mut(at.0, at.1)?.status = None;
                Ok(())
            }
            "-cureteam" => self.on_cureteam(line),
            "-boost" | "-unboost" | "-setboost" => self.on_boost(line),
            "-swapboost" => self.on_swapboost(line),
            "-invertboost" => {
                line.arity(1, Some(1))?;
                let at = self.find(line.arg(0), line.kind)?;
                for v in &mut self.mon_mut(at.0, at.1)?.boosts {
                    *v = -*v;
                }
                Ok(())
            }
            "-clearboost" => {
                line.arity(1, Some(1))?;
                let at = self.find(line.arg(0), line.kind)?;
                self.mon_mut(at.0, at.1)?.boosts = [0; 7];
                Ok(())
            }
            "-clearallboost" => {
                for side in &mut self.sides {
                    for m in side.roster.as_mut_slice() {
                        m.boosts = [0; 7];
                    }
                }
                Ok(())
            }
            "-clearpositiveboost" => {
                line.arity(3, Some(3))?;
                let at = self.find(line.arg(0), line.kind)?;
                self.find(line.arg(1), line.kind)?;
                for v in &mut self.mon_mut(at.0, at.1)?.boosts {
                    *v = (*v).min(0);
                }
                Ok(())
            }
            "-clearnegativeboost" => {
                line.arity(1, Some(1))?;
                let at = self.find(line.arg(0), line.kind)?;
                for v in &mut self.mon_mut(at.0, at.1)?.boosts {
                    *v = (*v).max(0);
                }
                Ok(())
            }
            "-copyboost" => {
                line.arity(2, Some(2))?;
                let copier = self.find(line.arg(0), line.kind)?;
                let from = self.find(line.arg(1), line.kind)?;
                let boosts = self.mon(from.0, from.1)?.boosts;
                self.mon_mut(copier.0, copier.1)?.boosts = boosts;
                Ok(())
            }
            "-weather" => {
                line.arity(1, Some(1))?;
                self.weather = if line.arg(0) == "none" {
                    None
                } else {
                    Some(self.named(line.arg(0))?)
                };
                Ok(())
            }
            "-fieldstart" => self.on_fieldstart(line),
            "-fieldend" => self.on_fieldend(line),
            "-sidestart" => self.on_sidestart(line),
            "-sideend" => self.on_sideend(line),
            "-swapsideconditions" => {
                let [own, opponent] = &mut self.sides;
                core::mem::swap(&mut own.conditions, &mut opponent.conditions);
                Ok(())
            }
            "-start" => self.on_vstart(line),
            "-end" => self.on_vend(line),
            "-item" => self.on_item(line),
            "-enditem" => self.on_enditem(line),
            "-ability" => self.on_ability(line),
            "-endability" => {
                line.arity(1, Some(1))?;
                let at = self.find(line.arg(0), line.kind)?;
                self.mon_mut(at.0, at.1)?.ability_suppressed = true;
                Ok(())
            }
            "-transform" => self.on_transform(line),
            "-mega" => self.on_mega(line),
            _ => fail!("no rule for line type '{}'", line.kind),
        }
    }

    fn on_player(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(1, Some(4))?;
        let side = self.side_of(line.arg(0), line.kind)?;
        if line.argc > 1 {
            let name = line.arg(1);
            let username = if name.is_empty() {
                None
            } else {
                Some(put::<TEXT_BYTES>(name, Field::Text)?)
            };
            self.side_mut(side)?.username = username;
        }
        Ok(())
    }

    fn on_tier(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(1, Some(1))?;
        let name = line.arg(0);
        self.format_name = if name.is_empty() {
            None
        } else {
            Some(put::<TEXT_BYTES>(name, Field::Text)?)
        };
        Ok(())
    }

    fn on_gametype(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(1, Some(1))?;
        let kind = line.arg(0);
        let letters = match kind {
            "singles" => 1,
            "doubles" => 2,
            "triples" => 3,
            _ => return fail!("unsupported gametype '{}'", kind),
        };
        self.gametype = Some(put::<ID_BYTES>(kind, Field::Id)?);
        for side in &mut self.sides {
            side.slots = [Slot::Absent; LETTERS];
            for slot in side.slots.iter_mut().take(letters) {
                *slot = Slot::Empty;
            }
        }
        Ok(())
    }

    fn on_clearpoke(&mut self) {
        if let Some(side) = self.sides.get_mut(1) {
            side.roster.clear();
            for slot in &mut side.slots {
                if *slot != Slot::Absent {
                    *slot = Slot::Empty;
                }
            }
        }
        if let Some(row) = self.shown.get_mut(1) {
            *row = [None; LETTERS];
        }
        if let Some(row) = self.disguise.get_mut(1) {
            *row = [None; LETTERS];
        }
    }

    fn on_poke(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(2, Some(3))?;
        if line.has(2) {
            let text = line.arg(2);
            need!(
                text.is_empty() || text == "item",
                "unknown item flag '{}'",
                text
            );
        }
        let side = self.side_of(line.arg(0), line.kind)?;
        let d = self.details(line.arg(1))?;
        if side == 0 {
            return Ok(());
        }
        let mut m = Mon::new(false);
        m.base_species = d.base;
        m.species = if d.hidden { None } else { Some(d.species) };
        m.level = Some(d.level);
        m.gender = d.gender;
        m.shiny = d.shiny;
        self.push_mon(side, m)?;
        Ok(())
    }

    fn on_teamsize(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(2, Some(2))?;
        let side = self.side_of(line.arg(0), line.kind)?;
        let size = integer(line.arg(1))?;
        self.side_mut(side)?.teamsize = Some(size);
        Ok(())
    }

    fn on_win(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(1, Some(1))?;
        let name = line.arg(0);
        let is = |side: &SideState| side.username.as_ref().is_some_and(|u| u.as_str() == name);
        let winner = if is(self.side(0)?) {
            Winner::Own
        } else if is(self.side(1)?) {
            Winner::Opponent
        } else {
            return fail!("'{}' is neither player", name);
        };
        self.winner = Some(winner);
        Ok(())
    }

    // ---- requests ----

    /// `ownByIdent`: the own roster entry a request entry names, made when it is new.
    fn own_by_ident(&mut self, ident: &str) -> Res<usize> {
        let name = side_prefix(ident).map_or("", |_| ident.get(4..).unwrap_or(""));
        if let Some(found) = self
            .side(0)?
            .roster
            .as_slice()
            .iter()
            .position(|m| m.named(name))
        {
            return Ok(found);
        }
        let mut created = Mon::new(true);
        created.name = Some(put::<NAME_BYTES>(name, Field::Nickname)?);
        self.push_mon(0, created)
    }

    /// `settleOwn`: an own request names the real Pokemon in each position, which settles a disguise.
    fn settle_own(&mut self, entries: &[RequestEntry<'_>]) -> Res {
        for (i, entry) in entries.iter().enumerate() {
            let Some(d) = self.disguise_at(0, i) else {
                continue;
            };
            let real = self.own_by_ident(entry.ident)?;
            let is_illusion = to_id(entry.ability)?.as_str() == "illusion";
            if !entry.active || real == d.index || !is_illusion {
                self.set_disguise(0, i, None);
                continue;
            }
            self.settle(0, i, real)?;
        }
        Ok(())
    }

    fn on_request(&mut self, input: Option<&RequestInput<'_>>) -> Res {
        let body = match input {
            None | Some(RequestInput::NotJson) => return fail!("a request that is not JSON"),
            Some(RequestInput::NoSide) => return fail!("a request with no side"),
            Some(RequestInput::OtherPlayer) => {
                return fail!("a request for the other player (refused: a secret half)");
            }
            Some(RequestInput::NoPhase) => return fail!("a request with no phase"),
            Some(RequestInput::Parsed(body)) => body,
        };
        self.requests += 1;
        let preview = body.kind == ReqKind::Preview;
        if !preview {
            self.settle_own(body.entries)?;
        }
        let mut listed: FixedVec<usize, ROSTER> = FixedVec::new();
        for entry in body.entries {
            let at = self.own_by_ident(entry.ident)?;
            let d = self.details(entry.details)?;
            let item = match entry.item {
                Some(text) => Some(to_id(text)?),
                None => None,
            };
            let ability = to_id(entry.ability)?;
            let mut stats: FixedVec<Stat, STATS> = FixedVec::new();
            for (key, value) in entry.stats {
                let stat = Stat {
                    key: put::<STAT_KEY_BYTES>(key, Field::Stats)?,
                    value: *value,
                };
                stats
                    .push(Field::Stats, stat)
                    .map_err(|_| Fail::Cap(Field::Stats))?;
            }
            let mut moves: FixedVec<Id, MOVES_OWN> = FixedVec::new();
            for text in entry.moves {
                moves
                    .push(Field::Moves, to_id(text)?)
                    .map_err(|_| Fail::Cap(Field::Moves))?;
            }
            let m = self.mon_mut(0, at)?;
            m.base_species = d.base;
            m.species = Some(d.species);
            m.level = Some(d.level);
            m.gender = d.gender;
            m.shiny = d.shiny;
            set_hp(m, entry.condition, true)?;
            m.item = item;
            m.item_known = true;
            m.ability = if ability.is_empty() {
                None
            } else {
                Some(ability)
            };
            m.stats = Some(stats);
            m.moves_own = Some(moves);
            listed
                .push(Field::Roster, at)
                .map_err(|_| Fail::Cap(Field::Roster))?;
        }
        if !preview {
            for (i, m) in self
                .side_mut(0)?
                .roster
                .as_mut_slice()
                .iter_mut()
                .enumerate()
            {
                m.brought = Some(listed.as_slice().contains(&i));
            }
        }
        for (index, active) in body.actives.iter().enumerate() {
            let Some(at) = listed.get(index).copied() else {
                return fail!("a request with more active entries than Pokemon");
            };
            for mv in active.moves {
                if let Some(pp) = mv.pp {
                    let id = to_id(mv.id)?;
                    let m = self.mon_mut(0, at)?;
                    if let Some(found) = m.pp.as_mut_slice().iter_mut().find(|e| e.id == id) {
                        found.pp = pp;
                    } else {
                        m.pp.push(Field::Pp, PpEntry { id, pp })
                            .map_err(|_| Fail::Cap(Field::Pp))?;
                    }
                }
                if let Some(name) = mv.name {
                    self.named(name)?;
                }
            }
            self.mon_mut(0, at)?.can_mega_evo = active.can_mega;
        }
        self.request_kind = Some(body.kind);
        Ok(())
    }

    // ---- Illusion ----

    /// `settle`: the Pokemon at `letter` is `real`; carry over what was seen there and put the one it was shown as
    /// back.
    fn settle(&mut self, side: usize, letter: usize, real: usize) -> Res {
        let taken = self.disguise_at(side, letter);
        self.set_disguise(side, letter, None);
        let Some(Disguise {
            index,
            before: Some(before),
        }) = taken
        else {
            return fail!("the disguise was not on the roster");
        };
        let shown = *self.mon(side, index)?;
        need!(
            !self
                .mon(side, real)?
                .active_slot
                .is_some_and(|slot| slot != letter),
            "the replaced Pokemon is already in play"
        );
        carry(&shown, &before, self.mon_mut(side, real)?, letter)?;
        *self.mon_mut(side, index)? = before;
        if before.active_slot.is_some() {
            self.mon_mut(side, index)?.switch_out();
        }
        self.set_slot(side, letter, Slot::Held(real));
        Ok(())
    }

    fn on_replace(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(2, Some(3))?;
        let (side, letter, name) = self.parse_r(line.arg(0), line.kind)?;
        let held = letter.and_then(|l| match self.slot(side, l) {
            Slot::Held(index) => Some((l, index)),
            _ => None,
        });
        let Some((letter, slot_index)) = held else {
            return fail!("replace names a position nobody holds");
        };
        let d = self.details(line.arg(1))?;
        let real;
        if let Some(disguised) = self.disguise_at(side, letter) {
            let mut named = 0;
            let mut named_first = None;
            let mut unnamed = 0;
            let mut unnamed_first = None;
            for (i, m) in self.side(side)?.roster.as_slice().iter().enumerate() {
                if i == disguised.index || m.phantom {
                    continue;
                }
                if m.named(name) {
                    named += 1;
                    named_first.get_or_insert(i);
                }
                if !m.own
                    && m.name.is_none()
                    && m.base_species == d.base
                    && (m.species.is_none() || m.species == Some(d.species))
                {
                    unnamed += 1;
                    unnamed_first.get_or_insert(i);
                }
            }
            let (count, first) = if named > 0 {
                (named, named_first)
            } else {
                (unnamed, unnamed_first)
            };
            let Some(found) = first.filter(|_| count == 1) else {
                return fail!("a replace that names no single Pokemon of the roster");
            };
            real = found;
            self.settle(side, letter, real)?;
        } else {
            real = slot_index;
            let m = self.mon(side, real)?;
            need!(
                m.own && m.named(name),
                "a replace with no disguise on record"
            );
        }
        need!(
            self.mon(side, real)?.base_species == d.base,
            "the Pokemon shown in a replace is not the roster's"
        );
        let shown_name = put::<NAME_BYTES>(name, Field::Nickname)?;
        let m = self.mon_mut(side, real)?;
        m.name = Some(shown_name);
        m.brought = Some(true);
        m.species = Some(d.species);
        m.level = Some(d.level);
        m.gender = d.gender;
        m.shiny = d.shiny;
        m.ability = Some(put::<ID_BYTES>("illusion", Field::Id)?);
        self.set_shown(side, letter, Some(shown_name));
        if line.has(2) {
            set_hp(self.mon_mut(side, real)?, line.arg(2), true)?;
        }
        Ok(())
    }

    // ---- switches and positions ----

    fn on_switch(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(3, Some(3))?;
        let (side, letter, name) = self.parse_r(line.arg(0), line.kind)?;
        let letter = match letter {
            Some(l) if self.slot(side, l) != Slot::Absent => l,
            _ => return fail!("a switch needs an active position"),
        };
        let d = self.details(line.arg(1))?;
        let located = self.locate(side, name, &d)?;
        let mut before = match located {
            Some(i) => Some(*self.mon(side, i)?),
            None => None,
        };
        let mut idx = self.bind(side, name, &d)?;
        let current = *self.mon(side, idx)?;
        if current.fainted && !current.own {
            // A fainted Pokemon cannot come back: the one that fainted was an Illusion user shown as this one.
            let mut dead = current;
            dead.phantom = true;
            self.push_mon(side, dead)?;
            let mut fresh = Mon::new(false);
            fresh.name = dead.name;
            fresh.base_species = dead.base_species;
            fresh.species = dead.species;
            *self.mon_mut(side, idx)? = fresh;
            before = Some(fresh);
        }
        let mut twin = false;
        let held = *self.mon(side, idx)?;
        if held.active_slot.is_some_and(|slot| slot != letter) {
            // Shown in two positions: one of the two is an Illusion user, and the channel does not say which.
            twin = true;
            let mut extra = if held.own {
                let mut copy = held;
                copy.moves_revealed.clear();
                copy
            } else {
                let mut fresh = Mon::new(false);
                fresh.name = held.name;
                fresh.base_species = held.base_species;
                fresh
            };
            extra.phantom = true;
            idx = self.push_mon(side, extra)?;
            before = Some(extra);
        }
        self.set_disguise(side, letter, Some(Disguise { index: idx, before }));
        let previous = self.slot(side, letter);
        // Baton Pass and Shed Tail: the engine's `copyVolatileFrom` hands the outgoing Pokemon's stat stages (Baton Pass
        // only) and its passable volatiles to the incoming one without a line of their own.
        let cause = to_id(line.tag("from").unwrap_or(""))?;
        let mut passed: Option<Passed> = None;
        if let Slot::Held(p) = previous {
            let shed = cause.as_str() == "shedtail";
            if shed || cause.as_str() == "batonpass" {
                let Some(table) = self.data.volatile_copy else {
                    return fail!("no volatile-copy table for a Baton Pass or Shed Tail switch");
                };
                let out = *self.mon(side, p)?;
                let keeps = |v: &str| {
                    if shed {
                        table.shed_tail_copies.contains(&v)
                    } else {
                        !table.not_copied.contains(&v)
                            && !table.not_copied.contains(&strip_derived(v))
                    }
                };
                let mut volatiles: FixedVec<Id, VOLATILES> = FixedVec::new();
                for v in out.volatiles.as_slice() {
                    if keeps(v.as_str()) {
                        volatiles
                            .push(Field::Volatiles, *v)
                            .map_err(|_| Fail::Cap(Field::Volatiles))?;
                    }
                }
                passed = Some(Passed {
                    boosts: if shed { [0; 7] } else { out.boosts },
                    volatiles,
                    suppressed: out.ability_suppressed && keeps("gastroacid"),
                });
            }
        }
        if let Slot::Held(p) = previous {
            self.mon_mut(side, p)?.switch_out();
        }
        self.set_slot(side, letter, Slot::Held(idx));
        self.set_shown(
            side,
            letter,
            Some(put::<NAME_BYTES>(name, Field::Nickname)?),
        );
        let m = self.mon_mut(side, idx)?;
        m.switch_out();
        if let Some(p) = passed {
            m.boosts = p.boosts;
            m.volatiles = p.volatiles;
            m.ability_suppressed = p.suppressed;
        }
        m.active_slot = Some(letter);
        m.brought = Some(true);
        m.species = Some(d.species);
        m.level = Some(d.level);
        m.gender = d.gender;
        m.shiny = d.shiny;
        if !m.own && m.base_species.is_empty() {
            m.base_species = d.base;
        }
        set_hp(m, line.arg(2), true)?;
        if twin {
            return fail!("a Pokemon shown in two positions (an Illusion twin) is not reconciled");
        }
        Ok(())
    }

    fn on_swap(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(2, Some(2))?;
        let (side, letter, name) = self.parse_r(line.arg(0), line.kind)?;
        let target = integer(line.arg(1))?;
        let target = usize::try_from(target).ok().filter(|t| *t < LETTERS);
        let (Some(letter), Some(target)) = (letter, target) else {
            return fail!("swap names an unknown position");
        };
        need!(
            self.slot(side, letter) != Slot::Absent && self.slot(side, target) != Slot::Absent,
            "swap names an unknown position"
        );
        need!(
            matches!(self.slot(side, letter), Slot::Held(_))
                && self
                    .shown_name(side, letter)
                    .is_some_and(|n| n.as_str() == name),
            "swap of a Pokemon that is not in that position"
        );
        let (a, b) = (self.slot(side, letter), self.slot(side, target));
        self.set_slot(side, letter, b);
        self.set_slot(side, target, a);
        let (sa, sb) = (self.shown_name(side, letter), self.shown_name(side, target));
        self.set_shown(side, letter, sb);
        self.set_shown(side, target, sa);
        let (da, db) = (
            self.disguise_at(side, letter),
            self.disguise_at(side, target),
        );
        self.set_disguise(side, letter, db);
        self.set_disguise(side, target, da);
        for position in [letter, target] {
            if let Slot::Held(index) = self.slot(side, position) {
                self.mon_mut(side, index)?.active_slot = Some(position);
            }
        }
        Ok(())
    }

    fn on_faint(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(1, Some(1))?;
        let (side, letter, _) = self.parse_r(line.arg(0), line.kind)?;
        let at = self.find(line.arg(0), line.kind)?;
        let m = self.mon_mut(at.0, at.1)?;
        m.fainted = true;
        m.hp_num = Some(0);
        if let Some(letter) = letter {
            if self.slot(side, letter) == Slot::Held(at.1) {
                self.set_slot(side, letter, Slot::Empty);
                self.set_disguise(side, letter, None);
            }
        }
        let m = self.mon_mut(at.0, at.1)?;
        m.switch_out();
        m.status = None;
        Ok(())
    }

    fn on_hp(&mut self, line: &Parsed<'_>, with_status: bool) -> Res {
        line.arity(2, Some(2))?;
        let at = self.find(line.arg(0), line.kind)?;
        set_hp(self.mon_mut(at.0, at.1)?, line.arg(1), with_status)?;
        if with_status {
            self.reveal_from(at, line)?;
        }
        Ok(())
    }

    fn on_detailschange(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(2, Some(3))?;
        let at = self.find(line.arg(0), line.kind)?;
        let d = self.details(line.arg(1))?;
        let m = self.mon_mut(at.0, at.1)?;
        m.species = Some(d.species);
        m.level = Some(d.level);
        m.gender = d.gender;
        m.shiny = d.shiny;
        if line.has(2) {
            set_hp(m, line.arg(2), true)?;
        }
        Ok(())
    }

    fn on_formechange(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(2, Some(3))?;
        let at = self.find(line.arg(0), line.kind)?;
        let id = to_id(line.arg(1))?;
        self.mon_mut(at.0, at.1)?.temp_species = Some(id);
        Ok(())
    }

    fn on_activate(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(1, Some(4))?;
        if line.argc > 1 && to_id(line.arg(1))?.as_str() == "moveskillswap" {
            let at = self.find(line.arg(0), line.kind)?;
            self.mon_mut(at.0, at.1)?.ability = None;
            if let Some(of) = line.tag("of") {
                let other = self.find(of, line.kind)?;
                self.mon_mut(other.0, other.1)?.ability = None;
            }
        }
        Ok(())
    }

    fn on_move(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(2, Some(3))?;
        let at = self.find(line.arg(0), line.kind)?;
        let id = self.named(line.arg(1))?;
        let target = line.arg(2);
        if !target.is_empty() && target != "null" {
            self.parse_r(target, line.kind)?;
        }
        if line.tag("from").is_none() {
            let m = self.mon_mut(at.0, at.1)?;
            if !m.moves_revealed.as_slice().contains(&id) {
                push_move(&mut m.moves_revealed, id)?;
            }
        }
        Ok(())
    }

    fn on_status(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(2, Some(2))?;
        let at = self.find(line.arg(0), line.kind)?;
        let id = to_id(line.arg(1))?;
        self.mon_mut(at.0, at.1)?.status = Some(id);
        self.reveal_from(at, line)
    }

    fn on_cureteam(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(1, Some(1))?;
        let (side, _, _) = self.parse_r(line.arg(0), line.kind)?;
        for m in self.side_mut(side)?.roster.as_mut_slice() {
            m.status = None;
        }
        Ok(())
    }

    // ---- stat stages ----

    fn on_boost(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(3, Some(3))?;
        let at = self.find(line.arg(0), line.kind)?;
        let stat = line.arg(1);
        let Some(si) = stat_index(stat) else {
            return fail!("unknown stat '{}'", stat);
        };
        let amount = integer(line.arg(2))?;
        let current = self.mon(at.0, at.1)?.boosts.get(si).copied().unwrap_or(0);
        let value = match line.kind {
            "-boost" => current + amount,
            "-unboost" => current - amount,
            _ => amount,
        };
        need!(value.abs() <= MAX_BOOST, "boost {} is outside -6..6", value);
        if let Some(slot) = self.mon_mut(at.0, at.1)?.boosts.get_mut(si) {
            *slot = value;
        }
        self.reveal_from(at, line)
    }

    fn swap_stat(&mut self, a: (usize, usize), b: (usize, usize), stat: &str) -> Res {
        let Some(si) = stat_index(stat) else {
            return fail!("unknown stat '{}'", stat);
        };
        let va = self.mon(a.0, a.1)?.boosts.get(si).copied().unwrap_or(0);
        let vb = self.mon(b.0, b.1)?.boosts.get(si).copied().unwrap_or(0);
        if let Some(slot) = self.mon_mut(a.0, a.1)?.boosts.get_mut(si) {
            *slot = vb;
        }
        if let Some(slot) = self.mon_mut(b.0, b.1)?.boosts.get_mut(si) {
            *slot = va;
        }
        Ok(())
    }

    fn on_swapboost(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(2, Some(3))?;
        let a = self.find(line.arg(0), line.kind)?;
        let b = self.find(line.arg(1), line.kind)?;
        if line.has(2) {
            for stat in line.arg(2).split(',') {
                self.swap_stat(a, b, stat.trim_matches(js_space))?;
            }
        } else {
            for stat in STAT_KEYS {
                self.swap_stat(a, b, stat)?;
            }
        }
        Ok(())
    }

    // ---- field and sides ----

    fn on_fieldstart(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(1, Some(1))?;
        let id = self.effect_id(line.arg(0))?;
        if self.data.terrains.contains(&id.as_str()) {
            self.terrain = Some(id);
        } else {
            add_sorted(&mut self.field_conditions, id)
                .map_err(|_| Fail::Cap(Field::FieldConditions))?;
        }
        Ok(())
    }

    fn on_fieldend(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(1, Some(1))?;
        let id = self.effect_id(line.arg(0))?;
        if self.data.terrains.contains(&id.as_str()) {
            if self.terrain == Some(id) {
                self.terrain = None;
            }
        } else {
            self.field_conditions.remove_where(|c| *c == id);
        }
        Ok(())
    }

    /// `sideConditionName` then `sideOfArg`: the condition id and the side a `-sidestart` or `-sideend` names.
    fn side_condition(&mut self, line: &Parsed<'_>) -> Res<(Id, usize)> {
        line.arity(2, Some(2))?;
        let text = line.arg(0);
        let Some(side_id) = side_prefix(text) else {
            return fail!("'{}' is not a side", text);
        };
        let id = self.effect_id(line.arg(1))?;
        let side = self.side_of(side_id, line.kind)?;
        Ok((id, side))
    }

    fn on_sidestart(&mut self, line: &Parsed<'_>) -> Res {
        let (id, side) = self.side_condition(line)?;
        let conditions = &mut self.side_mut(side)?.conditions;
        if let Some(found) = conditions.as_mut_slice().iter_mut().find(|c| c.id == id) {
            found.layers += 1;
            return Ok(());
        }
        conditions
            .push(Field::SideConditions, Cond { id, layers: 1 })
            .map_err(|_| Fail::Cap(Field::SideConditions))
    }

    fn on_sideend(&mut self, line: &Parsed<'_>) -> Res {
        let (id, side) = self.side_condition(line)?;
        self.side_mut(side)?.conditions.remove_where(|c| c.id == id);
        Ok(())
    }

    // ---- volatiles, items, abilities, formes ----

    fn on_vstart(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(2, Some(3))?;
        let at = self.find(line.arg(0), line.kind)?;
        let text = line.arg(1);
        let Some((kind, name)) = volatile(text).filter(|_| text.len() <= 64) else {
            return fail!("'{}' is not a volatile id", text);
        };
        let id = self.named(name)?;
        let m = self.mon_mut(at.0, at.1)?;
        if kind == Some("ability") {
            m.ability = Some(id);
        }
        add_sorted(&mut m.volatiles, id)
    }

    fn on_vend(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(2, Some(3))?;
        let at = self.find(line.arg(0), line.kind)?;
        let text = line.arg(1);
        let Some((_, name)) = volatile(text).filter(|_| text.len() <= 64) else {
            return fail!("'{}' is not a volatile id", text);
        };
        let id = to_id(name)?;
        self.mon_mut(at.0, at.1)?
            .volatiles
            .remove_where(|v| *v == id);
        Ok(())
    }

    fn on_item(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(2, Some(2))?;
        let at = self.find(line.arg(0), line.kind)?;
        let id = self.named(line.arg(1))?;
        let m = self.mon_mut(at.0, at.1)?;
        m.item = Some(id);
        m.item_known = true;
        m.item_lost = false;
        // An item that came from elsewhere is not the Pokemon's own: a `[from]` other than Frisk, which shows the
        // target's own item.
        if let Some(origin) = line.tag("from") {
            if to_id(origin)?.as_str() != "abilityfrisk" {
                self.mon_mut(at.0, at.1)?.item_received = true;
            } else if let Some(of) = line.tag("of") {
                let frisker = self.find(of, line.kind)?;
                self.mon_mut(frisker.0, frisker.1)?.ability =
                    Some(put::<ID_BYTES>("frisk", Field::Id)?);
            }
        }
        Ok(())
    }

    fn on_enditem(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(2, Some(2))?;
        let at = self.find(line.arg(0), line.kind)?;
        need!(
            !line.arg(1).is_empty() || line.tag("from") == Some("move: Fling"),
            "an item end names no item"
        );
        let m = self.mon_mut(at.0, at.1)?;
        m.item = None;
        m.item_known = true;
        m.item_lost = true;
        Ok(())
    }

    fn on_ability(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(2, Some(3))?;
        let at = self.find(line.arg(0), line.kind)?;
        let id = self.named(line.arg(1))?;
        let from = line.tag("from");
        let of = line.tag("of");
        let m = self.mon_mut(at.0, at.1)?;
        m.ability = Some(id);
        m.ability_suppressed = false;
        // An ability a move or another ability gave or copied is not the Pokemon's own.
        if from.is_some() || of.is_some() {
            m.ability_received = true;
        }
        if let (Some(from), Some(holder)) = (from, of) {
            let source = to_id(from)?;
            if matches!(source.as_str(), "abilitytrace" | "moveroleplay") {
                let other = self.find(holder, line.kind)?;
                self.mon_mut(other.0, other.1)?.ability = Some(id);
            }
        }
        Ok(())
    }

    fn on_transform(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(2, Some(2))?;
        let at = self.find(line.arg(0), line.kind)?;
        let target = self.find(line.arg(1), line.kind)?;
        let t = *self.mon(target.0, target.1)?;
        let transform = put::<ID_BYTES>("transform", Field::Id)?;
        let m = self.mon_mut(at.0, at.1)?;
        m.temp_species = t.temp_species.filter(|s| !s.is_empty()).or(t.species);
        m.boosts = t.boosts;
        add_sorted(&mut m.volatiles, transform)
    }

    fn on_mega(&mut self, line: &Parsed<'_>) -> Res {
        line.arity(3, Some(3))?;
        let at = self.find(line.arg(0), line.kind)?;
        let stone = self.named(line.arg(2))?;
        let m = self.mon_mut(at.0, at.1)?;
        m.mega = true;
        m.mega_stone = Some(stone);
        m.can_mega_evo = false;
        Ok(())
    }
}

/// `carry`: what `shown` gained since `before` goes over to `real`.
fn carry(shown: &Mon, before: &Mon, real: &mut Mon, letter: usize) -> Res {
    real.hp_num = shown.hp_num;
    real.hp_den = shown.hp_den;
    real.status = shown.status;
    real.fainted = shown.fainted;
    if shown.item != before.item
        || shown.item_known != before.item_known
        || shown.item_lost != before.item_lost
        || shown.item_received != before.item_received
    {
        real.item = shown.item;
        real.item_known = shown.item_known;
        real.item_lost = shown.item_lost;
        real.item_received = shown.item_received;
    }
    if shown.ability != before.ability || shown.ability_received != before.ability_received {
        real.ability = shown.ability;
        real.ability_received = shown.ability_received;
    }
    if shown.mega != before.mega {
        real.mega = shown.mega;
        real.mega_stone = shown.mega_stone;
    }
    real.boosts = shown.boosts;
    real.volatiles = shown.volatiles;
    real.temp_species = shown.temp_species;
    real.ability_suppressed = shown.ability_suppressed;
    for mv in shown.moves_revealed.as_slice() {
        if !real.moves_revealed.as_slice().contains(mv)
            && !before.moves_revealed.as_slice().contains(mv)
        {
            push_move(&mut real.moves_revealed, *mv)?;
        }
    }
    real.active_slot = Some(letter);
    real.brought = Some(true);
    Ok(())
}

// ---- captions ----

/// `who`: the Pokemon's name without its position.
fn who(text: &str) -> &str {
    parse_ref(text).map_or(text, |r| r.name)
}

/// `words`: the text without a `move: `, `ability: ` or `item: ` prefix.
fn words(text: &str) -> &str {
    prefixed(text).map_or(text, |(_, name)| name)
}

fn stat_name(stat: &str) -> &str {
    match stat {
        "atk" => "Attack",
        "def" => "Defense",
        "spa" => "Sp. Atk",
        "spd" => "Sp. Def",
        "spe" => "Speed",
        "accuracy" => "accuracy",
        "evasion" => "evasiveness",
        other => other,
    }
}

/// The text before the first comma (`text.split(",")[0]`).
fn before_comma(text: &str) -> &str {
    text.split(',').next().unwrap_or("")
}

/// `caption` of the reference: what to show for the line, `false` when it has none.
fn write_caption(out: &mut Caption, p: &Parsed<'_>) -> Result<bool, fmt::Error> {
    let (a0, a1, a2) = (p.arg(0), p.arg(1), p.arg(2));
    match p.kind {
        "turn" => write!(out, "Turn {a0}")?,
        "switch" => write!(out, "{} ({}) was sent out", who(a0), before_comma(a1))?,
        "drag" => write!(out, "{} was dragged out", who(a0))?,
        "move" => {
            write!(out, "{} used {a1}", who(a0))?;
            if !a2.is_empty() && a2 != "null" {
                write!(out, " on {}", who(a2))?;
            }
        }
        "-damage" | "-heal" => {
            let verb = if p.kind == "-damage" {
                "lost"
            } else {
                "regained"
            };
            write!(out, "{} {verb} HP", who(a0))?;
            if let Some(from) = p.tag("from").filter(|f| !f.is_empty()) {
                write!(out, " ({})", words(from))?;
            }
        }
        "-sethp" => write!(out, "{}'s HP was set", who(a0))?,
        "faint" => write!(out, "{} fainted", who(a0))?,
        "-status" => write!(out, "{} was afflicted: {a1}", who(a0))?,
        "-curestatus" => write!(out, "{} was cured of {a1}", who(a0))?,
        "-cureteam" => out.write_str("The team was cured")?,
        "-boost" | "-unboost" => {
            let verb = if p.kind == "-boost" { "rose" } else { "fell" };
            write!(out, "{}'s {} {verb}", who(a0), stat_name(a1))?;
            if a2 != "1" {
                write!(out, " by {a2}")?;
            }
        }
        "-setboost" => write!(out, "{}'s {} was set to {a2}", who(a0), stat_name(a1))?,
        "-clearallboost" => out.write_str("All stat changes were reset")?,
        "-clearboost" => write!(out, "{}'s stat changes were reset", who(a0))?,
        "-supereffective" => out.write_str("It's super effective!")?,
        "-resisted" => out.write_str("It's not very effective")?,
        "-immune" => write!(out, "{} is unaffected", who(a0))?,
        "-crit" => out.write_str("A critical hit!")?,
        "-miss" => write!(out, "{}'s attack missed", who(a0))?,
        "-fail" => out.write_str("But it failed")?,
        "cant" => {
            write!(out, "{} can't move", who(a0))?;
            if !a1.is_empty() {
                write!(out, " ({})", words(a1))?;
            }
        }
        "-weather" => {
            if a0 == "none" {
                out.write_str("The weather cleared")?;
            } else {
                write!(out, "Weather: {a0}")?;
            }
        }
        "-fieldstart" => write!(out, "{} began", words(a0))?,
        "-fieldend" => write!(out, "{} ended", words(a0))?,
        "-sidestart" => write!(out, "{} began on {}", words(a1), words(a0))?,
        "-sideend" => write!(out, "{} ended on {}", words(a1), words(a0))?,
        "-start" => write!(out, "{}: {} began", who(a0), words(a1))?,
        "-end" => write!(out, "{}: {} ended", who(a0), words(a1))?,
        "-item" => write!(out, "{} has {a1}", who(a0))?,
        "-enditem" => write!(out, "{} lost its {a1}", who(a0))?,
        "-ability" => write!(out, "{} has {a1}", who(a0))?,
        "-mega" => write!(out, "{} Mega Evolved", who(a0))?,
        "detailschange" => write!(out, "{} changed forme: {}", who(a0), before_comma(a1))?,
        "-formechange" => write!(out, "{} changed forme: {a1}", who(a0))?,
        "-transform" => write!(out, "{} transformed into {}", who(a0), who(a1))?,
        "replace" => write!(
            out,
            "{} was really {} (the disguise ended)",
            who(a0),
            before_comma(a1)
        )?,
        "swap" => write!(out, "{} changed places", who(a0))?,
        "win" => write!(out, "{a0} won the battle")?,
        "tie" => out.write_str("The battle ended in a tie")?,
        "error" => write!(out, "Choice refused: {}", p.free)?,
        "-message" | "-hint" => out.write_str(p.free)?,
        "-activate" | "-singleturn" | "-singlemove" => {
            write!(out, "{}: {}", who(a0), words(a1))?;
        }
        "-prepare" => write!(out, "{} is preparing {a1}", who(a0))?,
        "-block" => write!(out, "{} was protected", who(a0))?,
        "-hitcount" => write!(out, "Hit {a1} time(s)")?,
        "-notarget" => out.write_str("But there was no target")?,
        "-mustrecharge" => write!(out, "{} must recharge", who(a0))?,
        "-waiting" => write!(out, "{} is waiting for {}", who(a0), who(a1))?,
        "-fieldactivate" => write!(out, "{} took effect", words(a0))?,
        "-ohko" => out.write_str("It's a one-hit KO!")?,
        "-copyboost" => write!(out, "{} copied {}'s stat changes", who(a0), who(a1))?,
        "-swapboost" => write!(out, "{} swapped stat changes with {}", who(a0), who(a1))?,
        "-invertboost" => write!(out, "{}'s stat changes were inverted", who(a0))?,
        "-clearpositiveboost" => write!(out, "{}'s stat boosts were removed", who(a0))?,
        "-clearnegativeboost" => write!(out, "{}'s stat drops were removed", who(a0))?,
        "-swapsideconditions" => out.write_str("The side conditions were swapped")?,
        "-endability" => write!(out, "{}'s ability was suppressed", who(a0))?,
        _ => return Ok(false),
    }
    Ok(true)
}

// ---- writing ----

type Out<'w, T> = JsonWriter<'w, T>;

fn int(value: usize) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

fn os<const N: usize>(value: &Option<FixedStr<N>>) -> Option<&str> {
    value.as_ref().map(FixedStr::as_str)
}

fn w_opt<T: Write>(w: &mut Out<'_, T>, key: &str, value: Option<&str>) -> Result<(), WriteError> {
    w.key(key)?;
    match value {
        Some(text) => w.string(text),
        None => w.null(),
    }
}

fn w_int<T: Write>(w: &mut Out<'_, T>, key: &str, value: i64) -> Result<(), WriteError> {
    w.key(key)?;
    w.integer(value)
}

fn w_opt_int<T: Write>(
    w: &mut Out<'_, T>,
    key: &str,
    value: Option<i64>,
) -> Result<(), WriteError> {
    w.key(key)?;
    match value {
        Some(n) => w.integer(n),
        None => w.null(),
    }
}

fn w_bool<T: Write>(w: &mut Out<'_, T>, key: &str, value: bool) -> Result<(), WriteError> {
    w.key(key)?;
    w.boolean(value)
}

/// Call `emit` for each item in ascending key order (keys are unique), as a canonical object needs.
fn each_sorted<I>(
    items: &[I],
    key: impl for<'x> Fn(&'x I) -> &'x str,
    mut emit: impl FnMut(&I) -> Result<(), WriteError>,
) -> Result<(), WriteError> {
    let mut last: Option<&str> = None;
    for _ in 0..items.len() {
        let mut best: Option<&I> = None;
        for item in items {
            let k = key(item);
            if last.is_some_and(|l| k <= l) {
                continue;
            }
            if best.is_none_or(|b| k < key(b)) {
                best = Some(item);
            }
        }
        let Some(item) = best else { break };
        emit(item)?;
        last = Some(key(item));
    }
    Ok(())
}

fn write_ids<T: Write, const N: usize>(
    w: &mut Out<'_, T>,
    list: &FixedVec<Id, N>,
) -> Result<(), WriteError> {
    w.begin_array()?;
    for id in list.as_slice() {
        w.string(id.as_str())?;
    }
    w.end_array()
}

fn write_mon<T: Write>(w: &mut Out<'_, T>, m: &Mon) -> Result<(), WriteError> {
    w.begin_object()?;
    w_opt(w, "ability", os(&m.ability))?;
    w_bool(w, "ability_received", m.ability_received)?;
    w_bool(w, "ability_suppressed", m.ability_suppressed)?;
    w_opt(w, "active_slot", m.active_slot.map(letter_name))?;
    w.key("base_species")?;
    w.string(m.base_species.as_str())?;
    w.key("boosts")?;
    w.begin_object()?;
    for i in STAT_SORTED {
        w_int(
            w,
            STAT_KEYS.get(i).copied().unwrap_or(""),
            m.boosts.get(i).copied().unwrap_or(0),
        )?;
    }
    w.end_object()?;
    w.key("brought")?;
    match m.brought {
        Some(b) => w.boolean(b)?,
        None => w.null()?,
    }
    w_bool(w, "can_mega_evo", m.can_mega_evo)?;
    w_bool(w, "fainted", m.fainted)?;
    w_opt(
        w,
        "gender",
        m.gender.map(|c| if c == 'M' { "M" } else { "F" }),
    )?;
    w_opt_int(w, "hp_den", m.hp_den)?;
    w_opt_int(w, "hp_num", m.hp_num)?;
    w_opt(w, "item", os(&m.item))?;
    w_bool(w, "item_known", m.item_known)?;
    w_bool(w, "item_lost", m.item_lost)?;
    w_bool(w, "item_received", m.item_received)?;
    w_opt_int(w, "level", m.level)?;
    w_bool(w, "mega", m.mega)?;
    w_opt(w, "mega_stone", os(&m.mega_stone))?;
    w.key("moves_own")?;
    match &m.moves_own {
        Some(list) => write_ids(w, list)?,
        None => w.null()?,
    }
    w.key("moves_revealed")?;
    write_ids(w, &m.moves_revealed)?;
    w_opt(w, "name", os(&m.name))?;
    w_bool(w, "own", m.own)?;
    if m.phantom {
        w_bool(w, "phantom", true)?;
    }
    w.key("pp")?;
    w.begin_object()?;
    each_sorted(
        m.pp.as_slice(),
        |e| e.id.as_str(),
        |e| w_int(w, e.id.as_str(), e.pp),
    )?;
    w.end_object()?;
    w_bool(w, "shiny", m.shiny)?;
    w_opt(w, "species", os(&m.species))?;
    w.key("stats")?;
    match &m.stats {
        Some(list) => {
            w.begin_object()?;
            each_sorted(
                list.as_slice(),
                |e| e.key.as_str(),
                |e| w_int(w, e.key.as_str(), e.value),
            )?;
            w.end_object()?;
        }
        None => w.null()?,
    }
    w_opt(w, "status", os(&m.status))?;
    w_opt(w, "temp_species", os(&m.temp_species))?;
    w.key("volatiles")?;
    write_ids(w, &m.volatiles)?;
    w.end_object()
}

impl PublicReader<'_> {
    fn write_side<T: Write>(&self, w: &mut Out<'_, T>, index: usize) -> Result<(), WriteError> {
        let side = self.sides.get(index).ok_or(WriteError::State)?;
        let player = if index == 0 {
            self.player
        } else {
            3 - self.player
        };
        w.begin_object()?;
        w.key("conditions")?;
        w.begin_object()?;
        each_sorted(
            side.conditions.as_slice(),
            |c| c.id.as_str(),
            |c| w_int(w, c.id.as_str(), c.layers),
        )?;
        w.end_object()?;
        w.key("player")?;
        w.string(side_name(player))?;
        w.key("roster")?;
        w.begin_array()?;
        for m in side.roster.as_slice() {
            write_mon(w, m)?;
        }
        w.end_array()?;
        w.key("slots")?;
        w.begin_object()?;
        for (letter, slot) in side.slots.iter().enumerate() {
            match slot {
                Slot::Absent => {}
                Slot::Empty => {
                    w.key(letter_name(letter))?;
                    w.null()?;
                }
                Slot::Held(held) => w_int(w, letter_name(letter), int(*held))?,
            }
        }
        w.end_object()?;
        w_opt_int(w, "teamsize", side.teamsize)?;
        w_opt(w, "username", os(&side.username))?;
        w.end_object()
    }

    /// Write the reader's state as the reference's `snapshot()` JSON.
    ///
    /// # Errors
    /// [`WriteError`] when the output is full or the writer refuses a non-canonical value.
    pub fn write_state<T: Write>(&self, w: &mut JsonWriter<'_, T>) -> Result<(), WriteError> {
        w.begin_object()?;
        w.key("field_conditions")?;
        write_ids(w, &self.field_conditions)?;
        w_opt(w, "format_name", os(&self.format_name))?;
        w_opt(w, "gametype", os(&self.gametype))?;
        w.key("labels")?;
        w.begin_object()?;
        each_sorted(
            self.labels.as_slice(),
            |l| l.id.as_str(),
            |l| {
                w.key(l.id.as_str())?;
                w.string(l.name.as_str())
            },
        )?;
        w.end_object()?;
        w.key("opponent")?;
        self.write_side(w, 1)?;
        w.key("own")?;
        self.write_side(w, 0)?;
        w.key("player")?;
        w.string(side_name(self.player))?;
        w_opt(w, "request_kind", self.request_kind.map(ReqKind::name))?;
        w_bool(w, "started", self.started)?;
        w_opt(w, "terrain", os(&self.terrain))?;
        w_int(w, "turn", self.turn)?;
        w_opt(w, "weather", os(&self.weather))?;
        w_opt(
            w,
            "winner",
            self.winner.map(|winner| match winner {
                Winner::Own => "own",
                Winner::Opponent => "opponent",
                Winner::Tie => "tie",
            }),
        )?;
        w.end_object()
    }

    /// The caption of the frame for `line`, which the reader took without a flag.
    fn caption(line: &str) -> Result<Option<Caption>, RecordError> {
        let parsed = Parsed::parse(line).map_err(|_| RecordError::Write(WriteError::State))?;
        let mut out = Caption::new();
        match write_caption(&mut out, &parsed) {
            Ok(true) => Ok(Some(out)),
            Ok(false) => Ok(None),
            Err(_) => Err(RecordError::Overflow(Field::Caption)),
        }
    }

    /// Write the harness's record as of the lines fed: `{"flags": [...], "frame": {...}}`, the frame of the line fed last
    /// (the state after it, its caption and its flag) and every flag so far. `lines(i)` gives line `i` of the channel.
    ///
    /// # Errors
    /// [`RecordError`] when the output is full, a value is not canonical or a caption did not fit.
    pub fn write_record<'l, T: Write, L: Fn(usize) -> Option<&'l str>>(
        &self,
        w: &mut JsonWriter<'_, T>,
        lines: L,
    ) -> Result<(), RecordError> {
        let last = self.fed.checked_sub(1);
        let frame_line = match last {
            Some(i) => Some(lines(i).ok_or(WriteError::State)?),
            None => None,
        };
        let flagged = self
            .flags
            .as_slice()
            .last()
            .filter(|f| Some(f.index) == last);
        let caption = match (frame_line, flagged) {
            (Some(line), None) => Self::caption(line)?,
            _ => None,
        };
        w.begin_object()?;
        w.key("flags")?;
        w.begin_array()?;
        for f in self.flags.as_slice() {
            w.begin_object()?;
            w_int(w, "index", int(f.index))?;
            w.key("line")?;
            w.string(lines(f.index).ok_or(WriteError::State)?)?;
            w.key("reason")?;
            w.string(f.reason.as_str())?;
            w.end_object()?;
        }
        w.end_array()?;
        w.key("frame")?;
        w.begin_object()?;
        w_opt(w, "caption", caption.as_ref().map(FixedStr::as_str))?;
        w_opt(w, "flagged", flagged.map(|f| f.reason.as_str()))?;
        w_int(w, "index", last.map_or(-1, int))?;
        let kind = match frame_line {
            Some(line) if !self.parse_failed => line
                .strip_prefix('|')
                .and_then(|rest| rest.split('|').next())
                .unwrap_or(""),
            _ => "",
        };
        w.key("kind")?;
        w.string(kind)?;
        w.key("line")?;
        w.string(frame_line.unwrap_or(""))?;
        w_int(w, "request", int(self.requests))?;
        w.key("state")?;
        self.write_state(w)?;
        w.end_object()?;
        w.end_object()?;
        Ok(())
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
    /// The PP entries one Pokemon holds: 64 distinct move ids, the 65th refused.
    const PP_CAPACITY: usize = 64;

    extern crate std;
    use super::*;
    use std::format;
    use std::string::String;
    use std::vec::Vec;

    /// The reader is a fixed-capacity value that every caller holds, and a debug build holds several copies of it at once;
    /// the bounds keep one copy a fraction of a 2 MB thread stack (see the reducer's twin test).
    #[test]
    fn the_reader_and_its_parts_stay_small_enough_for_a_thread_stack() {
        use core::mem::size_of;
        let sizes = format!(
            "mon {} side {} reader {}",
            size_of::<Mon>(),
            size_of::<SideState>(),
            size_of::<PublicReader<'static>>()
        );
        assert!(size_of::<Mon>() <= 8 * 1024, "{sizes}");
        assert!(size_of::<SideState>() <= 128 * 1024, "{sizes}");
        assert!(size_of::<PublicReader<'static>>() <= 512 * 1024, "{sizes}");
    }

    const DATA: PublicData<'static> = PublicData {
        species: &[],
        terrains: &["grassyterrain"],
        volatile_copy: None,
    };

    /// The first capacity overflow the lines hit (the reader must refuse, never truncate), or `None`.
    fn overflow(lines: &[String]) -> Option<Field> {
        let mut reader = PublicReader::new(0, &DATA).unwrap();
        for line in lines {
            if let Err(CoreError::Overflow(field)) = reader.feed(line, None) {
                return Some(field);
            }
        }
        None
    }

    fn lines(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| String::from(*s)).collect()
    }

    /// Without the terrain ids a terrain that another one replaced stays among the field conditions, and a volatile stays that ends
    /// under another name than it started: the reference reads both so, and what asks the reader must see the same.
    #[test]
    fn a_reader_without_the_terrain_ids_keeps_a_replaced_terrain() {
        const BARE: PublicData<'static> = PublicData {
            species: &[],
            terrains: &[],
            volatile_copy: None,
        };
        let mut reader = PublicReader::new(0, &BARE).unwrap();
        let mut take = |line: &str| {
            reader.feed(line, None).unwrap();
            (reader.field_shown(), reader.own_is_plain("Arbok"))
        };
        assert_eq!(take("|poke|p1|Arbok, L50, F|"), (false, false));
        assert_eq!(
            take("|switch|p1a: Arbok|Arbok, L50, F|135/135"),
            (false, true)
        );
        assert_eq!(take("|-fieldstart|move: Electric Terrain"), (true, true));
        assert_eq!(take("|-fieldstart|move: Grassy Terrain"), (true, true));
        assert_eq!(take("|-fieldend|move: Grassy Terrain"), (true, true));
        assert_eq!(take("|-fieldend|move: Electric Terrain"), (false, true));
        assert_eq!(take("|-start|p1a: Arbok|stockpile1"), (false, false));
        assert_eq!(take("|-end|p1a: Arbok|Stockpile"), (false, false));
        assert_eq!(take("|-end|p1a: Arbok|stockpile1"), (false, true));
        assert_eq!(take("|faint|p1a: Arbok"), (false, false));
    }

    fn repeated(count: usize, make: impl Fn(usize) -> String) -> Vec<String> {
        (0..count).map(make).collect()
    }

    #[test]
    fn the_flag_list_refuses_its_seventeenth_flag() {
        assert_eq!(overflow(&repeated(FLAGS, |_| "hello".into())), None);
        assert_eq!(
            overflow(&repeated(FLAGS + 1, |_| "hello".into())),
            Some(Field::Flags)
        );
    }

    #[test]
    fn a_reason_that_does_not_fit_is_refused() {
        let long = format!("|turn|{}", "x".repeat(REASON_BYTES));
        assert_eq!(overflow(&[long]), Some(Field::Reason));
    }

    #[test]
    fn a_number_of_sixteen_digits_is_refused() {
        assert_eq!(
            overflow(&lines(&["|turn|1234567890123456"])),
            Some(Field::Number)
        );
        assert_eq!(overflow(&lines(&["|turn|123456789012345"])), None);
    }

    #[test]
    fn too_many_tags_are_refused() {
        let nine = "|move|p2a: A|X|[a] 1|[b] 1|[c] 1|[d] 1|[e] 1|[f] 1|[g] 1|[h] 1|[i] 1";
        assert_eq!(overflow(&lines(&[nine])), Some(Field::Tags));
        let eight = "|move|p2a: A|X|[a] 1|[b] 1|[c] 1|[d] 1|[e] 1|[f] 1|[g] 1|[h] 1";
        assert_ne!(overflow(&lines(&[eight])), Some(Field::Tags));
    }

    #[test]
    fn text_fields_that_do_not_fit_are_refused() {
        let long = "t".repeat(TEXT_BYTES + 1);
        assert_eq!(overflow(&[format!("|tier|{long}")]), Some(Field::Text));
        assert_eq!(
            overflow(&[format!("|player|p2|{long}|1|")]),
            Some(Field::Text)
        );
    }

    #[test]
    fn a_nickname_that_does_not_fit_is_refused() {
        let long = "N".repeat(NAME_BYTES + 1);
        assert_eq!(
            overflow(&[
                String::from("|gametype|doubles"),
                format!("|switch|p2a: {long}|Eevee, L50|100/100")
            ]),
            Some(Field::Nickname)
        );
    }

    #[test]
    fn an_id_that_does_not_fit_is_refused() {
        let long = "a".repeat(ID_BYTES + 1);
        assert_eq!(
            overflow(&[
                String::from("|gametype|doubles"),
                format!("|switch|p2a: Echo|{long}, L50|100/100")
            ]),
            Some(Field::Id)
        );
    }

    #[test]
    fn more_display_names_than_labels_are_refused() {
        let all = repeated(LABELS + 1, |i| format!("|-fieldend|move: X{i}"));
        assert_eq!(overflow(&all), Some(Field::Labels));
    }

    #[test]
    fn a_roster_over_its_capacity_is_refused() {
        let all = repeated(ROSTER + 1, |i| format!("|poke|p2|Species{i}, L50|"));
        assert_eq!(overflow(&all), Some(Field::Roster));
    }

    #[test]
    fn more_conditions_than_capacity_are_refused() {
        let field = repeated(FIELD_CONDITIONS + 1, |i| format!("|-fieldstart|move: F{i}"));
        assert_eq!(overflow(&field), Some(Field::FieldConditions));
        let side = repeated(SIDE_CONDITIONS + 1, |i| {
            format!("|-sidestart|p1: A|move: S{i}")
        });
        assert_eq!(overflow(&side), Some(Field::SideConditions));
    }

    #[test]
    fn more_volatiles_than_capacity_are_refused() {
        let mut all = lines(&[
            "|gametype|doubles",
            "|teamsize|p2|6",
            "|poke|p2|Eevee, L50|",
            "|switch|p2a: Echo|Eevee, L50|100/100",
        ]);
        all.extend(repeated(VOLATILES + 1, |i| {
            format!("|-start|p2a: Echo|v{i}")
        }));
        assert_eq!(overflow(&all), Some(Field::Volatiles));
    }

    #[test]
    fn more_revealed_moves_than_capacity_are_refused() {
        let mut all = lines(&[
            "|gametype|doubles",
            "|teamsize|p2|6",
            "|poke|p2|Eevee, L50|",
            "|switch|p2a: Echo|Eevee, L50|100/100",
        ]);
        all.extend(repeated(MOVES_REVEALED + 1, |i| {
            format!("|move|p2a: Echo|M{i}")
        }));
        assert_eq!(overflow(&all), Some(Field::Moves));
    }

    fn caption_overflow(line: &str) -> Option<Field> {
        let mut reader = PublicReader::new(0, &DATA).unwrap();
        reader.feed(line, None).unwrap();
        let mut out = String::new();
        let mut w = JsonWriter::new(&mut out);
        match reader.write_record(&mut w, |_| Some(line)) {
            Err(RecordError::Overflow(field)) => Some(field),
            _ => None,
        }
    }

    #[test]
    fn a_caption_that_does_not_fit_is_refused() {
        let fits = format!("|-message|{}", "m".repeat(CAPTION_BYTES));
        assert_eq!(caption_overflow(&fits), None);
        let long = format!("|-message|{}", "m".repeat(CAPTION_BYTES + 1));
        assert_eq!(caption_overflow(&long), Some(Field::Caption));
    }

    fn entry<'a>(
        ident: &'a str,
        stats: &'a [(&'a str, i64)],
        moves: &'a [&'a str],
    ) -> RequestEntry<'a> {
        RequestEntry {
            ident,
            details: "Pikachu, L50",
            condition: "100/100",
            item: None,
            ability: "static",
            active: true,
            stats,
            moves,
        }
    }

    fn request_overflow(
        entries: &[RequestEntry<'_>],
        actives: &[RequestActive<'_>],
    ) -> Option<Field> {
        let mut reader = PublicReader::new(0, &DATA).unwrap();
        let body = RequestBody {
            kind: ReqKind::Move,
            entries,
            actives,
        };
        match reader.feed("|request|{}", Some(&RequestInput::Parsed(body))) {
            Err(CoreError::Overflow(field)) => Some(field),
            _ => None,
        }
    }

    #[test]
    fn a_request_that_does_not_fit_is_refused() {
        let nine = [
            ("a", 1),
            ("b", 1),
            ("c", 1),
            ("d", 1),
            ("e", 1),
            ("f", 1),
            ("g", 1),
            ("h", 1),
            ("i", 1),
        ];
        assert_eq!(
            request_overflow(&[entry("p1: A", &nine[..STATS], &[])], &[]),
            None
        );
        assert_eq!(
            request_overflow(&[entry("p1: A", &nine, &[])], &[]),
            Some(Field::Stats)
        );
        let key = "k".repeat(STAT_KEY_BYTES + 1);
        let long_key = [(key.as_str(), 1)];
        assert_eq!(
            request_overflow(&[entry("p1: A", &long_key, &[])], &[]),
            Some(Field::Stats)
        );
        let moves = ["m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8", "m9"];
        assert_eq!(
            request_overflow(&[entry("p1: A", &[], &moves[..MOVES_OWN])], &[]),
            None
        );
        assert_eq!(
            request_overflow(&[entry("p1: A", &[], &moves)], &[]),
            Some(Field::Moves)
        );
        let ident = format!("p1: {}", "N".repeat(NAME_BYTES + 1));
        assert_eq!(
            request_overflow(&[entry(&ident, &[], &[])], &[]),
            Some(Field::Nickname)
        );
    }

    #[test]
    fn the_pp_of_every_move_a_copying_pokemon_listed_across_requests_is_kept() {
        // A Ditto that copied four different foes holds 17 entries with its own Transform (the sweep seed 1d9ed1a5).
        let ids: Vec<String> = (0..=PP_CAPACITY).map(|i| format!("move{i}")).collect();
        let mut reader = PublicReader::new(0, &DATA).unwrap();
        let own = [entry("p1: A", &[], &[])];
        let mut last = None;
        let mut kept = 0;
        for group in ids.chunks(4) {
            let moves: Vec<ActiveMove<'_>> = group
                .iter()
                .map(|id| ActiveMove {
                    id,
                    pp: Some(5),
                    name: None,
                })
                .collect();
            let actives = [RequestActive {
                moves: &moves,
                can_mega: false,
            }];
            let body = RequestBody {
                kind: ReqKind::Move,
                entries: &own,
                actives: &actives,
            };
            last = match reader.feed("|request|{}", Some(&RequestInput::Parsed(body))) {
                Err(CoreError::Overflow(field)) => Some(field),
                _ => None,
            };
            if last.is_some() {
                break;
            }
            kept += 4;
        }
        // Moves 0..PP fit; the one past them is the only refusal.
        assert_eq!((kept, last), (PP_CAPACITY, Some(Field::Pp)));
    }

    #[test]
    fn more_pp_entries_than_capacity_are_refused() {
        let ids: Vec<String> = (0..=PP_CAPACITY).map(|i| format!("move{i}")).collect();
        let moves: Vec<ActiveMove<'_>> = ids
            .iter()
            .map(|id| ActiveMove {
                id,
                pp: Some(5),
                name: None,
            })
            .collect();
        let fits = [RequestActive {
            moves: &moves[..PP_CAPACITY],
            can_mega: false,
        }];
        let over = [RequestActive {
            moves: &moves,
            can_mega: false,
        }];
        let own = [entry("p1: A", &[], &[])];
        assert_eq!(request_overflow(&own, &fits), None);
        assert_eq!(request_overflow(&own, &over), Some(Field::Pp));
    }

    #[test]
    fn the_lexical_helpers_follow_the_reference() {
        assert!(js_space(' ') && js_space('\u{feff}') && js_space('\u{a0}') && !js_space('a'));
        assert!(terminator('\n') && terminator('\u{2028}') && !terminator('a'));
        assert_eq!(to_id("Mr. Mime-Galar").unwrap().as_str(), "mrmimegalar");
        assert_eq!(to_id("É").unwrap().as_str(), "");
    }
}
