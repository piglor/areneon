//! The history facts reader (ADR-033 section 3, step A2b): a port of `packages/public-state/src/history-facts.ts`
//! (`history-facts/4`). One player's own channel goes in line by line; the facts the engine reads from battle history
//! that neither the public view nor the world facts track come out as the reference's JSON document.
//!
//! The reference is the definition; this is the third one. The names and the order of the steps follow it, a JS
//! behaviour that matters (`Number()`, the tag and identity regular expressions, `toId`) is reproduced where a
//! channel can reach it, and fixed capacities (documented below) refuse with a typed `CapacityOverflow` refusal the
//! reference never gives: that is a fallback to the references, never a truncation.
//!
//! Reviewed engine data is passed in ([`HistoryData`]); this module holds no game list. The `|request|` JSON of the
//! own side is parsed by the caller, which passes the move ids of each position to [`HistoryReader::feed_request`]
//! (the core has no JSON parser): a request that does not parse, or has no `active` array, is `feed_request` with no
//! moves, as `#request` ignores it.

#![allow(
    clippy::struct_excessive_bools,
    clippy::too_many_lines,
    clippy::float_cmp,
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

use crate::error::{CoreError, Field};
use crate::fixed::{FixedStr, FixedVec};
use crate::json::{JsonWriter, WriteError};
use crate::refusal::Refusal;
use crate::view::View;

/// The format of the derivation, as the reference states it.
pub const FORMAT: &str = "history-facts/7";
/// The longest Pokemon name (nickname) kept; 18 UTF-16 units are at most 54 bytes.
pub const NAME_BYTES: usize = 64;
/// The longest id (move, item, volatile) kept.
pub const ID_BYTES: usize = 48;
/// Positions a side holds (`a` to `c`).
pub const LETTERS: usize = 3;
/// Pokemon of a side's roster (the six, and the shown names an Illusion adds).
pub const ROSTER: usize = 16;
/// Moves a position's request lists, and moves a Pokemon used.
pub const MOVES: usize = 16;
/// Volatiles a Pokemon holds at once.
pub const VOLATILES: usize = 16;
/// Timed slot conditions per position.
pub const SLOT_CONDITIONS: usize = 4;
/// Tags on one line.
pub const TAGS: usize = 8;
/// Side-condition stall guards in one turn.
pub const GUARDS: usize = 8;
/// How many volatile starts one run of lines between action boundaries keeps (a move that removes volatiles copies at most four).
const FRESH: usize = 32;
/// A shown health at its lowest step above fainting.
const LOWEST: &str = "1/";

pub(crate) type Name = FixedStr<NAME_BYTES>;
pub(crate) type Id = FixedStr<ID_BYTES>;

/// A timed slot condition: the moves whose use starts it and the turn residuals it lasts.
#[derive(Clone, Copy, Debug)]
pub struct SlotCondition<'a> {
    pub id: &'a str,
    pub moves: &'a [&'a str],
    pub residual_turns: i64,
}

/// The stall condition's counter constants.
#[derive(Clone, Copy, Debug)]
pub struct StallCounter {
    pub start: i64,
    pub factor: i64,
    pub max: i64,
}

/// The reviewed engine data (`HistoryFactsData`). The lists named `*_ids` hold ids already normalised by `toId`
/// (the reference normalises them at construction); the others are compared as given.
#[derive(Clone, Copy, Debug)]
pub struct HistoryData<'a> {
    pub stall_moves: &'a [&'a str],
    pub ally_side_moves: &'a [&'a str],
    pub stall_counter: StallCounter,
    pub action_source_ids: &'a [&'a str],
    pub external_action_source_ids: &'a [&'a str],
    pub eat_tags: &'a [&'a str],
    pub steal_eat_tags: &'a [&'a str],
    pub gem_tags: &'a [&'a str],
    pub direct_end_items: &'a [&'a str],
    pub eaten_berries: &'a [&'a str],
    pub last_item_restorer_ids: &'a [&'a str],
    pub last_item_taker_ids: &'a [&'a str],
    pub item_use_source_ids: &'a [&'a str],
    pub slot_conditions: &'a [SlotCondition<'a>],
    pub null_cant_reasons: &'a [&'a str],
    pub protect_breaker_moves: &'a [&'a str],
    pub volatile_not_copied: &'a [&'a str],
    pub shed_tail_copies: &'a [&'a str],
    /// The moves the engine marks `smartTarget` (Dragon Darts): hit twice on two targets, they count one hit on each.
    pub smart_target_moves: &'a [&'a str],
    /// The moves that check their accuracy on each hit (Population Bomb) with the most hits they make.
    pub multiaccuracy_moves: &'a [(&'a str, i64)],
    /// The field conditions the engine announces only as `-fieldactivate`, with their duration in turns: the reducer's field reads them.
    pub field_activations: &'a [(&'a str, i64)],
    /// The ids a `-start` line prints that are no volatile of the engine (the type messages, an ability's count): never kept in `volatile_started`.
    pub protocol_starts: &'a [&'a str],
    /// The moves that take some volatiles off their user and copy the target's (Psych Up): the removal prints no line.
    pub volatile_overwrites: &'a [(&'a str, &'a [&'a str])],
    /// The field conditions whose start takes these volatiles off every Pokemon on the field (Gravity), by condition id.
    pub field_removals: &'a [(&'a str, &'a [&'a str])],
}

/// The reference's refusal codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Code {
    Malformed,
    Unattributable,
    StallUnresolved,
}

impl Code {
    const fn name(self) -> &'static str {
        match self {
            Code::Malformed => "malformed_line",
            Code::Unattributable => "unattributable_line",
            Code::StallUnresolved => "stall_unresolved",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Fail {
    Code(Code),
    Cap(Field),
}

impl From<CoreError> for Fail {
    fn from(error: CoreError) -> Self {
        match error {
            CoreError::Overflow(field) => Fail::Cap(field),
            CoreError::NotPorted(_) => Fail::Code(Code::Malformed),
        }
    }
}

pub(crate) type Res<T = ()> = Result<T, Fail>;

const fn malformed() -> Fail {
    Fail::Code(Code::Malformed)
}

const fn unattributable() -> Fail {
    Fail::Code(Code::Unattributable)
}

/// The refusal for `fail` at line `index`.
fn refusal(fail: Fail, index: usize) -> Refusal {
    match fail {
        Fail::Code(code) => Refusal::new(
            View::HistoryFacts,
            "HistoryFactsError",
            index,
            format_args!("history-facts: {} at line {}", code.name(), index),
        ),
        Fail::Cap(field) => Refusal::new(
            View::HistoryFacts,
            "CapacityOverflow",
            index,
            format_args!("history-facts: capacity {} at line {}", field.name(), index),
        ),
    }
}

// ---- JS text rules the reference's regular expressions and conversions imply ----

/// ECMAScript `WhiteSpace` and `LineTerminator`: what `\s` matches and `Number()` trims.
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

pub(crate) fn has_terminator(text: &str) -> bool {
    text.chars().any(terminator)
}

/// `Number(text)`, `None` for NaN.
pub(crate) fn js_number(text: &str) -> Option<f64> {
    let t = text.trim_matches(js_space);
    if t.is_empty() {
        return Some(0.0);
    }
    match t {
        "Infinity" | "+Infinity" => return Some(f64::INFINITY),
        "-Infinity" => return Some(f64::NEG_INFINITY),
        _ => {}
    }
    let radix = match t.get(..2) {
        Some("0x" | "0X") => Some(16),
        Some("0o" | "0O") => Some(8),
        Some("0b" | "0B") => Some(2),
        _ => None,
    };
    if let Some(radix) = radix {
        let digits = t.get(2..)?;
        if digits.is_empty() {
            return None;
        }
        let mut value = 0.0_f64;
        for c in digits.chars() {
            value = value * f64::from(radix) + f64::from(c.to_digit(radix)?);
        }
        return Some(value);
    }
    let body = t.strip_prefix(['+', '-']).unwrap_or(t);
    let (mantissa, exponent) = match body.find(['e', 'E']) {
        Some(at) => (body.get(..at)?, Some(body.get(at + 1..)?)),
        None => (body, None),
    };
    let mut parts = mantissa.splitn(2, '.');
    let whole = parts.next().unwrap_or("");
    let fraction = parts.next();
    let digits = |s: &str| s.bytes().all(|b| b.is_ascii_digit());
    let fraction_ok = fraction.is_none_or(digits);
    if !digits(whole) || !fraction_ok || (whole.is_empty() && fraction.is_none_or(str::is_empty)) {
        return None;
    }
    if let Some(e) = exponent {
        let e = e.strip_prefix(['+', '-']).unwrap_or(e);
        if e.is_empty() || !digits(e) {
            return None;
        }
    }
    t.parse::<f64>().ok()
}

/// A JS number as an integer, when it is one and within the safe range.
pub(crate) fn js_integer(value: f64) -> Option<i64> {
    const LIMIT: f64 = 9_007_199_254_740_991.0;
    if !(value.is_finite() && value.abs() <= LIMIT) {
        return None;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    let whole = value as i64;
    #[allow(clippy::cast_precision_loss)]
    let back = whole as f64;
    (back == value).then_some(whole)
}

/// The reference's `toId`: lower case, everything but a-z and 0-9 dropped.
pub(crate) fn to_id(text: &str) -> Res<Id> {
    let mut out = Id::new();
    for c in text.chars() {
        for lower in c.to_lowercase() {
            if lower.is_ascii_lowercase() || lower.is_ascii_digit() {
                out.write_char(lower)
                    .map_err(|_| Fail::Cap(Field::Derived))?;
            }
        }
    }
    Ok(out)
}

/// The reference's `effectId`: `toId` of the text without a leading `[a-z ]+: `.
/// `_DERIVED_SUFFIX.sub("", id)`: the id without a trailing number or stat suffix.
fn strip_derived(id: &str) -> &str {
    if id.bytes().last().is_some_and(|b| b.is_ascii_digit()) {
        return id.trim_end_matches(|c: char| c.is_ascii_digit());
    }
    for suffix in ["atk", "def", "spa", "spd", "spe"] {
        if let Some(stripped) = id.strip_suffix(suffix) {
            return stripped;
        }
    }
    id
}

/// The line names an ability as its effect (`-activate|MON|ability: ...`).
fn names_ability(line: &Parsed<'_>) -> bool {
    line.arg(1)
        .is_some_and(|name| name.starts_with("ability: "))
}

/// `Number(args[2]) === 0`: a boost line whose change is 0 (a stat at its limit).
fn zero_amount(line: &Parsed<'_>) -> bool {
    line.arg(2)
        .map_or(f64::NAN, |a| js_number(a).unwrap_or(f64::NAN))
        == 0.0
}

pub(crate) fn effect_id(text: &str) -> Res<Id> {
    let run = text
        .char_indices()
        .find(|&(_, c)| !(c.is_ascii_lowercase() || c == ' '))
        .map_or(text.len(), |(at, _)| at);
    let rest = if run >= 1 {
        text.get(run..)
            .and_then(|r| r.strip_prefix(": "))
            .unwrap_or(text)
    } else {
        text
    };
    to_id(rest)
}

pub(crate) fn called_tag(from: &str) -> bool {
    from.starts_with("move:") || from.starts_with("ability:") || from.starts_with("item:")
}

/// `^\[([A-Za-z_]+)\]\s?(.*)$` over one field.
pub(crate) fn tag(part: &str) -> Option<(&str, &str)> {
    let inner = part.strip_prefix('[')?;
    let end = inner
        .char_indices()
        .find(|&(_, c)| !(c.is_ascii_alphabetic() || c == '_'))
        .map(|(at, _)| at)?;
    if end == 0 || !inner.get(end..)?.starts_with(']') {
        return None;
    }
    let key = inner.get(..end)?;
    let rest = inner.get(end + 1..)?;
    if has_terminator(rest) {
        return None;
    }
    let value = match rest.chars().next() {
        Some(c) if js_space(c) => rest.get(c.len_utf8()..)?,
        _ => rest,
    };
    Some((key, value))
}

/// A parsed identity `^(p[12])([a-c])?: (.+)$`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ident<'a> {
    pub(crate) side: usize,
    pub(crate) letter: Option<usize>,
    pub(crate) name: &'a str,
}

pub(crate) fn ident(text: &str) -> Option<Ident<'_>> {
    let rest = text.strip_prefix('p')?;
    let mut chars = rest.chars();
    let side = match chars.next()? {
        '1' => 0,
        '2' => 1,
        _ => return None,
    };
    let after = chars.as_str();
    let (letter, after) = match after.chars().next() {
        Some(c @ 'a'..='c') => (
            Some(usize::from(
                u8::try_from(c).unwrap_or(b'a').saturating_sub(b'a'),
            )),
            after.get(1..)?,
        ),
        _ => (None, after),
    };
    let name = after.strip_prefix(": ")?;
    if name.is_empty() || has_terminator(name) {
        return None;
    }
    Some(Ident { side, letter, name })
}

/// Whether `text` starts with `p<side><letter>:` (the reference's template string test); `None` letter is `?`.
pub(crate) fn names_position(text: &str, side: usize, letter: Option<usize>) -> bool {
    let Some(letter) = letter else { return false };
    let mut expect = FixedStr::<6>::new();
    let ok = write!(
        expect,
        "p{}{}:",
        side + 1,
        char::from(b'a' + u8::try_from(letter).unwrap_or(0))
    )
    .is_ok();
    ok && text.starts_with(expect.as_str())
}

pub(crate) const BOUNDARY: [&str; 12] = [
    "move", "cant", "switch", "drag", "faint", "turn", "upkeep", "", "replace", "swap", "win",
    "tie",
];
const ACTION_END: [&str; 11] = [
    "move", "cant", "switch", "drag", "turn", "upkeep", "", "replace", "swap", "win", "tie",
];
const EFFECT: [&str; 32] = [
    "-damage",
    "-heal",
    "-boost",
    "-unboost",
    "-status",
    "-start",
    "-sidestart",
    "-fieldstart",
    "-weather",
    "-singleturn",
    "-singlemove",
    "-curestatus",
    "-setboost",
    "-item",
    "-ability",
    "-clearallboost",
    "-clearboost",
    "-clearnegativeboost",
    "-clearpositiveboost",
    "-copyboost",
    "-swapboost",
    "-invertboost",
    "-cureteam",
    "-sethp",
    "-transform",
    "-formechange",
    "-prepare",
    "-mustrecharge",
    "-sideend",
    "-fieldend",
    "-end",
    "-enditem",
];

/// A line split as the reference does: the kind, the arguments that are not tags and the tags.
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
            if let Some(slot) = parsed.args.first_mut() {
                *slot = Some(rest.unwrap_or(""));
            }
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

    /// The last value of tag `key` (a later tag overrides an earlier one).
    fn tag(&self, key: &str) -> Option<&'a str> {
        self.tags
            .as_slice()
            .iter()
            .rev()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| *v)
    }
}

pub(crate) fn listed(list: &[&str], item: &str) -> bool {
    list.contains(&item)
}

// ---- the state ----

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum Outcome {
    Ok,
    Failed,
    Unknown,
    #[default]
    None,
}

#[derive(Clone, Copy, Debug, Default)]
struct Volatile {
    id: Id,
    started_turn: i64,
    after_residual: bool,
}

#[derive(Clone, Copy, Debug)]
struct Occupant {
    uid: u32,
    name: Name,
    unknown: bool,
    move_actions: u32,
    stall_count: i64,
    stall_turn: i64,
    times_attacked: u32,
    /// The serial of the action that dealt the latest hit (0: none) and the count before it: what a faint in that
    /// same action leaves (`Battle.faintMessages` runs before the move adds its hits).
    hit_action: u32,
    hit_base: u32,
    /// The hits the action's move made on this Pokemon so far (a Substitute's included) and whether the latest dealt number damage.
    hit_count: u32,
    hurt: bool,
    /// Its health was last shown at the lowest step (`1/...`).
    lowest: bool,
    /// Attackers this turn: `3 * own + letter`, so that the numeric order is the reference's string order.
    attackers: FixedVec<u8, 6>,
    attackers_unsettled: bool,
    result: Outcome,
    last_failed: Option<bool>,
    raised: bool,
    lowered: bool,
    used: FixedVec<Id, MOVES>,
    volatiles: FixedVec<Volatile, VOLATILES>,
}

#[derive(Clone, Copy, Debug, Default)]
enum Active {
    #[default]
    Never,
    Empty,
    Held(Occupant),
}

#[derive(Clone, Copy, Debug, Default)]
struct Slot {
    condition: usize,
    started_turn: i64,
    after_residual: bool,
    source: u32,
    source_side: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct RosterEntry {
    name: Name,
    ate: bool,
    last_item: Id,
    unknown: bool,
    /// The `times_attacked` a fainted Pokemon keeps until it is revived.
    attacked: u32,
    /// `None`: it holds none; an empty id: not known; else the last item it was given, which may be gone (no line of its own says that another took it).
    holds: Option<Id>,
}

#[derive(Clone, Copy, Debug)]
struct SideState {
    active: [Active; LETTERS],
    total_fainted: u32,
    slots: [FixedVec<Slot, SLOT_CONDITIONS>; LETTERS],
    roster: FixedVec<RosterEntry, ROSTER>,
}

impl SideState {
    fn new() -> Self {
        SideState {
            active: [Active::Never; LETTERS],
            total_fainted: 0,
            slots: [FixedVec::new(); LETTERS],
            roster: FixedVec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct SlotMake {
    side: usize,
    letter: usize,
    condition: usize,
}

/// The move action being read.
#[derive(Clone, Copy, Debug)]
struct Action {
    /// Which action this is (from 1), to tell the hits of one action from another's.
    serial: u32,
    side: usize,
    /// `None` is the reference's `?`: a delayed attack whose user has left play.
    letter: Option<usize>,
    occupant: u32,
    target: Option<(usize, usize)>,
    hit: bool,
    misses: u32,
    self_effect: bool,
    other: bool,
    delayed: bool,
    nested: bool,
    self_target: bool,
    slot: Option<SlotMake>,
    /// A Substitute took a hit of this action.
    absorbed: bool,
    /// The roster entry (side, name) a thrown berry has been eaten by, with its `ate` before: a Substitute's absorbing or a miss in the action takes it back.
    eat: Option<(usize, Name, bool)>,
    /// The move's id, and the positions (side, letter) this action hit, at most four distinct ones.
    mv: Id,
    targets: [(usize, usize); 4],
    target_count: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct Pending {
    side: usize,
    letter: usize,
    mv: Id,
}

#[derive(Clone, Copy, Debug, Default)]
struct LastLetter {
    side: usize,
    name: Name,
    letter: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct Guard {
    side: usize,
    id: Id,
}

/// The reader.
#[derive(Debug)]
pub struct HistoryReader<'a> {
    player: usize,
    data: &'a HistoryData<'a>,
    sides: [SideState; 2],
    request_moves: [Option<FixedVec<Id, MOVES>>; LETTERS],
    guards: FixedVec<Guard, GUARDS>,
    /// The volatiles a `-start` gave since the last action boundary, as (occupant uid, key): a move that removes volatiles keeps the ones it has just copied.
    /// At most `FRESH` are kept (a longer run of `-start` lines is not a run a copying move is in).
    fresh: FixedVec<(u32, Id), FRESH>,
    last_letter: FixedVec<LastLetter, { 2 * ROSTER }>,
    turn: i64,
    fed: usize,
    upkeep_at: i64,
    last_move: Option<Id>,
    action: Option<Action>,
    last_cant: Option<u32>,
    /// The occupant whose ability the previous line showed at work (`-activate|MON|ability: ...`).
    acting: Option<u32>,
    pending: Option<Pending>,
    failure: Option<Refusal>,
    failed: Option<Fail>,
    next_uid: u32,
    next_action: u32,
}

/// Why a snapshot was not written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactsError {
    /// The reader refused a line (or has a stall unresolved).
    Refused(Refusal),
    /// The writer refused.
    Write(WriteError),
}

/// A seat other than p1 (`0`) or p2 (`1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeatError;

impl From<WriteError> for FactsError {
    fn from(error: WriteError) -> Self {
        FactsError::Write(error)
    }
}

impl<'a> HistoryReader<'a> {
    /// A reader for `player` (`0` is p1, `1` is p2).
    ///
    /// # Errors
    /// [`SeatError`] for any other seat.
    pub fn new(player: usize, data: &'a HistoryData<'a>) -> Result<Self, SeatError> {
        if player > 1 {
            return Err(SeatError);
        }
        Ok(HistoryReader {
            player,
            data,
            sides: [SideState::new(), SideState::new()],
            request_moves: [None; LETTERS],
            guards: FixedVec::new(),
            fresh: FixedVec::new(),
            last_letter: FixedVec::new(),
            turn: 0,
            fed: 0,
            upkeep_at: -1,
            last_move: None,
            action: None,
            last_cant: None,
            acting: None,
            pending: None,
            failure: None,
            failed: None,
            next_uid: 0,
            next_action: 1,
        })
    }

    /// The index of the line fed last (the reference's `#index`; -1 before any).
    fn index(&self) -> i64 {
        i64::try_from(self.fed).map_or(i64::MAX, |n| n - 1)
    }

    /// Lines fed so far.
    #[must_use]
    pub const fn fed(&self) -> usize {
        self.fed
    }

    /// Read one line. Never fails: a refusal is kept for [`HistoryReader::write_facts`].
    pub fn feed(&mut self, raw: &str) {
        let index = self.fed;
        self.fed += 1;
        if self.failure.is_some() {
            return;
        }
        let result = Parsed::parse(raw).and_then(|line| self.line(&line));
        if let Err(fail) = result {
            self.failed = Some(fail);
            self.failure = Some(refusal(fail, index));
        }
    }

    /// Read an own `|request|` line whose JSON the caller parsed: `moves[i]` is the set of move ids (with a PP count)
    /// of position `i`, `None` when the request does not list that position.
    pub fn feed_request(&mut self, moves: [Option<&[&str]>; LETTERS]) {
        let index = self.fed;
        self.fed += 1;
        if self.failure.is_some() {
            return;
        }
        self.last_cant = None;
        self.acting = None;
        for (letter, ids) in moves.iter().enumerate() {
            let Some(ids) = ids else { continue };
            let mut set: FixedVec<Id, MOVES> = FixedVec::new();
            for id in *ids {
                let mut one = Id::new();
                if one.write_str(id).is_err() || set.push(Field::Moves, one).is_err() {
                    self.failed = Some(Fail::Cap(Field::Moves));
                    self.failure = Some(refusal(Fail::Cap(Field::Moves), index));
                    return;
                }
                // a set: a repeated id stays once
                if set.as_slice().iter().filter(|m| **m == one).count() > 1 {
                    set.pop();
                }
            }
            if let Some(slot) = self.request_moves.get_mut(letter) {
                *slot = Some(set);
            }
        }
    }

    // ---- small accessors (no indexing: the core is panic-free) ----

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

    fn set_active(&mut self, side: usize, letter: usize, value: Active) {
        if let Some(slot) = self
            .sides
            .get_mut(side)
            .and_then(|s| s.active.get_mut(letter))
        {
            *slot = value;
        }
    }

    /// The position of the occupant with `uid`, if it is in play.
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

    fn occupant_by_uid_mut(&mut self, uid: u32) -> Option<&mut Occupant> {
        let (side, letter) = self.find_uid(uid)?;
        self.occupant_mut(side, letter)
    }

    /// `#at`: the Pokemon a position field names.
    fn at(&self, text: Option<&str>) -> Option<(usize, usize)> {
        let found = ident(text?)?;
        let letter = found.letter?;
        self.occupant(found.side, letter)?;
        Some((found.side, letter))
    }

    fn at_checked(&self, text: Option<&str>) -> Res<(usize, usize)> {
        self.at(text).ok_or_else(unattributable)
    }

    fn ident_checked<'t>(&self, text: Option<&'t str>) -> Res<Ident<'t>> {
        text.and_then(ident).ok_or_else(unattributable)
    }

    fn roster_index(&self, side: usize, name: &str) -> Option<usize> {
        self.sides
            .get(side)?
            .roster
            .as_slice()
            .iter()
            .position(|e| e.name.as_str() == name)
    }

    fn roster_mut(&mut self, side: usize, name: &str) -> Option<&mut RosterEntry> {
        let at = self.roster_index(side, name)?;
        self.sides.get_mut(side)?.roster.get_mut(at)
    }

    fn residual_ran(&self) -> bool {
        self.turn == 0 || self.upkeep_at == self.turn
    }

    fn remaining(&self, slot: &Slot) -> i64 {
        let span = self
            .data
            .slot_conditions
            .get(slot.condition)
            .map_or(0, |c| c.residual_turns);
        span - (self.turn - slot.started_turn - i64::from(slot.after_residual)
            + i64::from(self.upkeep_at == self.turn))
    }

    fn counter(&self, o: &Occupant) -> Option<i64> {
        let back = i64::from(self.upkeep_at != self.turn);
        if o.stall_count == 0 || o.stall_turn < self.turn - back {
            return None;
        }
        let c = self.data.stall_counter;
        let mut counter = c.start;
        let mut use_ = 1;
        while use_ < o.stall_count {
            if counter < c.max {
                counter = counter.saturating_mul(c.factor);
            }
            use_ += 1;
        }
        Some(counter)
    }

    fn seen(&self, side: usize, letter: usize) -> u8 {
        let own = u8::from(side == self.player);
        own * 3 + u8::try_from(letter).unwrap_or(0)
    }

    // ---- the line ----

    fn line(&mut self, line: &Parsed<'_>) -> Res {
        // The Pokemon whose `cant` came just before: a sleeping one's move (Snore, Sleep Talk) follows it as one action, with lines of effect between;
        // an action of anyone, or the move itself, ends the pair.
        let just_cant = self.last_cant;
        if ACTION_END.contains(&line.kind) {
            self.last_cant = None;
        }
        self.resolve_stall(line)?;
        // A blocking ability's `cant` (it has an `[of]`) is part of the move it stops: that action is still open when it comes.
        if ACTION_END.contains(&line.kind)
            && !(line.kind == "cant" && line.tag("of").is_some())
            && !self.nested_move(line)?
        {
            if self.action.is_some() {
                self.end_action()?;
            }
            self.fresh.clear();
        }
        match line.kind {
            "request" => {} // a request line fed as text: no moves (the caller parses the JSON)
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
                self.rollover(n);
            }
            "upkeep" => self.upkeep_at = self.turn,
            "switch" | "drag" => self.switch_in(line)?,
            "swap" => self.swap(line.arg(0), line.arg(1))?,
            "replace" => self.replace(line.arg(0))?,
            "faint" => self.faint(line.arg(0))?,
            "move" => self.move_line(line, just_cant)?,
            "cant" => self.cant(line),
            "-fail" | "-notarget" => self.fail(line.arg(0)),
            "-miss" | "-immune" => {
                if let Some(action) = self.action.as_mut() {
                    action.misses += 1;
                }
                self.uneat();
            }
            "-hitcount" => self.hit_count(line)?,
            "-damage" => self.damage(line),
            "-heal" | "-sethp" => {
                self.shown(line);
            }
            "-boost" => self.stat(line, true),
            "-unboost" => self.stat(line, false),
            // The engine prints `-setboost` only from its boost step, after a boost that went through (Belly Drum, Anger Point): the stat was raised.
            "-setboost" => self.set_boost(line),
            "-copyboost" => self.copy_boost(line)?,
            "-enditem" => self.end_item(line)?,
            "-item" => self.item(line)?,
            "-transform" => self.transform(line.arg(0), line.arg(1))?,
            "-start" => self.volatile_start(line.arg(0), line.arg(1))?,
            "-fieldstart" => self.field_start(line.arg(0))?,
            "-end" => {
                self.volatile_end(line.arg(0), line.arg(1))?;
                self.slot_lands(line.arg(0), line.arg(1))?;
                if let Some(name) = line.arg(1).filter(|n| !n.starts_with("move: ")) {
                    if listed(self.data.shed_tail_copies, effect_id(name)?.as_str()) {
                        self.substitute_hit(line);
                    }
                }
            }
            "-activate" => self.activate(line)?,
            _ => {}
        }
        self.acting = if line.kind == "-activate" && names_ability(line) {
            self.uid_at(line.arg(0))
        } else {
            None
        };
        if self.action.is_some() && line.kind != "-damage" && EFFECT.contains(&line.kind) {
            self.effect(line);
        }
        Ok(())
    }

    fn effect(&mut self, line: &Parsed<'_>) {
        let zero = (line.kind == "-boost" || line.kind == "-unboost") && zero_amount(line);
        let own_line = self.self_line(line.arg(0));
        if let Some(action) = self.action.as_mut() {
            if !zero && action.self_target && own_line {
                action.self_effect = true;
            } else {
                action.other = true;
            }
        }
    }

    fn nested_move(&self, line: &Parsed<'_>) -> Res<bool> {
        let Some(from) = line.tag("from") else {
            return Ok(false);
        };
        Ok(line.kind == "move"
            && called_tag(from)
            && !listed(self.data.action_source_ids, to_id(from)?.as_str()))
    }

    fn self_line(&self, text: Option<&str>) -> bool {
        match (self.action.as_ref(), text) {
            (Some(action), Some(text)) => names_position(text, action.side, action.letter),
            _ => false,
        }
    }

    fn rollover(&mut self, n: i64) {
        for side in &mut self.sides {
            for active in &mut side.active {
                let Active::Held(o) = active else { continue };
                o.last_failed = match o.result {
                    Outcome::Unknown => None,
                    other => Some(other == Outcome::Failed),
                };
                o.result = Outcome::None;
                o.attackers.clear();
                o.attackers_unsettled = false;
                if n != 1 {
                    o.hurt = false;
                    o.raised = false;
                    o.lowered = false;
                }
            }
        }
    }

    // ---- stalling ----

    fn resolve_stall(&mut self, line: &Parsed<'_>) -> Res {
        if line.kind == "-singleturn" {
            let side = line.arg(0).and_then(ident).map(|i| i.side);
            let shown = to_id(
                line.arg(1)
                    .unwrap_or("")
                    .strip_prefix("move: ")
                    .unwrap_or(line.arg(1).unwrap_or("")),
            )?;
            if let Some(side) = side {
                if listed(self.data.ally_side_moves, shown.as_str()) {
                    let known = self
                        .guards
                        .as_slice()
                        .iter()
                        .any(|g| g.side == side && g.id == shown);
                    if !known {
                        self.guards.push(Field::Moves, Guard { side, id: shown })?;
                    }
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
                return Err(Fail::Code(Code::StallUnresolved));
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

    // ---- actions ----

    fn end_action(&mut self) -> Res {
        let Some(action) = self.action.take() else {
            return Ok(());
        };
        if action.delayed {
            return Ok(());
        }
        let result = if action.nested {
            Outcome::Unknown
        } else if action.hit
            || (action.self_target && action.self_effect && action.misses == 0 && !action.other)
        {
            Outcome::Ok
        } else if action.misses > 0 && !action.self_effect && !action.other {
            Outcome::Failed
        } else {
            Outcome::Unknown
        };
        if let Some(o) = self.occupant_by_uid_mut(action.occupant) {
            o.result = result;
        }
        if let Some(slot) = action.slot {
            self.start_slot(slot, action.occupant, action.side)?;
        }
        Ok(())
    }

    fn start_slot(&mut self, make: SlotMake, source: u32, user: usize) -> Res {
        let turn = self.turn;
        let after = self.residual_ran();
        let fresh = Slot {
            condition: make.condition,
            started_turn: turn,
            after_residual: after,
            source,
            source_side: user,
        };
        let known = self
            .sides
            .get(make.side)
            .and_then(|s| s.slots.get(make.letter))
            .and_then(|slots| {
                slots
                    .as_slice()
                    .iter()
                    .position(|s| s.condition == make.condition)
            });
        let expired = match known {
            None => true,
            Some(at) => {
                let slot = self
                    .sides
                    .get(make.side)
                    .and_then(|s| s.slots.get(make.letter))
                    .and_then(|slots| slots.get(at))
                    .copied();
                slot.is_none_or(|s| self.remaining(&s) < 1)
            }
        };
        if !expired {
            return Ok(());
        }
        let Some(slots) = self
            .sides
            .get_mut(make.side)
            .and_then(|s| s.slots.get_mut(make.letter))
        else {
            return Ok(());
        };
        match known {
            Some(at) => {
                if let Some(slot) = slots.get_mut(at) {
                    *slot = fresh;
                }
            }
            None => slots.push(Field::SideConditions, fresh)?,
        }
        Ok(())
    }

    fn switch_in(&mut self, line: &Parsed<'_>) -> Res {
        let reference = self.ident_checked(line.arg(0))?;
        let letter = reference.letter.ok_or_else(unattributable)?;
        let uid = self.next_uid;
        self.next_uid += 1;
        let mut name = Name::new();
        name.write_str(reference.name)
            .map_err(|_| Fail::Cap(Field::Nickname))?;
        // A revived Pokemon returns with the count it fainted with; any other Pokemon was reset when it left play.
        let attacked = self
            .roster_mut(reference.side, reference.name)
            .map_or(0, |e| core::mem::take(&mut e.attacked));
        let mut occupant = Occupant {
            uid,
            name,
            unknown: false,
            move_actions: 0,
            stall_count: 0,
            stall_turn: -1,
            times_attacked: attacked,
            hit_action: 0,
            hit_base: 0,
            hit_count: 0,
            hurt: false,
            lowest: line.arg(2).is_some_and(|h| h.starts_with(LOWEST)),
            attackers: FixedVec::new(),
            attackers_unsettled: false,
            result: Outcome::None,
            last_failed: Some(false),
            raised: false,
            lowered: false,
            used: FixedVec::new(),
            volatiles: FixedVec::new(),
        };
        let from = line.tag("from");
        if let Some(out) = self.occupant(reference.side, letter) {
            if !out.unknown && matches!(from, Some("Baton Pass" | "Shed Tail")) {
                let copied = if from == Some("Baton Pass") {
                    !listed(self.data.volatile_not_copied, "stall")
                } else {
                    listed(self.data.shed_tail_copies, "stall")
                };
                if copied {
                    occupant.stall_count = out.stall_count;
                    occupant.stall_turn = out.stall_turn;
                }
            }
        }
        self.set_active(reference.side, letter, Active::Held(occupant));
        self.remember_letter(reference.side, name, letter)?;
        if reference.side == self.player {
            if let Some(slot) = self.request_moves.get_mut(letter) {
                *slot = None;
            }
        }
        if self.roster_index(reference.side, reference.name).is_none() {
            let entry = RosterEntry {
                name,
                ate: false,
                last_item: Id::new(),
                unknown: false,
                attacked: 0,
                holds: Some(Id::new()),
            };
            if let Some(side) = self.sides.get_mut(reference.side) {
                side.roster.push(Field::Roster, entry)?;
            }
        }
        Ok(())
    }

    fn remember_letter(&mut self, side: usize, name: Name, letter: usize) -> Res {
        let known = self
            .last_letter
            .as_slice()
            .iter()
            .position(|e| e.side == side && e.name == name);
        let entry = LastLetter { side, name, letter };
        if let Some(at) = known {
            if let Some(slot) = self.last_letter.get_mut(at) {
                *slot = entry;
            }
            Ok(())
        } else {
            Ok(self.last_letter.push(Field::Roster, entry)?)
        }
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
        self.set_active(side, letter, other);
        self.set_active(side, to, one);
        if let Active::Held(o) = one {
            self.remember_letter(side, o.name, to)?;
        }
        if let Active::Held(o) = other {
            self.remember_letter(side, o.name, letter)?;
        }
        if side == self.player {
            let first = self.request_moves.get(letter).copied().flatten();
            let second = self.request_moves.get(to).copied().flatten();
            if let Some(slot) = self.request_moves.get_mut(letter) {
                *slot = second;
            }
            if let Some(slot) = self.request_moves.get_mut(to) {
                *slot = first;
            }
        }
        Ok(())
    }

    fn replace(&mut self, text: Option<&str>) -> Res {
        let reference = self.ident_checked(text)?;
        let letter = reference.letter.ok_or_else(unattributable)?;
        let old = self
            .occupant(reference.side, letter)
            .map(|o| o.name)
            .ok_or_else(unattributable)?;
        let mut name = Name::new();
        name.write_str(reference.name)
            .map_err(|_| Fail::Cap(Field::Nickname))?;
        if let Some(shown) = self.roster_mut(reference.side, old.as_str()) {
            shown.unknown = true;
        }
        if let Some(o) = self.occupant_mut(reference.side, letter) {
            o.unknown = true;
            o.name = name;
        }
        let entry = RosterEntry {
            name,
            ate: false,
            last_item: Id::new(),
            unknown: true,
            attacked: 0,
            holds: Some(Id::new()),
        };
        match self.roster_index(reference.side, reference.name) {
            Some(at) => {
                if let Some(slot) = self
                    .sides
                    .get_mut(reference.side)
                    .and_then(|s| s.roster.get_mut(at))
                {
                    *slot = entry;
                }
            }
            None => {
                if let Some(side) = self.sides.get_mut(reference.side) {
                    side.roster.push(Field::Roster, entry)?;
                }
            }
        }
        Ok(())
    }

    fn faint(&mut self, text: Option<&str>) -> Res {
        let reference = self.ident_checked(text)?;
        let letter = reference.letter.ok_or_else(unattributable)?;
        if !self.has_position(reference.side, letter) {
            return Err(unattributable());
        }
        // The reset of `Battle.faintMessages` comes before the hits of the move being read, which land after it.
        let action = self.action.map(|a| a.serial);
        let mut kept = None;
        if let Some(o) = self.occupant(reference.side, letter) {
            if !o.unknown {
                kept = Some(if action == Some(o.hit_action) {
                    o.times_attacked.saturating_sub(o.hit_base)
                } else {
                    0
                });
            }
        }
        self.set_active(reference.side, letter, Active::Empty);
        if let Some(side) = self.sides.get_mut(reference.side) {
            side.total_fainted += 1;
        }
        if let Some(kept) = kept {
            if let Some(entry) = self.roster_mut(reference.side, reference.name) {
                entry.attacked = kept;
            }
        }
        Ok(())
    }

    fn move_line(&mut self, line: &Parsed<'_>, just_cant: Option<u32>) -> Res {
        let (side, letter) = self.at_checked(line.arg(0))?;
        let uid = self.occupant(side, letter).map_or(0, |o| o.uid);
        let mv = to_id(line.arg(1).unwrap_or(""))?;
        if mv.is_empty() {
            return Err(malformed());
        }
        self.last_move = Some(mv);
        let from = line.tag("from");
        let called = from.is_some_and(called_tag);
        let source_listed = match from {
            Some(f) if called => listed(self.data.action_source_ids, to_id(f)?.as_str()),
            _ => false,
        };
        let target = line.arg(2).and_then(ident);
        let slot_letter = match target {
            None => None,
            Some(t) => match t.letter {
                Some(l) => Some(l),
                None => {
                    let mut name = Name::new();
                    name.write_str(t.name)
                        .map_err(|_| Fail::Cap(Field::Nickname))?;
                    self.last_letter
                        .as_slice()
                        .iter()
                        .find(|e| e.side == t.side && e.name == name)
                        .map(|e| e.letter)
                }
            },
        };
        let mut slot = None;
        let creating = self
            .data
            .slot_conditions
            .iter()
            .position(|c| listed(c.moves, mv.as_str()));
        if let (Some(condition), Some(t), Some(letter)) = (creating, target, slot_letter) {
            slot = Some(SlotMake {
                side: t.side,
                letter,
                condition,
            });
        }
        let stalls = listed(self.data.stall_moves, mv.as_str());
        if called && !source_listed {
            if let Some(open) = self.action.as_mut().map(|a| {
                a.nested = true;
                // A slot move another move called (Wish through Sleep Talk) opens its slot with the action it runs in, unless a failure
                // follows.
                if a.slot.is_none() {
                    a.slot = slot;
                }
                a.occupant != uid
            }) {
                if open {
                    if let Some(o) = self.occupant_mut(side, letter) {
                        o.result = Outcome::Unknown;
                    }
                }
                if stalls {
                    self.pending = Some(Pending { side, letter, mv });
                }
                return Ok(());
            }
        }
        let serial = self.next_action;
        self.next_action += 1;
        self.action = Some(Action {
            serial,
            side,
            letter: Some(letter),
            occupant: uid,
            target: target.and_then(|t| t.letter.map(|l| (t.side, l))),
            hit: false,
            misses: 0,
            self_effect: false,
            other: false,
            delayed: false,
            nested: false,
            self_target: target.is_some_and(|t| t.side == side && t.letter == Some(letter)),
            slot,
            absorbed: false,
            eat: None,
            mv,
            targets: [(0, 0); 4],
            target_count: 0,
        });
        if called && !source_listed {
            if stalls {
                self.pending = Some(Pending { side, letter, mv });
            }
            return Ok(());
        }
        if just_cant != Some(uid) {
            if let Some(o) = self.occupant_mut(side, letter) {
                o.move_actions += 1;
            }
        }
        let external = match from {
            Some(f) if called => listed(self.data.external_action_source_ids, to_id(f)?.as_str()),
            _ => false,
        };
        let known = self
            .request_moves
            .get(letter)
            .and_then(|m| m.as_ref())
            .is_some_and(|m| m.as_slice().contains(&mv));
        if side == self.player && !external && known {
            if let Some(o) = self.occupant_mut(side, letter) {
                if !o.used.as_slice().contains(&mv) {
                    o.used.push(Field::Moves, mv)?;
                }
            }
        }
        if called {
            return Ok(());
        }
        if stalls {
            self.pending = Some(Pending { side, letter, mv });
        }
        Ok(())
    }

    fn cant(&mut self, line: &Parsed<'_>) {
        // A blocking ability (Damp, Armor Tail, Dazzling, Queenly Majesty) prints the holder first and the Pokemon whose move it stopped as `[of]`: the move
        // that was blocked is that Pokemon's, still open as its action, which failed. Any other `cant` names the Pokemon that could not act.
        if let Some(of) = line.tag("of") {
            if let Some((side, letter)) = self.at(Some(of)) {
                let uid = self.occupant(side, letter).map(|o| o.uid);
                if uid.is_some() && self.action.is_some_and(|a| Some(a.occupant) == uid) {
                    if let Some(o) = self.occupant_mut(side, letter) {
                        o.result = Outcome::Failed;
                    }
                    self.action = None;
                }
            }
            return;
        }
        let (text, reason) = (line.arg(0), line.arg(1));
        let Some((side, letter)) = self.at(text) else {
            return;
        };
        let null = listed(self.data.null_cant_reasons, reason.unwrap_or(""));
        let mut uid = None;
        if let Some(o) = self.occupant_mut(side, letter) {
            o.move_actions += 1;
            o.result = if null { Outcome::Ok } else { Outcome::Failed };
            uid = Some(o.uid);
        }
        self.last_cant = uid;
        self.action = None;
    }

    fn fail(&mut self, text: Option<&str>) {
        let Some(action) = self.action.as_mut() else {
            return;
        };
        if text.is_some_and(|t| names_position(t, action.side, action.letter)) {
            action.slot = None;
        }
        action.other = true;
    }

    /// The health a line shows for a Pokemon; whether it was and still is at its lowest step.
    fn shown(&mut self, line: &Parsed<'_>) -> bool {
        let lowest = line.arg(1).is_some_and(|h| h.starts_with(LOWEST));
        let Some((side, letter)) = self.at(line.arg(0)) else {
            return false;
        };
        self.occupant_mut(side, letter)
            .is_some_and(|o| core::mem::replace(&mut o.lowest, lowest) && lowest)
    }

    fn damage(&mut self, line: &Parsed<'_>) {
        let Some((side, letter)) = self.at(line.arg(0)) else {
            return;
        };
        let target_uid = self.occupant(side, letter).map_or(0, |o| o.uid);
        let from = line.tag("from");
        let own = self
            .action
            .as_ref()
            .is_some_and(|a| a.occupant == target_uid);
        let direct = from == Some("recoil") || (from.is_none() && own);
        if from == Some("confusion") {
            if let Some(o) = self.occupant_mut(side, letter) {
                o.move_actions += 1;
                o.result = Outcome::Failed;
            }
        }
        // Its last point of health that it keeps: the damage was 0, which hurts nothing.
        let kept = self.shown(line);
        if !direct && !kept {
            if let Some(o) = self.occupant_mut(side, letter) {
                o.hurt = true;
            }
        }
        if from.is_none() && !own {
            if let Some(action) = self.action {
                self.register_hit(action, side, letter, true);
                if let Some(a) = self.action.as_mut() {
                    a.hit = true;
                }
            }
        }
    }

    /// A hit of the action's move on a Pokemon. Every hit counts toward the total, which stands only while the latest hit
    /// dealt number damage (the engine adds a move's hits once, after the move, when its last hit's result is a number).
    fn register_hit(&mut self, action: Action, side: usize, letter: usize, damaged: bool) {
        let seen = action.letter.map(|l| self.seen(action.side, l));
        {
            let Some(o) = self.occupant_mut(side, letter) else {
                return;
            };
            if o.hit_action != action.serial {
                o.hit_action = action.serial;
                o.hit_base = o.times_attacked;
                o.hit_count = 0;
            }
            o.hit_count += 1;
            o.times_attacked = o.hit_base + if damaged { o.hit_count } else { 0 };
            if damaged {
                Self::add_attacker(o, seen);
            }
        }
        self.note_target(action, side, letter);
    }

    /// The target's attackers this turn take the move's user (`None`: a user the channel cannot place): the engine's `gotAttacked`
    /// records it for every hit it counts, with damage 0 for a Substitute's.
    fn add_attacker(o: &mut Occupant, seen: Option<u8>) {
        match seen {
            None => o.attackers_unsettled = true,
            Some(code) => {
                if !o.attackers.as_slice().contains(&code) {
                    // at most six distinct positions exist, so this cannot overflow
                    let _ = o.attackers.push(Field::Moves, code);
                }
            }
        }
    }

    /// A move marked `smartTarget` that hit two Pokemon counts its hit on each of them, a Substitute's too (the engine puts the
    /// whole target list back after the hit loop and reads each target's own result, which is a number for a Substitute's).
    fn note_target(&mut self, action: Action, side: usize, letter: usize) {
        let smart = listed(self.data.smart_target_moves, action.mv.as_str());
        let Some(current) = self.action.as_mut() else {
            return;
        };
        if current.serial != action.serial {
            return;
        }
        let position = (side, letter);
        let count = current.target_count;
        let known = current.targets.iter().take(count).any(|p| *p == position);
        if !known {
            if let Some(slot) = current.targets.get_mut(count) {
                *slot = position;
                current.target_count += 1;
            }
        }
        let (targets, count) = (current.targets, current.target_count);
        if !smart || count < 2 {
            return;
        }
        let seen = action.letter.map(|l| self.seen(action.side, l));
        for (s, l) in targets.iter().take(count).copied() {
            if let Some(o) = self.occupant_mut(s, l) {
                if o.hit_action == action.serial {
                    o.times_attacked = o.hit_base + o.hit_count;
                    Self::add_attacker(o, seen);
                }
            }
        }
    }

    /// `-hitcount|TARGET|N`: a move that checks its accuracy on each hit and made fewer hits than it can ended at a failed check, after
    /// the target list was put back whole, so the engine counts the hits it made even when the last one was a Substitute's.
    fn hit_count(&mut self, line: &Parsed<'_>) -> Res {
        let Some(action) = self.action else {
            return Ok(());
        };
        let mv = action.mv.as_str();
        let Some(&(_, hits)) = self.data.multiaccuracy_moves.iter().find(|(m, _)| *m == mv) else {
            return Ok(());
        };
        let Some((side, letter)) = self.at(line.arg(0)) else {
            return Ok(());
        };
        if self
            .occupant(side, letter)
            .is_none_or(|o| o.hit_action != action.serial)
        {
            return Ok(());
        }
        let made = line
            .arg(1)
            .and_then(js_number)
            .and_then(js_integer)
            .ok_or_else(malformed)?;
        if made >= hits {
            return Ok(());
        }
        let seen = action.letter.map(|l| self.seen(action.side, l));
        if let Some(o) = self.occupant_mut(side, letter) {
            o.times_attacked = o.hit_base + o.hit_count;
            Self::add_attacker(o, seen);
        }
        Ok(())
    }

    /// A hit a Substitute took (absorbed, or broken): a hit of the action and an effect on a target.
    fn substitute_hit(&mut self, line: &Parsed<'_>) {
        let Some((side, letter)) = self.at(line.arg(0)) else {
            return;
        };
        let target_uid = self.occupant(side, letter).map_or(0, |o| o.uid);
        let Some(action) = self.action else {
            return;
        };
        if action.occupant == target_uid || line.tag("from").is_some() {
            return;
        }
        self.register_hit(action, side, letter, false);
        if let Some(a) = self.action.as_mut() {
            a.hit = true;
            a.absorbed = true;
        }
    }

    fn stat(&mut self, line: &Parsed<'_>, raise: bool) {
        // A stat at its limit prints a change of 0: the engine sets the flags only for a change.
        if zero_amount(line) {
            return;
        }
        self.flag_stat(line.arg(0), raise);
    }

    fn set_boost(&mut self, line: &Parsed<'_>) {
        self.flag_stat(line.arg(0), true);
    }

    fn flag_stat(&mut self, text: Option<&str>, raise: bool) {
        let Some((side, letter)) = self.at(text) else {
            return;
        };
        if let Some(o) = self.occupant_mut(side, letter) {
            if raise {
                o.raised = true;
            } else {
                o.lowered = true;
            }
        }
    }

    fn end_item(&mut self, line: &Parsed<'_>) -> Res {
        let reference = self.ident_checked(line.arg(0))?;
        let item = to_id(line.arg(1).unwrap_or(""))?;
        let from = line.tag("from");
        let has_entry = self.roster_index(reference.side, reference.name).is_some();
        let by_ability = self.acting.is_some() && self.acting == self.uid_at(line.arg(0));
        let eaten = line
            .tags
            .as_slice()
            .iter()
            .any(|(key, _)| listed(self.data.eat_tags, key));
        if eaten {
            if let Some(entry) = self.roster_mut(reference.side, reference.name) {
                // Its own berry, or one eaten again (Cud Chew)? See the reference.
                let unknown = entry.holds.is_some_and(|held| held.is_empty());
                let before = entry.ate || entry.last_item.as_str() == "?";
                let either = by_ability && (entry.holds == Some(item) || (unknown && before));
                entry.ate = true;
                if either {
                    let mut unsettled = Id::new();
                    let _ = unsettled.write_str("?");
                    entry.last_item = unsettled;
                } else if !by_ability || unknown {
                    entry.last_item = item;
                } else {
                    return Ok(()); // eaten again: what it holds stays
                }
            }
        } else if from.is_some_and(|f| listed(self.data.steal_eat_tags, f)) {
            if let Some(eater) = line.tag("of").and_then(ident) {
                if let Some(entry) = self.roster_mut(eater.side, eater.name) {
                    entry.ate = true;
                }
            }
        } else {
            let use_source = match from {
                Some(f) => listed(self.data.item_use_source_ids, to_id(f)?.as_str()),
                None => false,
            };
            let gem = from.is_some_and(|f| listed(self.data.gem_tags, f));
            if from.is_none() || gem || use_source {
                if has_entry
                    && (from.is_some() || !listed(self.data.direct_end_items, item.as_str()))
                {
                    if let Some(entry) = self.roster_mut(reference.side, reference.name) {
                        entry.last_item = item;
                    }
                }
                let target = self.action.and_then(|a| a.target);
                if let (Some(_), false, Some((tside, tletter))) = (from, gem, target) {
                    if listed(self.data.eaten_berries, item.as_str()) {
                        let name = self.occupant(tside, tletter).map(|o| o.name);
                        // It is eaten when the throw lands (the target's `onHit`), after its damage: a Substitute's absorbing or a miss,
                        // before or after this line, takes it back.
                        let open = self.action.is_some_and(|a| {
                            !a.absorbed
                                && a.misses == 0
                                && a.targets
                                    .iter()
                                    .take(a.target_count)
                                    .any(|hit| *hit == (tside, tletter))
                        });
                        if let (Some(name), true) = (name, open) {
                            if let Some(entry) = self.roster_mut(tside, name.as_str()) {
                                let was = entry.ate;
                                entry.ate = true;
                                if let Some(a) = self.action.as_mut() {
                                    a.eat = Some((tside, name, was));
                                }
                            }
                        }
                    }
                }
            }
        }
        // The line of a berry that weakens a hit follows the one that says it was eaten: it may hold the next item by then. A line that
        // names another item than the one it was given says nothing of that one.
        if line.tag("weaken").is_some() {
            return Ok(());
        }
        if let Some(entry) = self.roster_mut(reference.side, reference.name) {
            if by_ability {
                entry.holds = Some(Id::new());
            } else if entry
                .holds
                .is_some_and(|held| held.is_empty() || held == item)
            {
                entry.holds = None;
            }
        }
        Ok(())
    }

    fn item(&mut self, line: &Parsed<'_>) -> Res {
        self.holds(line.arg(0), to_id(line.arg(1).unwrap_or(""))?);
        let Some(from) = line.tag("from") else {
            return Ok(());
        };
        let reference = self.ident_checked(line.arg(0))?;
        let from_id = to_id(from)?;
        if listed(self.data.last_item_restorer_ids, from_id.as_str()) {
            if let Some(entry) = self.roster_mut(reference.side, reference.name) {
                entry.last_item = Id::new();
            }
        } else if listed(self.data.last_item_taker_ids, from_id.as_str()) {
            let item = to_id(line.arg(1).unwrap_or(""))?;
            let mut unsettled = Id::new();
            let _ = unsettled.write_str("?");
            for side in &mut self.sides {
                for entry in side.roster.as_mut_slice() {
                    if entry.last_item == item {
                        entry.last_item = unsettled;
                    }
                }
            }
        }
        Ok(())
    }

    fn transform(&mut self, user: Option<&str>, target: Option<&str>) -> Res {
        let (side, letter) = self.at_checked(user)?;
        let (tside, tletter) = self.at(target).ok_or_else(unattributable)?;
        let copied = self
            .occupant(tside, tletter)
            .map_or(0, |o| o.times_attacked);
        if let Some(o) = self.occupant_mut(side, letter) {
            o.times_attacked = copied;
            o.used.clear();
        }
        Ok(())
    }

    fn slot_lands(&mut self, text: Option<&str>, name: Option<&str>) -> Res {
        let target = self.ident_checked(text)?;
        let Some(letter) = target.letter else {
            return Ok(());
        };
        let Some(name) = name.and_then(|n| n.starts_with("move: ").then_some(n)) else {
            return Ok(());
        };
        let mv = effect_id(name)?;
        let Some(condition) = self
            .data
            .slot_conditions
            .iter()
            .position(|c| listed(c.moves, mv.as_str()))
        else {
            return Ok(());
        };
        let slot = self
            .sides
            .get(target.side)
            .and_then(|s| s.slots.get(letter))
            .and_then(|slots| slots.as_slice().iter().find(|s| s.condition == condition))
            .copied();
        let Some(slot) = slot else {
            return Ok(());
        };
        let found = self.find_uid(slot.source);
        let (side, letter) = match found {
            Some((side, letter)) => (side, Some(letter)),
            None => (slot.source_side, None),
        };
        let serial = self.next_action;
        self.next_action += 1;
        self.action = Some(Action {
            serial,
            side,
            letter,
            occupant: slot.source,
            target: None,
            hit: false,
            misses: 0,
            self_effect: false,
            other: false,
            delayed: true,
            nested: false,
            self_target: false,
            slot: None,
            absorbed: false,
            eat: None,
            mv: Id::default(),
            targets: [(0, 0); 4],
            target_count: 0,
        });
        Ok(())
    }

    /// The occupant a line names.
    fn uid_at(&self, text: Option<&str>) -> Option<u32> {
        let (side, letter) = self.at(text)?;
        self.occupant(side, letter).map(|o| o.uid)
    }

    /// The Pokemon a line names was given an item (an empty id: one the line does not surely name).
    fn holds(&mut self, text: Option<&str>, item: Id) {
        if let Some(named) = text.and_then(ident) {
            if let Some(entry) = self.roster_mut(named.side, named.name) {
                // An item that acts at once has its end before the line that hands it over, and another may have come in between.
                entry.holds = Some(if entry.last_item == item {
                    Id::new()
                } else {
                    item
                });
            }
        }
    }

    fn activate(&mut self, line: &Parsed<'_>) -> Res {
        // An ability that hands its holder's item to the `[of]` Pokemon names the item, and no `-item` line follows (Symbiosis).
        if line.arg(2).is_some() && names_ability(line) {
            self.holds(line.tag("of"), Id::new());
        }
        if line.tag("damage").is_some() {
            // A Substitute took the hit: nothing the move's `onHit` does reaches the target (a thrown berry is not eaten).
            if let Some(a) = self.action.as_mut() {
                a.absorbed = true;
            }
            self.uneat();
            self.substitute_hit(line);
        }
        let Some(second) = line.arg(1).filter(|a| a.starts_with("move: ")) else {
            return Ok(());
        };
        let id = effect_id(second)?;
        // A stalling move that blocks the action's move stops what the move's `onHit` would do to the target, as a Substitute does: a thrown berry is
        // not eaten.
        if listed(self.data.stall_moves, id.as_str()) {
            let blocked = self
                .at(line.arg(0))
                .and_then(|(side, letter)| self.occupant(side, letter).map(|o| o.uid));
            if let Some(a) = self.action.as_mut() {
                if blocked != Some(a.occupant) {
                    a.absorbed = true;
                    self.uneat();
                }
            }
        }
        if !listed(self.data.protect_breaker_moves, id.as_str()) {
            return Ok(());
        }
        if let Some((side, letter)) = self.at(line.arg(0)) {
            if let Some(o) = self.occupant_mut(side, letter) {
                o.stall_count = 0;
                o.stall_turn = -1;
            }
        }
        Ok(())
    }

    /// A thrown berry the action's target did not eat after all.
    fn uneat(&mut self) {
        let Some((side, name, was)) = self.action.and_then(|a| a.eat) else {
            return;
        };
        if let Some(a) = self.action.as_mut() {
            a.eat = None;
        }
        if let Some(entry) = self.roster_mut(side, name.as_str()) {
            entry.ate = was;
        }
    }

    fn volatile_start(&mut self, text: Option<&str>, name: Option<&str>) -> Res {
        let found = self.at(text);
        let id = effect_id(name.unwrap_or(""))?;
        if id.is_empty() {
            return Err(malformed());
        }
        // One engine volatile prints under several derived names (`stockpile1`, `stockpile2`, `perish3`..`perish0`): it is one entry, kept under the name
        // without the number. What the engine does not call a volatile is kept out: the type messages and an ability's count (`protocol_starts`), and the
        // condition a move puts on the target's slot (Future Sight), which ends with its own line for the target, never for the user.
        let key = to_id(strip_derived(id.as_str()))?;
        let slot_move = self
            .data
            .slot_conditions
            .iter()
            .any(|c| listed(c.moves, id.as_str()));
        if listed(self.data.protocol_starts, key.as_str()) || slot_move {
            return Ok(());
        }
        let started = Volatile {
            id: key,
            started_turn: self.turn,
            after_residual: self.residual_ran(),
        };
        if let Some((side, letter)) = found {
            if let Some(o) = self.occupant_mut(side, letter) {
                let uid = o.uid;
                let held = o.volatiles.as_slice().iter().any(|v| v.id == key);
                if !held {
                    o.volatiles.push(Field::Volatiles, started)?;
                }
                let _ = self.fresh.push(Field::Volatiles, (uid, key));
            }
        }
        Ok(())
    }

    /// `-fieldstart|move: NAME` of a field condition whose start takes volatiles off the Pokemon on the field: they are gone, with no line of their own
    /// (Gravity).
    fn field_start(&mut self, name: Option<&str>) -> Res {
        let name = effect_id(name.unwrap_or(""))?;
        let data = self.data;
        let Some(&(_, removed)) = data
            .field_removals
            .iter()
            .find(|(f, _)| *f == name.as_str())
        else {
            return Ok(());
        };
        for side in &mut self.sides {
            for active in &mut side.active {
                if let Active::Held(o) = active {
                    if !o.unknown {
                        o.volatiles.remove_where(|v| listed(removed, v.id.as_str()));
                    }
                }
            }
        }
        Ok(())
    }

    /// `-copyboost|USER|TARGET|[from] move: NAME` of a move that removes some of its user's volatiles and copies the target's: the ones it did not just
    /// copy are gone, with no line.
    fn copy_boost(&mut self, line: &Parsed<'_>) -> Res {
        let Some(from) = line.tag("from") else {
            return Ok(());
        };
        let name = effect_id(from)?;
        let data = self.data;
        let Some(&(_, removed)) = data
            .volatile_overwrites
            .iter()
            .find(|(m, _)| *m == name.as_str())
        else {
            return Ok(());
        };
        let Some((side, letter)) = self.at(line.arg(0)) else {
            return Ok(());
        };
        let fresh = self.fresh;
        if let Some(o) = self.occupant_mut(side, letter) {
            let uid = o.uid;
            o.volatiles.remove_where(|v| {
                listed(removed, v.id.as_str())
                    && !fresh
                        .as_slice()
                        .iter()
                        .any(|(u, k)| *u == uid && *k == v.id)
            });
        }
        Ok(())
    }

    fn volatile_end(&mut self, text: Option<&str>, name: Option<&str>) -> Res {
        let id = effect_id(name.unwrap_or(""))?;
        if let Some((side, letter)) = self.at(text) {
            if let Some(o) = self.occupant_mut(side, letter) {
                // The engine has one volatile (`stockpile`) that the lines print as `stockpile1`, `stockpile2` and end as
                // `-end|Stockpile`: the end line ends every numbered or stat-suffixed form of the name.
                o.volatiles
                    .remove_where(|v| v.id == id || strip_derived(v.id.as_str()) == id.as_str());
            }
        }
        Ok(())
    }

    // ---- the facts ----

    /// What `facts()` says of a refusal: `Ok(Some(code))` (a refusal, or an unresolved stall), `Ok(None)` when
    /// there are facts, `Err(field)` when a fixed capacity was exceeded (no facts exist to write).
    ///
    /// # Errors
    /// The capacity that overflowed.
    pub fn refused_code(&self) -> Result<Option<&'static str>, Field> {
        match self.failed {
            Some(Fail::Code(code)) => Ok(Some(code.name())),
            Some(Fail::Cap(field)) => Err(field),
            None if self.pending.is_some() => Ok(Some(Code::StallUnresolved.name())),
            None => Ok(None),
        }
    }

    /// The facts after the lines fed so far as values: `Ok(None)` when the reader refused a line (or a stall is
    /// unresolved: the reference's `refused` state), `Err(field)` when a fixed capacity was exceeded.
    ///
    /// # Errors
    /// The capacity that overflowed ([`HistoryReader::refused_code`]).
    pub fn facts(&self) -> Result<Option<Facts<'_, 'a>>, Field> {
        Ok(self
            .refused_code()?
            .is_none()
            .then_some(Facts { reader: self }))
    }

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
                Fail::Code(Code::StallUnresolved),
                at,
            )));
        }
        let opposing = 1 - self.player;
        w.begin_object()?;
        w.key("field_last_move")?;
        match &self.last_move {
            Some(m) => w.string(m.as_str())?,
            None => w.null()?,
        }
        w.key("history_facts_format")?;
        w.string(FORMAT)?;
        w.key("opponent")?;
        self.write_side(w, opposing)?;
        w.key("own")?;
        self.write_side(w, self.player)?;
        w.key("turn")?;
        w.integer(self.turn)?;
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
        let own = side == self.player;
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
                    self.write_occupant(w, o, own)?;
                }
            }
        }
        w.end_object()?;
        w.key("pending_slot")?;
        w.begin_object()?;
        for (letter, slots) in state.slots.iter().enumerate() {
            let mut live: FixedVec<usize, SLOT_CONDITIONS> = FixedVec::new();
            for (at, slot) in slots.as_slice().iter().enumerate() {
                if self.remaining(slot) >= 1 {
                    let _ = live.push(Field::SideConditions, at);
                }
            }
            if live.is_empty() {
                continue;
            }
            let mut order = [0_usize; SLOT_CONDITIONS];
            let n = live.len();
            for (k, at) in live.as_slice().iter().enumerate() {
                if let Some(cell) = order.get_mut(k) {
                    *cell = *at;
                }
            }
            sort_by(order.get_mut(..n).unwrap_or(&mut []), |a, b| {
                let id = |at: &usize| {
                    slots
                        .get(*at)
                        .and_then(|s| self.data.slot_conditions.get(s.condition))
                        .map_or("", |c| c.id)
                };
                id(a).encode_utf16().cmp(id(b).encode_utf16())
            });
            w.key(key_letter(letter).as_str())?;
            w.begin_object()?;
            for at in order.iter().take(n) {
                let Some(slot) = slots.get(*at) else { continue };
                let id = self
                    .data
                    .slot_conditions
                    .get(slot.condition)
                    .map_or("", |c| c.id);
                w.key(id)?;
                w.begin_object()?;
                w.key("after_residual")?;
                w.boolean(slot.after_residual)?;
                w.key("remaining")?;
                w.integer(self.remaining(slot))?;
                w.key("started_turn")?;
                w.integer(slot.started_turn)?;
                w.end_object()?;
            }
            w.end_object()?;
        }
        w.end_object()?;
        w.key("roster")?;
        w.begin_object()?;
        let mut order = [0_usize; ROSTER];
        let n = state.roster.len();
        for (k, cell) in order.iter_mut().enumerate().take(n) {
            *cell = k;
        }
        sort_by(order.get_mut(..n).unwrap_or(&mut []), |a, b| {
            let name = |at: &usize| state.roster.get(*at).map_or("", |e| e.name.as_str());
            name(a).encode_utf16().cmp(name(b).encode_utf16())
        });
        for at in order.iter().take(n) {
            let Some(entry) = state.roster.get(*at) else {
                continue;
            };
            w.key(entry.name.as_str())?;
            w.begin_object()?;
            w.key("ate_berry")?;
            if entry.unknown {
                w.null()?;
            } else {
                w.boolean(entry.ate)?;
            }
            w.key("last_item")?;
            match (entry.unknown, entry.last_item.as_str()) {
                (true, _) | (false, "") => w.null()?,
                (false, "?") => w.string("unsettled")?,
                (false, item) => w.string(item)?,
            }
            w.end_object()?;
        }
        w.end_object()?;
        w.key("total_fainted")?;
        w.integer(i64::from(state.total_fainted))?;
        w.end_object()?;
        Ok(())
    }

    fn write_occupant<W: Write>(
        &self,
        w: &mut JsonWriter<'_, W>,
        o: &Occupant,
        own: bool,
    ) -> Result<(), FactsError> {
        w.begin_object()?;
        if o.unknown {
            w.key("name")?;
            w.string(o.name.as_str())?;
            w.key("unknown")?;
            w.boolean(true)?;
            w.end_object()?;
            return Ok(());
        }
        w.key("attackers_this_turn")?;
        if o.attackers_unsettled {
            w.null()?;
        } else {
            let mut codes = [0_u8; 6];
            let n = o.attackers.len();
            for (cell, code) in codes.iter_mut().zip(o.attackers.as_slice()) {
                *cell = *code;
            }
            sort_by(codes.get_mut(..n).unwrap_or(&mut []), u8::cmp);
            w.begin_array()?;
            for code in codes.iter().take(n) {
                let mut text = FixedStr::<16>::new();
                let letter = char::from(b'a' + (*code % 3));
                let prefix = if *code >= 3 { "own" } else { "opponent" };
                write!(text, "{prefix}:{letter}").map_err(|_| WriteError::Output)?;
                w.string(text.as_str())?;
            }
            w.end_array()?;
        }
        w.key("hurt_this_turn")?;
        w.boolean(o.hurt)?;
        w.key("last_move_failed")?;
        match o.last_failed {
            Some(b) => w.boolean(b)?,
            None => w.null()?,
        }
        w.key("move_actions")?;
        w.integer(i64::from(o.move_actions))?;
        w.key("moves_used")?;
        if own {
            let mut order = [0_usize; MOVES];
            let n = o.used.len();
            for (k, cell) in order.iter_mut().enumerate().take(n) {
                *cell = k;
            }
            sort_by(order.get_mut(..n).unwrap_or(&mut []), |a, b| {
                let id = |at: &usize| o.used.get(*at).map_or("", Id::as_str);
                id(a).encode_utf16().cmp(id(b).encode_utf16())
            });
            w.begin_array()?;
            for at in order.iter().take(n) {
                if let Some(id) = o.used.get(*at) {
                    w.string(id.as_str())?;
                }
            }
            w.end_array()?;
        } else {
            w.null()?;
        }
        w.key("name")?;
        w.string(o.name.as_str())?;
        w.key("stall_counter")?;
        match self.counter(o) {
            Some(c) => w.integer(c)?,
            None => w.null()?,
        }
        w.key("stats_lowered_this_turn")?;
        w.boolean(o.lowered)?;
        w.key("stats_raised_this_turn")?;
        w.boolean(o.raised)?;
        w.key("times_attacked")?;
        w.integer(i64::from(o.times_attacked))?;
        w.key("unknown")?;
        w.boolean(false)?;
        w.key("volatile_started")?;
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
            w.key("started_turn")?;
            w.integer(v.started_turn)?;
            w.end_object()?;
        }
        w.end_object()?;
        w.end_object()?;
        Ok(())
    }
}

pub(crate) fn key_letter(letter: usize) -> FixedStr<1> {
    let mut key = FixedStr::<1>::new();
    let _ = key.write_char(char::from(b'a' + u8::try_from(letter).unwrap_or(0)));
    key
}

/// An insertion sort (the lists are a handful of entries; no allocation, no indexing).
pub(crate) fn sort_by<T: Copy>(items: &mut [T], cmp: impl Fn(&T, &T) -> core::cmp::Ordering) {
    for i in 1..items.len() {
        let mut j = i;
        while j > 0 {
            let (Some(prev), Some(cur)) = (items.get(j - 1).copied(), items.get(j).copied()) else {
                break;
            };
            if cmp(&prev, &cur) == core::cmp::Ordering::Greater {
                items.swap(j - 1, j);
                j -= 1;
            } else {
                break;
            }
        }
    }
}

// ---- the facts as the encoder reads them ----

/// What the facts say of the item a Pokemon last used up (`last_item` of a roster entry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LastItem<'r> {
    /// No item (`null`).
    Nothing,
    /// An item used up but not yet named (`"unsettled"`).
    Unsettled,
    /// The item's id.
    Named(&'r str),
}

/// A roster entry of the facts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RosterFact<'r> {
    /// Whether the Pokemon ate a berry; `None` when the channel cannot settle it.
    pub ate_berry: Option<bool>,
    pub last_item: LastItem<'r>,
}

/// The facts of a position's occupant (the reference's `active[letter]`, not unknown).
#[derive(Clone, Copy, Debug)]
pub struct OccupantFact<'r> {
    pub name: &'r str,
    pub move_actions: u32,
    pub stall_counter: Option<i64>,
    pub times_attacked: u32,
    pub hurt_this_turn: bool,
    /// Who hit it this turn, own positions a to c then the opponent's; `None` when unsettled.
    pub attackers: Option<[bool; 2 * LETTERS]>,
    pub last_move_failed: Option<bool>,
    pub stats_raised_this_turn: bool,
    pub stats_lowered_this_turn: bool,
    /// Volatiles held, and turns since the oldest began (0 when none).
    pub volatile_count: usize,
    pub volatile_oldest_age: i64,
    /// The moves it used; only the own side's are known.
    used: Option<&'r [Id]>,
}

impl OccupantFact<'_> {
    /// Whether the moves used are known (the own side's).
    #[must_use]
    pub const fn used_known(&self) -> bool {
        self.used.is_some()
    }

    /// Whether `id` is among the moves used.
    #[must_use]
    pub fn used(&self, id: &str) -> bool {
        self.used
            .is_some_and(|list| list.iter().any(|used| used.as_str() == id))
    }
}

/// What a position holds in the facts.
#[derive(Clone, Copy, Debug)]
pub enum ActiveFact<'r> {
    /// Never occupied, or empty now (`absent` or `null`).
    Absent,
    /// An occupant the channel cannot attribute facts to.
    Unknown,
    Held(OccupantFact<'r>),
}

/// The facts after the lines fed so far, read as values (the same document `write_facts` writes). `own` is the
/// reader's player, the other side the opponent.
#[derive(Clone, Copy, Debug)]
pub struct Facts<'r, 'a> {
    reader: &'r HistoryReader<'a>,
}

impl<'r> Facts<'r, '_> {
    fn side(self, own: bool) -> Option<&'r SideState> {
        let seat = if own {
            self.reader.player
        } else {
            1 - self.reader.player
        };
        self.reader.sides.get(seat)
    }

    /// `turn`.
    #[must_use]
    pub const fn turn(&self) -> i64 {
        self.reader.turn
    }

    /// `field_last_move`.
    #[must_use]
    pub fn field_last_move(&self) -> Option<&'r str> {
        self.reader.last_move.as_ref().map(Id::as_str)
    }

    /// `total_fainted` of a side.
    #[must_use]
    pub fn total_fainted(&self, own: bool) -> i64 {
        self.side(own)
            .map_or(0, |side| i64::from(side.total_fainted))
    }

    /// The roster entry named `name`, if the side has one.
    #[must_use]
    pub fn roster(&self, own: bool, name: &str) -> Option<RosterFact<'r>> {
        let entry = self
            .side(own)?
            .roster
            .as_slice()
            .iter()
            .find(|entry| entry.name.as_str() == name)?;
        let last_item = match entry.last_item.as_str() {
            "" => LastItem::Nothing,
            "?" | "unsettled" => LastItem::Unsettled,
            item => LastItem::Named(item),
        };
        Some(RosterFact {
            ate_berry: (!entry.unknown).then_some(entry.ate),
            last_item,
        })
    }

    /// What position `letter` (0 for a) of a side holds.
    #[must_use]
    pub fn active(&self, own: bool, letter: usize) -> ActiveFact<'r> {
        match self.side(own).and_then(|side| side.active.get(letter)) {
            Some(Active::Held(held)) if held.unknown => ActiveFact::Unknown,
            Some(Active::Held(held)) => ActiveFact::Held(self.occupant(held, own)),
            _ => ActiveFact::Absent,
        }
    }

    fn occupant(self, held: &'r Occupant, own: bool) -> OccupantFact<'r> {
        let mut attackers = [false; 2 * LETTERS];
        for code in held.attackers.as_slice() {
            let place = usize::from(*code % 3);
            let base = if *code >= 3 { 0 } else { LETTERS };
            if let Some(cell) = attackers.get_mut(base + place) {
                *cell = true;
            }
        }
        let turn = self.reader.turn;
        OccupantFact {
            name: held.name.as_str(),
            move_actions: held.move_actions,
            stall_counter: self.reader.counter(held),
            times_attacked: held.times_attacked,
            hurt_this_turn: held.hurt,
            attackers: (!held.attackers_unsettled).then_some(attackers),
            last_move_failed: held.last_failed,
            stats_raised_this_turn: held.raised,
            stats_lowered_this_turn: held.lowered,
            volatile_count: held.volatiles.len(),
            volatile_oldest_age: held
                .volatiles
                .as_slice()
                .iter()
                .map(|v| turn - v.started_turn)
                .max()
                .unwrap_or(0),
            used: own.then_some(held.used.as_slice()),
        }
    }

    /// The turns a pending slot condition (`condition` indexes the data's `slot_conditions`) has left at position
    /// `letter` of a side; `None` when none is pending there.
    #[must_use]
    pub fn pending_remaining(&self, own: bool, letter: usize, condition: usize) -> Option<i64> {
        let slot = self
            .side(own)?
            .slots
            .get(letter)?
            .as_slice()
            .iter()
            .find(|slot| slot.condition == condition)?;
        let left = self.reader.remaining(slot);
        (left >= 1).then_some(left)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;

    const NONE: &[&str] = &[];
    const CONDITION_MOVES: &[&str] = &["wish"];
    const CONDITIONS: &[SlotCondition<'static>] = &[SlotCondition {
        id: "wish",
        moves: CONDITION_MOVES,
        residual_turns: 2,
    }];

    fn data() -> HistoryData<'static> {
        HistoryData {
            stall_moves: &["protect", "quickguard"],
            ally_side_moves: &["quickguard"],
            stall_counter: StallCounter {
                start: 3,
                factor: 3,
                max: 729,
            },
            action_source_ids: &["round"],
            external_action_source_ids: NONE,
            eat_tags: &["eat"],
            steal_eat_tags: NONE,
            gem_tags: NONE,
            direct_end_items: NONE,
            eaten_berries: NONE,
            last_item_restorer_ids: NONE,
            last_item_taker_ids: NONE,
            item_use_source_ids: NONE,
            slot_conditions: CONDITIONS,
            null_cant_reasons: &["recharge"],
            protect_breaker_moves: NONE,
            volatile_not_copied: NONE,
            shed_tail_copies: &["substitute"],
            smart_target_moves: &["dragondarts"],
            multiaccuracy_moves: &[("populationbomb", 10)],
            field_activations: &[("fairylock", 2)],
            protocol_starts: &["fallen", "typeadd", "typechange"],
            volatile_overwrites: &[("psychup", &["dragoncheer", "focusenergy"])],
            field_removals: &[("gravity", &["magnetrise", "telekinesis"])],
        }
    }

    /// The facts after `lines` for p1 (as a JSON text), or the refusal.
    fn run(lines: &[&str]) -> Result<std::string::String, Refusal> {
        run_with(&data(), lines)
    }

    fn run_with(data: &HistoryData<'_>, lines: &[&str]) -> Result<std::string::String, Refusal> {
        let mut reader = HistoryReader::new(0, data).unwrap();
        for line in lines {
            reader.feed(line);
        }
        let mut out = std::string::String::new();
        let mut writer = JsonWriter::new(&mut out);
        match reader.write_facts(&mut writer) {
            Ok(()) => Ok(out.clone()),
            Err(FactsError::Refused(refusal)) => Err(refusal),
            Err(other) => panic!("{other:?}"),
        }
    }

    fn refused(lines: &[&str]) -> (&'static str, usize, std::string::String) {
        let refusal = run(lines).unwrap_err();
        (
            refusal.class,
            refusal.line,
            std::string::String::from(refusal.message()),
        )
    }

    #[test]
    fn js_number_follows_ecmascript() {
        for (text, want) in [
            ("", Some(0.0)),
            ("  7 ", Some(7.0)),
            ("0x1f", Some(31.0)),
            ("0b101", Some(5.0)),
            ("0o17", Some(15.0)),
            ("1e3", Some(1000.0)),
            (".5", Some(0.5)),
            ("5.", Some(5.0)),
            ("+3", Some(3.0)),
            ("-2.5e-1", Some(-0.25)),
            ("Infinity", Some(f64::INFINITY)),
            ("-Infinity", Some(f64::NEG_INFINITY)),
        ] {
            assert_eq!(js_number(text), want, "{text:?}");
        }
        for text in [
            "-", "1e", "0x", "0xg", "abc", "1_0", ".", "e5", "1.2.3", "--1", "0x-1", "infinity",
            "1e+",
        ] {
            assert_eq!(js_number(text), None, "{text:?}");
        }
        assert_eq!(js_integer(3.0), Some(3));
        assert_eq!(js_integer(-0.0), Some(0));
        for bad in [3.5, f64::NAN, f64::INFINITY, 1e300] {
            assert_eq!(js_integer(bad), None);
        }
    }

    #[test]
    fn the_regular_expressions_of_the_reference() {
        assert_eq!(tag("[from] move: Fling"), Some(("from", "move: Fling")));
        assert_eq!(tag("[of]p1a: A"), Some(("of", "p1a: A")));
        assert_eq!(tag("[spread] p1a,p2a"), Some(("spread", "p1a,p2a")));
        assert_eq!(tag("[from]"), Some(("from", "")));
        for bad in [
            "from",
            "[]",
            "[1x]",
            "[from",
            "[from] a\nb",
            "[from]\r",
            "[from] a\u{2028}",
        ] {
            let text = bad
                .replace("\\n", "\n")
                .replace("\\r", "\r")
                .replace("\\u{2028}", "\u{2028}");
            assert_eq!(tag(&text), None, "{bad:?}");
        }
        let id = ident("p2b: Mr. Mime").unwrap();
        assert_eq!((id.side, id.letter, id.name), (1, Some(1), "Mr. Mime"));
        let id = ident("p1: Name").unwrap();
        assert_eq!((id.side, id.letter), (0, None));
        for bad in [
            "p3a: X",
            "p1d: X",
            "p1a:X",
            "p1a: ",
            "x1a: X",
            "p1a: a\nb",
            "",
        ] {
            let text = bad.replace("\\n", "\n");
            assert!(ident(&text).is_none(), "{bad:?}");
        }
        assert!(names_position("p1a: X", 0, Some(0)));
        assert!(!names_position("p1a: X", 1, Some(0)));
        assert!(!names_position("p1a: X", 0, None));
        assert_eq!(effect_id("move: Fire Spin").unwrap().as_str(), "firespin");
        assert_eq!(effect_id("Fire Spin").unwrap().as_str(), "firespin");
        assert_eq!(effect_id(": x").unwrap().as_str(), "x");
        assert_eq!(
            effect_id("ability: Mold Breaker").unwrap().as_str(),
            "moldbreaker"
        );
        assert_eq!(effect_id("typechange").unwrap().as_str(), "typechange");
        assert_eq!(
            to_id("Mr. Mime-Galar \u{130}").unwrap().as_str(),
            "mrmimegalari"
        );
        assert!(
            called_tag("ability: X")
                && called_tag("item: X")
                && called_tag("move: X")
                && !called_tag("lockedmove")
        );
    }

    #[test]
    fn the_first_refusal_stops_the_reader_and_names_its_line() {
        assert_eq!(
            refused(&["|turn|1", "|turn|x"]),
            (
                "HistoryFactsError",
                1,
                std::string::String::from("history-facts: malformed_line at line 1")
            )
        );
        assert_eq!(
            refused(&["no bar"]).2,
            "history-facts: malformed_line at line 0"
        );
        assert_eq!(refused(&["|turn|1", "|turn|0"]).1, 1);
        assert_eq!(
            refused(&["|move|p1a: A|Tackle"]).2,
            "history-facts: unattributable_line at line 0"
        );
        assert_eq!(
            refused(&["|faint|p1a: A"]).2,
            "history-facts: unattributable_line at line 0"
        );
        assert_eq!(
            refused(&["|switch|p1: A|x"]).2,
            "history-facts: unattributable_line at line 0"
        );
        assert_eq!(
            refused(&["|swap|p1a: A|1"]).2,
            "history-facts: unattributable_line at line 0"
        );
        assert_eq!(
            refused(&["|replace|p1a: A"]).2,
            "history-facts: unattributable_line at line 0"
        );
        assert_eq!(
            refused(&["|switch|p1a: A|x", "|-start|p1a: A|"]).2,
            "history-facts: malformed_line at line 1"
        );
        assert_eq!(
            refused(&["|switch|p1a: A|x", "|move|p1a: A|"]).2,
            "history-facts: malformed_line at line 1"
        );
        assert_eq!(
            refused(&["|-enditem|nobody|X"]).2,
            "history-facts: unattributable_line at line 0"
        );
        assert_eq!(
            refused(&["|-item|nobody|X|[from] move: Recycle"]).2,
            "history-facts: unattributable_line at line 0"
        );
        assert_eq!(
            refused(&["|switch|p1a: A|x", "|-transform|p1a: A|p2a: B"]).2,
            "history-facts: unattributable_line at line 1"
        );
        assert_eq!(
            refused(&["|-end|nobody|x"]).2,
            "history-facts: unattributable_line at line 0"
        );
        // later lines never change the first refusal
        assert_eq!(refused(&["|turn|x", "|turn|1", "|move|p1a: A|Tackle"]).1, 0);
    }

    #[test]
    fn a_stalling_move_with_no_outcome_is_refused() {
        let switch = "|switch|p1a: A|x";
        let one = "|turn|1";
        let protect = "|move|p1a: A|Protect|p1a: A";
        assert_eq!(
            refused(&[switch, one, protect, "|turn|2"]).2,
            "history-facts: stall_unresolved at line 3"
        );
        assert_eq!(
            refused(&[switch, one, protect]).2,
            "history-facts: stall_unresolved at line 2"
        );
        let ok = run(&[
            switch,
            one,
            protect,
            "|-singleturn|p1a: A|Protect",
            "|turn|2",
        ])
        .unwrap();
        assert!(ok.contains("\"stall_counter\":3"), "{ok}");
        // a second use the next turn is the second step of the counter
        let twice = run(&[
            switch,
            one,
            protect,
            "|-singleturn|p1a: A|Protect",
            "|turn|2",
            protect,
            "|-singleturn|p1a: A|Protect",
        ])
        .unwrap();
        assert!(twice.contains("\"stall_counter\":9"), "{twice}");
        // a failed use ends the chain
        let failed = run(&[
            switch,
            one,
            protect,
            "|-singleturn|p1a: A|Protect",
            "|turn|2",
            protect,
            "|-fail|p1a: A",
            "|turn|3",
        ])
        .unwrap();
        assert!(failed.contains("\"stall_counter\":null"), "{failed}");
    }

    /// The Pokemon at `p2a` after a two-hit move whose lines are `action`, then a turn: its facts as JSON.
    fn attacked_after(action: &[&str]) -> std::string::String {
        let mut lines = std::vec![
            "|switch|p1a: A|x",
            "|switch|p1b: C|x",
            "|switch|p2a: B|y",
            "|switch|p2b: D|y",
            "|turn|1",
            "|move|p1a: A|Double Hit|p2a: B",
        ];
        lines.extend_from_slice(action);
        lines.extend_from_slice(&["|", "|upkeep", "|turn|2"]);
        run(&lines).unwrap()
    }

    #[test]
    fn a_hit_a_substitute_takes_counts_when_the_last_hit_dealt_damage() {
        let absorbed = "|-activate|p2a: B|move: Substitute|[damage]";
        let broken = "|-end|p2a: B|Substitute";
        let dealt = "|-damage|p2a: B|60/100";
        let count = "|-hitcount|p2a: B|2";
        for lines in [[broken, dealt, count], [absorbed, dealt, count]] {
            assert!(attacked_after(&lines).contains("\"times_attacked\":2"));
        }
        // a Substitute's hit last: none, whatever the earlier hits dealt
        for lines in [
            std::vec![dealt, absorbed, count],
            std::vec![absorbed, broken],
            std::vec![absorbed],
        ] {
            assert!(attacked_after(&lines).contains("\"times_attacked\":0"));
        }
        // plain hits are unchanged, and a `[from]`-tagged end is no hit
        assert!(attacked_after(&[dealt, dealt, count]).contains("\"times_attacked\":2"));
        assert!(
            attacked_after(&["|-end|p2a: B|Substitute|[from] move: Tidy Up"])
                .contains("\"times_attacked\":0")
        );
    }

    /// The `times_attacked` of the opposing Pokemon at `letter` after `mv` aimed at `p2a` with the lines `action`, then a turn.
    fn counts(mv: &str, action: &[&str], letter: &str) -> i64 {
        let line = std::format!("|move|p1a: A|{mv}|p2a: B");
        let mut lines = std::vec![
            "|switch|p1a: A|x",
            "|switch|p1b: C|x",
            "|switch|p2a: B|y",
            "|switch|p2b: D|y",
            "|turn|1",
            line.as_str(),
        ];
        lines.extend_from_slice(action);
        lines.extend_from_slice(&["|", "|upkeep", "|turn|2"]);
        let facts: serde_json::Value = serde_json::from_str(&run(&lines).unwrap()).unwrap();
        facts["opponent"]["active"][letter]["times_attacked"]
            .as_i64()
            .unwrap()
    }

    #[test]
    fn an_end_line_ends_every_numbered_or_stat_suffixed_form_of_a_volatile() {
        let held = |extra: &[&str]| -> std::vec::Vec<std::string::String> {
            let mut lines = std::vec![
                "|switch|p1a: A|x",
                "|switch|p1b: C|x",
                "|switch|p2a: B|y",
                "|turn|1",
                "|-start|p1a: A|stockpile1",
                "|-start|p1a: A|stockpile2",
                "|-start|p1a: A|perish3",
                "|-start|p1a: A|protosynthesisatk",
                "|-start|p1b: C|stockpile1",
            ];
            lines.extend_from_slice(extra);
            let facts: serde_json::Value = serde_json::from_str(&run(&lines).unwrap()).unwrap();
            let mut keys: std::vec::Vec<std::string::String> =
                facts["own"]["active"]["a"]["volatile_started"]
                    .as_object()
                    .unwrap()
                    .keys()
                    .cloned()
                    .collect();
            keys.sort();
            keys
        };
        assert_eq!(held(&[]), ["perish", "protosynthesis", "stockpile"]);
        assert_eq!(
            held(&["|-end|p1a: A|Stockpile"]),
            ["perish", "protosynthesis"]
        );
        assert_eq!(held(&["|-end|p1a: A|Protosynthesis"]).len(), 2);
        assert_eq!(held(&["|-end|p1b: C|Stockpile"]).len(), 3);
    }

    fn facts_json(lines: &[&str]) -> serde_json::Value {
        serde_json::from_str(&run(lines).unwrap()).unwrap()
    }

    fn volatile_keys(
        facts: &serde_json::Value,
        letter: &str,
    ) -> std::vec::Vec<std::string::String> {
        let mut keys: std::vec::Vec<std::string::String> =
            facts["own"]["active"][letter]["volatile_started"]
                .as_object()
                .unwrap()
                .keys()
                .cloned()
                .collect();
        keys.sort();
        keys
    }

    const HEAD: [&str; 5] = [
        "|switch|p1a: A|x",
        "|switch|p1b: C|x",
        "|switch|p2a: B|y",
        "|switch|p2b: D|y",
        "|turn|1",
    ];

    fn with_head(extra: &[&'static str]) -> std::vec::Vec<&'static str> {
        let mut lines = std::vec::Vec::from(HEAD);
        lines.extend_from_slice(extra);
        lines
    }

    #[test]
    fn a_numbered_volatile_is_one_entry_with_its_first_start() {
        let facts = facts_json(&with_head(&[
            "|-start|p1a: A|perish3",
            "|upkeep",
            "|turn|2",
            "|-start|p1a: A|perish2",
            "|-start|p1a: A|perish0",
        ]));
        assert_eq!(volatile_keys(&facts, "a"), ["perish"]);
        assert_eq!(
            facts["own"]["active"]["a"]["volatile_started"]["perish"]["started_turn"],
            1
        );
    }

    #[test]
    fn what_the_engine_does_not_call_a_volatile_is_kept_out() {
        let lines = with_head(&[
            "|-start|p1a: A|typechange|Fire",
            "|-start|p1a: A|typeadd|Ghost",
            "|-start|p1a: A|fallen3|[silent]",
            "|-start|p1b: C|move: Wish",
            "|move|p1b: C|Wish|p1b: C",
            "|-start|p1b: C|move: Taunt",
        ]);
        let facts = facts_json(&lines);
        assert!(volatile_keys(&facts, "a").is_empty());
        // `wish` is a move that starts a slot condition: the line is the condition's, not a volatile of the user
        assert_eq!(volatile_keys(&facts, "b"), ["taunt"]);
    }

    #[test]
    fn a_move_that_removes_volatiles_takes_them_off_its_user_unless_it_just_copied_them() {
        let held = [
            "|-start|p1a: A|move: Focus Energy",
            "|-start|p1a: A|move: Dragon Cheer",
            "|upkeep",
            "|turn|2",
        ];
        let psych = "|move|p1a: A|Psych Up|p2a: B";
        let copy = "|-copyboost|p1a: A|p2a: B|[from] move: Psych Up";
        let run_after = |extra: &[&'static str]| {
            let mut lines = std::vec::Vec::from(held);
            lines.extend_from_slice(extra);
            volatile_keys(&facts_json(&with_head(&lines)), "a")
        };
        assert!(run_after(&[psych, copy]).is_empty());
        assert_eq!(
            run_after(&[psych, "|-start|p1a: A|move: Focus Energy|[silent]", copy]),
            ["focusenergy"]
        );
        assert_eq!(
            run_after(&["|-start|p1a: A|move: Taunt", psych, copy]),
            ["taunt"]
        );
        assert_eq!(
            run_after(&[
                "|move|p1a: A|Skill Swap|p2a: B",
                "|-copyboost|p1a: A|p2a: B|[from] move: Skill Swap"
            ]),
            ["dragoncheer", "focusenergy"]
        );
        assert_eq!(run_after(&["|-copyboost|p1a: A|p2a: B"]).len(), 2);
        assert_eq!(
            run_after(&["|-copyboost|p1a: A|p2a: B|[from] move"]).len(),
            2
        );
        assert_eq!(
            run_after(&["|-copyboost|p1c: Z|p2a: B|[from] move: Psych Up"]).len(),
            2
        );
    }

    #[test]
    fn a_field_start_takes_its_volatiles_off_every_pokemon_on_the_field() {
        let lines = [
            "|-start|p1a: A|Magnet Rise",
            "|-start|p2a: B|Telekinesis",
            "|-start|p2b: D|move: Taunt",
            "|-start|p1b: C|Magnet Rise",
        ];
        let keys = |extra: &[&'static str], side: &str, letter: &str| {
            let mut all = std::vec::Vec::from(lines);
            all.extend_from_slice(extra);
            let facts = facts_json(&with_head(&all));
            let mut keys: std::vec::Vec<std::string::String> =
                facts[side]["active"][letter]["volatile_started"]
                    .as_object()
                    .unwrap()
                    .keys()
                    .cloned()
                    .collect();
            keys.sort();
            keys
        };
        assert_eq!(keys(&[], "own", "a"), ["magnetrise"]);
        let gravity = [
            "|-fieldstart|move: Gravity",
            "|-activate|p1a: A|move: Gravity",
        ];
        assert!(keys(&gravity, "own", "a").is_empty());
        assert!(keys(&gravity, "own", "b").is_empty());
        assert!(keys(&gravity, "opponent", "a").is_empty());
        assert_eq!(keys(&gravity, "opponent", "b"), ["taunt"]);
        // another field condition removes nothing
        assert_eq!(
            keys(&["|-fieldstart|move: Trick Room"], "own", "a"),
            ["magnetrise"]
        );
    }

    #[test]
    fn a_sleeping_pokemons_move_counts_once_with_effect_lines_between_cant_and_move() {
        let actions = |extra: &[&'static str]| {
            let facts = facts_json(&with_head(extra));
            facts["opponent"]["active"]["b"]["move_actions"]
                .as_i64()
                .unwrap()
        };
        for between in [
            std::vec!["|-formechange|p2b: D|D-Blade|"],
            std::vec!["|-end|p2b: D|confusion"],
            std::vec![],
        ] {
            let mut lines = std::vec!["|move|p1a: A|Tackle|p2a: B", "|cant|p2b: D|slp"];
            lines.extend(between);
            lines.push("|move|p2b: D|Snore|p1a: A");
            assert_eq!(actions(&lines), 1);
        }
        // another action in between is another action
        assert_eq!(
            actions(&[
                "|cant|p2b: D|slp",
                "|move|p2a: B|Tackle|p1a: A",
                "|move|p2b: D|Snore|p1a: A"
            ]),
            2
        );
    }

    #[test]
    fn a_slot_move_that_another_move_called_opens_its_slot_unless_a_fail_follows() {
        let pending = |extra: &[&'static str]| {
            let mut all = std::vec::Vec::from([
                "|cant|p1a: A|slp",
                "|move|p1a: A|Sleep Talk|p1a: A",
                "|move|p1a: A|Wish|p1a: A|[from] move: Sleep Talk",
            ]);
            all.extend_from_slice(extra);
            all.extend_from_slice(&["|upkeep", "|turn|2"]);
            facts_json(&with_head(&all))["own"]["pending_slot"].clone()
        };
        assert_eq!(
            pending(&[])["a"]["wish"],
            serde_json::json!({"started_turn": 1, "after_residual": false, "remaining": 1})
        );
        assert_eq!(pending(&["|-fail|p1a: A"]), serde_json::json!({}));
        // a called move that creates no slot opens none
        let plain = facts_json(&with_head(&[
            "|move|p1a: A|Metronome|p1a: A",
            "|move|p1a: A|Tackle|p2a: B|[from] move: Metronome",
            "|upkeep",
            "|turn|2",
        ]));
        assert_eq!(plain["own"]["pending_slot"], serde_json::json!({}));
    }

    #[test]
    fn a_blocking_abilitys_cant_is_the_failure_of_the_move_it_stopped() {
        let blocked = with_head(&[
            "|move|p2a: B|Self-Destruct||[still]",
            "|cant|p1b: C|ability: Damp|Self-Destruct|[of] p2a: B",
            "|upkeep",
            "|turn|2",
        ]);
        let facts = facts_json(&blocked);
        assert_eq!(facts["own"]["active"]["b"]["move_actions"], 0);
        assert_eq!(facts["own"]["active"]["b"]["last_move_failed"], false);
        assert_eq!(facts["opponent"]["active"]["a"]["move_actions"], 1);
        assert_eq!(facts["opponent"]["active"]["a"]["last_move_failed"], true);
        // the blocked Pokemon is not the open action's: nothing is closed
        let other = facts_json(&with_head(&[
            "|move|p2a: B|Tackle|p1a: A",
            "|cant|p1b: C|ability: Damp|Self-Destruct|[of] p2b: D",
        ]));
        assert_eq!(other["opponent"]["active"]["a"]["move_actions"], 1);
        let unknown = facts_json(&with_head(&["|cant|p1b: C|ability: Damp|X|[of] p3a: Z"]));
        assert_eq!(unknown["own"]["active"]["b"]["move_actions"], 0);
        let own = facts_json(&with_head(&["|cant|p1b: C|par", "|upkeep", "|turn|2"]));
        assert_eq!(own["own"]["active"]["b"]["move_actions"], 1);
        assert_eq!(own["own"]["active"]["b"]["last_move_failed"], true);
    }

    #[test]
    fn a_change_of_zero_sets_neither_stat_flag() {
        let facts = facts_json(&with_head(&[
            "|-boost|p1a: A|evasion|0",
            "|-unboost|p1b: C|def|0",
        ]));
        assert_eq!(facts["own"]["active"]["a"]["stats_raised_this_turn"], false);
        assert_eq!(
            facts["own"]["active"]["b"]["stats_lowered_this_turn"],
            false
        );
        let both = facts_json(&with_head(&[
            "|-boost|p1a: A|atk|1",
            "|-boost|p1a: A|def|0",
        ]));
        assert_eq!(both["own"]["active"]["a"]["stats_raised_this_turn"], true);
        // a set boost (Belly Drum, Anger Point) is a raise
        let set = facts_json(&with_head(&[
            "|-setboost|p1a: A|atk|6|[from] move: Belly Drum",
        ]));
        assert_eq!(set["own"]["active"]["a"]["stats_raised_this_turn"], true);
        assert_eq!(set["own"]["active"]["a"]["stats_lowered_this_turn"], false);
    }

    #[test]
    fn a_berry_thrown_at_a_substitute_or_a_miss_is_not_eaten_in_either_line_order() {
        let mut thrown = data();
        thrown.item_use_source_ids = &["movefling"];
        thrown.eaten_berries = &["oranberry"];
        let fling = "|move|p1a: A|Fling|p2a: B";
        let berry = "|-enditem|p1a: A|Oran Berry|[from] move: Fling";
        let hit = "|-damage|p2a: B|90/100";
        let absorbed = "|-activate|p2a: B|move: Substitute|[damage]";
        let ate = |extra: &[&'static str]| -> bool {
            let facts: serde_json::Value =
                serde_json::from_str(&run_with(&thrown, &with_head(extra)).unwrap()).unwrap();
            facts["opponent"]["roster"]["B"]["ate_berry"]
                .as_bool()
                .unwrap()
        };
        assert!(ate(&[fling, hit, berry]));
        // an ability that stops the throw still ends the item: no damage, not eaten
        assert!(!ate(&[
            fling,
            "|-activate|p2a: B|ability: Telepathy",
            berry
        ]));
        assert!(!ate(&[fling, absorbed, berry]));
        assert!(!ate(&[fling, hit, berry, absorbed]));
        assert!(!ate(&[fling, "|-end|p2a: B|Substitute", berry]));
        assert!(!ate(&[fling, "|-activate|p2a: B|move: Protect", berry]));
        assert!(!ate(&[
            fling,
            hit,
            berry,
            "|-activate|p2a: B|move: Protect"
        ]));
        assert!(!ate(&[fling, "|-miss|p1a: A|p2a: B", berry]));
        assert!(!ate(&[fling, hit, berry, "|-immune|p2a: B"]));
        assert!(ate(&[
            "|-enditem|p2a: B|Oran Berry|[eat]",
            fling,
            absorbed,
            berry
        ]));
        assert!(ate(&[
            fling,
            hit,
            berry,
            "|",
            "|move|p1b: C|Tackle|p2a: B",
            "|-miss|p1b: C|p2a: B"
        ]));
    }

    #[test]
    fn a_berry_that_may_be_eaten_again_is_not_taken_for_the_last_item() {
        let mut named = data();
        named.item_use_source_ids = &["movefling"];
        named.last_item_taker_ids = &["abilitypickup"];
        let last = |lines: &[&[&'static str]]| -> serde_json::Value {
            let all = lines.concat();
            let facts: serde_json::Value =
                serde_json::from_str(&run_with(&named, &with_head(&all)).unwrap()).unwrap();
            facts["own"]["roster"]["A"]["last_item"].clone()
        };
        let none = serde_json::Value::Null;
        let eat = "|-enditem|p1a: A|Oran Berry|[eat]";
        let again = ["|-activate|p1a: A|ability: Cud Chew", eat];
        let knocked = "|-enditem|p1a: A|Oran Berry|[from] move: Knock Off|[of] p2a: B";
        let back = "|-item|p1a: A|Oran Berry|[from] move: Pickpocket|[of] p2a: B";
        let stolen = "|-item|p1a: A|Sitrus Berry|[from] move: Thief|[of] p2a: B";
        let sitrus = "|-enditem|p1a: A|Sitrus Berry|[eat]";
        assert_eq!(last(&[&[knocked], &again]), none);
        let swap = "|-activate|p1b: C|move: Skill Swap|Ripen|Cud Chew|[of] p1a: A";
        assert_eq!(last(&[&[knocked, swap], &again]), none);
        assert_eq!(last(&[&[knocked, stolen], &again]), none);
        assert_eq!(
            last(&[&[knocked, stolen], &again, &[sitrus]]),
            "sitrusberry"
        );
        assert_eq!(last(&[&[knocked, back], &again]), "unsettled");
        assert_eq!(last(&[&[knocked, back], &again, &[eat]]), "oranberry");
        assert_eq!(
            last(&[&["|-activate|p1a: A|ability: Ripen", eat]]),
            "oranberry"
        );
        assert_eq!(
            last(&[&[eat, "|-activate|p1b: C|ability: Ripen", sitrus]]),
            "sitrusberry"
        );
        let given = "|-activate|p1b: C|ability: Symbiosis|Lum Berry|[of] p1a: A";
        let weaken = "|-enditem|p1a: A|Oran Berry|[weaken]";
        let lum = "|-enditem|p1a: A|Lum Berry|[eat]";
        assert_eq!(last(&[&[eat, given, weaken, lum]]), "lumberry");
        let ripen = "|-activate|p1a: A|ability: Ripen";
        assert_eq!(last(&[&[eat, given, weaken, ripen, lum]]), "unsettled");
        let thrown = "|-enditem|p1a: A|Oran Berry|[from] move: Fling";
        let handed = "|-activate|p1b: C|ability: Symbiosis|Oran Berry|[of] p1a: A";
        let picked_up = "|-item|p2a: B|Oran Berry|[from] ability: Pickup";
        assert_eq!(last(&[&[thrown, handed, picked_up], &again]), "unsettled");
        let herb = "|-enditem|p1a: A|White Herb";
        let herb_given = "|-item|p1a: A|White Herb|[from] move: Trick";
        assert_eq!(last(&[&[herb, given, herb_given, ripen, lum]]), "lumberry");
    }

    #[test]
    fn a_hit_that_leaves_the_last_point_of_health_where_it_was_does_not_hurt() {
        let hurt = |before: &[&'static str], after: &'static str| -> serde_json::Value {
            let mut lines = with_head(before);
            lines.extend_from_slice(&["|move|p1a: A|Tackle|p2a: B", after]);
            facts_json(&lines)["opponent"]["active"]["a"].clone()
        };
        let one = "|-damage|p2a: B|1/100";
        let set = "|-sethp|p2a: B|1/100|[from] move: Pain Split";
        let kept = hurt(&[set], one);
        assert_eq!(kept["hurt_this_turn"], false);
        assert_eq!(kept["times_attacked"], 1);
        assert_eq!(
            hurt(&["|switch|p2a: B|y|1/100 brn"], one)["hurt_this_turn"],
            false
        );
        assert_eq!(hurt(&[], one)["hurt_this_turn"], true);
        assert_eq!(
            hurt(&[set, "|-heal|p2a: B|50/100"], one)["hurt_this_turn"],
            true
        );
        let eleven = "|-heal|p2a: B|11/100";
        assert_eq!(
            hurt(&[eleven], "|-damage|p2a: B|11/100")["hurt_this_turn"],
            true
        );
        // a line on an empty position shows nothing
        assert_eq!(hurt(&["|-heal|p2c: X|1/100"], one)["hurt_this_turn"], true);
    }

    #[test]
    fn a_smart_target_move_that_hit_two_pokemon_counts_one_hit_on_each() {
        let sub_a = "|-activate|p2a: B|move: Substitute|[damage]";
        let sub_b = "|-activate|p2b: D|move: Substitute|[damage]";
        let dealt = "|-damage|p2a: B|60/100";
        let anim = "|-anim|p1a: A|Dragon Darts|p2b: D";
        for action in [
            [dealt, anim, sub_b],
            [sub_a, anim, sub_b],
            [sub_a, anim, "|-end|p2b: D|Substitute"],
        ] {
            assert_eq!(counts("Dragon Darts", &action, "a"), 1);
            assert_eq!(counts("Dragon Darts", &action, "b"), 1);
        }
        // one Pokemon hit twice, or a move that is not marked, counts as any move does
        assert_eq!(counts("Dragon Darts", &[sub_a, sub_a], "a"), 0);
        assert_eq!(counts("Dragon Darts", &[dealt, sub_a], "a"), 0);
        assert_eq!(counts("Double Hit", &[dealt, sub_b], "a"), 1);
        assert_eq!(counts("Double Hit", &[dealt, sub_b], "b"), 0);
    }

    #[test]
    fn the_attackers_follow_the_hits_that_count() {
        let attackers = |mv: &str, action: &[&str], letter: &str| -> std::string::String {
            let line = std::format!("|move|p1a: A|{mv}|p2a: B");
            let mut lines = std::vec![
                "|switch|p1a: A|x",
                "|switch|p1b: C|x",
                "|switch|p2a: B|y",
                "|switch|p2b: D|y",
                "|turn|1",
                line.as_str(),
            ];
            lines.extend_from_slice(action);
            let facts: serde_json::Value = serde_json::from_str(&run(&lines).unwrap()).unwrap();
            serde_json::to_string(&facts["opponent"]["active"][letter]["attackers_this_turn"])
                .unwrap()
        };
        let sub_a = "|-activate|p2a: B|move: Substitute|[damage]";
        let sub_b = "|-activate|p2b: D|move: Substitute|[damage]";
        let anim = "|-anim|p1a: A|Dragon Darts|p2b: D";
        assert_eq!(
            attackers("Dragon Darts", &[sub_a, anim, sub_b], "a"),
            "[\"own:a\"]"
        );
        assert_eq!(
            attackers("Dragon Darts", &[sub_a, anim, sub_b], "b"),
            "[\"own:a\"]"
        );
        assert_eq!(attackers("Dragon Darts", &[sub_a, sub_a], "a"), "[]");
        assert_eq!(attackers("Double Hit", &[sub_a, sub_b], "b"), "[]");
        let ended = [sub_a, sub_a, "|-hitcount|p2a: B|2"];
        assert_eq!(attackers("Population Bomb", &ended, "a"), "[\"own:a\"]");
    }

    #[test]
    fn a_multiaccuracy_move_counts_the_hits_it_made_when_a_failed_check_ended_it() {
        let sub = "|-activate|p2a: B|move: Substitute|[damage]";
        let dealt = "|-damage|p2a: B|60/100";
        let broken = "|-end|p2a: B|Substitute";
        // ended after three hits: all three count, the last one a Substitute's too
        assert_eq!(
            counts(
                "Population Bomb",
                &[sub, sub, sub, "|-hitcount|p2a: B|3"],
                "a"
            ),
            3
        );
        assert_eq!(
            counts(
                "Population Bomb",
                &[sub, sub, broken, "|-hitcount|p2a: B|3"],
                "a"
            ),
            3
        );
        // ran to its last hit: none when that hit was a Substitute's, every hit when it dealt damage
        let every = std::vec![sub; 10];
        let mut all = every.clone();
        all.push("|-hitcount|p2a: B|10");
        assert_eq!(counts("Population Bomb", &all, "a"), 0);
        assert_eq!(
            counts("Population Bomb", &[sub, dealt, "|-hitcount|p2a: B|2"], "a"),
            2
        );
        assert_eq!(
            counts("Double Hit", &[sub, sub, sub, "|-hitcount|p2a: B|3"], "a"),
            0
        );
        // another target's count is left alone, and a count that is no number is refused
        assert_eq!(
            counts("Population Bomb", &[sub, "|-hitcount|p2b: D|1"], "a"),
            0
        );
        let lines = [
            "|switch|p1a: A|x",
            "|switch|p2a: B|y",
            "|turn|1",
            "|move|p1a: A|Population Bomb|p2a: B",
            sub,
            "|-hitcount|p2a: B|many",
        ];
        assert_eq!(refused(&lines).2, "history-facts: malformed_line at line 5");
    }

    #[test]
    fn a_hit_a_substitute_took_is_an_effect_on_a_target() {
        let result = |action: &[&str]| {
            let mut lines = std::vec![
                "|switch|p1a: A|x",
                "|switch|p1b: C|x",
                "|switch|p2a: B|y",
                "|switch|p2b: D|y",
                "|turn|1",
                "|move|p1a: A|Earthquake|p2a: B|[spread] p1b",
            ];
            lines.extend_from_slice(action);
            lines.extend_from_slice(&["|", "|upkeep", "|turn|2"]);
            run(&lines).unwrap()
        };
        assert!(
            result(&[
                "|-immune|p2b: D",
                "|-activate|p2a: B|move: Substitute|[damage]"
            ])
            .contains("\"last_move_failed\":false")
        );
        assert!(
            result(&["|-immune|p2b: D", "|-immune|p2a: B"]).contains("\"last_move_failed\":true")
        );
    }

    #[test]
    fn a_side_condition_stall_move_succeeds_silently_when_its_guard_is_up() {
        let both = ["|switch|p1a: A|x", "|switch|p1b: B|x"];
        let quick = "|move|p1a: A|Quick Guard|p1a: A";
        let lines = [
            both[0],
            both[1],
            quick,
            "|-singleturn|p1b: B|move: Quick Guard",
            "|turn|2",
        ];
        assert!(run(&lines).is_ok());
    }

    #[test]
    fn counts_hits_failures_stats_and_volatiles() {
        let lines = [
            "|switch|p1a: A|x",
            "|switch|p2a: B|y",
            "|turn|1",
            "|move|p2a: B|Tackle|p1a: A",
            "|-damage|p1a: A|50/100",
            "|move|p1a: A|Growl|p2a: B",
            "|-unboost|p2a: B|atk|1",
            "|-boost|p1a: A|spe|1",
            "|-start|p1a: A|confusion",
            "|-start|p1a: A|confusion",
            "|-activate|p1a: A|move: Feint",
            "|-end|p1a: A|move: Foo",
            "|upkeep",
            "|turn|2",
        ];
        let facts = run(&lines).unwrap();
        assert!(facts.contains("\"times_attacked\":1"), "{facts}");
        assert!(facts.contains("\"attackers_this_turn\":[]"), "{facts}");
        assert!(
            facts.contains(
                "\"volatile_started\":{\"confusion\":{\"after_residual\":false,\"started_turn\":1}}"
            ),
            "{facts}"
        );
        assert!(
            facts.contains("\"stats_raised_this_turn\":false"),
            "{facts}"
        );
        assert!(facts.contains("\"field_last_move\":\"growl\""), "{facts}");
        // a turn rollover keeps turn 1's marks only at turn 1
        let at_one = run(&lines[..13]).unwrap();
        assert!(
            at_one.contains("\"stats_raised_this_turn\":true"),
            "{at_one}"
        );
        assert!(
            at_one.contains("\"attackers_this_turn\":[\"opponent:a\"]"),
            "{at_one}"
        );
    }

    #[test]
    fn a_faint_keeps_the_fatal_actions_hits_and_a_revived_pokemon_returns_with_them() {
        let hit = ["|move|p1a: A|Tackle|p2a: B", "|-damage|p2a: B|70/100"];
        let revive = [
            "|upkeep",
            "|turn|3",
            "|-heal|p2a: B|50/100|[from] move: Revival Blessing",
            "|switch|p2a: B|y",
        ];
        let kill = [
            "|switch|p1a: A|x",
            "|switch|p2a: B|y",
            "|turn|1",
            hit[0],
            hit[1],
            "|upkeep",
            "|turn|2",
            hit[0],
            "|-damage|p2a: B|0 fnt",
            "|faint|p2a: B",
        ];
        // the earlier hit does not survive the faint, the fatal action's own hit does
        let mut all: std::vec::Vec<&str> = kill.to_vec();
        all.extend_from_slice(&revive);
        let revived = run(&all).unwrap();
        assert!(revived.contains("\"times_attacked\":1"), "{revived}");
        // the revived Pokemon is hit again from the kept count
        all.extend_from_slice(&hit);
        let again = run(&all).unwrap();
        assert!(again.contains("\"times_attacked\":2"), "{again}");
        // a faint from another cause keeps none
        let residual = run(&[
            "|switch|p1a: A|x",
            "|switch|p2a: B|y",
            "|turn|1",
            hit[0],
            hit[1],
            "|upkeep",
            "|-damage|p2a: B|0 fnt|[from] psn",
            "|faint|p2a: B",
            revive[0],
            revive[1],
            revive[2],
            revive[3],
        ])
        .unwrap();
        assert!(!residual.contains("\"times_attacked\":1"), "{residual}");
    }

    #[test]
    fn a_wish_is_pending_for_its_residuals_and_a_cant_is_a_failed_action() {
        let lines = [
            "|switch|p1a: A|x",
            "|switch|p2a: B|y",
            "|turn|1",
            "|move|p1a: A|Wish|p1a: A",
            "|-fail|p1a: A",
            "|move|p1a: A|Wish|p1a: A",
            "|move|p2a: B|Wish|p2a: B",
            "|cant|p2a: B|recharge",
            "|cant|p2a: B|slp",
            "|cant|nobody|slp",
            "|upkeep",
            "|turn|2",
        ];
        let facts = run(&lines).unwrap();
        assert!(facts.contains("\"pending_slot\":{\"a\":{\"wish\":{\"after_residual\":false,\"remaining\":1,\"started_turn\":1}}}"), "{facts}");
        assert!(facts.contains("\"last_move_failed\":true"), "{facts}");
        assert!(facts.contains("\"move_actions\":2"), "{facts}");
    }

    #[test]
    fn items_berries_illusion_swap_faint_and_transform() {
        let lines = [
            "|switch|p1a: A|x",
            "|switch|p1b: B|x",
            "|switch|p2a: C|y",
            "|-enditem|p1a: A|Sitrus Berry|[eat]",
            "|-enditem|p1b: B|Leppa Berry",
            "|-item|p1a: A|Sitrus Berry|[from] move: Foo",
            "|swap|p1a: A|1",
            "|replace|p2a: Zoroark",
            "|-transform|p1a: B|p2a: Zoroark",
            "|faint|p1b: A",
            "|turn|2",
        ];
        let facts = run(&lines).unwrap();
        assert!(facts.contains("\"total_fainted\":1"), "{facts}");
        assert!(facts.contains("\"unknown\":true"), "{facts}");
        assert!(facts.contains("\"ate_berry\":true"), "{facts}");
        assert!(facts.contains("\"last_item\":\"leppaberry\""), "{facts}");
        assert!(facts.contains("\"b\":null"), "{facts}");
    }

    #[test]
    fn capacities_overflow_with_a_typed_refusal() {
        // letters only: a trailing number is a derived suffix and would fold the names into one volatile
        let letters = |mut i: usize| -> std::string::String {
            let mut out = std::string::String::new();
            loop {
                out.push(char::from(b'a' + u8::try_from(i % 26).unwrap()));
                i /= 26;
                if i == 0 {
                    return out;
                }
            }
        };
        let long = "n".repeat(NAME_BYTES + 1);
        let line = std::format!("|switch|p1a: {long}|x");
        let (class, at, message) = refused(&[&line]);
        assert_eq!((class, at), ("CapacityOverflow", 0));
        assert_eq!(message, "history-facts: capacity nickname at line 0");
        let mut lines = std::vec::Vec::new();
        for i in 0..=ROSTER {
            lines.push(std::format!("|switch|p1a: P{i}|x"));
        }
        let refs: std::vec::Vec<&str> = lines.iter().map(std::string::String::as_str).collect();
        assert_eq!(refused(&refs).0, "CapacityOverflow");
        let many: std::vec::Vec<std::string::String> = (0..=VOLATILES)
            .map(|i| std::format!("|-start|p1a: P0|v{}", letters(i)))
            .collect();
        let mut with_switch: std::vec::Vec<&str> = std::vec!["|switch|p1a: P0|x"];
        with_switch.extend(many.iter().map(std::string::String::as_str));
        assert_eq!(refused(&with_switch).0, "CapacityOverflow");
    }

    #[test]
    fn request_moves_mark_used_moves_of_the_own_side_only() {
        let data = data();
        let mut reader = HistoryReader::new(0, &data).unwrap();
        for line in ["|switch|p1a: A|x", "|switch|p2a: B|y", "|turn|1"] {
            reader.feed(line);
        }
        reader.feed_request([Some(&["tackle", "tackle", "protect"][..]), None, None]);
        for line in [
            "|move|p1a: A|Tackle|p2a: B",
            "|move|p1a: A|Surf|p2a: B",
            "|move|p2a: B|Tackle|p1a: A",
        ] {
            reader.feed(line);
        }
        assert_eq!(reader.fed(), 7);
        let mut out = std::string::String::new();
        let mut writer = JsonWriter::new(&mut out);
        reader.write_facts(&mut writer).unwrap();
        assert!(out.contains("\"moves_used\":[\"tackle\"]"), "{out}");
        assert!(out.contains("\"moves_used\":null"), "{out}");
        // too many move ids for a position is a capacity refusal, a later feed is ignored
        let many: std::vec::Vec<std::string::String> =
            (0..=MOVES).map(|i| std::format!("m{i}")).collect();
        let refs: std::vec::Vec<&str> = many.iter().map(std::string::String::as_str).collect();
        reader.feed_request([Some(&refs[..]), None, None]);
        reader.feed_request([None, None, None]);
        let mut again = std::string::String::new();
        let mut writer = JsonWriter::new(&mut again);
        assert!(
            matches!(reader.write_facts(&mut writer), Err(FactsError::Refused(r)) if r.class == "CapacityOverflow")
        );
    }

    #[test]
    fn the_writer_refuses_a_full_output() {
        let data = data();
        let reader = HistoryReader::new(0, &data).unwrap();
        let mut tiny = crate::fixed::FixedStr::<8>::new();
        let mut writer = JsonWriter::new(&mut tiny);
        assert_eq!(
            reader.write_facts(&mut writer),
            Err(FactsError::Write(WriteError::Output))
        );
    }
    #[test]
    fn a_seat_beyond_p2_is_refused() {
        let data = data();
        assert!(matches!(HistoryReader::new(2, &data), Err(SeatError)));
        assert!(HistoryReader::new(1, &data).is_ok());
    }

    #[test]
    fn repeated_side_guard_lines_count_once_like_the_references_set() {
        let mut lines = std::vec![
            "|switch|p1a: A|x",
            "|switch|p2a: B|y",
            "|turn|1",
            "|move|p1a: A|Quick Guard|p1a: A"
        ];
        lines.extend(core::iter::repeat_n(
            "|-singleturn|p1a: A|Quick Guard",
            GUARDS + 4,
        ));
        lines.extend(core::iter::repeat_n(
            "|-singleturn|p2a: B|Quick Guard",
            GUARDS + 4,
        ));
        assert!(run(&lines).is_ok());
    }

    #[test]
    fn the_facts_are_read_as_values() {
        let data = data();
        let mut reader = HistoryReader::new(0, &data).unwrap();
        for line in [
            "|switch|p1a: A|x",
            "|switch|p2a: B|y",
            "|turn|1",
            "|move|p1a: A|Wish|p1a: A",
            "|-fail|p1a: A",
        ] {
            reader.feed(line);
        }
        reader.feed_request([Some(&["wish"][..]), None, None]);
        for line in [
            "|move|p1a: A|Wish|p1a: A",
            "|move|p2a: B|Wish|p2a: B",
            "|cant|p2a: B|recharge",
            "|upkeep",
            "|turn|2",
        ] {
            reader.feed(line);
        }
        let facts = reader.facts().unwrap().unwrap();
        assert_eq!(facts.turn(), 2);
        assert_eq!(facts.field_last_move(), Some("wish"));
        assert_eq!(facts.total_fainted(true), 0);
        assert_eq!(facts.pending_remaining(true, 0, 0), Some(1));
        assert_eq!(facts.pending_remaining(true, 1, 0), None);
        assert_eq!(facts.pending_remaining(true, 0, 5), None);
        assert_eq!(facts.pending_remaining(true, 9, 0), None);
        let ActiveFact::Held(own) = facts.active(true, 0) else {
            panic!("the own position is held");
        };
        assert_eq!(own.name, "A");
        assert_eq!(own.move_actions, 2);
        assert!(own.used_known() && own.used("wish") && !own.used("tackle"));
        assert_eq!(own.stall_counter, None);
        let ActiveFact::Held(foe) = facts.active(false, 0) else {
            panic!("the opponent's position is held");
        };
        assert!(!foe.used_known() && !foe.used("wish"));
        assert!(matches!(facts.active(true, 1), ActiveFact::Absent));
        assert!(matches!(facts.active(true, 7), ActiveFact::Absent));
        assert_eq!(
            facts.roster(true, "A"),
            Some(RosterFact {
                ate_berry: Some(false),
                last_item: LastItem::Nothing
            })
        );
        assert_eq!(facts.roster(true, "nobody"), None);
    }

    #[test]
    fn the_facts_say_who_hit_what_it_ate_and_what_is_unknown() {
        let data = data();
        let mut reader = HistoryReader::new(0, &data).unwrap();
        for line in [
            "|switch|p1a: A|x",
            "|switch|p1b: B|x",
            "|switch|p2a: C|y",
            "|turn|1",
            "|move|p2a: C|Tackle|p1a: A",
            "|-damage|p1a: A|50/100",
            "|-start|p1a: A|confusion",
            "|-enditem|p1a: A|Sitrus Berry|[eat]",
            "|-enditem|p1b: B|Leppa Berry",
            "|-item|p1a: A|Sitrus Berry|[from] move: Foo",
            "|swap|p1a: A|1",
            "|replace|p2a: Zoroark",
            "|-transform|p1a: B|p2a: Zoroark",
            "|faint|p1b: A",
            "|turn|2",
        ] {
            reader.feed(line);
        }
        let facts = reader.facts().unwrap().unwrap();
        assert_eq!(facts.total_fainted(true), 1);
        let named = ["A", "B"]
            .iter()
            .filter_map(|name| facts.roster(true, name))
            .any(|entry| entry.last_item == LastItem::Named("leppaberry"));
        assert!(named);
        assert!((0..LETTERS).any(|letter| {
            matches!(facts.active(false, letter), ActiveFact::Unknown)
                || matches!(facts.active(true, letter), ActiveFact::Unknown)
        }));
        let hit = (0..LETTERS).find_map(|letter| match facts.active(true, letter) {
            ActiveFact::Held(o) if o.times_attacked > 0 => Some(o),
            _ => None,
        });
        if let Some(hit) = hit {
            assert_eq!(
                hit.attackers.and_then(|a| a.get(LETTERS).copied()),
                Some(true)
            );
            assert!(hit.hurt_this_turn);
        }
    }

    #[test]
    fn a_refused_reader_has_no_facts_and_an_overflowing_one_names_the_capacity() {
        let data = data();
        let mut reader = HistoryReader::new(0, &data).unwrap();
        reader.feed("|turn|x");
        assert!(reader.facts().unwrap().is_none());
        let mut full = HistoryReader::new(0, &data).unwrap();
        let long = "n".repeat(NAME_BYTES + 1);
        full.feed(&std::format!("|switch|p1a: {long}|x"));
        assert!(full.facts().is_err());
        // an unresolved stall is a refusal too
        let mut stalled = HistoryReader::new(0, &data).unwrap();
        for line in ["|switch|p1a: A|x", "|turn|1", "|move|p1a: A|Protect|p1a: A"] {
            stalled.feed(line);
        }
        assert!(stalled.facts().unwrap().is_none());
    }
}
