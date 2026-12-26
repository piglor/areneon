//! The Rust twin of the reducer reference (ADR-033 step A2e-1): the records the Python wrapper
//! (`scripts/native_reducer_subset.py`) writes, made by the core's [`Reducer`]. This module holds the mirror of every
//! rule of that wrapper: the line subset, the `|request|` body subset (parsed here, the core has no JSON parser) and
//! the request shapes the reference would crash on, all of which end the stream with an `Unsupported` refusal at that
//! line, as the wrapper does.

#![allow(clippy::result_large_err, clippy::too_many_lines)]

use std::fmt::Write as _;

use areneon_observe_core::history::HistoryData;
use areneon_observe_core::json::JsonWriter;
use areneon_observe_core::reducer::feed::INTERNAL;
use areneon_observe_core::reducer::request::{ReqActive, ReqKind, ReqMon, ReqMove, RequestInput};
use areneon_observe_core::reducer::text::{self, Fail};
use areneon_observe_core::reducer::{Reducer, StateError, TeamSet, Vocab};
use serde_json::Value;

use crate::history_driver::{OwnedData, Record, refusal_record};

pub const NONASCII_MESSAGE: &str = "reducer: a character outside the supported subset";
pub const DIGITS_MESSAGE: &str =
    "reducer: a number of more than 15 digits is outside the supported subset";
pub const BODY_MESSAGE: &str = "reducer: request JSON outside the supported subset";
pub const SHAPE_MESSAGE: &str = "reducer: request shape the reference cannot take";
pub const CRASH_MESSAGE: &str = "reducer: a line the reference cannot take";

/// The gate's data file (the pinned engine-data digest and the reviewed history data), relative to the root.
pub const DATA_FILE: &str = "fixtures/native-observation/reducer-view/data.json";
/// The engine-data table the reference builds its vocabulary from, of the active format.
///
/// # Errors
/// The active regulation record is malformed.
pub fn engine_file() -> Result<String, String> {
    crate::active::fixture_file("engine-data-2.json")
}

const REQUEST_KEYS: [&str; 9] = [
    "wait",
    "teamPreview",
    "forceSwitch",
    "maxChosenTeamSize",
    "active",
    "side",
    "noCancel",
    "update",
    "rqid",
];
const SIDE_KEYS: [&str; 4] = ["name", "id", "pokemon", "noCancel"];
const POKEMON_KEYS: [&str; 12] = [
    "ident",
    "details",
    "condition",
    "active",
    "stats",
    "moves",
    "baseAbility",
    "item",
    "pokeball",
    "ability",
    "commanding",
    "reviving",
];
const ACTIVE_KEYS: [&str; 8] = [
    "moves",
    "maybeDisabled",
    "maybeLocked",
    "trapped",
    "maybeTrapped",
    "canMegaEvo",
    "canMegaEvoX",
    "canMegaEvoY",
];
const MOVE_KEYS: [&str; 7] = [
    "move",
    "id",
    "pp",
    "maxpp",
    "target",
    "disabled",
    "disabledSource",
];
const MEGA_FLAGS: [&str; 3] = ["canMegaEvo", "canMegaEvoX", "canMegaEvoY"];
const MAX_DEPTH: usize = 128;
const DIGIT_RUN: usize = 16;

// ---- the line and body subset ----

fn char_ok(c: char) -> bool {
    text::char_ok(c)
}

/// The refusal of a line before the reference reads it, or `None`.
#[must_use]
pub fn line_outside_subset(raw: &str) -> Option<&'static str> {
    if !raw.chars().all(char_ok) {
        return Some(NONASCII_MESSAGE);
    }
    let mut run = 0;
    for b in raw.bytes() {
        if b.is_ascii_digit() {
            run += 1;
            if run >= DIGIT_RUN {
                return Some(DIGITS_MESSAGE);
            }
        } else {
            run = 0;
        }
    }
    None
}

fn has_unicode_escape(body: &str) -> bool {
    let (mut in_string, mut escaped) = (false, false);
    for c in body.chars() {
        if !in_string {
            in_string = c == '"';
        } else if escaped {
            if c == 'u' {
                return true;
            }
            escaped = false;
        } else if c == '\\' {
            escaped = true;
        } else if c == '"' {
            in_string = false;
        }
    }
    false
}

/// A `-0` token (serde reads it as a float, Python as the integer 0).
fn has_negative_zero(body: &str) -> bool {
    let chars: Vec<char> = body.chars().collect();
    let (mut in_string, mut escaped) = (false, false);
    for (at, c) in chars.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if *c == '\\' {
                escaped = true;
            } else if *c == '"' {
                in_string = false;
            }
            continue;
        }
        if *c == '"' {
            in_string = true;
        } else if *c == '-'
            && chars.get(at + 1) == Some(&'0')
            && !chars.get(at + 2).is_some_and(char::is_ascii_digit)
        {
            return true;
        }
    }
    false
}

/// Whether a request body is outside the JSON both readers take alike (or does not parse).
#[must_use]
pub fn body_outside_subset(body: &str) -> bool {
    let (mut in_string, mut escaped) = (false, false);
    let (mut depth, mut run) = (0usize, 0usize);
    for c in body.chars() {
        if in_string {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            continue;
        }
        if c == '"' {
            in_string = true;
        } else if c == '[' || c == '{' {
            depth += 1;
            if depth > MAX_DEPTH {
                return true;
            }
        } else if c == ']' || c == '}' {
            depth = depth.saturating_sub(1);
        }
        if c == '.' || ((c == 'e' || c == 'E') && run > 0) {
            return true;
        }
        run = if c.is_ascii_digit() { run + 1 } else { 0 };
    }
    if has_unicode_escape(body) || has_negative_zero(body) {
        return true;
    }
    serde_json::from_str::<Value>(body).is_err()
}

// ---- the request shape ----

fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_i64() != Some(0) && n.as_u64() != Some(0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

fn extra_keys<'a>(map: &'a serde_json::Map<String, Value>, allowed: &[&str]) -> Vec<&'a str> {
    let mut extra: Vec<&str> = map
        .keys()
        .map(String::as_str)
        .filter(|k| !allowed.contains(k))
        .collect();
    extra.sort_unstable();
    extra
}

fn is_int(value: &Value) -> bool {
    value.is_i64() || value.is_u64()
}

fn strict_entry(entry: &serde_json::Map<String, Value>) -> bool {
    for key in ["ident", "details", "condition"] {
        if !entry.get(key).is_some_and(Value::is_string) {
            return false;
        }
    }
    match entry.get("item") {
        Some(Value::Null | Value::String(_)) => {}
        _ => return false,
    }
    let ability = entry.get("ability");
    if !matches!(ability, None | Some(Value::Null | Value::String(_))) {
        return false;
    }
    if !truthy(ability) && !entry.get("baseAbility").is_some_and(Value::is_string) {
        return false;
    }
    let Some(stats) = entry.get("stats").and_then(Value::as_object) else {
        return false;
    };
    if !stats.values().all(is_int) {
        return false;
    }
    entry
        .get("moves")
        .and_then(Value::as_array)
        .is_some_and(|m| m.iter().all(Value::is_string))
}

/// Whether the reader refuses the request shape up front (the reference would raise an exception that is not a
/// `ReducerError`): `request_shape_refused` of the wrapper.
#[must_use]
pub fn request_shape_refused(value: &Value, seat: &str) -> bool {
    let Some(root) = value.as_object() else {
        return false;
    };
    if !extra_keys(root, &REQUEST_KEYS).is_empty() {
        return false;
    }
    let Some(side) = root.get("side").and_then(Value::as_object) else {
        return false;
    };
    if !extra_keys(side, &SIDE_KEYS).is_empty()
        || side.get("id").and_then(Value::as_str) != Some(seat)
    {
        return false;
    }
    if !(truthy(root.get("wait"))
        || truthy(root.get("teamPreview"))
        || root.contains_key("forceSwitch")
        || root.contains_key("active"))
    {
        return false;
    }
    let empty = Vec::new();
    let entries = match side.get("pokemon") {
        None => &empty,
        Some(Value::Array(list)) => list,
        Some(_) => return true,
    };
    for entry in entries {
        let Some(map) = entry.as_object() else {
            return false;
        };
        if !extra_keys(map, &POKEMON_KEYS).is_empty() {
            return false;
        }
    }
    if !entries
        .iter()
        .all(|e| e.as_object().is_some_and(strict_entry))
    {
        return true;
    }
    let actives = match root.get("active") {
        None => &empty,
        Some(Value::Array(list)) => list,
        Some(_) => return true,
    };
    for (index, active) in actives.iter().enumerate() {
        let Some(map) = active.as_object() else {
            return false;
        };
        if !extra_keys(map, &ACTIVE_KEYS).is_empty() || index >= entries.len() {
            return false;
        }
        let Some(moves) = map.get("moves").and_then(Value::as_array) else {
            return true;
        };
        for entry in moves {
            let Some(mv) = entry.as_object() else {
                return false;
            };
            if !extra_keys(mv, &MOVE_KEYS).is_empty() {
                return false;
            }
            let pp = mv.get("pp");
            if matches!(pp, Some(Value::Bool(_))) {
                return true;
            }
            if pp.is_some_and(is_int) && !mv.get("id").is_some_and(Value::is_string) {
                return true;
            }
        }
    }
    false
}

// ---- owned data ----

/// The engine-data lists the reducer indexes, owned.
#[derive(Debug, Clone)]
pub struct OwnedVocab {
    species: Vec<(String, String)>,
    moves: Vec<String>,
    items: Vec<String>,
    abilities: Vec<String>,
    statuses: Vec<String>,
    weathers: Vec<String>,
    terrains: Vec<String>,
    types: Vec<String>,
    conditions: Option<Vec<String>>,
    ally_side: Vec<String>,
    form_abilities: Vec<(String, String)>,
    history: OwnedData,
}

fn ids(engine: &Value, key: &str) -> Result<Vec<String>, String> {
    let list = engine
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("engine data: {key} is not a list"))?;
    let mut out = list
        .iter()
        .map(|r| {
            r.get("id")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| format!("engine data: a {key} entry has no id"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// The formes that have exactly one ability, with it, sorted by form (`Vocabulary.form_abilities`).
fn form_abilities(engine: &Value) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    let species = engine.get("species").and_then(Value::as_array);
    for entry in species.into_iter().flatten() {
        let abilities = entry
            .get("abilities")
            .and_then(Value::as_array)
            .ok_or("engine data: a species entry has no list of abilities")?;
        let (id, base) = (entry.get("id"), entry.get("base_species"));
        if let (Some(id), [only]) = (id.and_then(Value::as_str), abilities.as_slice())
            && base.and_then(Value::as_str) != Some(id)
        {
            let ability = only
                .as_str()
                .ok_or("engine data: an ability of a species is not text")?;
            out.push((id.to_owned(), ability.to_owned()));
        }
    }
    out.sort_unstable();
    Ok(out)
}

fn refs(list: &[String]) -> Vec<&str> {
    list.iter().map(String::as_str).collect()
}

fn sorted_refs<'a>(list: &'a [&'a str]) -> Vec<&'a str> {
    let mut out = list.to_vec();
    out.sort_unstable();
    out.dedup();
    out
}

impl OwnedVocab {
    /// The lists of an engine-data table (version 1 or 2) and the reviewed history data.
    ///
    /// # Errors
    /// The table or the data is malformed.
    pub fn new(engine: &Value, history: Value) -> Result<Self, String> {
        let version = engine.get("schema_version").and_then(Value::as_i64);
        if !matches!(version, Some(1 | 2)) {
            return Err("engine data: unsupported schema_version".to_owned());
        }
        let mut species = engine
            .get("species")
            .and_then(Value::as_array)
            .ok_or("engine data: species is not a list")?
            .iter()
            .map(|r| {
                let id = r.get("id").and_then(Value::as_str);
                let base = r.get("base_species").and_then(Value::as_str);
                match (id, base) {
                    (Some(id), Some(base)) => Ok((id.to_owned(), base.to_owned())),
                    _ => Err("engine data: a species entry has no id or base species".to_owned()),
                }
            })
            .collect::<Result<Vec<_>, String>>()?;
        species.sort_unstable();
        species.dedup();
        let mut ally_side: Vec<String> = engine
            .get("moves")
            .and_then(Value::as_array)
            .ok_or("engine data: moves is not a list")?
            .iter()
            .filter(|r| r.get("target").and_then(Value::as_str) == Some("allySide"))
            .filter_map(|r| r.get("id").and_then(Value::as_str).map(str::to_owned))
            .collect();
        ally_side.sort_unstable();
        ally_side.dedup();
        Ok(OwnedVocab {
            species,
            moves: ids(engine, "moves")?,
            items: ids(engine, "items")?,
            abilities: ids(engine, "abilities")?,
            statuses: ids(engine, "statuses")?,
            weathers: ids(engine, "weathers")?,
            terrains: ids(engine, "terrains")?,
            types: ids(engine, "types")?,
            conditions: if version == Some(2) {
                Some(ids(engine, "conditions")?)
            } else {
                None
            },
            ally_side,
            form_abilities: form_abilities(engine)?,
            history: OwnedData::new(history)?,
        })
    }

    /// Run `f` with the borrowed form.
    ///
    /// # Errors
    /// The history data is malformed.
    pub fn with<R>(&self, f: impl FnOnce(&Vocab<'_>) -> R) -> Result<R, String> {
        self.history.with(|data: &HistoryData<'_>| {
            let species: Vec<(&str, &str)> = self
                .species
                .iter()
                .map(|(a, b)| (a.as_str(), b.as_str()))
                .collect();
            let (moves, items, abilities) =
                (refs(&self.moves), refs(&self.items), refs(&self.abilities));
            let (statuses, weathers, terrains, types) = (
                refs(&self.statuses),
                refs(&self.weathers),
                refs(&self.terrains),
                refs(&self.types),
            );
            let forms: Vec<(&str, &str)> = self
                .form_abilities
                .iter()
                .map(|(a, b)| (a.as_str(), b.as_str()))
                .collect();
            let conditions = self.conditions.as_deref().map(refs);
            let ally = refs(&self.ally_side);
            let not_copied = sorted_refs(data.volatile_not_copied);
            let shed = sorted_refs(data.shed_tail_copies);
            let stall = sorted_refs(data.stall_moves);
            let vocab = Vocab {
                species: &species,
                moves: &moves,
                items: &items,
                abilities: &abilities,
                statuses: &statuses,
                weathers: &weathers,
                terrains: &terrains,
                types: &types,
                conditions: conditions.as_deref(),
                not_copied: Some(&not_copied),
                shed_tail_copies: Some(&shed),
                stall_moves: Some(&stall),
                ally_side_moves: &ally,
                form_abilities: &forms,
                history: Some(data),
            };
            f(&vocab)
        })
    }
}

// ---- the records ----

/// The refusal of a stream: `index`, class, message and the line it names.
fn refused(index: usize, class: &str, message: &str) -> Record {
    refusal_record(index, class, message, index)
}

/// A `ReducerError` as the reference prints it: the message, then the line's `repr`.
fn reference_message(message: &str, raw: &str) -> String {
    let mut out = String::from(message);
    out.push_str(": ");
    let _ = text::repr(&mut out, raw);
    out
}

/// The record of a refusal of the core at `index`, for the line `raw` when there is one.
#[must_use]
pub fn fail_record(index: usize, fail: &Fail, raw: Option<&str>) -> Record {
    match *fail {
        Fail::Refuse(class, message) => {
            let message = match raw {
                Some(raw) => reference_message(message.as_str(), raw),
                None => message.as_str().to_owned(),
            };
            refused(index, class.name(), &message)
        }
        Fail::Cap(field) => refused(
            index,
            "CapacityOverflow",
            &format!("reducer: capacity {} exceeded", field.name()),
        ),
        Fail::Unsupported(why) => refused(index, "Unsupported", why),
    }
}

fn state_text(reducer: &Reducer<'_>) -> Result<String, StateError> {
    let mut out = String::new();
    {
        let mut writer = JsonWriter::new(&mut out);
        reducer.write_state(&mut writer)?;
        writer.finish()?;
    }
    Ok(out)
}

fn state_record(index: usize, reducer: &Reducer<'_>) -> Record {
    match state_text(reducer) {
        Ok(text) => Record {
            index,
            jcs: format!("{{\"index\":{index},\"value\":{text}}}"),
        },
        Err(StateError::Cap(field)) => refused(
            index,
            "CapacityOverflow",
            &format!("reducer: capacity {} exceeded", field.name()),
        ),
        Err(StateError::Write(error)) => {
            refused(index, "WriterError", &format!("reducer writer: {error:?}"))
        }
    }
}

/// The request of a line, parsed: the reducer's own early checks in the reference's order, then its input.
struct Built {
    entries: Vec<OwnedEntry>,
    actives: Vec<OwnedActive>,
    kind: ReqKind,
}

struct OwnedEntry {
    ident: String,
    details: String,
    condition: String,
    item: Option<String>,
    ability: Option<String>,
    base_ability: Option<String>,
    active: bool,
    stats: Vec<(String, i64)>,
    moves: Vec<String>,
}

struct OwnedMove {
    object: bool,
    extra: Vec<String>,
    id: Option<String>,
    pp: Option<i64>,
    maxpp_numeric: bool,
}

enum OwnedActive {
    NotObject,
    Entry {
        extra: Vec<String>,
        moves: Vec<OwnedMove>,
        mega: bool,
    },
}

fn msg(class: text::Class, words: &str) -> Fail {
    match text::refuse::<()>(class, format_args!("{words}")) {
        Err(fail) => fail,
        Ok(()) => Fail::Unsupported(INTERNAL),
    }
}

fn unknown_keys(what: &str, extra: &[&str]) -> Fail {
    match text::refuse::<()>(
        text::Class::UnknownField,
        format_args!("{what} carries unknown keys {}", text::ReprList(extra)),
    ) {
        Err(fail) => fail,
        Ok(()) => Fail::Unsupported(INTERNAL),
    }
}

/// `_keys`: an object without keys outside `allowed`.
fn keys_of<'v>(
    data: &'v Value,
    allowed: &[&str],
    what: &str,
) -> Result<&'v serde_json::Map<String, Value>, Fail> {
    let Some(map) = data.as_object() else {
        return Err(msg(
            text::Class::Malformed,
            &format!("{what} is not an object"),
        ));
    };
    let extra = extra_keys(map, allowed);
    if extra.is_empty() {
        Ok(map)
    } else {
        Err(unknown_keys(what, &extra))
    }
}

fn str_of(value: Option<&Value>) -> String {
    value.and_then(Value::as_str).unwrap_or("").to_owned()
}

/// The part of `_request` before `_settle_own`, then the entries and actives as the core reads them.
fn build(value: &Value, seat: &str) -> Result<Built, Fail> {
    let root = keys_of(value, &REQUEST_KEYS, "request")?;
    let Some(side) = root.get("side").and_then(Value::as_object) else {
        return Err(msg(text::Class::Malformed, "request has no side"));
    };
    keys_of(&Value::Object(side.clone()), &SIDE_KEYS, "request side")?;
    if side.get("id").and_then(Value::as_str) != Some(seat) {
        return Err(msg(
            text::Class::OpponentSecret,
            "a request for the other player",
        ));
    }
    let kind = if truthy(root.get("wait")) {
        ReqKind::Wait
    } else if truthy(root.get("teamPreview")) {
        ReqKind::Preview
    } else if root.contains_key("forceSwitch") {
        ReqKind::ForceSwitch
    } else if root.contains_key("active") {
        ReqKind::Move
    } else {
        return Err(msg(text::Class::Malformed, "request has no phase"));
    };
    let empty = Vec::new();
    let listed = match side.get("pokemon") {
        Some(Value::Array(list)) => list,
        _ => &empty,
    };
    let mut entries = Vec::new();
    for entry in listed {
        let map = keys_of(entry, &POKEMON_KEYS, "request pokemon")?;
        let mut stats: Vec<(String, i64)> = map
            .get("stats")
            .and_then(Value::as_object)
            .map(|s| {
                s.iter()
                    .map(|(k, v)| (k.clone(), v.as_i64().unwrap_or(0)))
                    .collect()
            })
            .unwrap_or_default();
        stats.sort();
        entries.push(OwnedEntry {
            ident: str_of(map.get("ident")),
            details: str_of(map.get("details")),
            condition: str_of(map.get("condition")),
            item: map.get("item").and_then(Value::as_str).map(str::to_owned),
            ability: map
                .get("ability")
                .and_then(Value::as_str)
                .map(str::to_owned),
            base_ability: map
                .get("baseAbility")
                .and_then(Value::as_str)
                .map(str::to_owned),
            active: truthy(map.get("active")),
            stats,
            moves: map
                .get("moves")
                .and_then(Value::as_array)
                .map(|m| {
                    m.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default(),
        });
    }
    let mut actives = Vec::new();
    if let Some(Value::Array(list)) = root.get("active") {
        for active in list {
            let Some(map) = active.as_object() else {
                actives.push(OwnedActive::NotObject);
                break;
            };
            let extra: Vec<String> = extra_keys(map, &ACTIVE_KEYS)
                .into_iter()
                .map(str::to_owned)
                .collect();
            let mut moves = Vec::new();
            for entry in map
                .get("moves")
                .and_then(Value::as_array)
                .map_or(&[][..], Vec::as_slice)
            {
                let Some(mv) = entry.as_object() else {
                    moves.push(OwnedMove {
                        object: false,
                        extra: Vec::new(),
                        id: None,
                        pp: None,
                        maxpp_numeric: false,
                    });
                    break;
                };
                moves.push(OwnedMove {
                    object: true,
                    extra: extra_keys(mv, &MOVE_KEYS)
                        .into_iter()
                        .map(str::to_owned)
                        .collect(),
                    id: mv.get("id").and_then(Value::as_str).map(str::to_owned),
                    pp: mv.get("pp").filter(|p| is_int(p)).and_then(Value::as_i64),
                    maxpp_numeric: mv.get("maxpp").is_some_and(Value::is_number),
                });
            }
            let mega = MEGA_FLAGS.iter().any(|k| truthy(map.get(*k)));
            actives.push(OwnedActive::Entry { extra, moves, mega });
            if !(extra_keys(map, &ACTIVE_KEYS).is_empty()) {
                break;
            }
        }
    }
    Ok(Built {
        entries,
        actives,
        kind,
    })
}

/// A reducer for `seat` and the own `team` (the sets of a battle file), or the refusal of its construction.
///
/// # Errors
/// The record of the reference's refusal of the construction, at index 0 and line 0.
pub fn make_reducer<'v>(
    seat: &str,
    team: &[Value],
    vocab: &'v Vocab<'v>,
) -> Result<Box<Reducer<'v>>, Record> {
    build_reducer(seat, team, vocab).map_err(|fail| fail_record(0, &fail, None))
}

/// The reducer of [`make_reducer`], or the reducer's own refusal of its construction.
///
/// A frame of its own and never inlined: the reducer is a large fixed-capacity value, built here with the `Result` it is returned
/// in, and the caller keeps only the box, so none of that is on the stack while the lines are fed.
#[inline(never)]
fn build_reducer<'v>(
    seat: &str,
    team: &[Value],
    vocab: &'v Vocab<'v>,
) -> Result<Box<Reducer<'v>>, Fail> {
    let storage: Vec<Vec<&str>> = team
        .iter()
        .map(|set| {
            set.get("moves")
                .and_then(Value::as_array)
                .map(|m| m.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default()
        })
        .collect();
    let sets: Vec<TeamSet<'_>> = team
        .iter()
        .zip(&storage)
        .map(|(set, moves)| TeamSet {
            species: set.get("species").and_then(Value::as_str),
            name: set.get("name").and_then(Value::as_str),
            item: set.get("item").and_then(Value::as_str),
            ability: set.get("ability").and_then(Value::as_str),
            moves: set
                .get("moves")
                .and_then(Value::as_array)
                .map(|_| moves.as_slice()),
            level: set.get("level").and_then(Value::as_i64),
            gender: set.get("gender").and_then(Value::as_str),
            nature: set.get("nature").and_then(Value::as_str),
        })
        .collect();
    Reducer::new(seat, &sets, vocab).map(Box::new)
}

/// One line of the channel at `index` fed to `reducer`: the subset checks of the Python reference, then the reducer.
///
/// # Errors
/// The record of the refusal, at `index` and naming it as the line.
pub fn feed_line(
    reducer: &mut Reducer<'_>,
    seat: &str,
    index: usize,
    raw: &str,
) -> Result<(), Record> {
    if let Some(why) = line_outside_subset(raw) {
        return Err(refused(index, "Unsupported", why));
    }
    let result = if let Some(body) = raw.strip_prefix("|request|") {
        feed_request(reducer, seat, raw, body)
    } else if raw == "|request" {
        return Err(refused(index, "Unsupported", BODY_MESSAGE));
    } else {
        reducer.feed(raw)
    };
    result.map_err(|fail| fail_record(index, &fail, Some(raw)))
}

/// The records the reference driver gives for `seat`'s `lines` and own `team`.
#[must_use]
pub fn records(seat: &str, lines: &[String], team: &[Value], vocab: &Vocab<'_>) -> Vec<Record> {
    let mut reducer = match build_reducer(seat, team, vocab) {
        Ok(reducer) => reducer,
        Err(fail) => return vec![fail_record(0, &fail, None)],
    };
    let mut out = Vec::new();
    for (index, raw) in lines.iter().enumerate() {
        if let Some(why) = line_outside_subset(raw) {
            out.push(refused(index, "Unsupported", why));
            return out;
        }
        let result = if let Some(body) = raw.strip_prefix("|request|") {
            feed_request(&mut reducer, seat, raw, body)
        } else if raw == "|request" {
            out.push(refused(index, "Unsupported", BODY_MESSAGE));
            return out;
        } else {
            reducer.feed(raw)
        };
        if let Err(fail) = result {
            out.push(fail_record(index, &fail, Some(raw)));
            return out;
        }
        if raw.starts_with("|request|") {
            out.push(state_record(index, &reducer));
        }
    }
    out.push(state_record(lines.len(), &reducer));
    out
}

fn feed_request(reducer: &mut Reducer<'_>, seat: &str, raw: &str, body: &str) -> Result<(), Fail> {
    if raw.starts_with("|split|") {
        return reducer.feed(raw);
    }
    if body_outside_subset(body) {
        return Err(Fail::Unsupported(BODY_MESSAGE));
    }
    let value: Value = serde_json::from_str(body).map_err(|_| Fail::Unsupported(BODY_MESSAGE))?;
    if request_shape_refused(&value, seat) {
        return Err(Fail::Unsupported(SHAPE_MESSAGE));
    }
    match build(&value, seat) {
        Err(fail) => reducer.feed_request(raw, Err(fail)),
        Ok(built) => {
            let stats: Vec<Vec<(&str, i64)>> = built
                .entries
                .iter()
                .map(|e| e.stats.iter().map(|(k, v)| (k.as_str(), *v)).collect())
                .collect();
            let moves: Vec<Vec<&str>> = built
                .entries
                .iter()
                .map(|e| e.moves.iter().map(String::as_str).collect())
                .collect();
            run_request(reducer, raw, &built, &stats, &moves)
        }
    }
}

fn run_request(
    reducer: &mut Reducer<'_>,
    raw: &str,
    built: &Built,
    stats: &[Vec<(&str, i64)>],
    moves: &[Vec<&str>],
) -> Result<(), Fail> {
    let entries: Vec<ReqMon<'_>> = built
        .entries
        .iter()
        .zip(stats)
        .zip(moves)
        .map(|((e, s), m)| ReqMon {
            ident: &e.ident,
            details: &e.details,
            condition: &e.condition,
            item: e.item.as_deref(),
            ability: e.ability.as_deref(),
            base_ability: e.base_ability.as_deref(),
            active: e.active,
            stats: s,
            moves: m,
        })
        .collect();
    let extras: Vec<Vec<&str>> = built
        .actives
        .iter()
        .map(|a| match a {
            OwnedActive::NotObject => Vec::new(),
            OwnedActive::Entry { extra, .. } => extra.iter().map(String::as_str).collect(),
        })
        .collect();
    let move_extras: Vec<Vec<Vec<&str>>> = built
        .actives
        .iter()
        .map(|a| match a {
            OwnedActive::NotObject => Vec::new(),
            OwnedActive::Entry { moves, .. } => moves
                .iter()
                .map(|m| m.extra.iter().map(String::as_str).collect())
                .collect(),
        })
        .collect();
    let move_rows: Vec<Vec<ReqMove<'_>>> = built
        .actives
        .iter()
        .zip(&move_extras)
        .map(|(a, extras)| match a {
            OwnedActive::NotObject => Vec::new(),
            OwnedActive::Entry { moves, .. } => moves
                .iter()
                .zip(extras)
                .map(|(m, extra)| ReqMove {
                    object: m.object,
                    extra,
                    id: m.id.as_deref(),
                    pp: m.pp,
                    maxpp_numeric: m.maxpp_numeric,
                })
                .collect(),
        })
        .collect();
    let actives: Vec<ReqActive<'_>> = built
        .actives
        .iter()
        .zip(&extras)
        .zip(&move_rows)
        .map(|((a, extra), rows)| match a {
            OwnedActive::NotObject => ReqActive::NotObject,
            OwnedActive::Entry { mega, .. } => ReqActive::Entry {
                extra,
                moves: rows,
                mega: *mega,
            },
        })
        .collect();
    let input = RequestInput {
        kind: built.kind,
        entries: &entries,
        actives: &actives,
    };
    reducer.feed_request(raw, Ok(&input))
}

// ---- the harness slot ----

/// The reducer's data, loaded from the repository.
#[derive(Debug, Clone)]
pub struct ReducerData {
    vocab: OwnedVocab,
}

impl ReducerData {
    /// Read the gate's data file and the engine-data table it pins.
    ///
    /// # Errors
    /// A file is unreadable or malformed, or the engine-data digest differs from the pinned one.
    pub fn load(root: &std::path::Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(root.join(DATA_FILE))
            .map_err(|e| format!("{DATA_FILE}: {e}"))?;
        let data: Value = serde_json::from_str(&text).map_err(|e| format!("{DATA_FILE}: {e}"))?;
        let engine_file = engine_file()?;
        let engine_text = std::fs::read_to_string(root.join(&engine_file))
            .map_err(|e| format!("{engine_file}: {e}"))?;
        let digest = {
            use sha2::{Digest, Sha256};
            let mut hex = String::new();
            for byte in Sha256::digest(engine_text.as_bytes()) {
                let _ = write!(hex, "{byte:02x}");
            }
            hex
        };
        let pinned = data
            .get("engine_data_sha256")
            .and_then(Value::as_str)
            .ok_or("reducer data: no engine_data_sha256")?;
        if pinned != digest {
            return Err("reducer data: the engine-data table is not the pinned one".to_owned());
        }
        let engine: Value =
            serde_json::from_str(&engine_text).map_err(|e| format!("{engine_file}: {e}"))?;
        let history = data
            .get("history_data")
            .cloned()
            .ok_or("reducer data: no history_data")?;
        Ok(ReducerData {
            vocab: OwnedVocab::new(&engine, history)?,
        })
    }

    /// Run `f` with the borrowed vocabulary the reducer reads.
    ///
    /// # Errors
    /// The history data is malformed.
    pub fn with_vocab<R>(&self, f: impl FnOnce(&Vocab<'_>) -> R) -> Result<R, String> {
        self.vocab.with(f)
    }

    /// The records for one channel of a battle file.
    ///
    /// # Errors
    /// The file is unreadable or has no such channel or team.
    pub fn file_records(&self, path: &std::path::Path, seat: &str) -> Result<Vec<Record>, String> {
        let lines = crate::history_driver::channel_lines(path, seat)?;
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let value: Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let team = value
            .get("teams")
            .and_then(|t| t.get(seat))
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{}: no team for seat {seat}", path.display()))?;
        let player = value
            .get("as_player")
            .and_then(|m| m.get(seat))
            .and_then(Value::as_str)
            .unwrap_or(seat);
        self.vocab
            .with(|vocab| records(player, &lines, team, vocab))
    }
}
