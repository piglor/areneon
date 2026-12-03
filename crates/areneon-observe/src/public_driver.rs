//! The Rust twin of the public-view reference (ADR-033 step A2d): the records the TypeScript driver writes
//! (`{"index", "value": {"frame", "flags"}}` at each `|request|` line, after the line, and one at the end of the
//! channel), made by the core's [`PublicReader`]. The `|request|` JSON is parsed here (the core has no JSON parser) into
//! the [`RequestInput`] the reference's `onRequest` reads: a shape the reference would crash on (a TypeError) is a typed
//! `Unsupported` refusal, never a guess.

#![allow(clippy::pedantic, clippy::result_large_err)]

use crate::history_driver::Record;
use areneon_observe_core::CoreError;
use areneon_observe_core::json::JsonWriter;
use areneon_observe_core::line::Line;
use areneon_observe_core::public::{
    ActiveMove, PublicData, PublicReader, RecordError, ReqKind, RequestActive, RequestBody,
    RequestEntry, RequestInput, VolatileCopy,
};
use serde_json::{Value, json};
use std::path::Path;

/// Where the gate's reviewed data lives, relative to the repository root.
pub const DATA_FILE: &str = "fixtures/native-observation/public-view/data.json";

/// The reviewed data of the reference (`data.json` of the gate fixtures, the committed volatile-copy table the
/// `@areneon/public-state` wrapper adds), owned.
#[derive(Debug, Clone, Default)]
pub struct OwnedPublicData {
    species: Vec<(String, String)>,
    terrains: Vec<String>,
    copy: Option<(Vec<String>, Vec<String>)>,
}

fn strings(value: &Value, what: &str) -> Result<Vec<String>, String> {
    value
        .as_array()
        .ok_or_else(|| format!("data: {what} is not a list"))?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("data: {what} holds a non-string"))
        })
        .collect()
}

impl OwnedPublicData {
    /// Read the data from its JSON document: `{"volatile_copy": {"not_copied", "shed_tail_copies"}}`, and optionally
    /// `"terrains"` (a list of ids) and `"species"` (a map from species id to `{"base": ...}`), as the reference's `dex`.
    ///
    /// # Errors
    /// A field is not of the shape the reference's `dex` has.
    pub fn new(value: &Value) -> Result<Self, String> {
        let mut data = OwnedPublicData::default();
        if let Some(list) = value.get("terrains") {
            data.terrains = strings(list, "terrains")?;
        }
        if let Some(map) = value.get("species") {
            let map = map.as_object().ok_or("data: species is not an object")?;
            for (id, entry) in map {
                let base = entry
                    .get("base")
                    .and_then(Value::as_str)
                    .ok_or("data: a species entry has no base")?;
                data.species.push((id.clone(), base.to_owned()));
            }
        }
        if let Some(copy) = value.get("volatile_copy").filter(|c| !c.is_null()) {
            let not_copied = strings(
                copy.get("not_copied").unwrap_or(&Value::Null),
                "volatile_copy.not_copied",
            )?;
            let shed = strings(
                copy.get("shed_tail_copies").unwrap_or(&Value::Null),
                "volatile_copy.shed_tail_copies",
            )?;
            data.copy = Some((not_copied, shed));
        }
        Ok(data)
    }

    /// The data a case file asks for: its `dex` over this data, as the wrapper adds the committed volatile-copy table to
    /// a dex that has none; with `"raw": true` the case reads the raw interpreter, which adds nothing.
    ///
    /// # Errors
    /// The case's `dex` is malformed.
    pub fn for_case(&self, case: &Value) -> Result<Self, String> {
        let raw = case.get("raw").and_then(Value::as_bool).unwrap_or(false);
        let mut data = if raw {
            OwnedPublicData::default()
        } else {
            self.clone()
        };
        if let Some(dex) = case.get("dex") {
            let own = OwnedPublicData::new(dex)?;
            data.species = own.species;
            data.terrains = own.terrains;
            if own.copy.is_some() {
                data.copy = own.copy;
            }
        }
        Ok(data)
    }

    /// Run `f` with the borrowed form of the data.
    pub fn with<R>(&self, f: impl FnOnce(&PublicData<'_>) -> R) -> R {
        let species: Vec<(&str, &str)> = self
            .species
            .iter()
            .map(|(id, base)| (id.as_str(), base.as_str()))
            .collect();
        let terrains: Vec<&str> = self.terrains.iter().map(String::as_str).collect();
        let (not_copied, shed): (Vec<&str>, Vec<&str>) = match &self.copy {
            Some((a, b)) => (
                a.iter().map(String::as_str).collect(),
                b.iter().map(String::as_str).collect(),
            ),
            None => (Vec::new(), Vec::new()),
        };
        let data = PublicData {
            species: &species,
            terrains: &terrains,
            volatile_copy: self.copy.as_ref().map(|_| VolatileCopy {
                not_copied: &not_copied,
                shed_tail_copies: &shed,
            }),
        };
        f(&data)
    }
}

/// JavaScript truthiness of a parsed JSON value (`undefined` is `None`).
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0 && !f.is_nan()),
        Some(Value::String(s)) => !s.is_empty(),
        Some(_) => true,
    }
}

fn unsupported<T>(what: &str) -> Result<T, String> {
    Err(format!("the reference throws on {what}"))
}

/// A truthy string field; a truthy value of another type is a shape the reference crashes or stringifies on.
fn text_field<'v>(value: Option<&'v Value>, what: &str) -> Result<Option<&'v str>, String> {
    match value {
        Some(Value::String(s)) if !s.is_empty() => Ok(Some(s.as_str())),
        other if !truthy(other) => Ok(None),
        _ => unsupported(what),
    }
}

fn required_text<'v>(value: Option<&'v Value>, what: &str) -> Result<&'v str, String> {
    match value {
        Some(Value::String(s)) => Ok(s.as_str()),
        _ => unsupported(what),
    }
}

/// The list at `key`, `[]` when falsy, an error for any other non-list.
fn list<'v>(parent: &'v Value, key: &str) -> Result<&'v [Value], String> {
    match parent.get(key) {
        Some(Value::Array(items)) => Ok(items.as_slice()),
        other if !truthy(other) => Ok(&[]),
        _ => unsupported(key),
    }
}

struct EntryParts<'v> {
    stats: Vec<(&'v str, i64)>,
    moves: Vec<&'v str>,
}

fn entry_parts(entry: &Value) -> Result<EntryParts<'_>, String> {
    let mut stats = Vec::new();
    match entry.get("stats") {
        Some(Value::Object(map)) => {
            for (key, value) in map {
                let Some(n) = value.as_i64() else {
                    return unsupported("a stat that is not an integer");
                };
                stats.push((key.as_str(), n));
            }
        }
        other if !truthy(other) => {}
        _ => return unsupported("stats that are not an object"),
    }
    let mut moves = Vec::new();
    for item in list(entry, "moves")? {
        moves.push(required_text(Some(item), "a move that is not a string")?);
    }
    Ok(EntryParts { stats, moves })
}

/// Read a request line's JSON as the reference's `onRequest` does and hand the reader's input to `f`. `Err` is a shape the
/// reference cannot take (it throws a TypeError there).
///
/// # Errors
/// The shape is one the reference crashes on.
pub fn with_request<R>(
    seat: &str,
    body: &str,
    f: impl FnOnce(RequestInput<'_>) -> R,
) -> Result<R, String> {
    let Ok(value) = serde_json::from_str::<Value>(body) else {
        return Ok(f(RequestInput::NotJson));
    };
    let side = match value.get("side") {
        Some(side @ (Value::Object(_) | Value::Array(_))) => side,
        _ => return Ok(f(RequestInput::NoSide)),
    };
    if side.get("id").and_then(Value::as_str) != Some(seat) {
        return Ok(f(RequestInput::OtherPlayer));
    }
    let kind = if truthy(value.get("wait")) {
        ReqKind::Wait
    } else if truthy(value.get("teamPreview")) {
        ReqKind::Preview
    } else if value.get("forceSwitch").is_some() {
        ReqKind::ForceSwitch
    } else if value.get("active").is_some() {
        ReqKind::Move
    } else {
        return Ok(f(RequestInput::NoPhase));
    };
    let pokemon = list(side, "pokemon")?;
    let mut parts = Vec::new();
    for entry in pokemon {
        if !entry.is_object() {
            return unsupported("a request entry that is not an object");
        }
        parts.push(entry_parts(entry)?);
    }
    let mut entries = Vec::new();
    for (entry, part) in pokemon.iter().zip(&parts) {
        let ident = match entry.get("ident") {
            None => "undefined",
            other => required_text(other, "an ident that is not a string")?,
        };
        let ability = text_field(entry.get("ability"), "an ability that is not a string")?;
        let base_ability = text_field(
            entry.get("baseAbility"),
            "a baseAbility that is not a string",
        )?;
        entries.push(RequestEntry {
            ident,
            details: required_text(entry.get("details"), "details that are not a string")?,
            condition: required_text(entry.get("condition"), "a condition that is not a string")?,
            item: text_field(entry.get("item"), "an item that is not a string")?,
            ability: ability.or(base_ability).unwrap_or(""),
            active: truthy(entry.get("active")),
            stats: &part.stats,
            moves: &part.moves,
        });
    }
    let active_values = list(&value, "active")?;
    let mut active_moves: Vec<Vec<ActiveMove<'_>>> = Vec::new();
    for active in active_values {
        if !active.is_object() {
            return unsupported("an active entry that is not an object");
        }
        let mut moves = Vec::new();
        for item in list(active, "moves")? {
            if !item.is_object() {
                return unsupported("a move that is not an object");
            }
            let pp = match item.get("pp") {
                Some(Value::Number(n)) => match n.as_i64() {
                    Some(pp) => Some(pp),
                    None => return unsupported("a pp that is not an integer"),
                },
                _ => None,
            };
            let id = match item.get("id") {
                None => "undefined",
                other => required_text(other, "a move id that is not a string")?,
            };
            let name = match item.get("move") {
                Some(Value::String(s)) => Some(s.as_str()),
                _ => None,
            };
            moves.push(ActiveMove { id, pp, name });
        }
        active_moves.push(moves);
    }
    let actives: Vec<RequestActive<'_>> = active_values
        .iter()
        .zip(&active_moves)
        .map(|(active, moves)| RequestActive {
            moves,
            can_mega: truthy(active.get("canMegaEvo"))
                || truthy(active.get("canMegaEvoX"))
                || truthy(active.get("canMegaEvoY")),
        })
        .collect();
    Ok(f(RequestInput::Parsed(RequestBody {
        kind,
        entries: &entries,
        actives: &actives,
    })))
}

fn refusal_record(index: usize, class: &str, message: &str) -> Record {
    let value =
        json!({"index": index, "refusal": {"class": class, "message": message, "line": index}});
    Record {
        index,
        jcs: crate::jcs::canonicalize(&value).unwrap_or_default(),
    }
}

/// The record at `index`: the reader's frame of the line fed last and every flag so far.
fn record(reader: &PublicReader<'_>, lines: &[String], index: usize) -> Result<Record, Record> {
    let mut text = String::new();
    let result = {
        let mut writer = JsonWriter::new(&mut text);
        reader
            .write_record(&mut writer, |i| lines.get(i).map(String::as_str))
            .and_then(|()| writer.finish().map_err(RecordError::Write))
    };
    match result {
        Ok(()) => Ok(Record {
            index,
            jcs: format!("{{\"index\":{index},\"value\":{text}}}"),
        }),
        Err(RecordError::Overflow(field)) => Err(refusal_record(
            index,
            "CapacityOverflow",
            &format!("public: capacity {} at line {index}", field.name()),
        )),
        Err(RecordError::Write(error)) => Err(refusal_record(
            index,
            "WriterError",
            &format!("public writer: {error:?}"),
        )),
    }
}

/// The records the reference driver gives for `seat`'s `lines`: one after each `|request|` line (after every line when
/// `every_line`, as a hand-written case may ask) and one at the end.
#[must_use]
pub fn records(
    seat: &str,
    lines: &[String],
    data: &PublicData<'_>,
    every_line: bool,
) -> Vec<Record> {
    let player = match seat {
        "p1" => 0,
        "p2" => 1,
        _ => {
            return vec![refusal_record(0, "SeatError", "public: unsupported player")];
        }
    };
    let Ok(mut reader) = PublicReader::new(player, data) else {
        return vec![refusal_record(0, "SeatError", "public: unsupported player")];
    };
    let mut out = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        let is_request = Line::new(line).kind() == Some("request");
        let fed = if is_request {
            let body = Line::new(line).rest().unwrap_or("");
            match with_request(seat, body, |input| reader.feed(line, Some(&input))) {
                Ok(fed) => fed,
                Err(why) => {
                    out.push(refusal_record(index, "Unsupported", &why));
                    return out;
                }
            }
        } else {
            reader.feed(line, None)
        };
        if let Err(CoreError::Overflow(field)) = fed {
            out.push(refusal_record(
                index,
                "CapacityOverflow",
                &format!("public: capacity {} at line {index}", field.name()),
            ));
            return out;
        }
        if is_request || every_line {
            match record(&reader, lines, index) {
                Ok(done) => out.push(done),
                Err(refusal) => {
                    out.push(refusal);
                    return out;
                }
            }
        }
    }
    match record(&reader, lines, lines.len()) {
        Ok(done) | Err(done) => out.push(done),
    }
    out
}

/// The records of one channel file for `seat`, with the file's own `dex` over `base` (a case file may carry one).
///
/// # Errors
/// The file is unreadable, has no such channel or its `dex` is malformed.
pub fn file_records(
    path: &Path,
    seat: &str,
    base: &OwnedPublicData,
) -> Result<Vec<Record>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let value: Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let lines: Vec<String> = value
        .get("channels")
        .and_then(|c| c.get(seat))
        .and_then(|c| c.get("lines"))
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{}: no channel for seat {seat}", path.display()))?
        .iter()
        .map(|l| {
            l.as_str()
                .map(str::to_owned)
                .ok_or_else(|| "a line is not a string".to_owned())
        })
        .collect::<Result<_, _>>()?;
    let data = base.for_case(&value)?;
    let every_line = value
        .get("every_line")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Ok(data.with(|d| records(seat, &lines, d, every_line)))
}
