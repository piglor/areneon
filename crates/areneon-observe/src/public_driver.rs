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
    /// The own property names of `Object.prototype` (the generator derives them): a line that names one is refused.
    proto_names: Vec<String>,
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
        if let Some(list) = value.get("object_prototype_names") {
            data.proto_names = strings(list, "object_prototype_names")?;
        }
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
            OwnedPublicData {
                proto_names: self.proto_names.clone(),
                ..OwnedPublicData::default()
            }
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

    /// The borrowed form for the life of the process: for readers that live as long as their game. Made once per run.
    #[must_use]
    pub fn leaked(&self) -> &'static PublicData<'static> {
        let own: &'static Self = Box::leak(Box::new(self.clone()));
        let list = |of: &'static [String]| -> &'static [&'static str] {
            Box::leak(
                of.iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            )
        };
        let species: Vec<(&'static str, &'static str)> = own
            .species
            .iter()
            .map(|(id, base)| (id.as_str(), base.as_str()))
            .collect();
        Box::leak(Box::new(PublicData {
            species: Box::leak(species.into_boxed_slice()),
            terrains: list(&own.terrains),
            volatile_copy: own.copy.as_ref().map(|(not_copied, shed)| VolatileCopy {
                not_copied: list(not_copied),
                shed_tail_copies: list(shed),
            }),
        }))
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

/// The one message of every refusal of a request shape the reference cannot take (it throws a TypeError there).
pub const SHAPE_MESSAGE: &str = "public: request shape the reference cannot take";
/// A line names a member of `Object.prototype` (which the reference's plain objects would find).
pub const PROTO_MESSAGE: &str =
    "public: a name of Object.prototype is outside the supported subset";
/// A `|swap|` position the reference would turn into a character code outside the supported range.
pub const SWAP_MESSAGE: &str =
    "public: a swap position of 65536 or more is outside the supported subset";
/// A request body `serde_json` and `JSON.parse` could read differently.
pub const BODY_MESSAGE: &str = "public: request JSON outside the supported subset";

fn unsupported<T>(_what: &str) -> Result<T, String> {
    Err(SHAPE_MESSAGE.to_owned())
}

/// Whether the line names a member of `Object.prototype`, as a token of letters, digits and underscores, exactly or
/// lower-cased (the reference lower-cases ids).
fn names_a_prototype_member(line: &str, names: &[String]) -> bool {
    line.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|t| !t.is_empty())
        .any(|t| {
            names.iter().any(|n| n == t) || {
                let lower = t.to_ascii_lowercase();
                names.contains(&lower)
            }
        })
}

/// A `|swap|` whose position is a number of 65536 or more.
fn huge_swap(line: &str) -> bool {
    let mut fields = line.split('|');
    if fields.nth(1) != Some("swap") {
        return false;
    }
    let Some(position) = fields.nth(1) else {
        return false;
    };
    if position.is_empty() || !position.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let digits = position.trim_start_matches('0');
    digits.len() > 5 || digits.parse::<u32>().is_ok_and(|n| n >= 65536)
}

/// A request body the two JSON readers could take differently: an escape of a surrogate code unit, nesting over 128
/// levels, an integer literal of more than 15 digits, or a fraction or an exponent (outside strings).
fn body_outside_subset(body: &str) -> bool {
    let bytes = body.as_bytes();
    const HEX: &[u8] = b"0123456789abcdefABCDEF";
    const HIGH: &[u8] = b"89abcdefABCDEF";
    let surrogate = bytes.windows(6).any(|window| {
        matches!(
            window,
            [b'\\', b'u', b'd' | b'D', third, fourth, fifth]
                if HIGH.contains(third) && HEX.contains(fourth) && HEX.contains(fifth)
        )
    });
    if surrogate {
        return true;
    }
    let (mut in_string, mut escaped, mut depth, mut run) = (false, false, 0usize, 0usize);
    for &b in bytes {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'[' | b'{' => {
                depth += 1;
                if depth > 128 {
                    return true;
                }
            }
            b']' | b'}' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if b == b'.' || (matches!(b, b'e' | b'E') && run > 0) {
            return true;
        }
        if b.is_ascii_digit() {
            run += 1;
            if run > 15 {
                return true;
            }
        } else {
            run = 0;
        }
    }
    false
}

/// The refusal of a line before the reader sees it, in the order the reference's gate checks: a name of
/// `Object.prototype`, a huge swap position, a request body outside the subset.
pub fn refused_before_reading(line: &str, names: &[String]) -> Option<&'static str> {
    if names_a_prototype_member(line, names) {
        return Some(PROTO_MESSAGE);
    }
    if huge_swap(line) {
        return Some(SWAP_MESSAGE);
    }
    line.strip_prefix("|request|")
        .filter(|body| body_outside_subset(body))
        .map(|_| BODY_MESSAGE)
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
/// `every_line`, as a hand-written case may ask) and one at the end. A line the gate refuses before the reader (see
/// [`refused_before_reading`]), a request shape the reference cannot take or a full capacity ends the stream with a
/// refusal record at that line.
#[must_use]
pub fn records(
    seat: &str,
    lines: &[String],
    data: &PublicData<'_>,
    names: &[String],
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
        if let Some(why) = refused_before_reading(line, names) {
            out.push(refusal_record(index, "Unsupported", why));
            return out;
        }
        // The reference reads a request's JSON from any `request` line, but takes a record at the `|request|` prefix only.
        let fed = if Line::new(line).kind() == Some("request") {
            let body = Line::new(line).rest().unwrap_or("");
            match with_request(seat, body, |input| reader.feed(line, Some(&input))) {
                Ok(fed) => fed,
                Err(_) => {
                    out.push(refusal_record(index, "Unsupported", SHAPE_MESSAGE));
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
        if every_line || line.starts_with("|request|") {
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
    Ok(data.with(|d| records(seat, &lines, d, &data.proto_names, every_line)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data() -> OwnedPublicData {
        OwnedPublicData::new(&json!({
            "volatile_copy": {"not_copied": ["a"], "shed_tail_copies": ["b"]},
            "terrains": ["grassyterrain"],
            "species": {"eevee": {"base": "eevee"}}
        }))
        .unwrap()
    }

    fn request(seat: &str, extra: &Value) -> String {
        let mut body = json!({"side": {"id": seat, "pokemon": [
            {"ident": format!("{seat}: A"), "details": "Pikachu, L50", "condition": "100/100",
             "active": true, "moves": ["tackle"], "stats": {"atk": 1}}]}});
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        body.to_string()
    }

    fn parse(body: &str) -> Result<&'static str, String> {
        with_request("p1", body, |input| match input {
            RequestInput::NotJson => "not-json",
            RequestInput::NoSide => "no-side",
            RequestInput::OtherPlayer => "other",
            RequestInput::NoPhase => "no-phase",
            RequestInput::Parsed(_) => "parsed",
        })
    }

    #[test]
    fn the_data_readers_refuse_malformed_documents() {
        assert!(OwnedPublicData::new(&json!({"terrains": 1})).is_err());
        assert!(OwnedPublicData::new(&json!({"terrains": [1]})).is_err());
        assert!(OwnedPublicData::new(&json!({"species": 1})).is_err());
        assert!(OwnedPublicData::new(&json!({"species": {"x": {}}})).is_err());
        assert!(OwnedPublicData::new(&json!({"volatile_copy": {}})).is_err());
        assert!(OwnedPublicData::new(&json!({"volatile_copy": {"not_copied": []}})).is_err());
        assert!(OwnedPublicData::new(&json!({})).unwrap().copy.is_none());
        assert!(
            OwnedPublicData::new(&json!({"volatile_copy": null}))
                .unwrap()
                .copy
                .is_none()
        );
    }

    #[test]
    fn a_case_may_carry_its_own_dex_or_read_the_raw_interpreter() {
        let base = data();
        let plain = base.for_case(&json!({})).unwrap();
        assert!(plain.copy.is_some() && plain.species.len() == 1);
        let raw = base.for_case(&json!({"raw": true})).unwrap();
        assert!(raw.copy.is_none() && raw.species.is_empty());
        let own = base
            .for_case(
                &json!({"dex": {"species": {"a": {"base": "b"}}, "terrains": ["t"],
                "volatile_copy": {"not_copied": [], "shed_tail_copies": []}}}),
            )
            .unwrap();
        assert_eq!(own.terrains, ["t"]);
        let kept = base.for_case(&json!({"dex": {}})).unwrap();
        assert!(kept.copy.is_some() && kept.species.is_empty());
        assert!(base.for_case(&json!({"dex": {"terrains": 1}})).is_err());
        raw.with(|d| assert!(d.volatile_copy.is_none()));
        plain.with(|d| assert!(d.volatile_copy.is_some()));
    }

    #[test]
    fn a_request_is_read_as_the_reference_reads_it() {
        assert_eq!(parse("{"), Ok("not-json"));
        assert_eq!(parse("{}"), Ok("no-side"));
        assert_eq!(parse("{\"side\":\"x\"}"), Ok("no-side"));
        assert_eq!(parse(&request("p2", &json!({"wait": true}))), Ok("other"));
        assert_eq!(parse(&request("p1", &json!({}))), Ok("no-phase"));
        for extra in [
            json!({"wait": true}),
            json!({"teamPreview": true}),
            json!({"forceSwitch": [true]}),
            json!({"active": [{"moves": [{"id": "tackle", "pp": 3, "move": "Tackle"}, {"id": "x"}], "canMegaEvoX": true}]}),
        ] {
            assert_eq!(parse(&request("p1", &extra)), Ok("parsed"), "{extra}");
        }
    }

    #[test]
    fn a_shape_the_reference_crashes_on_is_unsupported() {
        for body in [
            json!({"side": {"id": "p1", "pokemon": [1]}, "wait": true}),
            json!({"side": {"id": "p1", "pokemon": 3}, "wait": true}),
            json!({"side": {"id": "p1", "pokemon": [{"details": 1, "condition": "1/1"}]}, "wait": true}),
            json!({"side": {"id": "p1", "pokemon": [{"ident": 1, "details": "a", "condition": "1/1"}]}, "wait": true}),
            json!({"side": {"id": "p1", "pokemon": [{"details": "a", "condition": "1/1", "item": 1}]}, "wait": true}),
            json!({"side": {"id": "p1", "pokemon": [{"details": "a", "condition": "1/1", "stats": {"a": 1.5}}]}, "wait": true}),
            json!({"side": {"id": "p1", "pokemon": [{"details": "a", "condition": "1/1", "stats": 1}]}, "wait": true}),
            json!({"side": {"id": "p1", "pokemon": [{"details": "a", "condition": "1/1", "moves": [1]}]}, "wait": true}),
            json!({"side": {"id": "p1", "pokemon": []}, "active": 5}),
            json!({"side": {"id": "p1", "pokemon": []}, "active": [1]}),
            json!({"side": {"id": "p1", "pokemon": []}, "active": [{"moves": [1]}]}),
            json!({"side": {"id": "p1", "pokemon": []}, "active": [{"moves": [{"pp": 1.5}]}]}),
            json!({"side": {"id": "p1", "pokemon": []}, "active": [{"moves": [{"id": 1}]}]}),
        ] {
            assert!(parse(&body.to_string()).is_err(), "{body}");
        }
        // Falsy values stand for absent ones, as in the reference.
        let ok = json!({"side": {"id": "p1", "pokemon": [{"ident": "p1: A", "details": "a", "condition": "1/1",
            "ability": "", "baseAbility": "x", "item": 0, "moves": null, "stats": 0}]}, "active": [{"moves": [{"move": 4}]}]});
        assert_eq!(parse(&ok.to_string()), Ok("parsed"));
    }

    #[test]
    fn truthiness_follows_javascript() {
        assert!(!truthy(None) && !truthy(Some(&json!(null))) && !truthy(Some(&json!(0))));
        assert!(!truthy(Some(&json!(""))) && !truthy(Some(&json!(false))));
        assert!(truthy(Some(&json!([]))) && truthy(Some(&json!(1))) && truthy(Some(&json!("x"))));
        assert!(truthy(Some(&json!(true))));
    }

    fn lines(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| String::from(*s)).collect()
    }

    #[test]
    fn records_refuse_what_they_cannot_take() {
        let data = data();
        data.with(|d| {
            assert_eq!(records("p3", &[], d, &[], false).len(), 1);
            let bad = lines(&["|request|{\"side\":{\"id\":\"p1\",\"pokemon\":[1]},\"wait\":true}"]);
            let out = records("p1", &bad, d, &[], false);
            assert_eq!(out.len(), 1);
            assert!(out[0].jcs.contains("Unsupported"));
            let flags = vec!["hello".to_owned(); 17];
            let out = records("p1", &flags, d, &[], true);
            assert!(
                out.last().unwrap().jcs.contains("CapacityOverflow"),
                "{}",
                out.len()
            );
            let ok = lines(&[
                "|turn|1",
                "|request|{\"side\":{\"id\":\"p1\",\"pokemon\":[]},\"wait\":true}",
            ]);
            assert_eq!(records("p1", &ok, d, &[], false).len(), 2);
            assert_eq!(records("p1", &ok, d, &[], true).len(), 3);
            assert_eq!(records("p2", &[], d, &[], false).len(), 1);
        });
    }

    #[test]
    fn an_overlong_text_is_a_capacity_refusal_never_a_truncation() {
        let data = data();
        data.with(|d| {
            let long = format!("|tier|{}", "t".repeat(500));
            let out = records("p1", &[long], d, &[], true);
            assert!(out[0].jcs.contains("CapacityOverflow"));
        });
    }

    #[test]
    fn file_records_report_an_unreadable_file() {
        let base = data();
        assert!(file_records(Path::new("/nonexistent/x.json"), "p1", &base).is_err());
        let dir = std::env::temp_dir().join(format!("public-driver-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bad = dir.join("bad.json");
        std::fs::write(&bad, "{").unwrap();
        assert!(file_records(&bad, "p1", &base).is_err());
        let none = dir.join("none.json");
        std::fs::write(&none, "{\"channels\":{}}").unwrap();
        assert!(file_records(&none, "p1", &base).is_err());
        let nonstring = dir.join("nonstring.json");
        std::fs::write(&nonstring, "{\"channels\":{\"p1\":{\"lines\":[1]}}}").unwrap();
        assert!(file_records(&nonstring, "p1", &base).is_err());
        let good = dir.join("good.json");
        std::fs::write(
            &good,
            "{\"channels\":{\"p1\":{\"lines\":[\"|turn|1\"]}},\"every_line\":true,\"dex\":{}}",
        )
        .unwrap();
        assert_eq!(file_records(&good, "p1", &base).unwrap().len(), 2);
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn names() -> Vec<String> {
        [
            "constructor",
            "toString",
            "valueOf",
            "__proto__",
            "hasOwnProperty",
        ]
        .iter()
        .map(|n| String::from(*n))
        .collect()
    }

    #[test]
    fn a_caption_that_does_not_fit_is_a_capacity_refusal() {
        let data = data();
        data.with(|d| {
            let long = format!("|-message|{}", "m".repeat(400));
            let out = records("p1", &[long], d, &[], true);
            assert!(out[0].jcs.contains("CapacityOverflow"), "{}", out[0].jcs);
            assert!(out[0].jcs.contains("caption"), "{}", out[0].jcs);
        });
    }

    #[test]
    fn a_bare_request_line_gives_no_record_of_its_own() {
        let data = data();
        data.with(|d| {
            let out = records("p1", &lines(&["|request", "|turn|1"]), d, &[], false);
            assert_eq!(out.len(), 1);
            let out = records("p1", &lines(&["|request|null", "|turn|1"]), d, &[], false);
            assert_eq!(out.len(), 2);
        });
    }

    #[test]
    fn a_name_of_object_prototype_or_a_huge_swap_is_refused_before_the_reader() {
        let data = data();
        let names = names();
        data.with(|d| {
            for line in [
                "|constructor|x",
                "|-boost|p1a: A|constructor|1",
                "|-start|p1a: A|Constructor",
                "|toString",
                "|-end|p1a: A|__proto__",
            ] {
                let out = records("p1", &lines(&["|turn|1", line]), d, &names, false);
                assert_eq!(out.len(), 1, "{line}");
                assert!(out[0].jcs.contains("Object.prototype"), "{line}");
                assert!(out[0].jcs.contains("\"index\":1"), "{line}");
            }
            for line in [
                "|swap|p1a: A|65536",
                "|swap|p1a: A|000065536",
                "|swap|p1a: A|99999999999999999999",
            ] {
                let out = records("p1", &lines(&[line]), d, &names, false);
                assert!(out[0].jcs.contains("swap position"), "{line}");
            }
            for line in [
                "|swap|p1a: A|65535",
                "|swap|p1a: A|x",
                "|swap|p1a: A",
                "|turn|65536",
            ] {
                let out = records("p1", &lines(&[line]), d, &names, false);
                assert!(!out[0].jcs.contains("Unsupported"), "{line}");
            }
        });
    }

    #[test]
    fn a_request_body_the_two_json_readers_could_differ_on_is_refused() {
        let data = data();
        data.with(|d| {
            let deep = format!("|request|{}1{}", "[".repeat(129), "]".repeat(129));
            let shallow = format!("|request|{}1{}", "[".repeat(128), "]".repeat(128));
            for (body, refused) in [
                ("|request|{\"a\":\"\\ud800\"}", true),
                ("|request|{\"a\":\"\\uDFFF\"}", true),
                ("|request|{\"a\":\"\\ud7ff\"}", false),
                ("|request|{\"a\":\"\\u00e9\"}", false),
                ("|request|{\"a\":1234567890123456}", true),
                ("|request|{\"a\":123456789012345}", false),
                ("|request|{\"a\":\"1234567890123456\"}", false),
                ("|request|{\"a\":\"x\\\"y\"}", false),
                (deep.as_str(), true),
                (shallow.as_str(), false),
            ] {
                let out = records("p1", &[body.to_owned()], d, &[], false);
                assert_eq!(
                    out[0].jcs.contains("outside the supported subset"),
                    refused,
                    "{body}"
                );
            }
        });
    }
}
