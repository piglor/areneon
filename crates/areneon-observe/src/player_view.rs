//! The `PlayerView` validator (ADR-033 section 2, step A1): rules V1 to V4 of `playerChannel`, in batch and in
//! streaming form. This is the only file that issues the core's `ValidatorToken` (a source test requires it).
//!
//! - V1: the `PlayerChannelLog` envelope, against the closed `player-channel-log` schema.
//! - V2: the sheet binding (`assertSheetBinding`), for the regime `closed` or `open` of the format.
//! - V3: `secretOfOpponent`, in the core.
//! - V4: every `|request|` line decoded against the closed `engine-request` schema, its `request_hash`, and the
//!   request's player equal to the log's.
//!
//! Order, as `playerChannel`: V1, then V2 over the whole channel, then per line V3 and V4. The streaming form
//! ([`PlayerStream`]) checks each line as it arrives and so reports the earliest failing line; it refuses exactly
//! the channels the batch form refuses.

use std::sync::OnceLock;

use areneon_observe_core::player_view::{
    Phase, PlayerView, Seat, ValidatedRequest, ValidatorToken, secret_of_opponent,
};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::jcs;

const ENGINE_REQUEST_SCHEMA: &str =
    include_str!("../../../packages/schema/contracts/v1/engine-request.schema.json");
const CHANNEL_SCHEMA: &str =
    include_str!("../../../packages/schema/contracts/v1/player-channel-log.schema.json");

const REQUEST: &str = "|request|";
const SHOWTEAM: &str = "|showteam";

/// The rule of `playerChannel` a log broke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    V1,
    V2,
    V3,
    V4,
}

impl Rule {
    /// The id the drivers and the cases file use.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Rule::V1 => "V1",
            Rule::V2 => "V2",
            Rule::V3 => "V3",
            Rule::V4 => "V4",
        }
    }
}

/// Whether the format sends team sheets (`team_sheets` of the rules snapshot, read once per run).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Regime {
    Closed,
    Open,
}

impl Regime {
    /// The regime called `name` (`closed` or `open`).
    #[must_use]
    pub fn parse(name: &str) -> Option<Regime> {
        match name {
            "closed" => Some(Regime::Closed),
            "open" => Some(Regime::Open),
            _ => None,
        }
    }
}

/// A refusal: the rule, the index of the first failing line (none for the envelope and the whole-channel V2) and
/// the text. Only V2 and V3 messages are compared with TypeScript: V1 and V4 text is Ajv's or the JSON parser's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub rule: Rule,
    pub line: Option<usize>,
    pub message: String,
}

impl Refusal {
    fn new(rule: Rule, line: Option<usize>, message: impl Into<String>) -> Self {
        Refusal {
            rule,
            line,
            message: message.into(),
        }
    }

    /// The message when it is one of the fixed words compared with TypeScript (V2 and V3).
    #[must_use]
    pub fn compared_message(&self) -> Option<&str> {
        match self.rule {
            Rule::V2 | Rule::V3 => Some(&self.message),
            Rule::V1 | Rule::V4 => None,
        }
    }
}

fn schema(cell: &'static OnceLock<Value>, text: &str) -> &'static Value {
    cell.get_or_init(|| serde_json::from_str(text).unwrap_or(Value::Null))
}

fn request_schema() -> &'static Value {
    static CELL: OnceLock<Value> = OnceLock::new();
    schema(&CELL, ENGINE_REQUEST_SCHEMA)
}

fn channel_schema() -> &'static Value {
    static CELL: OnceLock<Value> = OnceLock::new();
    schema(&CELL, CHANNEL_SCHEMA)
}

/// Why a value does not satisfy a schema.
#[derive(Debug, PartialEq, Eq)]
enum SchemaFault {
    /// The value breaks the schema.
    Invalid,
    /// The schema uses a keyword this interpreter does not know: refuse rather than guess.
    Unsupported,
}

/// Ajv's `integer`: a number with no fractional part (`Number.isInteger`).
#[allow(clippy::float_cmp)]
fn is_integer(value: &Value) -> bool {
    value.is_i64()
        || value.is_u64()
        || value
            .as_f64()
            .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
}

fn has_type(name: &str, value: &Value) -> Result<bool, SchemaFault> {
    Ok(match name {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "integer" => is_integer(value),
        "number" => value.is_number(),
        "null" => value.is_null(),
        _ => return Err(SchemaFault::Unsupported),
    })
}

fn check_type(spec: &Value, value: &Value) -> Result<(), SchemaFault> {
    let names: Vec<&Value> = match spec {
        Value::Array(list) => list.iter().collect(),
        other => vec![other],
    };
    for name in names {
        let name = name.as_str().ok_or(SchemaFault::Unsupported)?;
        if has_type(name, value)? {
            return Ok(());
        }
    }
    Err(SchemaFault::Invalid)
}

fn resolve<'a>(root: &'a Value, reference: &str) -> Result<&'a Value, SchemaFault> {
    let path = reference
        .strip_prefix("#/")
        .ok_or(SchemaFault::Unsupported)?;
    let mut node = root;
    for part in path.split('/') {
        node = node.get(part).ok_or(SchemaFault::Unsupported)?;
    }
    Ok(node)
}

fn check_object(
    schema: &Map<String, Value>,
    root: &Value,
    value: &Value,
) -> Result<(), SchemaFault> {
    let Some(object) = value.as_object() else {
        return Ok(());
    };
    if let Some(required) = schema.get("required") {
        for key in required.as_array().ok_or(SchemaFault::Unsupported)? {
            let key = key.as_str().ok_or(SchemaFault::Unsupported)?;
            if !object.contains_key(key) {
                return Err(SchemaFault::Invalid);
            }
        }
    }
    let properties = match schema.get("properties") {
        Some(p) => Some(p.as_object().ok_or(SchemaFault::Unsupported)?),
        None => None,
    };
    match schema.get("additionalProperties") {
        None | Some(Value::Bool(true)) => {}
        Some(Value::Bool(false)) => {
            let known = properties.ok_or(SchemaFault::Unsupported)?;
            if object.keys().any(|k| !known.contains_key(k)) {
                return Err(SchemaFault::Invalid);
            }
        }
        Some(_) => return Err(SchemaFault::Unsupported),
    }
    if let Some(known) = properties {
        for (key, sub) in known {
            if let Some(member) = object.get(key) {
                check(root, sub, member)?;
            }
        }
    }
    Ok(())
}

fn check_bounds(schema: &Map<String, Value>, value: &Value) -> Result<(), SchemaFault> {
    let Some(number) = value.as_f64() else {
        return Ok(());
    };
    if let Some(min) = schema.get("minimum")
        && number < min.as_f64().ok_or(SchemaFault::Unsupported)?
    {
        return Err(SchemaFault::Invalid);
    }
    if let Some(max) = schema.get("maximum")
        && number > max.as_f64().ok_or(SchemaFault::Unsupported)?
    {
        return Err(SchemaFault::Invalid);
    }
    Ok(())
}

/// The keyword subset of the closed engine-mirror and contract profiles: `type`, `properties`, `required`,
/// `additionalProperties: false`, `items`, `const`, `enum`, `minimum`, `maximum`, local `$ref`, and the
/// annotation keywords. Any other keyword is `Unsupported`, never ignored.
fn check(root: &Value, schema: &Value, value: &Value) -> Result<(), SchemaFault> {
    let schema = schema.as_object().ok_or(SchemaFault::Unsupported)?;
    for (keyword, spec) in schema {
        match keyword.as_str() {
            "$schema"
            | "$id"
            | "title"
            | "description"
            | "$defs"
            | "properties"
            | "required"
            | "additionalProperties"
            | "minimum"
            | "maximum" => {}
            "type" => check_type(spec, value)?,
            "const" => {
                if !same_json(spec, value) {
                    return Err(SchemaFault::Invalid);
                }
            }
            "enum" => {
                let options = spec.as_array().ok_or(SchemaFault::Unsupported)?;
                if !options.iter().any(|o| same_json(o, value)) {
                    return Err(SchemaFault::Invalid);
                }
            }
            "items" => {
                if let Some(list) = value.as_array() {
                    for member in list {
                        check(root, spec, member)?;
                    }
                }
            }
            "$ref" => {
                let target = resolve(root, spec.as_str().ok_or(SchemaFault::Unsupported)?)?;
                check(root, target, value)?;
            }
            _ => return Err(SchemaFault::Unsupported),
        }
    }
    check_object(schema, root, value)?;
    check_bounds(schema, value)
}

/// JSON equality as Ajv's `const` and `enum` take it: numbers by value, so `1` and `1.0` are one.
#[allow(clippy::float_cmp)]
fn same_json(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(one), Value::Number(other)) => {
            one == other
                || matches!((one.as_f64(), other.as_f64()), (Some(first), Some(second)) if first == second)
        }
        _ => left == right,
    }
}

/// V1: the envelope. Returns the seat and the lines.
///
/// # Errors
/// A [`Refusal`] of rule V1 when the value is not a `PlayerChannelLog`.
pub fn envelope(value: &Value) -> Result<(Seat, Vec<String>), Refusal> {
    let root = channel_schema();
    check(root, root, value).map_err(|_| Refusal::new(Rule::V1, None, "not a PlayerChannelLog"))?;
    let seat = value
        .get("player")
        .and_then(Value::as_str)
        .and_then(Seat::parse)
        .ok_or_else(|| Refusal::new(Rule::V1, None, "not a PlayerChannelLog"))?;
    let lines = value
        .get("lines")
        .and_then(Value::as_array)
        .ok_or_else(|| Refusal::new(Rule::V1, None, "not a PlayerChannelLog"))?
        .iter()
        .map(|l| l.as_str().map(str::to_owned))
        .collect::<Option<Vec<String>>>()
        .ok_or_else(|| Refusal::new(Rule::V1, None, "not a PlayerChannelLog"))?;
    Ok((seat, lines))
}

/// A request decoded and checked (`parseRequest`): its phase, the side it is for and its `request_hash`.
struct Decoded {
    phase: Phase,
    side: String,
    hash: [u8; 32],
}

fn phase_of(request: &Map<String, Value>) -> Result<Phase, String> {
    let marks = [
        (
            Phase::Preview,
            request.get("teamPreview") == Some(&Value::Bool(true)),
        ),
        (Phase::Wait, request.get("wait") == Some(&Value::Bool(true))),
        (
            Phase::ForceSwitch,
            request.get("forceSwitch").is_some_and(Value::is_array),
        ),
        (
            Phase::Move,
            request.get("active").is_some_and(Value::is_array),
        ),
    ];
    let mut phases = marks.iter().filter(|(_, marked)| *marked).map(|(p, _)| *p);
    let first = phases.next().ok_or("request has no recognisable phase")?;
    if phases.next().is_some() {
        return Err("request marks more than one phase".to_owned());
    }
    Ok(first)
}

fn decode(body: &str) -> Result<Decoded, String> {
    let parsed: Value =
        serde_json::from_str(body).map_err(|e| format!("request is not JSON: {e}"))?;
    let root = request_schema();
    check(root, root, &parsed)
        .map_err(|_| "request does not match the engine's request shape".to_owned())?;
    let request = parsed.as_object().ok_or("request is not an object")?;
    let phase = phase_of(request)?;
    if phase == Phase::Preview
        && !request
            .get("maxChosenTeamSize")
            .is_some_and(Value::is_number)
    {
        return Err("preview request has no maxChosenTeamSize".to_owned());
    }
    let side = request
        .get("side")
        .and_then(|s| s.get("id"))
        .and_then(Value::as_str)
        .ok_or("request has no side id")?
        .to_owned();
    let mut identity = request.clone();
    identity.remove("rqid");
    let text = jcs::canonicalize(&Value::Object(identity)).map_err(|e| e.to_string())?;
    let hash: [u8; 32] = Sha256::digest(text.as_bytes()).into();
    Ok(Decoded { phase, side, hash })
}

fn v3_message(seat: Seat, line: &str) -> String {
    format!(
        "{}'s channel holds a line only the opponent may see: {line}",
        seat.name()
    )
}

/// V4 on one line, if it is a request: `Ok(None)` for other lines.
fn request_line(
    token: &ValidatorToken,
    seat: Seat,
    index: usize,
    line: &str,
) -> Result<Option<ValidatedRequest>, Refusal> {
    let Some(body) = line.strip_prefix(REQUEST) else {
        return Ok(None);
    };
    let decoded = decode(body).map_err(|why| Refusal::new(Rule::V4, Some(index), why))?;
    if decoded.side != seat.name() {
        return Err(Refusal::new(
            Rule::V4,
            Some(index),
            format!(
                "{}'s channel holds a request for {}",
                seat.name(),
                decoded.side
            ),
        ));
    }
    Ok(Some(ValidatedRequest::new(
        token,
        seat,
        decoded.phase,
        decoded.hash,
    )))
}

fn is_sheet(line: &str) -> bool {
    line == SHOWTEAM || line.starts_with("|showteam|")
}

const CLOSED_SHEET: &str = "a closed-sheet format's channel holds a |showteam| line";
const NO_SIDE: &str = "an open-sheet channel's |showteam| line names no side";
const SECOND_SHEET: &str = "an open-sheet channel holds a second |showteam| line for one side";
const NOT_BEFORE_PREVIEW: &str =
    "an open-sheet channel's |showteam| line is not before Team Preview";
const PREVIEW_SHEETS: &str =
    "an open-sheet channel's Team Preview request is not preceded by one |showteam| line per side";

/// V2 over the whole channel (`assertSheetBinding`).
fn sheet_binding(lines: &[String], regime: Regime) -> Result<(), String> {
    let sheets: Vec<&String> = lines.iter().filter(|l| is_sheet(l)).collect();
    if regime == Regime::Closed {
        return if sheets.is_empty() {
            Ok(())
        } else {
            Err(CLOSED_SHEET.to_owned())
        };
    }
    let mut counts = [0_usize; 2];
    for line in &sheets {
        match line.split('|').nth(2) {
            Some("p1") => counts[0] += 1,
            Some("p2") => counts[1] += 1,
            _ => return Err(NO_SIDE.to_owned()),
        }
    }
    if counts.iter().any(|n| *n > 1) {
        return Err(SECOND_SHEET.to_owned());
    }
    let start = lines.iter().position(|l| l == "|start");
    let first_request = lines.iter().position(|l| l.starts_with(REQUEST));
    let last = lines.iter().rposition(|l| is_sheet(l));
    if let Some(last) = last {
        let after_start = start.is_some_and(|s| last > s);
        let after_request = first_request.is_some_and(|r| last > r);
        if after_start || after_request {
            return Err(NOT_BEFORE_PREVIEW.to_owned());
        }
    }
    if let Some(at) = first_request {
        let body = lines
            .get(at)
            .and_then(|l| l.strip_prefix(REQUEST))
            .unwrap_or("");
        let decoded = decode(body)?;
        if decoded.phase == Phase::Preview && counts.iter().filter(|n| **n > 0).count() != 2 {
            return Err(PREVIEW_SHEETS.to_owned());
        }
    }
    Ok(())
}

/// A channel that passed V1 to V4 in batch: the lines and the requests decoded from them.
#[derive(Debug)]
pub struct ValidatedChannel {
    seat: Seat,
    lines: Vec<String>,
    requests: Vec<ValidatedRequest>,
}

impl ValidatedChannel {
    /// `PlayerView::validate`: the only constructor of a validated channel (private fields, no `Default`).
    ///
    /// # Errors
    /// The first [`Refusal`], in the order of `playerChannel`: V1, V2 over the whole channel, then per line V3 and V4.
    pub fn validate(log: &Value, regime: Regime) -> Result<Self, Refusal> {
        let (seat, lines) = envelope(log)?;
        sheet_binding(&lines, regime).map_err(|why| Refusal::new(Rule::V2, None, why))?;
        let token = ValidatorToken::issue();
        let mut requests = Vec::new();
        for (index, line) in lines.iter().enumerate() {
            if secret_of_opponent(line, seat) {
                return Err(Refusal::new(Rule::V3, Some(index), v3_message(seat, line)));
            }
            if let Some(request) = request_line(&token, seat, index, line)? {
                requests.push(request);
            }
        }
        Ok(ValidatedChannel {
            seat,
            lines,
            requests,
        })
    }

    /// Whose channel this is.
    #[must_use]
    pub const fn seat(&self) -> Seat {
        self.seat
    }

    /// The requests of the channel, in order.
    #[must_use]
    pub fn requests(&self) -> &[ValidatedRequest] {
        &self.requests
    }

    /// The core's view over the validated lines.
    #[must_use]
    pub fn view(&self) -> PlayerView<'_, String> {
        PlayerView::new(&ValidatorToken::issue(), self.seat, &self.lines)
    }
}

/// The streaming form: lines are fed in order, each checked as it arrives (V2 where it can be decided, then V3 and
/// V4). It reports the earliest failing line and refuses exactly the channels [`ValidatedChannel::validate`] refuses.
#[derive(Debug)]
pub struct PlayerStream {
    seat: Seat,
    regime: Regime,
    token: ValidatorToken,
    line: usize,
    started: bool,
    request_seen: bool,
    sheets: [bool; 2],
    poisoned: Option<Refusal>,
}

impl PlayerStream {
    /// A stream for the seat of a V1-checked envelope.
    #[must_use]
    pub const fn new(seat: Seat, regime: Regime) -> Self {
        PlayerStream {
            seat,
            regime,
            token: ValidatorToken::issue(),
            line: 0,
            started: false,
            request_seen: false,
            sheets: [false; 2],
            poisoned: None,
        }
    }

    fn sheet_line(&mut self, index: usize, line: &str) -> Result<(), Refusal> {
        if self.regime == Regime::Closed {
            return Err(Refusal::new(Rule::V2, Some(index), CLOSED_SHEET));
        }
        let slot = match line.split('|').nth(2) {
            Some("p1") => 0,
            Some("p2") => 1,
            _ => return Err(Refusal::new(Rule::V2, Some(index), NO_SIDE)),
        };
        if self.sheets.get(slot).copied().unwrap_or(false) {
            return Err(Refusal::new(Rule::V2, Some(index), SECOND_SHEET));
        }
        if self.started || self.request_seen {
            return Err(Refusal::new(Rule::V2, Some(index), NOT_BEFORE_PREVIEW));
        }
        if let Some(seen) = self.sheets.get_mut(slot) {
            *seen = true;
        }
        Ok(())
    }

    /// Check the next line.
    ///
    /// # Errors
    /// A [`Refusal`] naming the line. After a refusal every later feed returns that same refusal.
    pub fn feed(&mut self, line: &str) -> Result<Option<ValidatedRequest>, Refusal> {
        if let Some(refusal) = &self.poisoned {
            return Err(refusal.clone());
        }
        let result = self.check_line(line);
        if let Err(refusal) = &result {
            self.poisoned = Some(refusal.clone());
        }
        result
    }

    fn check_line(&mut self, line: &str) -> Result<Option<ValidatedRequest>, Refusal> {
        let index = self.line;
        self.line += 1;
        if is_sheet(line) {
            self.sheet_line(index, line)?;
        }
        if secret_of_opponent(line, self.seat) {
            return Err(Refusal::new(
                Rule::V3,
                Some(index),
                v3_message(self.seat, line),
            ));
        }
        let request = request_line(&self.token, self.seat, index, line)?;
        if line == "|start" {
            self.started = true;
        }
        if request.is_some() {
            let first = !self.request_seen;
            self.request_seen = true;
            if first && self.regime == Regime::Open {
                let preview = request.is_some_and(|r| r.phase() == Phase::Preview);
                if preview && self.sheets != [true, true] {
                    return Err(Refusal::new(Rule::V2, Some(index), PREVIEW_SHEETS));
                }
            }
        }
        Ok(request)
    }
}

/// The owning streaming form: lines are fed one at a time through a [`PlayerStream`] and kept once accepted, so
/// the loop can hold one seat's channel as it grows and hand the reader a [`PlayerView`] at any request. It mints
/// the view here, in the validator's own file, like [`ValidatedChannel::view`].
#[derive(Debug)]
pub struct SeatStream {
    seat: Seat,
    stream: PlayerStream,
    lines: Vec<String>,
    requests: Vec<ValidatedRequest>,
}

impl SeatStream {
    /// An empty channel of `seat`.
    #[must_use]
    pub const fn new(seat: Seat, regime: Regime) -> Self {
        SeatStream {
            seat,
            stream: PlayerStream::new(seat, regime),
            lines: Vec::new(),
            requests: Vec::new(),
        }
    }

    /// Check and keep the next line; a request line returns its decoding.
    ///
    /// # Errors
    /// A [`Refusal`] naming the line; the refused line is not kept, and every later push repeats the refusal.
    pub fn push(&mut self, line: &str) -> Result<Option<ValidatedRequest>, Refusal> {
        let request = self.stream.feed(line)?;
        self.lines.push(line.to_owned());
        if let Some(request) = request {
            self.requests.push(request);
        }
        Ok(request)
    }

    /// Whose channel this is.
    #[must_use]
    pub const fn seat(&self) -> Seat {
        self.seat
    }

    /// The accepted lines, in order.
    #[must_use]
    pub fn lines(&self) -> &[String] {
        &self.lines
    }

    /// The accepted requests, in order.
    #[must_use]
    pub fn requests(&self) -> &[ValidatedRequest] {
        &self.requests
    }

    /// The core's view over the accepted lines.
    #[must_use]
    pub fn view(&self) -> PlayerView<'_, String> {
        PlayerView::new(&ValidatorToken::issue(), self.seat, &self.lines)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn verdict(schema: &Value, value: &Value) -> Result<(), SchemaFault> {
        check(schema, schema, value)
    }

    #[test]
    fn the_interpreter_reads_the_keyword_subset() {
        let schema = json!({
            "type": "object", "additionalProperties": false, "required": ["a"],
            "properties": {
                "a": {"type": ["string", "boolean"]},
                "n": {"type": "integer", "minimum": 1, "maximum": 5},
                "l": {"type": "array", "items": {"enum": ["x", 1]}},
                "c": {"const": 2},
                "r": {"$ref": "#/$defs/R"}
            },
            "$defs": {"R": {"type": "null"}}
        });
        assert_eq!(
            verdict(
                &schema,
                &json!({"a": "s", "n": 3, "l": ["x", 1], "c": 2.0, "r": null})
            ),
            Ok(())
        );
        assert_eq!(verdict(&schema, &json!({"a": true, "n": 5.0})), Ok(()));
        for bad in [
            json!({}),
            json!({"a": 1}),
            json!({"a": "s", "extra": 1}),
            json!({"a": "s", "n": 0}),
            json!({"a": "s", "n": 6}),
            json!({"a": "s", "n": 1.5}),
            json!({"a": "s", "l": ["y"]}),
            json!({"a": "s", "c": 3}),
            json!({"a": "s", "r": 1}),
            json!([1]),
        ] {
            assert_eq!(verdict(&schema, &bad), Err(SchemaFault::Invalid), "{bad}");
        }
    }

    #[test]
    fn the_interpreter_refuses_what_it_does_not_know() {
        let value = json!({"a": 1});
        for schema in [
            json!({"pattern": "x"}),
            json!({"oneOf": []}),
            json!({"type": "nonsense"}),
            json!({"type": 5}),
            json!({"$ref": "http://elsewhere"}),
            json!({"$ref": "#/$defs/missing"}),
            json!({"$ref": 5}),
            json!({"required": 5}),
            json!({"required": [5]}),
            json!({"properties": 5}),
            json!({"additionalProperties": false}),
            json!({"additionalProperties": {"type": "string"}, "properties": {}}),
            json!({"enum": 5}),
            3.into(),
        ] {
            let outcome = verdict(&schema, &value);
            assert_eq!(outcome, Err(SchemaFault::Unsupported), "{schema}");
        }
        assert_eq!(
            verdict(&json!({"minimum": "x"}), &json!(3)),
            Err(SchemaFault::Unsupported)
        );
        assert_eq!(
            verdict(&json!({"maximum": "x"}), &json!(3)),
            Err(SchemaFault::Unsupported)
        );
        assert_eq!(
            verdict(&json!({"items": {"pattern": "x"}}), &json!([1])),
            Err(SchemaFault::Unsupported)
        );
    }

    #[test]
    fn integers_and_consts_are_exact_like_ajv() {
        let integer = json!({"type": "integer"});
        for ok in [json!(3), json!(3.0), json!(-0.0), json!(1e300)] {
            assert_eq!(verdict(&integer, &ok), Ok(()), "{ok}");
        }
        for bad in [
            json!(1e-17),
            json!(0.5),
            json!(1.000_000_000_000_000_2),
            json!("1"),
        ] {
            assert_eq!(verdict(&integer, &bad), Err(SchemaFault::Invalid), "{bad}");
        }
        let zero = json!({"const": 0});
        assert_eq!(verdict(&zero, &json!(0.0)), Ok(()));
        assert_eq!(verdict(&zero, &json!(1e-17)), Err(SchemaFault::Invalid));
        let one = json!({"const": 1});
        assert_eq!(
            verdict(&one, &json!(0.999_999_999_999_999_9)),
            Err(SchemaFault::Invalid)
        );
        assert_eq!(verdict(&one, &json!(1.0)), Ok(()));
    }

    #[test]
    fn a_stream_stays_refused_after_its_first_refusal() {
        let mut stream = PlayerStream::new(Seat::P1, Regime::Closed);
        let first = stream.feed("|showteam|p1|x").unwrap_err();
        assert_eq!(first.rule, Rule::V2);
        assert_eq!(stream.feed("|turn|1").unwrap_err(), first);
    }

    #[test]
    fn the_embedded_schemas_load() {
        assert!(request_schema().is_object());
        assert!(channel_schema().is_object());
    }

    #[test]
    fn requests_decode_and_hash_without_rqid() {
        let side = json!({"name": "n", "id": "p1", "pokemon": []});
        let with = json!({"wait": true, "side": side, "rqid": 4}).to_string();
        let without = json!({"wait": true, "side": side}).to_string();
        let a = decode(&with).unwrap();
        let b = decode(&without).unwrap();
        assert_eq!(a.hash, b.hash);
        assert_eq!((a.phase, a.side.as_str()), (Phase::Wait, "p1"));
    }

    #[test]
    fn requests_are_refused_for_each_fault() {
        let side = json!({"name": "n", "id": "p1", "pokemon": []});
        assert!(decode("{nope").is_err());
        assert!(decode(&json!({"wait": true, "side": side, "extra": 1}).to_string()).is_err());
        assert!(decode(&json!({"side": side}).to_string()).is_err());
        assert!(
            decode(&json!({"wait": true, "teamPreview": true, "side": side}).to_string()).is_err()
        );
        assert!(decode(&json!({"teamPreview": true, "side": side}).to_string()).is_err());
        assert_eq!(
            decode(&json!({"teamPreview": true, "maxChosenTeamSize": 4, "side": side}).to_string())
                .unwrap()
                .phase,
            Phase::Preview
        );
        assert_eq!(
            decode(&json!({"forceSwitch": [true], "side": side}).to_string())
                .unwrap()
                .phase,
            Phase::ForceSwitch
        );
        assert_eq!(
            decode(&json!({"active": [], "side": side}).to_string())
                .unwrap()
                .phase,
            Phase::Move
        );
    }

    #[test]
    fn a_request_for_the_other_seat_is_a_v4_refusal() {
        let line = format!(
            "|request|{}",
            json!({"wait": true, "side": {"name": "n", "id": "p2", "pokemon": []}})
        );
        let token = ValidatorToken::issue();
        let refusal = request_line(&token, Seat::P1, 3, &line).unwrap_err();
        assert_eq!((refusal.rule, refusal.line), (Rule::V4, Some(3)));
        assert_eq!(refusal.compared_message(), None);
        assert!(
            request_line(&token, Seat::P1, 0, "|move|x")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn rules_and_regimes_have_names() {
        assert_eq!(
            [Rule::V1, Rule::V2, Rule::V3, Rule::V4].map(Rule::name),
            ["V1", "V2", "V3", "V4"]
        );
        assert_eq!(Regime::parse("closed"), Some(Regime::Closed));
        assert_eq!(Regime::parse("open"), Some(Regime::Open));
        assert_eq!(Regime::parse("x"), None);
    }

    #[test]
    fn the_envelope_is_the_player_channel_log() {
        let good = json!({"schema_version": 1, "data_class": "synthetic", "player": "p2", "lines": ["|a"]});
        assert_eq!(envelope(&good).unwrap(), (Seat::P2, vec!["|a".to_owned()]));
        let bad =
            json!({"schema_version": 1, "data_class": "synthetic", "player": "p2", "lines": [1]});
        assert_eq!(envelope(&bad).unwrap_err().rule, Rule::V1);
        assert_eq!(envelope(&json!(null)).unwrap_err().compared_message(), None);
    }

    #[test]
    fn the_streaming_open_regime_decides_sheets_at_the_first_request() {
        let sheet = |side: &str| format!("|showteam|{side}|x");
        let preview = format!(
            "|request|{}",
            json!({"teamPreview": true, "maxChosenTeamSize": 4, "side": {"name": "n", "id": "p1", "pokemon": []}})
        );
        let mut ok = PlayerStream::new(Seat::P1, Regime::Open);
        ok.feed(&sheet("p1")).unwrap();
        ok.feed(&sheet("p2")).unwrap();
        assert!(ok.feed(&preview).unwrap().is_some());
        let mut short = PlayerStream::new(Seat::P1, Regime::Open);
        short.feed(&sheet("p1")).unwrap();
        assert_eq!(short.feed(&preview).unwrap_err().rule, Rule::V2);
        let mut late = PlayerStream::new(Seat::P1, Regime::Open);
        late.feed("|start").unwrap();
        assert_eq!(late.feed(&sheet("p1")).unwrap_err().rule, Rule::V2);
        let mut twice = PlayerStream::new(Seat::P1, Regime::Open);
        twice.feed(&sheet("p1")).unwrap();
        assert_eq!(
            twice.feed(&sheet("p1")).unwrap_err().compared_message(),
            Some(SECOND_SHEET)
        );
        let mut nameless = PlayerStream::new(Seat::P1, Regime::Open);
        assert_eq!(
            nameless.feed("|showteam").unwrap_err().compared_message(),
            Some(NO_SIDE)
        );
        let mut closed = PlayerStream::new(Seat::P1, Regime::Closed);
        assert_eq!(
            closed.feed(&sheet("p1")).unwrap_err().compared_message(),
            Some(CLOSED_SHEET)
        );
    }
}
