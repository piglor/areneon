//! The real [`View`] and [`Assumer`] of the native `damage-aware@v3` port (ADR-032 step L4b-2b, #1588): what `damageView` and
//! `buildAssumedSet` of the TypeScript actor read, over the native observation crates.
//!
//! * [`SeatReader`] feeds one seat's validated channel ([`SeatChannel`]: the loop's only source of a seat's lines) to the public-view
//!   reader of `areneon-observe-core`, and gives, at each request, the reader's state as the reference's `snapshot()` JSON (the
//!   state the bit-equality gate holds equal to the TypeScript reader), the request being answered, the facts the assumed-set machine
//!   reads and whether a line fed since the last decision was flagged.
//! * [`ObservedView`] reads the own actives of that request as probe combatants (the player's own request and own team), the opposing
//!   positions' public facts and the declared field. Nothing of the opponent beyond its public state is an input.
//! * [`ObservedAssumer`] drives the assumed-set round machine of `areneon-observe-core` for one opposing Pokemon, asking the
//!   legality cache for the validator's verdict of each set and nothing else.
//! * [`DamageAwareSeat`] is one game's seat: the reader, the scorer's counts and the probe session, and `decide` answers one request.
//!
//! No game rule is written here. Names and ids come from the engine's exported tables (`SeatTables`), the validator's verdicts from
//! the cache, every number from the probe. The reader's state is taken through its JSON writer, which costs a serialisation per
//! decision; typed accessors would remove it and are a performance step, not a correctness one.

#![allow(clippy::pedantic)]

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

use areneon_observe::assumed_driver::{AssumedFiles, AssumedTables};
use areneon_observe::cache::{LegalityCache, Source, Verdict};
use areneon_observe::jcs::canonicalize;
use areneon_observe::public_driver::{DATA_FILE, refused_before_reading, with_request};
use areneon_observe_core::CoreError;
use areneon_observe_core::assumed::{Answer, Ask, Machine, MonFacts};
use areneon_observe_core::json::JsonWriter;
use areneon_observe_core::line::Line;
use areneon_observe_core::player_view::Seat;
use areneon_observe_core::public::{POSITIONS, PublicData, PublicReader, VolatileCopy};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::active;
use crate::damage_aware::{Actor, Counts, Decision, Defect, Move, Phase, Revealed, Scoring};
use crate::native_port::{
    AssumeFail, Assumed, Assumer, Field, Fighter, FoeMon, HpRounding, NativePort, Probe, Session,
    View,
};
use crate::seat_log::SeatChannel;

/// The exported tables of the format (species, items, moves, terrains), relative to the repository root.
fn engine_data_file() -> Result<String, ObservedError> {
    active::engine_data_file().map_err(ObservedError::Data)
}

/// The committed volatile-copy table the public-state wrapper adds to the reader's data.
fn volatile_copy_file() -> Result<String, ObservedError> {
    Ok(format!(
        "ml/areneon_ml/reducer/data/volatile-copy.{}.json",
        active::format_id().map_err(ObservedError::Data)?
    ))
}
/// The reviewed record of the baseline this port plays: its weights and hit-point rounding.
pub const BASELINE_FILE: &str = "config/baselines/damage-aware.v3.json";

/// Why a seat could not read a request.
#[derive(Debug)]
pub enum ObservedError {
    /// A table or record is missing or of another shape.
    Data(String),
    /// The reader refused a line or the request is not one the baseline knows.
    Reader(String),
}

impl fmt::Display for ObservedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Data(why) => write!(f, "observed data: {why}"),
            Self::Reader(why) => write!(f, "observed reader: {why}"),
        }
    }
}

impl std::error::Error for ObservedError {}

/// What a seat's decision can end in besides a choice: a defect of the run.
#[derive(Debug)]
pub enum SeatError {
    Observed(ObservedError),
    Defect(Defect),
}

impl fmt::Display for SeatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Observed(error) => fmt::Display::fmt(error, f),
            Self::Defect(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for SeatError {}

impl From<ObservedError> for SeatError {
    fn from(value: ObservedError) -> Self {
        Self::Observed(value)
    }
}

impl From<Defect> for SeatError {
    fn from(value: Defect) -> Self {
        Self::Defect(value)
    }
}

/// An id as the engine writes it: lower case letters and digits only (`toID`).
#[must_use]
pub fn to_id(text: &str) -> String {
    text.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn leak_strings(list: Vec<String>) -> &'static [&'static str] {
    let leaked: Vec<&'static str> = list
        .into_iter()
        .map(|text| &*Box::leak(text.into_boxed_str()))
        .collect();
    Box::leak(leaked.into_boxed_slice())
}

fn strings(value: &Value, what: &str) -> Result<Vec<String>, ObservedError> {
    value
        .as_array()
        .ok_or_else(|| ObservedError::Data(format!("{what} is not a list")))?
        .iter()
        .map(|item| {
            item.as_str()
                .map(str::to_owned)
                .ok_or_else(|| ObservedError::Data(format!("{what} holds a non-string")))
        })
        .collect()
}

fn read_json(root: &Path, file: &str) -> Result<Value, ObservedError> {
    let text = fs::read_to_string(root.join(file))
        .map_err(|e| ObservedError::Data(format!("{file}: {e}")))?;
    serde_json::from_str(&text).map_err(|e| ObservedError::Data(format!("{file}: {e}")))
}

/// One hash over the tables a seat reads under `root` and the mechanics config at `mechanics`: SHA-256 of the canonical JSON of
/// each table's SHA-256 by its name. `seatTablesSha256` of `packages/team-dataset/src/differential-native-seat.ts` gives the same.
///
/// # Errors
/// A table cannot be read, or the format's files cannot be named.
pub fn seat_tables_sha256(root: &Path, mechanics: &Path) -> Result<String, ObservedError> {
    let assumed = AssumedFiles::active(root).map_err(|e| ObservedError::Data(e.to_string()))?;
    let cosmetic = active::fixture_file("cosmetic-forms.json").map_err(ObservedError::Data)?;
    let sha256 = |bytes: &[u8]| -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    };
    let mut tables = serde_json::Map::new();
    for (name, file) in [
        ("assumed_config", root.join(assumed.config)),
        ("assumed_names", root.join(assumed.names)),
        ("baseline", root.join(BASELINE_FILE)),
        ("cosmetic_forms", root.join(cosmetic)),
        ("engine_data", root.join(engine_data_file()?)),
        ("mechanics", mechanics.to_path_buf()),
        ("reader_names", root.join(DATA_FILE)),
        ("team_vocabulary", root.join(assumed.vocabulary)),
        ("volatile_copy", root.join(volatile_copy_file()?)),
    ] {
        let bytes =
            fs::read(&file).map_err(|e| ObservedError::Data(format!("{}: {e}", file.display())))?;
        tables.insert(name.to_owned(), Value::String(sha256(&bytes)));
    }
    let text =
        canonicalize(&Value::Object(tables)).map_err(|e| ObservedError::Data(format!("{e:?}")))?;
    Ok(sha256(text.as_bytes()))
}

fn table_of(
    value: &Value,
    what: &str,
    each: impl Fn(&Value) -> Option<(String, String)>,
) -> Result<HashMap<String, String>, ObservedError> {
    value
        .as_array()
        .ok_or_else(|| ObservedError::Data(format!("{what} is not a list")))?
        .iter()
        .map(|entry| {
            each(entry).ok_or_else(|| ObservedError::Data(format!("{what} holds a bad entry")))
        })
        .collect()
}

fn pair(entry: &Value, key: &str, value: &str) -> Option<(String, String)> {
    Some((
        entry.get(key)?.as_str()?.to_owned(),
        entry.get(value)?.as_str()?.to_owned(),
    ))
}

/// Everything a seat reads that does not change from game to game: the reader's reviewed data, the assumed-set tables, the engine's
/// exported names and the record's weights. Built once per run; the reader's data is leaked for the run's life (it is a few kilobytes
/// of reviewed ids that every reader borrows).
pub struct SeatTables {
    public: &'static PublicData<'static>,
    proto_names: Vec<String>,
    assumed: AssumedTables,
    /// Species id to its name and its base species' id; a cosmetic form, which the engine data has no row for, has its id as its name.
    species: HashMap<String, (String, String)>,
    /// Item id to name.
    items: HashMap<String, String>,
    /// Move id to category.
    moves: HashMap<String, String>,
    terrains: HashSet<String>,
    scoring: Scoring,
    rounding: HpRounding,
    epsilon_ppm: u64,
}

/// The tables of this process: loaded once (the reader's reviewed data is leaked for the life of the process, so a second load would
/// leak it again).
static SHARED: OnceLock<SeatTables> = OnceLock::new();

/// The stack a build thread has: the public reader and the assumed-set machine are large fixed-capacity values that are built before
/// they can be boxed, and a caller's thread (a worker of the loop) may have the default 2 MB.
const BUILD_STACK: usize = 32 << 20;

/// Run `build` on a thread with a stack of its own and give its result back.
pub(crate) fn on_big_stack<R: Send>(build: impl FnOnce() -> R + Send) -> Result<R, String> {
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(BUILD_STACK)
            .spawn_scoped(scope, build)
            .map_err(|e| format!("a build thread could not start: {e}"))?
            .join()
            .map_err(|_| "a build thread panicked".to_owned())
    })
}

impl SeatTables {
    /// The tables of this process, read under the repository `root` on the first call; later calls return the same tables whatever
    /// `root` they are given (a process has one repository).
    ///
    /// # Errors
    /// The first call: a file is missing or not of the shape the tables have.
    pub fn shared(root: &Path) -> Result<&'static Self, ObservedError> {
        if let Some(tables) = SHARED.get() {
            return Ok(tables);
        }
        let loaded = Self::load(root)?;
        Ok(SHARED.get_or_init(|| loaded))
    }

    /// Read the tables under the repository `root`. Leaks the reader's reviewed data: use [`SeatTables::shared`].
    ///
    /// # Errors
    /// A file is missing or not of the shape the tables have.
    fn load(root: &Path) -> Result<Self, ObservedError> {
        let engine = read_json(root, &engine_data_file()?)?;
        let copy = read_json(root, &volatile_copy_file()?)?;
        let names = read_json(root, DATA_FILE)?;
        let baseline = read_json(root, BASELINE_FILE)?;
        let assumed = AssumedTables::load(root).map_err(|e| ObservedError::Data(e.to_string()))?;
        // As the wrapper of the reference's reader: a cosmetic form is known by its base species.
        let forms_file =
            active::fixture_file("cosmetic-forms.json").map_err(ObservedError::Data)?;
        let forms: Vec<(String, String)> = read_json(root, &forms_file)?["forms"]
            .as_object()
            .ok_or_else(|| ObservedError::Data("the cosmetic forms are not an object".to_owned()))?
            .iter()
            .map(|(form, base)| Some((form.clone(), base.as_str()?.to_owned())))
            .collect::<Option<_>>()
            .ok_or_else(|| ObservedError::Data("a cosmetic form is bad".to_owned()))?;
        let leaked: Vec<(&'static str, &'static str)> = forms
            .iter()
            .map(|(form, base)| (&*form.clone().leak(), &*base.clone().leak()))
            .collect();
        let public: &'static PublicData<'static> = Box::leak(Box::new(PublicData {
            species: Box::leak(leaked.into_boxed_slice()),
            terrains: &[],
            volatile_copy: Some(VolatileCopy {
                not_copied: leak_strings(strings(&copy["not_copied"], "not_copied")?),
                shed_tail_copies: leak_strings(strings(
                    &copy["shed_tail_copies"],
                    "shed_tail_copies",
                )?),
            }),
        }));
        let mut species = HashMap::new();
        for entry in engine["species"]
            .as_array()
            .ok_or_else(|| ObservedError::Data("species is not a list".to_owned()))?
        {
            let id = entry["id"].as_str();
            let name = entry["name"].as_str();
            let base = entry["base_species"].as_str();
            let (Some(id), Some(name), Some(base)) = (id, name, base) else {
                return Err(ObservedError::Data("a species entry is bad".to_owned()));
            };
            species.insert(id.to_owned(), (name.to_owned(), base.to_owned()));
        }
        for (form, base) in forms {
            species.entry(form.clone()).or_insert((form, base));
        }
        let terrains = engine["terrains"]
            .as_array()
            .ok_or_else(|| ObservedError::Data("terrains is not a list".to_owned()))?
            .iter()
            .filter_map(|entry| entry["id"].as_str().map(str::to_owned))
            .collect();
        let rounding = match baseline["hp_rounding"].as_str() {
            Some("floor") => HpRounding::Floor,
            Some("ceil") => HpRounding::Ceil,
            Some("nearest") => HpRounding::Nearest,
            _ => return Err(ObservedError::Data("hp_rounding is unknown".to_owned())),
        };
        let weight = |key: &str| {
            baseline["scoring"][key]
                .as_i64()
                .ok_or_else(|| ObservedError::Data(format!("scoring.{key} is missing")))
        };
        Ok(Self {
            public,
            proto_names: strings(&names["object_prototype_names"], "object_prototype_names")?,
            assumed,
            species,
            items: table_of(&engine["items"], "items", |e| pair(e, "id", "name"))?,
            moves: table_of(&engine["moves"], "moves", |e| pair(e, "id", "category"))?,
            terrains,
            scoring: Scoring {
                ko_weight_ppm: weight("ko_weight_ppm")?,
                turn_order_discount_ppm: weight("turn_order_discount_ppm")?,
                crit_weight_ppm: weight("crit_weight_ppm")?,
            },
            rounding,
            epsilon_ppm: baseline["epsilon_ppm"]
                .as_u64()
                .ok_or_else(|| ObservedError::Data("epsilon_ppm is missing".to_owned()))?,
        })
    }

    /// The assumed-set tables, whose format and pin key the legality cache.
    #[must_use]
    pub const fn assumed(&self) -> &AssumedTables {
        &self.assumed
    }

    /// The record's weights.
    #[must_use]
    pub const fn scoring(&self) -> Scoring {
        self.scoring
    }

    /// The record's hit-point rounding.
    #[must_use]
    pub const fn rounding(&self) -> HpRounding {
        self.rounding
    }

    /// The record's epsilon (0 for evaluation).
    #[must_use]
    pub const fn epsilon_ppm(&self) -> u64 {
        self.epsilon_ppm
    }

    /// The name of the item `id` (the engine gives an unknown id back).
    fn item_name<'a>(&'a self, id: &'a str) -> &'a str {
        self.items.get(id).map_or(id, String::as_str)
    }

    /// The name of the base species of the species called `name`.
    fn base_species_name<'a>(&'a self, name: &'a str) -> &'a str {
        self.species
            .get(&to_id(name))
            .and_then(|(_, base)| self.species.get(base))
            .map_or(name, |(base_name, _)| base_name.as_str())
    }

    /// The move is known to the engine and is not a Status move.
    fn damaging(&self, id: &str) -> bool {
        self.moves
            .get(id)
            .is_some_and(|category| category != "Status")
    }

    fn status_move(&self, id: &str) -> bool {
        self.moves
            .get(id)
            .is_some_and(|category| category == "Status")
    }
}

/// One decision's reading of the seat: the reader's state, the request being answered and the facts of the opposing actives.
pub struct Observation {
    state: Value,
    request: Value,
    /// By position letter (`a` is 0): the opposing Pokemon's roster index and what the assumed-set machine reads of it.
    foes: Vec<(usize, MonFacts)>,
    /// A line fed since the last decision was flagged.
    pub flagged: bool,
}

impl Observation {
    /// The request being answered.
    #[must_use]
    pub const fn request(&self) -> &Value {
        &self.request
    }

    /// The reader's state (the TypeScript reader's `PublicState`).
    #[must_use]
    pub const fn state(&self) -> &Value {
        &self.state
    }

    /// What kind of request this is, in the order the engine's request decoder tells them apart.
    #[must_use]
    pub fn phase(&self) -> Phase {
        phase_of(&self.request)
    }
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        _ => true,
    }
}

/// The phase of a request body: wait, team preview, forced switch, then move.
#[must_use]
pub fn phase_of(request: &Value) -> Phase {
    if truthy(&request["wait"]) {
        Phase::Other
    } else if truthy(&request["teamPreview"]) {
        Phase::Preview
    } else if request.get("forceSwitch").is_some() {
        Phase::Other
    } else if request.get("active").is_some() {
        Phase::Move
    } else {
        Phase::Other
    }
}

/// The state of a reader, as the reference's record has it.
pub(crate) fn state_json(reader: &PublicReader<'_>) -> Result<Value, String> {
    let mut text = String::new();
    let mut writer = JsonWriter::new(&mut text);
    reader
        .write_state(&mut writer)
        .map_err(|e| format!("the state could not be written ({e:?})"))?;
    writer
        .finish()
        .map_err(|e| format!("the state could not be written ({e:?})"))?;
    serde_json::from_str(&text).map_err(|e| e.to_string())
}

/// One seat's reader over its channel.
pub struct SeatReader {
    reader: Box<PublicReader<'static>>,
    seat: &'static str,
    fed: usize,
    request: Option<Value>,
}

impl SeatReader {
    /// A reader for `seat`.
    ///
    /// # Errors
    /// The seat is not one the reader takes.
    pub fn new(tables: &SeatTables, seat: Seat) -> Result<Self, ObservedError> {
        let player = match seat {
            Seat::P1 => 0,
            Seat::P2 => 1,
        };
        let data = tables.public;
        // built on a stack of its own and boxed there: no caller needs a big stack
        let reader = on_big_stack(|| PublicReader::new(player, data).map(Box::new))
            .map_err(ObservedError::Reader)?
            .map_err(|_| ObservedError::Reader("the reader takes no such seat".to_owned()))?;
        Ok(Self {
            reader,
            seat: seat.name(),
            fed: 0,
            request: None,
        })
    }

    /// The number of lines fed.
    #[must_use]
    pub const fn fed(&self) -> usize {
        self.fed
    }

    fn flag_count(&self) -> usize {
        self.reader.flags().count()
    }

    fn feed_line(&mut self, tables: &SeatTables, line: &str) -> Result<(), ObservedError> {
        if let Some(why) = refused_before_reading(line, &tables.proto_names) {
            return Err(ObservedError::Reader(why.to_owned()));
        }
        let seat = self.seat;
        let fed = if Line::new(line).kind() == Some("request") {
            let body = Line::new(line).rest().unwrap_or("");
            self.request = serde_json::from_str::<Value>(body)
                .ok()
                .filter(Value::is_object);
            let reader = &mut self.reader;
            with_request(seat, body, |input| reader.feed(line, Some(&input))).map_err(|why| {
                ObservedError::Reader(format!("a request shape the reader cannot take ({why})"))
            })?
        } else {
            self.reader.feed(line, None)
        };
        match fed {
            Ok(()) => {
                self.fed += 1;
                Ok(())
            }
            Err(CoreError::Overflow(field)) => Err(ObservedError::Reader(format!(
                "a fixed capacity of the reader was exceeded ({})",
                field.name()
            ))),
            Err(_) => Err(ObservedError::Reader(
                "the reader could not take a line".to_owned(),
            )),
        }
    }

    /// Feed the lines of `channel` up to the first `upto` and read the request they end in.
    ///
    /// # Errors
    /// The reader refused a line, `upto` is behind the lines already fed or past the channel, or the last line is not a request.
    pub fn observe(
        &mut self,
        tables: &SeatTables,
        channel: &SeatChannel,
        upto: usize,
    ) -> Result<Observation, ObservedError> {
        let lines = channel.lines();
        if upto < self.fed || upto > lines.len() {
            return Err(ObservedError::Reader(
                "a seat reads one channel forward only".to_owned(),
            ));
        }
        let before = self.flag_count();
        for line in lines.get(self.fed..upto).unwrap_or(&[]) {
            self.feed_line(tables, line)?;
        }
        let flagged = self.flag_count() > before;
        let last = upto
            .checked_sub(1)
            .and_then(|at| lines.get(at))
            .is_some_and(|line| line.starts_with("|request|"));
        let request = match (&self.request, last) {
            (Some(request), true) => request.clone(),
            _ => {
                return Err(ObservedError::Reader(
                    "the channel does not end in a request".to_owned(),
                ));
            }
        };
        let state = state_json(&self.reader).map_err(ObservedError::Reader)?;
        let mut foes = Vec::new();
        for position in 0..POSITIONS {
            let letter = char::from(b'a'.saturating_add(u8::try_from(position).unwrap_or(0)));
            let index = state["opponent"]["slots"][letter.to_string()]
                .as_u64()
                .and_then(|i| usize::try_from(i).ok());
            if let (Some(index), Some(mon)) = (index, self.reader.opponent_active(position)) {
                foes.push((index, mon));
            }
        }
        Ok(Observation {
            state,
            request,
            foes,
            flagged,
        })
    }
}

/// The legality cache and its source, shared by the view (the own sets' pastes) and the assumer (the assumed sets).
pub struct Legality<'a> {
    pub cache: &'a mut LegalityCache,
    pub source: &'a mut dyn Source,
}

impl Legality<'_> {
    fn resolve(&mut self, set: &Value) -> Result<areneon_observe::cache::Outcome, String> {
        let outcomes = self
            .cache
            .resolve_batch(std::slice::from_ref(set), &mut *self.source)
            .map_err(|e| format!("legality: {e}"))?;
        outcomes
            .into_iter()
            .next()
            .ok_or_else(|| "legality: no outcome for a set".to_owned())
    }
}

fn defect<T>(message: &str) -> Result<T, Defect> {
    Err(Defect(message.to_string()))
}

fn array<'v>(value: &'v Value, what: &str) -> Result<&'v Vec<Value>, Defect> {
    value
        .as_array()
        .ok_or_else(|| Defect(format!("{what} is not an array")))
}

/// `(hit points, maximum, status)` of a request condition (`^(\d+)(?:/(\d+))?(?: ([a-z]+))?$`).
fn parse_condition(text: &str) -> Option<(i64, Option<i64>, Option<&str>)> {
    let (head, status) = match text.split_once(' ') {
        Some((head, status)) => (head, Some(status)),
        None => (text, None),
    };
    if status.is_some_and(|s| s.is_empty() || !s.bytes().all(|b| b.is_ascii_lowercase())) {
        return None;
    }
    let number = |digits: &str| {
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        digits.parse::<i64>().ok()
    };
    match head.split_once('/') {
        Some((hp, max)) => Some((number(hp)?, Some(number(max)?), status)),
        None => Some((number(head)?, None, status)),
    }
}

/// The own actives of the request as probe combatants, the opposing positions' public facts and the declared field.
pub struct ObservedView<'s, 'a> {
    tables: &'s SeatTables,
    observation: &'s Observation,
    team: &'s [Value],
    legality: &'s RefCell<Legality<'a>>,
}

impl<'s, 'a> ObservedView<'s, 'a> {
    #[must_use]
    pub const fn new(
        tables: &'s SeatTables,
        observation: &'s Observation,
        team: &'s [Value],
        legality: &'s RefCell<Legality<'a>>,
    ) -> Self {
        Self {
            tables,
            observation,
            team,
            legality,
        }
    }

    /// `ownSlot`: the own Pokemon at index `slot` of the request's `side.pokemon`, from its own request and own team.
    fn own_slot(&self, slot: usize) -> Result<Fighter, crate::damage_aware::Fail> {
        let request = &self.observation.request;
        let pokemon = array(&request["side"]["pokemon"], "side.pokemon")?;
        let mon = pokemon
            .get(slot)
            .filter(|m| m.is_object())
            .ok_or_else(|| Defect("an active Pokemon is not an object".to_string()))?;
        let ident = mon["ident"]
            .as_str()
            .ok_or_else(|| Defect("ident is not a string".to_string()))?;
        let at = ident.find(": ").map_or(1, |i| i + 2);
        let name = ident
            .get(at..)
            .ok_or_else(|| Defect("an ident has no name".to_string()))?;
        let matches: Vec<&Value> = self
            .team
            .iter()
            .filter(|set| {
                let nick = set["name"].as_str().unwrap_or("");
                let species = set["species"].as_str().unwrap_or("");
                let base = self.tables.base_species_name(species);
                name == nick
                    || (nick.is_empty() && name == species)
                    || (name.is_empty() && !nick.is_empty())
                    || name == base
            })
            .collect();
        let [matched] = matches.as_slice() else {
            return defect::<Fighter>(
                "an own Pokemon matches no set, or more than one, of the team as brought",
            )
            .map_err(Into::into);
        };
        let shown = array(&self.observation.state["own"]["roster"], "own roster")?
            .iter()
            .find(|candidate| candidate["name"].as_str() == Some(name))
            .ok_or(crate::damage_aware::Fail::ReaderGap)?;
        let condition = mon["condition"]
            .as_str()
            .ok_or_else(|| Defect("condition is not a string".to_string()))?;
        let Some((hp, max, status)) = parse_condition(condition) else {
            return defect::<Fighter>(
                "an own Pokemon's condition has a shape the baseline does not know",
            )
            .map_err(Into::into);
        };
        let item = mon["item"]
            .as_str()
            .ok_or_else(|| Defect("item is not a string".to_string()))?;
        let mut set = (*matched).clone();
        let object = set
            .as_object_mut()
            .ok_or_else(|| Defect("a team set is not an object".to_string()))?;
        object.insert(
            "item".to_owned(),
            Value::String(if item.is_empty() {
                String::new()
            } else {
                self.tables.item_name(item).to_owned()
            }),
        );
        let outcome = self.legality.borrow_mut().resolve(&set).map_err(Defect)?;
        let paste = match (outcome.verdict, outcome.paste) {
            (Verdict::Legal, Some(paste)) => paste,
            _ => return defect::<Fighter>("an own set has no canonical paste").map_err(Into::into),
        };
        let stage = |key: &str| shown["boosts"][key].as_i64().unwrap_or(0);
        Ok(Fighter {
            paste,
            hp: match max {
                Some(max) if max != hp => Some(hp),
                _ => None,
            },
            status: status
                .filter(|status| *status != "fnt")
                .map(ToString::to_string),
            boosts: [
                stage("atk"),
                stage("def"),
                stage("spa"),
                stage("spd"),
                stage("spe"),
            ],
            mega: shown["mega"].as_bool().unwrap_or(false),
            ability: None,
        })
    }
}

impl View for ObservedView<'_, '_> {
    fn own(&mut self) -> Result<Vec<Fighter>, crate::damage_aware::Fail> {
        let active = array(&self.observation.request["active"], "active")?;
        (0..active.len()).map(|slot| self.own_slot(slot)).collect()
    }

    fn foe_slots(&mut self) -> Vec<Option<FoeMon>> {
        let state = &self.observation.state["opponent"];
        let mut letters: Vec<&String> = state["slots"]
            .as_object()
            .map(|slots| slots.keys().collect())
            .unwrap_or_default();
        letters.sort();
        letters
            .into_iter()
            .map(|letter| {
                let index = state["slots"][letter.as_str()]
                    .as_u64()
                    .and_then(|i| usize::try_from(i).ok())?;
                let mon = state["roster"].get(index)?;
                let stage = |key: &str| mon["boosts"][key].as_i64().unwrap_or(0);
                Some(FoeMon {
                    roster: index,
                    fainted: mon["fainted"].as_bool().unwrap_or(false),
                    status: mon["status"].as_str().map(ToString::to_string),
                    boosts: [
                        stage("atk"),
                        stage("def"),
                        stage("spa"),
                        stage("spd"),
                        stage("spe"),
                    ],
                    ability_known: mon["ability"].as_str().is_some(),
                })
            })
            .collect()
    }

    fn field(&self, attacker_is_own: bool) -> Field {
        let state = &self.observation.state;
        let (first, second) = if attacker_is_own {
            (&state["own"], &state["opponent"])
        } else {
            (&state["opponent"], &state["own"])
        };
        let side = |side: &Value| {
            let has = |id: &str| side["conditions"].get(id).is_some();
            [
                has("auroraveil"),
                has("lightscreen"),
                has("reflect"),
                has("tailwind"),
            ]
        };
        let conditions: Vec<&str> = state["field_conditions"]
            .as_array()
            .map(|list| list.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let terrain = state["terrain"]
            .as_str()
            .or_else(|| {
                conditions
                    .iter()
                    .copied()
                    .find(|id| self.tables.terrains.contains(*id))
            })
            .map(ToString::to_string);
        Field {
            weather: state["weather"].as_str().map(ToString::to_string),
            terrain,
            trick_room: conditions.contains(&"trickroom"),
            sides: [side(first), side(second)],
        }
    }
}

/// `buildAssumedSet` for one opposing Pokemon: the round machine over the legality cache.
pub struct ObservedAssumer<'s, 'a> {
    tables: &'s SeatTables,
    foes: &'s [(usize, MonFacts)],
    legality: &'s RefCell<Legality<'a>>,
}

impl<'s, 'a> ObservedAssumer<'s, 'a> {
    #[must_use]
    pub fn new(
        tables: &'s SeatTables,
        observation: &'s Observation,
        legality: &'s RefCell<Legality<'a>>,
    ) -> Self {
        Self {
            tables,
            foes: &observation.foes,
            legality,
        }
    }
}

fn machine_defect(what: impl fmt::Display) -> AssumeFail {
    AssumeFail::Defect(Defect(format!("assumed set: {what}")))
}

fn render(
    write: impl FnOnce(
        &mut JsonWriter<'_, String>,
    ) -> Result<(), areneon_observe_core::json::WriteError>,
) -> Result<Value, AssumeFail> {
    let mut text = String::new();
    {
        let mut writer = JsonWriter::new(&mut text);
        write(&mut writer).map_err(machine_defect_write)?;
        writer.finish().map_err(machine_defect_write)?;
    }
    serde_json::from_str(&text).map_err(machine_defect)
}

fn machine_defect_write(error: areneon_observe_core::json::WriteError) -> AssumeFail {
    machine_defect(format!("a writer refused ({error:?})"))
}

impl Assumer for ObservedAssumer<'_, '_> {
    fn assume(&mut self, roster: usize, ruled_out: &[String]) -> Result<Assumed, AssumeFail> {
        let Some((_, mon)) = self.foes.iter().find(|(index, _)| *index == roster) else {
            return Err(machine_defect(
                "the Pokemon is not an opposing active of this request",
            ));
        };
        self.tables.assumed.with(|data| {
            // the machine's fixed-capacity tables are large: built on a stack of its own and kept on the heap
            let mut machine =
                on_big_stack(|| Box::new(Machine::new(data, mon))).map_err(machine_defect)?;
            let mut ask = machine.resume(Answer::Start).map_err(machine_defect)?;
            let mut declared = 0;
            loop {
                match ask {
                    Ask::Legality => {
                        let set = render(|w| machine.write_pre(w))?;
                        let outcome = self
                            .legality
                            .borrow_mut()
                            .resolve(&set)
                            .map_err(machine_defect)?;
                        ask = machine
                            .resume(Answer::Legality {
                                legal: outcome.verdict == Verdict::Legal,
                                round_trip_ok: outcome.round_trip_ok,
                                paste: outcome.paste.as_deref().unwrap_or(""),
                            })
                            .map_err(machine_defect)?;
                    }
                    Ask::Declared => {
                        // the port asks the probe whether the public status blocks this set; it tells the abilities it ruled out
                        let blocked = declared < ruled_out.len();
                        declared += 1;
                        ask = machine
                            .resume(Answer::Declared(blocked))
                            .map_err(machine_defect)?;
                    }
                    Ask::Done => break,
                }
            }
            if machine.refusal().is_some() {
                return Err(AssumeFail::NoSet);
            }
            let result = render(|w| machine.write_result("", w))?;
            let revealed: Vec<Revealed> = result["revealed_moves"]
                .as_array()
                .ok_or_else(|| machine_defect("a result has no revealed moves"))?
                .iter()
                .filter_map(Value::as_str)
                .map(|id| Revealed {
                    id: id.to_owned(),
                    status: self.tables.status_move(id),
                })
                .collect();
            let first_move = revealed
                .first()
                .map(|r| r.id.clone())
                .or_else(|| {
                    result["filler_moves"]
                        .get(0)
                        .and_then(Value::as_str)
                        .map(ToString::to_string)
                })
                .ok_or_else(|| machine_defect("a set has no first move"))?;
            Ok(Assumed {
                paste: result["paste"]
                    .as_str()
                    .ok_or_else(|| machine_defect("a result has no paste"))?
                    .to_owned(),
                revealed,
                first_move,
                ability: result["set"]["ability"]
                    .as_str()
                    .ok_or_else(|| machine_defect("a result has no ability"))?
                    .to_owned(),
                shown_hp_percent: result["shown_hp_percent"].as_i64(),
                mega: result["mega"].as_bool().unwrap_or(false),
            })
        })
    }
}

/// The own actives' moves of a request, by request slot (`TraceMove` of the TypeScript actor).
///
/// # Errors
/// The request's `active` is not of the shape the baseline reads.
pub fn active_moves(tables: &SeatTables, request: &Value) -> Result<Vec<Vec<Move>>, Defect> {
    let mut out = Vec::new();
    for entry in array(&request["active"], "active")? {
        let mut moves = Vec::new();
        for item in array(&entry["moves"], "moves")? {
            let id = item["id"]
                .as_str()
                .ok_or_else(|| Defect("a move id is not a string".to_string()))?;
            moves.push(Move {
                id: id.to_owned(),
                target: item["target"].as_str().map(ToString::to_string),
                damaging: tables.damaging(id),
            });
        }
        out.push(moves);
    }
    Ok(out)
}

/// One game's damage-aware seat: its reader, the scorer's counts and the probe's session.
pub struct DamageAwareSeat<'t, P> {
    tables: &'t SeatTables,
    reader: SeatReader,
    actor: Actor,
    session: Session<P>,
    team: Vec<Value>,
}

impl<'t, P: Probe> DamageAwareSeat<'t, P> {
    /// A seat of one game. `team` is the player's own team as brought (the engine's `PokemonSet` objects).
    ///
    /// # Errors
    /// The seat is not one the reader takes, or the record asks for a stream the seat has no seed for.
    pub fn new(
        tables: &'t SeatTables,
        seat: Seat,
        team: Vec<Value>,
        probe: P,
    ) -> Result<Self, SeatError> {
        Ok(Self {
            tables,
            reader: SeatReader::new(tables, seat)?,
            actor: Actor::new(tables.scoring, tables.epsilon_ppm, None)?,
            session: Session::new(probe),
            team,
        })
    }

    /// The nine counts so far.
    #[must_use]
    pub const fn counts(&self) -> &Counts {
        self.actor.counts()
    }

    /// The probe session, for the probe's own counts.
    #[must_use]
    pub const fn session(&self) -> &Session<P> {
        &self.session
    }

    /// Feed the seat's reader the lines of `channel` up to the first `upto` and read the request they end in.
    ///
    /// # Errors
    /// The reader refused a line, or the channel does not end in a request at `upto`.
    pub fn observe(
        &mut self,
        channel: &SeatChannel,
        upto: usize,
    ) -> Result<Observation, SeatError> {
        Ok(self.reader.observe(self.tables, channel, upto)?)
    }

    /// Answer the request `channel` ends in at its first `upto` lines. `choices` are the legal set's non-pending candidates in
    /// canonical order and `pending` its pending ones.
    ///
    /// # Errors
    /// A defect of the run: a line or request the reader cannot take, or a shape the baseline does not know.
    pub fn decide(
        &mut self,
        channel: &SeatChannel,
        upto: usize,
        choices: &[String],
        pending: &[String],
        cache: &mut LegalityCache,
        source: &mut dyn Source,
    ) -> Result<String, SeatError> {
        let observation = self.observe(channel, upto)?;
        let legality = RefCell::new(Legality { cache, source });
        self.decide_with(&observation, choices, pending, &legality, |assumer| {
            Box::new(assumer)
        })
    }

    /// `decide` over an observation already made, with the assumer wrapped by `wrap` (a test seam: the leak control wraps it).
    ///
    /// # Errors
    /// As [`DamageAwareSeat::decide`].
    pub fn decide_with<'l>(
        &mut self,
        observation: &Observation,
        choices: &[String],
        pending: &[String],
        legality: &RefCell<Legality<'l>>,
        wrap: impl for<'x> FnOnce(ObservedAssumer<'x, 'l>) -> Box<dyn Assumer + 'x>,
    ) -> Result<String, SeatError> {
        let active = if observation.phase() == Phase::Move {
            active_moves(self.tables, &observation.request)?
        } else {
            Vec::new()
        };
        let decision = Decision {
            phase: observation.phase(),
            choices,
            pending,
            flagged: observation.flagged,
            active: &active,
        };
        let view = ObservedView::new(self.tables, observation, &self.team, legality);
        let assumer = wrap(ObservedAssumer::new(self.tables, observation, legality));
        let mut port = NativePort::new(view, assumer, &mut self.session, self.tables.rounding);
        Ok(self.actor.decide(&decision, &mut port)?)
    }
}

impl<A: Assumer + ?Sized> Assumer for Box<A> {
    fn assume(&mut self, roster: usize, ruled_out: &[String]) -> Result<Assumed, AssumeFail> {
        (**self).assume(roster, ruled_out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_port::{ProbeFailure, ProbeQuery, ProbeResult};

    #[test]
    fn ids_drop_everything_but_letters_and_digits() {
        assert_eq!(to_id("Mr. Mime-Galar"), "mrmimegalar");
        assert_eq!(to_id("Farfetch'd"), "farfetchd");
        assert_eq!(to_id(""), "");
    }

    #[test]
    fn conditions_parse_as_the_request_regular_expression_does() {
        assert_eq!(parse_condition("100/100"), Some((100, Some(100), None)));
        assert_eq!(
            parse_condition("55/100 par"),
            Some((55, Some(100), Some("par")))
        );
        assert_eq!(parse_condition("0 fnt"), Some((0, None, Some("fnt"))));
        for bad in [
            "",
            "x",
            "10/",
            "/10",
            "10/10 ",
            "10/10 PAR",
            "10 par x",
            "1a/10",
        ] {
            assert_eq!(parse_condition(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn requests_are_told_apart_in_the_decoders_order() {
        let phase = |text: &str| phase_of(&serde_json::from_str(text).unwrap());
        assert_eq!(phase("{\"wait\":true,\"teamPreview\":true}"), Phase::Other);
        assert_eq!(
            phase("{\"teamPreview\":true,\"active\":[]}"),
            Phase::Preview
        );
        assert_eq!(
            phase("{\"forceSwitch\":[true],\"active\":[]}"),
            Phase::Other
        );
        assert_eq!(phase("{\"active\":[]}"), Phase::Move);
        assert_eq!(phase("{\"side\":{}}"), Phase::Other);
        assert_eq!(phase("{\"wait\":0,\"active\":[]}"), Phase::Move);
    }

    use areneon_observe::cache::{LegalityError, Limits, Outcome};
    use serde_json::json;

    /// The public reader's tables are large fixed-capacity values: run on a stack of its own.
    fn on_a_worker(body: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(body)
            .expect("a worker thread")
            .join()
            .expect("the body passed");
    }

    fn tables() -> &'static SeatTables {
        SeatTables::shared(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).expect("tables")
    }

    struct Refusing;

    impl Source for Refusing {
        fn resolve(
            &mut self,
            _: &str,
            _: &str,
            _: &[Value],
        ) -> Result<Vec<Outcome>, LegalityError> {
            Err(LegalityError::Service("no".to_string()))
        }
    }

    fn observation(state: Value, request: Value) -> Observation {
        Observation {
            state,
            request,
            foes: Vec::new(),
            flagged: false,
        }
    }

    fn with_view<R>(
        tables: &SeatTables,
        observation: &Observation,
        team: &[Value],
        body: impl FnOnce(&mut ObservedView<'_, '_>) -> R,
    ) -> R {
        let mut cache = LegalityCache::in_memory(
            active::format_id().expect("format"),
            "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b",
            Limits::default(),
        )
        .expect("cache");
        let mut source = Refusing;
        let legality = RefCell::new(Legality {
            cache: &mut cache,
            source: &mut source,
        });
        let mut view = ObservedView::new(tables, observation, team, &legality);
        body(&mut view)
    }

    #[test]
    fn tables_of_a_missing_root_are_a_data_error() {
        assert!(matches!(
            SeatTables::load(Path::new("/nonexistent-root")),
            Err(ObservedError::Data(_))
        ));
    }

    #[test]
    fn the_tables_hash_reads_every_table_and_the_given_mechanics() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mechanics = root.join(format!(
            "config/mechanics/{}.json",
            active::format_id().expect("format")
        ));
        let hash = seat_tables_sha256(&root, &mechanics).expect("a hash");
        assert_eq!(hash.len(), 64);
        assert_eq!(seat_tables_sha256(&root, &mechanics).expect("a hash"), hash);
        let other = seat_tables_sha256(&root, &root.join(BASELINE_FILE)).expect("a hash");
        assert_ne!(other, hash);
        for (root, mechanics) in [
            (root.as_path(), Path::new("/nonexistent-mechanics")),
            (Path::new("/nonexistent-root"), mechanics.as_path()),
        ] {
            assert!(matches!(
                seat_tables_sha256(root, mechanics),
                Err(ObservedError::Data(_))
            ));
        }
    }

    #[test]
    fn tables_answer_the_records_values() {
        let tables = tables();
        assert_eq!(tables.scoring().ko_weight_ppm, 1_000_000);
        assert_eq!(tables.epsilon_ppm(), 0);
        assert!(matches!(
            tables.rounding(),
            HpRounding::Floor | HpRounding::Ceil | HpRounding::Nearest
        ));
        assert!(tables.assumed().with(|_| true));
        assert_eq!(tables.item_name("nosuchitem"), "nosuchitem");
        assert!(tables.damaging("flamethrower") && !tables.status_move("flamethrower"));
        assert!(tables.status_move("protect") && !tables.damaging("protect"));
        assert!(!tables.damaging("nosuchmove") && !tables.status_move("nosuchmove"));
        assert_eq!(tables.base_species_name("Nosuchmon"), "Nosuchmon");
    }

    #[test]
    fn a_seat_reads_one_channel_forward_and_only_to_a_request() {
        on_a_worker(|| {
            let tables = tables();
            let mut reader = SeatReader::new(tables, Seat::P1).expect("reader");
            let mut channel =
                SeatChannel::open(Seat::P1, areneon_observe::player_view::Regime::Closed);
            channel.push("|player|p1|Ann|1|").expect("a line");
            assert!(matches!(
                reader.observe(tables, &channel, 1),
                Err(ObservedError::Reader(_))
            ));
            assert!(matches!(
                reader.observe(tables, &channel, 9),
                Err(ObservedError::Reader(_))
            ));
            let _ = reader.fed();
            assert!(matches!(
                reader.observe(tables, &channel, 0),
                Err(ObservedError::Reader(_))
            ));
        });
    }

    #[test]
    fn lines_that_name_a_prototype_member_are_refused_before_reading() {
        on_a_worker(|| {
            let tables = tables();
            let mut reader = SeatReader::new(tables, Seat::P1).expect("reader");
            assert!(
                reader
                    .feed_line(tables, "|player|p1|constructor|1|")
                    .is_err()
            );
        });
    }

    #[test]
    fn requests_of_the_wrong_shape_are_defects_and_conditions_are_read_as_the_request_has_them() {
        let tables = tables();
        assert!(active_moves(tables, &json!({})).is_err());
        assert!(active_moves(tables, &json!({"active": [{}]})).is_err());
        assert!(active_moves(tables, &json!({"active": [{"moves": [{}]}]})).is_err());
        let moves = active_moves(
            tables,
            &json!({"active": [{"moves": [{"id": "protect"}, {"id": "flamethrower", "target": "normal"}]}]}),
        )
        .expect("moves");
        assert_eq!(moves[0][0].target, None);
        assert!(!moves[0][0].damaging && moves[0][1].damaging);
        for value in [
            json!(null),
            json!(false),
            json!(0),
            json!(""),
            json!(2),
            json!("x"),
            json!([]),
        ] {
            let wait = json!({"wait": value, "active": []});
            assert!(matches!(phase_of(&wait), Phase::Other | Phase::Move));
        }
    }

    #[test]
    fn an_own_pokemon_the_request_or_team_cannot_name_is_a_defect() {
        let tables = tables();
        let state = json!({"own": {"roster": []}, "opponent": {"roster": [], "slots": {}}});
        let team = [json!({"name": "Ann", "species": "Pikachu"})];
        let bad = |request: Value| {
            let observation = observation(state.clone(), request);
            with_view(tables, &observation, &team, |view| view.own().is_err())
        };
        assert!(bad(json!({})));
        assert!(bad(json!({"active": [{}], "side": {"pokemon": []}})));
        assert!(bad(json!({"active": [{}], "side": {"pokemon": [1]}})));
        assert!(bad(
            json!({"active": [{}], "side": {"pokemon": [{"ident": 1}]}})
        ));
        assert!(bad(
            json!({"active": [{}], "side": {"pokemon": [{"ident": "p1: Zed"}]}})
        ));
        // named, but the reader shows no such Pokemon
        assert!(bad(
            json!({"active": [{}], "side": {"pokemon": [{"ident": "p1: Ann", "condition": "1/1", "item": ""}]}})
        ));
        let shown = json!({"own": {"roster": [{"name": "Ann", "boosts": {}}]}, "opponent": {"roster": [], "slots": {}}});
        for pokemon in [
            json!({"ident": "p1: Ann", "item": ""}),
            json!({"ident": "p1: Ann", "condition": "bad", "item": ""}),
            json!({"ident": "p1: Ann", "condition": "1/1"}),
            json!({"ident": "p1: Ann", "condition": "1/1", "item": ""}),
        ] {
            let observation = observation(
                shown.clone(),
                json!({"active": [{}], "side": {"pokemon": [pokemon]}}),
            );
            assert!(with_view(tables, &observation, &team, |view| view
                .own()
                .is_err()));
        }
    }

    #[test]
    fn the_foes_and_the_field_are_read_from_the_state() {
        let tables = tables();
        let state = json!({
            "own": {"conditions": {"reflect": 1}},
            "opponent": {
                "conditions": {"tailwind": 1, "auroraveil": 1, "lightscreen": 1},
                "slots": {"b": 1, "a": 0, "c": 7},
                "roster": [
                    {"fainted": true, "boosts": {"atk": -1}},
                    {"status": "par", "ability": "levitate", "boosts": {}}
                ]
            },
            "weather": "raindance",
            "field_conditions": ["trickroom", "electricterrain"]
        });
        let observation = observation(state, json!({}));
        with_view(tables, &observation, &[], |view| {
            let foes = view.foe_slots();
            assert_eq!(foes.len(), 3);
            assert!(
                foes[0]
                    .as_ref()
                    .is_some_and(|f| f.fainted && f.boosts[0] == -1 && !f.ability_known)
            );
            assert!(
                foes[1]
                    .as_ref()
                    .is_some_and(|f| f.status.as_deref() == Some("par") && f.ability_known)
            );
            assert!(foes[2].is_none());
            let own = view.field(true);
            assert_eq!(own.weather.as_deref(), Some("raindance"));
            assert_eq!(own.terrain.as_deref(), Some("electricterrain"));
            assert!(own.trick_room);
            assert_eq!(
                own.sides,
                [[false, false, true, false], [true, true, false, true]]
            );
            assert_eq!(
                view.field(false).sides,
                [[true, true, false, true], [false, false, true, false]]
            );
        });
        let calm = observation_of_nothing();
        with_view(tables, &calm, &[], |view| {
            assert!(view.foe_slots().is_empty());
            let field = view.field(true);
            assert!(field.weather.is_none() && field.terrain.is_none() && !field.trick_room);
        });
    }

    fn observation_of_nothing() -> Observation {
        observation(json!({"own": {}, "opponent": {}}), json!({}))
    }

    #[test]
    fn a_foe_that_is_not_an_active_of_the_request_has_no_assumed_set() {
        let tables = tables();
        let observation = observation_of_nothing();
        let mut cache = LegalityCache::in_memory(
            active::format_id().expect("format"),
            "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b",
            Limits::default(),
        )
        .expect("cache");
        let mut source = Refusing;
        let legality = RefCell::new(Legality {
            cache: &mut cache,
            source: &mut source,
        });
        let mut assumer = ObservedAssumer::new(tables, &observation, &legality);
        assert!(matches!(assumer.assume(0, &[]), Err(AssumeFail::Defect(_))));
    }

    struct NoProbe;

    impl Probe for NoProbe {
        fn ask(&mut self, _: &ProbeQuery) -> Result<ProbeResult, ProbeFailure> {
            Ok(ProbeResult::Unsupported)
        }
    }

    #[test]
    fn a_seat_is_built_on_the_default_worker_stack() {
        std::thread::Builder::new()
            .stack_size(2 << 20)
            .spawn(|| {
                let seat =
                    DamageAwareSeat::new(tables(), Seat::P2, Vec::new(), NoProbe).expect("a seat");
                assert_eq!(seat.counts().decisions, 0);
            })
            .expect("a thread")
            .join()
            .expect("no stack overflow");
    }

    #[test]
    fn errors_say_what_they_are() {
        assert!(
            ObservedError::Data("x".to_string())
                .to_string()
                .contains("data")
        );
        assert!(
            ObservedError::Reader("x".to_string())
                .to_string()
                .contains("reader")
        );
        let seat: SeatError = Defect("d".to_string()).into();
        assert!(seat.to_string().contains("damage-aware"));
        let seat: SeatError = ObservedError::Data("y".to_string()).into();
        assert!(seat.to_string().contains("observed data"));
    }
}
