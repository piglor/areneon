//! The native feature rows `probe-damage/1` and `/2` as query rounds (ADR-033 section 6, step A5a, #1598): the Rust twin of
//! `candidateFeaturesG` and `candidateFeatures2G` (`candidate-features.ts`, `candidate-features-2.ts`) over the batch seam of
//! `probe-batch.ts`.
//!
//! The reference builders are generators: wherever they need the mechanics probe they yield one query and are handed its answer.
//! This twin runs a build as a pure pass over the request, the reader's state and the memo of answers: a query whose answer the
//! memo lacks is collected (with every other query the pass reaches) and the pass is discarded; the driver answers the round's
//! queries as one batch and runs the pass again, until a pass asks nothing new. A round is therefore exactly the queries one
//! slot parks on for a wave, the answers never depend on how the rounds fell, and nothing is guessed: a pass that is not
//! complete never yields a row. The memo is by query hash (SHA-256 of the query's JCS bytes), a probe refusal is part of an
//! answer and is remembered like one (the #1246 rule: a refused declared state makes the rows that ask it `unsupported`
//! (`query_kind`), never the whole request), and one game's memo serves every request and both sets.
//!
//! `probe-damage/4` and `probe-damage-sheet/1` are `/1`'s rows with each Pokemon as it is on the field now (`corrected`); the second one
//! reads the opposing sets of an open-sheet game from the sheet in the player's own channel ([`crate::sheet_sets`]).
//!
//! Nothing here knows a rule of the game. The numbers are the probe's answers; the ids come from the request, the player's
//! own team, the reader's state and the engine's exported tables ([`RowsEnv`]); the legality of an assumed set is the
//! `LegalityCache`'s, through the assumed-set machine. The queries are built as the reference builds them (closed objects,
//! not run through the contract schema: their keys and value types are fixed here). Where the languages differ the driver
//! refuses, as the assumed sets do, never guesses: an own species the exported tables lack is an
//! error (the reference reads its base species from the engine). An item id the engine does not know keeps its id as its name in the reference,
//! and here too; the item table holds every item of the engine.
//!
//! Known limits (documented, refused rather than approximated): only move requests are featured (Team Preview, a forced switch
//! and a wait have no rows in the reference either), a request the reference cannot classify is skipped, and the production
//! [`Probe`] (`ninjask::declared`, with the TS probe service behind it for an abstention) is the loop's, not this file's.

// `Value["key"]` of serde_json never panics (a missing key is `Null`), which is what the indexing lint cannot see. The
// other allows are the pedantic lints this file trips (A5b narrowed the blanket `clippy::pedantic` to them): the reference's
// own shapes (long builders, an `if` chain over a comparison, owned arguments of the round machine).
#![allow(
    clippy::comparison_chain,
    clippy::needless_pass_by_value,
    clippy::result_large_err,
    clippy::similar_names,
    clippy::single_match_else,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::indexing_slicing
)]

mod corrected;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;

use areneon_observe_core::CoreError;
use areneon_observe_core::assumed::{Data, MonFacts};
use areneon_observe_core::features::choice::{self, Part};
use areneon_observe_core::features::damage;
use areneon_observe_core::features::target::{self, Kind};
use areneon_observe_core::held_facts::HeldFacts;
use areneon_observe_core::json::{JsonWriter, WriteError};
use areneon_observe_core::line::Line;
use areneon_observe_core::public::{POSITIONS, PublicData, PublicReader};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::assumed_driver::{AssumedError, AssumedFiles, AssumedTables, Declared, Oracle};
use crate::cache::{LegalityCache, Source};
use crate::corpus::hex;
use crate::history_driver::Record;
use crate::jcs::canonicalize;
use crate::public_driver::{OwnedPublicData, SHAPE_MESSAGE, with_request};
use crate::sheet_sets::{SheetEntry, parse_sheet};
use crate::shown_state::{Unpriced, to_id};

pub(crate) use corrected::battle_form;
use corrected::{Seen, evolving};

/// The feature set of `rows`.
pub const SET_1: &str = "probe-damage/1";
/// The feature set that adds threats, speeds and priorities.
pub const SET_2: &str = "probe-damage/2";
/// `probe-damage/1`'s rows with each Pokemon as it is on the field now.
pub const SET_4: &str = "probe-damage/4";
/// `probe-damage/4` with the opponent's sheet in an open-sheet game.
pub const SET_SHEET: &str = "probe-damage-sheet/1";

/// The engine's table of the active format's moves and species, the item names and the terrain ids, relative to the repository root.
///
/// # Errors
/// The active regulation record is malformed.
pub fn engine_data_file() -> Result<String, RowsError> {
    crate::active::fixture_file("engine-data-2.json").map_err(RowsError::Data)
}

/// The exported item names of the active format.
///
/// # Errors
/// The active regulation record is malformed.
pub fn names_file() -> Result<String, RowsError> {
    crate::active::fixture_file("assumed-set-names.json").map_err(RowsError::Data)
}

/// The forms of the active format; its `battle_formes` are the engine's `battleOnly` ones without the Mega Evolutions.
///
/// # Errors
/// The active regulation record is malformed.
pub fn forms_file() -> Result<String, RowsError> {
    crate::active::fixture_file("form-table.json").map_err(RowsError::Data)
}
/// The cosmetic forms of the active format's species, each with its base species: the engine data has no row for them.
///
/// # Errors
/// The active regulation record is malformed.
pub fn cosmetic_forms_file() -> Result<String, RowsError> {
    crate::active::fixture_file("cosmetic-forms.json").map_err(RowsError::Data)
}
/// The terrain ids of the engine (the world facts' data).
pub const TERRAINS_FILE: &str = "fixtures/native-observation/world-facts/data.json";
/// The data class the probe queries carry (they are never stored).
pub const DATA_CLASS: &str = "synthetic";

/// The probe's words for a declared status the engine will not take (`damage-aware-view.ts`).
const STATUS_REFUSED: &str = "the engine does not take that status";
/// The probe's refusal of a query for a format its config is not for: a defect of the run, never a row.
const CONFIG_DEFECT: &str = "the mechanics config is for another format";
/// The probe's refusal of an action it cannot order, and its other speed-order limit.
const UNQUEUEABLE: &str = "the action needs more than a move and a Mega Evolution";
const FRACTIONAL: &str = "the action's priority is not a whole number";
/// The marker the assumed-set oracle uses for a query whose answer is still to come.
const PENDING: &str = "pending";

/// A failure that is not a reference refusal: the caller's fallback to the reference path, never a guess.
#[derive(Debug, PartialEq, Eq)]
pub enum RowsError {
    /// The reader refused a line (the references' own words).
    Reader(String),
    /// A table or a fixture is not of the shape the reference has, or an answer is missing.
    Data(String),
    /// The probe, the exporter or the legality source could not answer.
    Source(String),
}

impl std::fmt::Display for RowsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RowsError::Reader(why) => write!(f, "rows reader: {why}"),
            RowsError::Data(why) => write!(f, "rows data: {why}"),
            RowsError::Source(why) => write!(f, "rows source: {why}"),
        }
    }
}

impl std::error::Error for RowsError {}

/// One mechanics query and its identity.
#[derive(Clone, Debug)]
pub struct Query {
    /// SHA-256 of the query's JCS bytes: the memo key and the probe's `query_hash`.
    pub hash: String,
    /// The `MechanicsQuery` document.
    pub value: Value,
}

/// What the probe answered: a `MechanicsResult`, or the words of its refusal (a refusal is part of an answer).
#[derive(Clone, Debug)]
pub enum Reply {
    Result(Value),
    Refused { message: String },
}

/// What a refusal of the probe is to the builders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// The engine does not take the declared status.
    Status,
    /// A speed order that names an action the probe cannot queue.
    Unqueueable,
    /// A speed order whose priority is not a whole number.
    Fractional,
    /// Any other declared state the engine does not take.
    Other,
}

impl Reply {
    /// A refusal for a probe that names its kind and not the reference's words.
    #[must_use]
    pub fn refused(kind: Refused) -> Self {
        let message = match kind {
            Refused::Status => STATUS_REFUSED,
            Refused::Unqueueable => UNQUEUEABLE,
            Refused::Fractional => FRACTIONAL,
            Refused::Other => "the engine does not take the declared state",
        };
        Self::Refused {
            message: message.to_owned(),
        }
    }
}

/// The mechanics probe behind the builders: `ninjask::declared` in process, the TS probe service for an abstention, or a
/// recorded table in the gate.
pub trait Probe {
    /// The answers to one round's queries, in order.
    ///
    /// # Errors
    /// The probe cannot answer: a fallback, never a guess.
    fn answer(&mut self, queries: &[Query]) -> Result<Vec<Reply>, String>;
}

/// The engine's `PokePaste` export of one own set (the legality service's `exportPaste`).
pub trait Exporter {
    /// # Errors
    /// The exporter cannot answer.
    fn paste(&mut self, set: &Value) -> Result<String, String>;
}

/// The request the opposing sets are asked for: what the player has seen, never the opponent's team.
pub struct FoeRequest<'q> {
    /// The reader's state at the request.
    pub state: &'q Value,
    /// The living opposing actives, by the letter of their position.
    pub actives: &'q [(char, MonFacts)],
    /// The line of the request in the channel.
    pub index: usize,
    /// The opponent's sheet as the player's own channel gives it, in the order of the preview; only for `probe-damage-sheet/1`.
    pub sheet: Option<&'q [SheetEntry]>,
}

/// The set a builder takes for one opposing active.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoeSet {
    /// The letter of its position.
    pub slot: char,
    /// The set, or `None` when the source has none (the request is then refused as `assumed_set`).
    pub set: Option<FoeFacts>,
    /// Why this Pokemon has no number: its rows are then `unsupported` and the request stands.
    pub unpriced: Option<Unpriced>,
}

/// What a builder reads of an opposing set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoeFacts {
    /// The set in the engine's export format: what the probe is asked about.
    pub paste: String,
    /// Whether it has already Mega Evolved.
    pub mega: bool,
    /// The shown percentage of its hit points; without one, or at 0, it is no target.
    pub shown_hp_percent: Option<i64>,
    /// The moves whose threat `probe-damage/2` asks about.
    pub moves: Vec<String>,
    /// The set's ability, by name or id.
    pub ability: String,
    /// The source did not ask whether the set's ability blocks the status shown.
    pub status_unchecked: bool,
}

/// Where the sets of the opposing actives come from. A build depends on its source only through this answer, so another source needs no
/// other builder. What a source reads is part of the feature set's identity: a run that changes its source changes its feature set.
///
/// A source is a pure function of the request and of `blocked`'s answers: the same request always has the same sets. The builder asks
/// until it has one whole answer and uses that one for every row and every feature set of the request.
pub trait FoeSets {
    /// One entry per living active of `request`. `blocked` asks the probe whether a set can have the status shown.
    ///
    /// # Errors
    /// The source cannot answer, or `blocked` could not yet: an error of `blocked` is handed back unchanged and the pass runs again.
    fn sets(
        &mut self,
        request: &FoeRequest<'_>,
        blocked: &mut dyn Oracle,
    ) -> Result<Vec<FoeSet>, AssumedError>;
}

/// The reference's source: the assumed set of each active (ADR-018), from the public facts and the reviewed record.
pub struct AssumedSets<'s> {
    pub data: &'s Data<'s>,
    pub cache: &'s mut LegalityCache,
    pub source: &'s mut dyn Source,
}

impl FoeSets for AssumedSets<'_> {
    fn sets(
        &mut self,
        request: &FoeRequest<'_>,
        blocked: &mut dyn Oracle,
    ) -> Result<Vec<FoeSet>, AssumedError> {
        let text = crate::assumed_driver::entries(
            self.data,
            request.actives,
            request.index,
            self.cache,
            self.source,
            blocked,
        )?;
        let entries: Vec<Value> =
            serde_json::from_str(&text).map_err(|e| AssumedError::Data(e.to_string()))?;
        entries.iter().map(assumed_entry).collect()
    }
}

/// One entry of the assumed-set driver as a [`FoeSet`].
fn assumed_entry(entry: &Value) -> Result<FoeSet, AssumedError> {
    let slot = entry["slot"]
        .as_str()
        .and_then(|slot| slot.chars().next())
        .ok_or_else(|| AssumedError::Data("an assumed-set entry has no slot".to_owned()))?;
    let result = &entry["result"];
    if !result["refusal"].is_null() {
        return Ok(FoeSet {
            slot,
            set: None,
            unpriced: None,
        });
    }
    let paste = result["paste"]
        .as_str()
        .ok_or_else(|| AssumedError::Data("an assumed set has no paste".to_owned()))?
        .to_owned();
    let moves = result["revealed_moves"]
        .as_array()
        .map_or_else(Vec::new, |list| {
            list.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        });
    Ok(FoeSet {
        slot,
        set: Some(FoeFacts {
            paste,
            mega: result["mega"].as_bool().unwrap_or(false),
            shown_hp_percent: result["shown_hp_percent"].as_i64(),
            moves,
            ability: result["set"]["ability"]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
            status_unchecked: false,
        }),
        unpriced: None,
    })
}

/// The feature sets a build makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sets {
    /// `probe-damage/1` alone: none of `/2`'s queries is asked.
    One,
    /// `probe-damage/2` alone.
    Two,
    /// Both, on one memo.
    Both,
    /// `probe-damage/4` alone.
    Four,
    /// `probe-damage-sheet/1` alone.
    Sheet,
}

impl Sets {
    /// Whether the set takes each Pokemon as it is on the field now. Its readers are told the terrains and follow the held facts; the other
    /// sets keep the reading their stored rows and hashes were made with.
    #[must_use]
    pub const fn corrected(self) -> bool {
        matches!(self, Sets::Four | Sets::Sheet)
    }
}

/// The tables the readers of a seat borrow, for one kind of feature set ([`RowsEnv::with_readers`], [`RowsEnv::leaked_readers`]).
#[derive(Clone, Copy, Debug)]
pub struct ReaderTables<'p> {
    public: &'p PublicData<'p>,
    /// Each species' first ability by species id, sorted: what the held facts read for a Mega form. `None` for a set that does not read them.
    abilities: Option<&'p [(&'p str, &'p str)]>,
}

/// The reference's refusal of a request: an error class and its words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub class: String,
    pub message: String,
}

impl Refusal {
    /// The code of the reference's `FeatureBuildError`, for a refusal of the request that is one: the seat then forfeits with it.
    /// Any other refusal is a defect, which stops the reference's run.
    #[must_use]
    pub fn build_code(&self) -> Option<&'static str> {
        [
            "reader_flagged",
            "reader_gap",
            "assumed_set",
            "probe_refused",
        ]
        .into_iter()
        .find(|code| build_error(code) == *self)
    }
}

fn refusal(class: &str, message: &str) -> Refusal {
    Refusal {
        class: class.to_owned(),
        message: message.to_owned(),
    }
}

/// `FeatureBuildError` and the words of each code (`candidate-features.ts`).
fn build_error(code: &str) -> Refusal {
    let message = match code {
        "reader_flagged" => "the state reader flagged a line since the previous request",
        "reader_gap" => "the state reader does not show an own Pokemon the request lists",
        "assumed_set" => "no legal assumed opponent set could be built",
        _ => "the mechanics probe refused a query the builder declared",
    };
    refusal("FeatureBuildError", message)
}

/// Why a pass stopped.
enum Stop {
    /// A query is unanswered: it is in the round's list; the pass is run again after the answers.
    Pending,
    /// The reference throws this.
    Refuse(Refusal),
    /// The probe refused a declared state (`ProbeRefusal`).
    Probe,
    /// The reader does not show an own Pokemon (`ReaderGap`).
    Gap,
    /// No legal assumed set (`AssumedSetError`).
    Assumed,
    /// The driver cannot go on.
    Fatal(RowsError),
}

type R<T> = Result<T, Stop>;

fn damage_error(message: &str) -> Stop {
    Stop::Refuse(refusal("DamageAwareError", message))
}

fn fatal<T>(why: impl Into<String>) -> R<T> {
    Err(Stop::Fatal(RowsError::Data(why.into())))
}

// ------------------------------------------------------------------------------------------------ the tables

/// What the builders read of the engine, owned: the exported tables and the reviewed record.
#[derive(Debug, Clone)]
pub struct RowsEnv {
    pub tables: AssumedTables,
    /// The public reader's data; `corrected` also names the terrains, for the sets that read them ([`Sets::corrected`]).
    public: OwnedPublicData,
    corrected: OwnedPublicData,
    /// A move's category and target type, by id (`engine-data-2.json`).
    moves: HashMap<String, (String, String)>,
    /// An item's name, by id.
    items: HashMap<String, String>,
    /// A species' base species name, by species id, the cosmetic forms too.
    bases: HashMap<String, String>,
    /// A species' name and its first ability as an id, by species id.
    species: HashMap<String, (String, String)>,
    /// The forms that exist only in battle, the Mega Evolutions apart.
    battle_forms: HashSet<String>,
    terrains: Vec<String>,
    hp_rounding: String,
}

fn read_json(root: &Path, file: &str) -> Result<Value, RowsError> {
    let text = std::fs::read_to_string(root.join(file))
        .map_err(|e| RowsError::Data(format!("{file}: {e}")))?;
    serde_json::from_str(&text).map_err(|e| RowsError::Data(format!("{file}: {e}")))
}

fn string_of(value: &Value, what: &str) -> Result<String, RowsError> {
    value
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| RowsError::Data(format!("{what} is not a string")))
}

impl RowsEnv {
    /// Read the tables under `root`.
    ///
    /// # Errors
    /// A file is unreadable or not of the expected shape.
    pub fn load(root: &Path) -> Result<Self, RowsError> {
        let data = read_json(root, &engine_data_file()?)?;
        let mut moves = HashMap::new();
        for entry in data["moves"].as_array().map_or(&[][..], Vec::as_slice) {
            moves.insert(
                string_of(&entry["id"], "a move id")?,
                (
                    string_of(&entry["category"], "a move category")?,
                    string_of(&entry["target"], "a move target")?,
                ),
            );
        }
        let species = data["species"].as_array().map_or(&[][..], Vec::as_slice);
        let names: HashMap<String, String> = species
            .iter()
            .filter_map(|e| Some((e["id"].as_str()?.to_owned(), e["name"].as_str()?.to_owned())))
            .collect();
        let facts = species
            .iter()
            .filter_map(|e| {
                let text = |value: &Value| value.as_str().map(str::to_owned);
                Some((
                    text(&e["id"])?,
                    (text(&e["name"])?, text(&e["abilities"][0])?),
                ))
            })
            .collect();
        let battle_forms = read_json(root, &forms_file()?)?["battle_formes"]
            .as_object()
            .ok_or_else(|| RowsError::Data("battle_formes is not an object".to_owned()))?
            .values()
            .flat_map(|forms| forms.as_array().map_or(&[][..], Vec::as_slice))
            .map(|form| string_of(form, "a battle form"))
            .collect::<Result<HashSet<_>, _>>()?;
        let mut bases = HashMap::new();
        for entry in species {
            let id = string_of(&entry["id"], "a species id")?;
            let base = string_of(&entry["base_species"], "a base species")?;
            bases.insert(id, names.get(&base).cloned().unwrap_or(base));
        }
        // As the reader of the reference takes them: a row that holds the base species alone, never in the place of an engine row.
        let mut forms = Map::new();
        for (form, base) in read_json(root, &cosmetic_forms_file()?)?["forms"]
            .as_object()
            .ok_or_else(|| RowsError::Data("the cosmetic forms are not an object".to_owned()))?
        {
            let base = string_of(base, "a cosmetic form's base species")?;
            forms.insert(form.clone(), json!({"base": base}));
            let name = names.get(&base).cloned().unwrap_or(base);
            bases.entry(form.clone()).or_insert(name);
        }
        let mut items = HashMap::new();
        let item_names = read_json(root, &names_file()?)?;
        for entry in item_names["items"]
            .as_array()
            .map_or(&[][..], Vec::as_slice)
        {
            items.insert(
                string_of(&entry["id"], "an item id")?,
                string_of(&entry["name"], "an item name")?,
            );
        }
        let terrains = read_json(root, TERRAINS_FILE)?["terrains"]
            .as_array()
            .ok_or_else(|| RowsError::Data("terrains is not a list".to_owned()))?
            .iter()
            .map(|v| string_of(v, "a terrain"))
            .collect::<Result<Vec<_>, _>>()?;
        let record = AssumedFiles::active(root)
            .map_err(|e| RowsError::Data(e.to_string()))?
            .config;
        let hp_rounding = string_of(&read_json(root, &record)?["hp_rounding"], "hp_rounding")?;
        let mut data = read_json(root, crate::public_driver::DATA_FILE)?;
        data["species"] = Value::Object(forms);
        let public = OwnedPublicData::new(&data).map_err(RowsError::Data)?;
        data["terrains"] = json!(terrains);
        let corrected = OwnedPublicData::new(&data).map_err(RowsError::Data)?;
        Ok(Self {
            tables: AssumedTables::load(root).map_err(|e| RowsError::Data(e.to_string()))?,
            public,
            corrected,
            moves,
            items,
            bases,
            species: facts,
            battle_forms,
            terrains,
            hp_rounding,
        })
    }

    /// Each species' first ability by species id, sorted.
    fn first_abilities(&self) -> Vec<(&str, &str)> {
        let mut all: Vec<(&str, &str)> = self
            .species
            .iter()
            .map(|(id, (_, ability))| (id.as_str(), ability.as_str()))
            .collect();
        all.sort_unstable();
        all
    }

    /// Run `f` with the tables of the readers of `sets`.
    pub fn with_readers<R>(&self, sets: Sets, f: impl FnOnce(ReaderTables<'_>) -> R) -> R {
        if !sets.corrected() {
            return self.public.with(|public| {
                f(ReaderTables {
                    public,
                    abilities: None,
                })
            });
        }
        let abilities = self.first_abilities();
        self.corrected.with(|public| {
            f(ReaderTables {
                public,
                abilities: Some(&abilities),
            })
        })
    }

    /// The tables of the readers of `sets` for the life of the process: for readers that live as long as their game. Made once per run.
    #[must_use]
    pub fn leaked_readers(&self, sets: Sets) -> ReaderTables<'static> {
        if !sets.corrected() {
            return ReaderTables {
                public: self.public.leaked(),
                abilities: None,
            };
        }
        let own: &'static Self = Box::leak(Box::new(self.clone()));
        ReaderTables {
            public: own.corrected.leaked(),
            abilities: Some(Box::leak(own.first_abilities().into_boxed_slice())),
        }
    }
}

// ------------------------------------------------------------------------------------------------ fighters

/// One Pokemon as a probe combatant.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct Fighter {
    paste: String,
    hp: Option<i64>,
    status: Option<String>,
    /// atk, def, spa, spd, spe.
    boosts: [i64; 5],
    mega: bool,
    /// The ability in force, where the set does not give it.
    ability: Option<String>,
}

const STATS: [&str; 5] = ["atk", "def", "spa", "spd", "spe"];

impl Fighter {
    fn combatant(&self, mega: bool) -> Value {
        let mut boosts = Map::new();
        for (key, n) in STATS.iter().zip(self.boosts) {
            boosts.insert((*key).to_owned(), json!(n));
        }
        let mut out = json!({"set": self.paste, "boosts": boosts, "status": self.status, "hp": self.hp, "mega": mega});
        if let Some(ability) = &self.ability {
            out["ability"] = json!(ability);
        }
        out
    }
}

struct OwnSlot {
    fighter: Fighter,
    /// The name the request gives it, and the ability of its set.
    name: String,
    ability: String,
    unpriced: Option<Unpriced>,
}

struct Foe {
    /// Its moves, sorted, each once.
    moves: Vec<String>,
    fighter: Fighter,
    loc: i64,
    unpriced: Option<Unpriced>,
}

struct Entry {
    position: usize,
    fighter: Fighter,
    slot: Option<usize>,
}

fn boosts_of(mon: &Value) -> [i64; 5] {
    let mut out = [0; 5];
    for (slot, key) in out.iter_mut().zip(STATS) {
        *slot = mon["boosts"][key].as_i64().unwrap_or(0);
    }
    out
}

// ------------------------------------------------------------------------------------------------ the pass

/// A damage question of one request, before it is a query. The declared field and the hit steps are the request's.
#[derive(PartialEq, Eq, Hash)]
struct Question {
    attacker: Fighter,
    attacker_mega: bool,
    defender: Fighter,
    defender_mega: bool,
    mv: String,
    attacker_is_own: bool,
}

/// What the passes of one request share because no answer of the probe changes it.
#[derive(Default)]
struct Settled {
    /// The query hash of each damage question asked: a later pass finds its answer without making the query again.
    questions: HashMap<Question, String>,
    /// The own actives and the candidates' parts, for the corrected sets.
    own: Option<(Vec<OwnSlot>, Vec<Vec<Part>>)>,
}

/// What one pass reads.
struct Pass<'a> {
    settled: &'a mut Settled,
    env: &'a RowsEnv,
    memo: &'a HashMap<String, Reply>,
    state: &'a Value,
    body: &'a Value,
    team: &'a [Value],
    actives: &'a [(char, MonFacts)],
    index: usize,
    foe_sets: &'a mut dyn FoeSets,
    /// The source's answer for this request, once it has given one: shared by the rounds and the feature sets.
    given: &'a mut Option<Vec<FoeSet>>,
    exporter: &'a mut dyn Exporter,
    pastes: &'a mut HashMap<String, String>,
    /// The queries this pass reached that the memo lacks, in the order reached.
    pending: Vec<Query>,
    foes: Option<Vec<Foe>>,
    /// Given for the sets that take each Pokemon as it is on the field now.
    seen: Option<Seen<'a>>,
    /// The rows without a number of this pass, by cause, and all rows of a corrected set.
    unpriced: BTreeMap<&'static str, usize>,
    state_rows: usize,
}

enum Asked {
    Result(Value),
    Limit(&'static str),
}

fn text_of<'v>(value: &'v Value, what: &str) -> R<&'v str> {
    value
        .as_str()
        .ok_or_else(|| damage_error(&format!("{what} is not a string")))
}

fn object_of<'v>(value: &'v Value, what: &str) -> R<&'v Map<String, Value>> {
    value
        .as_object()
        .ok_or_else(|| damage_error(&format!("{what} is not an object")))
}

fn array_of<'v>(value: &'v Value, what: &str) -> R<&'v Vec<Value>> {
    value
        .as_array()
        .ok_or_else(|| damage_error(&format!("{what} is not an array")))
}

fn query_of(env: &RowsEnv, body: Value) -> Result<Query, RowsError> {
    let value = json!({"schema_version": 1, "data_class": DATA_CLASS, "format_id": env.tables.format_id, "query": body});
    let text = canonicalize(&value).map_err(|e| RowsError::Data(format!("a query: {e:?}")))?;
    Ok(Query {
        hash: hex(&Sha256::digest(text.as_bytes())),
        value,
    })
}

/// The first number of a condition `^(\d+)(?:\/(\d+))?(?: ([a-z]+))?$`.
fn condition(text: &str) -> Option<(i64, Option<i64>, Option<&str>)> {
    let (head, status) = match text.split_once(' ') {
        Some((head, status)) => {
            if status.is_empty() || !status.bytes().all(|b| b.is_ascii_lowercase()) {
                return None;
            }
            (head, Some(status))
        }
        None => (text, None),
    };
    let number = |s: &str| -> Option<i64> {
        if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        s.parse::<i64>().ok()
    };
    match head.split_once('/') {
        Some((hp, max)) => Some((number(hp)?, Some(number(max)?), status)),
        None => Some((number(head)?, None, status)),
    }
}

/// `assumedHp`: the hit points of a shown percentage, rounded as the record states, never 0 for a percentage above 0.
fn assumed_hp(percent: i64, max: i64, rounding: &str) -> R<i64> {
    if !(0..=100).contains(&percent) {
        return Err(Stop::Assumed);
    }
    if max < 1 {
        return Err(Stop::Assumed);
    }
    if percent == 0 {
        return Ok(0);
    }
    // Checked: the maximum is the shown denominator of a request, so an absurd one is a refusal, never an overflow.
    let scaled = max.checked_mul(percent).ok_or(Stop::Assumed)?;
    let raw = match rounding {
        "floor" => scaled.div_euclid(100),
        "ceil" => scaled.checked_add(99).ok_or(Stop::Assumed)?.div_euclid(100),
        _ => scaled
            .checked_mul(2)
            .and_then(|doubled| doubled.checked_add(100))
            .ok_or(Stop::Assumed)?
            .div_euclid(200),
    };
    Ok(max.min(raw.max(1)))
}

/// The declared field (`view.field`), the attacker's side first (a query's `sides` are the attacker's, then the defender's).
fn field_of(env: &RowsEnv, state: &Value, attacker_is_own: bool) -> Value {
    let (first, second) = if attacker_is_own {
        (&state["own"], &state["opponent"])
    } else {
        (&state["opponent"], &state["own"])
    };
    let side = |side: &Value| {
        let has = |id: &str| side["conditions"].get(id).is_some();
        json!({"aurora_veil": has("auroraveil"), "light_screen": has("lightscreen"), "reflect": has("reflect"), "tailwind": has("tailwind")})
    };
    let conditions: Vec<&str> = state["field_conditions"]
        .as_array()
        .map_or(Vec::new(), |list| {
            list.iter().filter_map(Value::as_str).collect()
        });
    let terrain = state["terrain"].as_str().map(str::to_owned).or_else(|| {
        conditions
            .iter()
            .find(|id| env.terrains.iter().any(|t| t == **id))
            .map(|id| (*id).to_owned())
    });
    json!({
        "weather": state["weather"],
        "terrain": terrain,
        "trick_room": conditions.contains(&"trickroom"),
        "sides": [side(first), side(second)],
    })
}

/// The body of a damage query. With `hit_steps` it asks for the damage after the steps the engine's hit loop runs before it, as every
/// damage query of `probe-damage/4` and `probe-damage-sheet/1` does; the other sets' queries have no such member.
fn damage_query(
    attacker: &Value,
    defender: &Value,
    mv: &str,
    state: &Value,
    hit_steps: bool,
) -> Value {
    let mut body = json!({"kind": "damage", "attacker": attacker, "defender": defender, "move": mv, "state": state});
    if hit_steps {
        body["hit_steps"] = json!(true);
    }
    body
}

/// What a reply of the probe is to the builder of a query of `kind`.
fn asked_of(kind: &str, reply: &Reply) -> R<Asked> {
    match reply {
        Reply::Result(value) => {
            if value["kind"] == "refused" {
                return Err(damage_error("the probe refused a set the baseline built"));
            }
            Ok(Asked::Result(value.clone()))
        }
        Reply::Refused { message } => {
            if message.starts_with(CONFIG_DEFECT) {
                return Err(Stop::Fatal(RowsError::Source(message.clone())));
            }
            if kind == "speed_order" && message.starts_with(UNQUEUEABLE) {
                return Ok(Asked::Limit("unqueueable"));
            }
            if kind == "speed_order" && message.starts_with(FRACTIONAL) {
                return Ok(Asked::Limit("fractional_priority"));
            }
            Err(Stop::Probe)
        }
    }
}

impl Pass<'_> {
    /// One probe answer, or the query joins the round's list.
    fn ask(&mut self, body: Value) -> R<Asked> {
        let kind = body["kind"].as_str().unwrap_or("").to_owned();
        let query = query_of(self.env, body).map_err(Stop::Fatal)?;
        self.ask_query(&kind, query)
    }

    /// The answer to `query`, or it joins the round's list.
    fn ask_query(&mut self, kind: &str, query: Query) -> R<Asked> {
        let memo = self.memo;
        if let Some(reply) = memo.get(&query.hash) {
            return asked_of(kind, reply);
        }
        if !self.pending.iter().any(|q| q.hash == query.hash) {
            self.pending.push(query);
        }
        Err(Stop::Pending)
    }

    /// `view.field`: the declared field, the attacker's side first.
    fn field(&self, attacker_is_own: bool) -> Value {
        field_of(self.env, self.state, attacker_is_own)
    }

    /// One damage query's whole answer (a `computed` or `unsupported` result).
    fn damage_result(
        &mut self,
        attacker: &Fighter,
        attacker_mega: bool,
        defender: &Fighter,
        defender_mega: bool,
        mv: &str,
        attacker_is_own: bool,
    ) -> R<Value> {
        let question = Question {
            attacker: attacker.clone(),
            attacker_mega,
            defender: defender.clone(),
            defender_mega,
            mv: mv.to_owned(),
            attacker_is_own,
        };
        let memo = self.memo;
        let known = self.settled.questions.get(&question);
        let asked = if let Some(reply) = known.and_then(|hash| memo.get(hash)) {
            asked_of("damage", reply)?
        } else {
            let body = damage_query(
                &attacker.combatant(attacker_mega),
                &defender.combatant(defender_mega),
                mv,
                &self.field(attacker_is_own),
                self.seen.is_some(),
            );
            let query = query_of(self.env, body).map_err(Stop::Fatal)?;
            self.settled.questions.insert(question, query.hash.clone());
            self.ask_query("damage", query)?
        };
        match asked {
            Asked::Result(value) => Ok(value),
            Asked::Limit(_) => fatal("a damage query has no speed-order limit"),
        }
    }

    /// `damageValuesOf`: a state the probe refuses to declare makes this row `unsupported` (`query_kind`), never the request.
    fn damage_values_of(
        &mut self,
        attacker: &Fighter,
        attacker_mega: bool,
        defender: &Fighter,
        defender_mega: bool,
        mv: &str,
        attacker_is_own: bool,
    ) -> R<Map<String, Value>> {
        match self.damage_result(
            attacker,
            attacker_mega,
            defender,
            defender_mega,
            mv,
            attacker_is_own,
        ) {
            Err(Stop::Probe) => {
                let mut out = Map::new();
                out.insert("kind".to_owned(), json!("unsupported"));
                out.insert("reason".to_owned(), json!("query_kind"));
                Ok(out)
            }
            Err(other) => Err(other),
            Ok(result) => damage_values(&result),
        }
    }

    /// The maximum hit points of a set, from a `stats` query.
    fn max_hp(&mut self, paste: &str) -> R<i64> {
        let Asked::Result(result) = self.ask(json!({"kind": "stats", "set": paste}))? else {
            return fatal("a stats query has no speed-order limit");
        };
        if let (true, Some(hp)) = (
            result["kind"] == "computed" && result["answer"]["kind"] == "stats",
            result["answer"]["stats"]["hp"].as_i64(),
        ) {
            return Ok(hp);
        }
        Err(damage_error(
            "the probe could not give an assumed set's maximum hit points",
        ))
    }

    /// The own Pokemon at index `slot` of the request's `side.pokemon`, from its own request and own team (`ownSlot`).
    fn own_slot(&mut self, team: &[Value], slot: usize, bench: bool) -> R<OwnSlot> {
        let (env, body, state) = (self.env, self.body, self.state);
        let side = object_of(&body["side"], "side")?;
        let pokemon = array_of(side.get("pokemon").unwrap_or(&Value::Null), "side.pokemon")?;
        let mon = object_of(
            pokemon.get(slot).unwrap_or(&Value::Null),
            "an active Pokemon",
        )?;
        let ident = text_of(mon.get("ident").unwrap_or(&Value::Null), "ident")?;
        let from = ident.find(": ").map_or(1, |at| at + 2);
        let name = ident.get(from..).unwrap_or("");
        let known = |set: &Value| {
            let species = set["species"].as_str().unwrap_or("");
            env.bases.contains_key(&to_id(species))
        };
        if !team.iter().all(known) {
            return fatal("an own species is not in the exported table");
        }
        let matches: Vec<&Value> = team
            .iter()
            .filter(|set| {
                let species = set["species"].as_str().unwrap_or("");
                let own_name = set["name"].as_str().unwrap_or("");
                let base = env
                    .bases
                    .get(&to_id(species))
                    .map_or(species, String::as_str);
                // `[set.name, set.name === "" ? set.species : "", baseSpecies].includes(name)`
                name == own_name
                    || (if own_name.is_empty() {
                        name == species
                    } else {
                        name.is_empty()
                    })
                    || name == base
            })
            .collect();
        let [matched] = matches.as_slice() else {
            return Err(damage_error(
                "an own Pokemon matches no set, or more than one, of the team as brought",
            ));
        };
        let shown = state["own"]["roster"]
            .as_array()
            .and_then(|roster| roster.iter().find(|c| c["name"].as_str() == Some(name)))
            .cloned();
        if shown.is_none() && !bench {
            return Err(Stop::Gap);
        }
        let Some((hp, max, status)) = condition(text_of(
            mon.get("condition").unwrap_or(&Value::Null),
            "condition",
        )?) else {
            return Err(damage_error(
                "an own Pokemon's condition has a shape the baseline does not know",
            ));
        };
        let item = text_of(mon.get("item").unwrap_or(&Value::Null), "item")?;
        let mut set = (*matched).clone();
        let shown_item = if item.is_empty() {
            String::new()
        } else {
            env.items
                .get(item)
                .cloned()
                .unwrap_or_else(|| item.to_owned())
        };
        set["item"] = json!(shown_item);
        let key = canonicalize(&set).map_err(|e| Stop::Fatal(RowsError::Data(format!("{e:?}"))))?;
        let paste = match self.pastes.get(&key) {
            Some(paste) => paste.clone(),
            None => {
                let paste = self
                    .exporter
                    .paste(&set)
                    .map_err(|e| Stop::Fatal(RowsError::Source(e)))?;
                self.pastes.insert(key, paste.clone());
                paste
            }
        };
        let boosts = match (&shown, bench) {
            (Some(mon), false) => boosts_of(mon),
            _ => [0; 5],
        };
        Ok(OwnSlot {
            name: name.to_owned(),
            ability: matched["ability"].as_str().unwrap_or_default().to_owned(),
            unpriced: None,
            fighter: Fighter {
                paste,
                hp: match max {
                    Some(max) if hp != max => Some(hp),
                    _ => None,
                },
                status: match status {
                    None | Some("fnt") => None,
                    Some(status) => Some(status.to_owned()),
                },
                boosts,
                mega: match (&shown, bench) {
                    (Some(mon), _) => mon["mega"].as_bool().unwrap_or(false),
                    _ => false,
                },
                ability: None,
            },
        })
    }

    /// The opposing active Pokemon with the sets the source gives them, by choice location (`foesOfG`), built once per pass.
    fn foes_now(&mut self) -> R<()> {
        if self.foes.is_some() {
            return Ok(());
        }
        if let Some(seen) = self.seen {
            return self.foes_corrected(seen);
        }
        let results = self.sets_of_foes(self.actives, None)?;
        let state = self.state;
        let slots = state["opponent"]["slots"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        let mut letters: Vec<&String> = slots.keys().collect();
        letters.sort();
        let roster = state["opponent"]["roster"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let mut out = Vec::new();
        let mut deferred = false;
        for (position, letter) in letters.iter().enumerate() {
            let Some(index) = slots[*letter].as_u64() else {
                continue;
            };
            let Some(mon) = roster.get(usize::try_from(index).unwrap_or(usize::MAX)) else {
                continue;
            };
            if mon["fainted"].as_bool().unwrap_or(false) {
                continue;
            }
            let Some(entry) = results.iter().find(|e| letter.chars().eq([e.slot])) else {
                return fatal("an opposing active has no set entry");
            };
            let Some(set) = &entry.set else {
                return Err(Stop::Assumed);
            };
            let Some(percent) = set.shown_hp_percent.filter(|p| *p != 0) else {
                continue;
            };
            let max = match self.max_hp(&set.paste) {
                Err(Stop::Pending) => {
                    deferred = true;
                    continue;
                }
                other => other?,
            };
            let hp = assumed_hp(percent, max, &self.env.hp_rounding)?;
            let mut moves = set.moves.clone();
            moves.sort();
            moves.dedup();
            out.push(Foe {
                moves,
                fighter: Fighter {
                    paste: set.paste.clone(),
                    hp: (hp != max).then_some(hp),
                    status: mon["status"].as_str().map(str::to_owned),
                    boosts: boosts_of(mon),
                    mega: set.mega,
                    ability: None,
                },
                loc: i64::try_from(position + 1).unwrap_or(i64::MAX),
                unpriced: None,
            });
        }
        if deferred {
            return Err(Stop::Pending);
        }
        self.foes = Some(out);
        Ok(())
    }

    /// The sets of the opposing actives from the build's source, its declared-status questions asked of the probe.
    fn sets_of_foes(
        &mut self,
        actives: &[(char, MonFacts)],
        sheet: Option<&[SheetEntry]>,
    ) -> R<Vec<FoeSet>> {
        if let Some(sets) = &*self.given {
            return Ok(sets.clone());
        }
        let env = self.env;
        let memo = self.memo;
        let state = self.state;
        let hit_steps = self.seen.is_some();
        let pending = &mut self.pending;
        let mut oracle = |question: &Declared<'_>| -> Result<bool, String> {
            let asked: Value = serde_json::from_str(question.query).map_err(|e| e.to_string())?;
            let paste = asked["paste"].as_str().unwrap_or("").to_owned();
            let mut boosts = Map::new();
            for key in STATS {
                boosts.insert(key.to_owned(), asked["boosts"][key].clone());
            }
            let mega = asked["mega"].clone();
            let combatant = |status: Value| json!({"set": paste, "boosts": boosts, "status": status, "hp": null, "mega": mega});
            let body = damage_query(
                &combatant(Value::Null),
                &combatant(asked["status"].clone()),
                asked["move"].as_str().unwrap_or(""),
                &field_of(env, state, false),
                hit_steps,
            );
            let query = query_of(env, body).map_err(|e| e.to_string())?;
            match memo.get(&query.hash) {
                None => {
                    if !pending.iter().any(|q| q.hash == query.hash) {
                        pending.push(query);
                    }
                    Err(PENDING.to_owned())
                }
                Some(Reply::Refused { message }) if message.starts_with(STATUS_REFUSED) => Ok(true),
                Some(Reply::Refused { .. }) => Err("probe".to_owned()),
                Some(Reply::Result(value)) if value["kind"] == "refused" => {
                    Err("refused".to_owned())
                }
                Some(Reply::Result(_)) => Ok(false),
            }
        };
        let request = FoeRequest {
            state,
            actives,
            index: self.index,
            sheet,
        };
        match self.foe_sets.sets(&request, &mut oracle) {
            Ok(sets) => {
                *self.given = Some(sets.clone());
                Ok(sets)
            }
            Err(AssumedError::Oracle(why)) if why == PENDING => Err(Stop::Pending),
            Err(AssumedError::Oracle(why)) if why == "probe" => Err(Stop::Probe),
            Err(AssumedError::Oracle(why)) if why == "refused" => {
                Err(damage_error("the probe refused a set the baseline built"))
            }
            Err(other) => Err(Stop::Fatal(RowsError::Source(other.to_string()))),
        }
    }

    fn foes(&self) -> &[Foe] {
        self.foes.as_deref().unwrap_or(&[])
    }
}

/// `damageValues`: integers from the engine's rolls, or the probe's closed reason.
fn damage_values(result: &Value) -> R<Map<String, Value>> {
    let mut out = Map::new();
    if result["kind"] == "unsupported" {
        let reason = text_of(&result["reason"], "a reason")?;
        if reason == "history_unknown" {
            return Err(Stop::Refuse(refusal(
                "MechanicsResultError",
                "history_unknown answers a query that declares an unknown history fact",
            )));
        }
        out.insert("kind".to_owned(), json!("unsupported"));
        out.insert("reason".to_owned(), json!(reason));
        return Ok(out);
    }
    let answer = &result["answer"];
    if result["kind"] != "computed" || answer["kind"] != "damage" {
        return Err(damage_error(
            "the probe gave no damage answer to a damage query",
        ));
    }
    let rolls: Vec<i64> = answer["no_crit"].as_array().map_or(Vec::new(), |list| {
        list.iter().filter_map(Value::as_i64).collect()
    });
    let hp = answer["hp_current"].as_i64().unwrap_or(0);
    let Some(values) = damage::values(&rolls, hp) else {
        return Err(Stop::Refuse(refusal("RangeError", damage::RANGE)));
    };
    out.insert("kind".to_owned(), json!("computed"));
    out.insert("mean_ppm".to_owned(), json!(values.mean_ppm));
    out.insert("max_ppm".to_owned(), json!(values.max_ppm));
    out.insert("min_ppm".to_owned(), json!(values.min_ppm));
    let ohko = if answer["ko"]["kind"] == "counts" {
        answer["ko"]["ohko_no_crit"].clone()
    } else {
        Value::Null
    };
    out.insert("ohko_rolls".to_owned(), ohko);
    Ok(out)
}

fn merged(mut base: Map<String, Value>, values: Map<String, Value>) -> Value {
    base.extend(values);
    Value::Object(base)
}

fn keyed(pairs: &[(&str, Value)]) -> Map<String, Value> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect()
}

/// The slot parts of every candidate, each the request's active count long.
fn parsed_candidates(candidates: &[String], slots: usize) -> R<Vec<Vec<Part>>> {
    let mut out = Vec::new();
    for choice in candidates {
        let mut parts = Vec::new();
        for part in choice::parts(choice) {
            parts.push(
                part.map_err(|e| Stop::Refuse(refusal(choice::ChoiceError::CLASS, e.message())))?,
            );
        }
        if parts.len() != slots {
            return Err(damage_error(
                "a choice has a different number of parts than the request has active Pokemon",
            ));
        }
        out.push(parts);
    }
    Ok(out)
}

impl Pass<'_> {
    /// The move of the request's active slot at `index` (from 1): its id and target type.
    fn request_move(&self, slot: usize, index: u64) -> R<(String, Option<String>)> {
        let body = self.body;
        let active = array_of(&body["active"], "active")?;
        let entry = object_of(active.get(slot).unwrap_or(&Value::Null), "an active entry")?;
        let moves = array_of(entry.get("moves").unwrap_or(&Value::Null), "moves")?;
        let at = usize::try_from(index - 1).unwrap_or(usize::MAX);
        let slot_move = object_of(
            moves.get(at).unwrap_or(&Value::Null),
            "a move of the request",
        )?;
        let id = text_of(slot_move.get("id").unwrap_or(&Value::Null), "a move id")?.to_owned();
        let kind = slot_move
            .get("target")
            .and_then(Value::as_str)
            .map(str::to_owned);
        Ok((id, kind))
    }

    /// `damageRowsG`: one damage query per distinct (slot, move position, target position, Mega flag) that some candidate uses
    /// with a damaging move into an opposing active, in canonical order.
    fn damage_rows(&mut self, own: &[OwnSlot], parsed: &[Vec<Part>]) -> R<Vec<Value>> {
        let mut rows: BTreeMap<(usize, u64, i64, bool), Value> = BTreeMap::new();
        let mut deferred = false;
        // Hundreds of joint candidates are made of a few parts: each part is read once, and each row asked for once in a pass. A
        // query that is still to come has no row yet, so the rows alone cannot tell that it was asked for.
        let mut read: BTreeSet<(usize, u64, Option<i64>, bool)> = BTreeSet::new();
        let mut asked: BTreeSet<(usize, u64, i64, bool)> = BTreeSet::new();
        for parts in parsed {
            for (slot, part) in parts.iter().enumerate() {
                let Part::Move {
                    index,
                    target: aim,
                    mega,
                } = *part
                else {
                    continue;
                };
                if !read.insert((slot, index, aim, mega)) {
                    continue;
                }
                let (id, kind) = self.request_move(slot, index)?;
                let Some((category, _)) = self.env.moves.get(&id) else {
                    continue;
                };
                if category == "Status" {
                    continue;
                }
                let hit = match target::kind_of(kind.as_deref()).map_err(damage_error)? {
                    Kind::None => None,
                    Kind::Single => {
                        if aim.is_none() {
                            return Err(damage_error("a move that needs a target has none"));
                        }
                        Some(aim)
                    }
                    Kind::Random | Kind::Every => Some(None),
                };
                let Some(aim) = hit else { continue };
                self.foes_now()?;
                let locs: Vec<i64> = self
                    .foes()
                    .iter()
                    .map(|foe| foe.loc)
                    .filter(|loc| aim.is_none_or(|a| a == *loc))
                    .collect();
                for loc in locs {
                    let key = (slot, index, loc, mega);
                    if !asked.insert(key) {
                        continue;
                    }
                    let mine = &own[slot].fighter;
                    let foe = self
                        .foes()
                        .iter()
                        .position(|foe| foe.loc == loc)
                        .ok_or(Stop::Assumed)?;
                    let base = keyed(&[
                        ("slot", json!(slot)),
                        ("move", json!(index)),
                        ("target", json!(loc)),
                        ("mega", json!(mega)),
                    ]);
                    if let Some(cause) = own[slot].unpriced.or(self.foes()[foe].unpriced) {
                        *self.unpriced.entry(cause.name()).or_default() += 1;
                        let none = [
                            ("kind", json!("unsupported")),
                            ("reason", json!("query_kind")),
                        ];
                        rows.insert(key, merged(base, keyed(&none)));
                        continue;
                    }
                    let (theirs, mut mine) = (self.foes()[foe].fighter.clone(), mine.clone());
                    if mega {
                        mine = evolving(mine);
                    }
                    match self.damage_values_of(
                        &mine,
                        mine.mega || mega,
                        &theirs,
                        theirs.mega,
                        &id,
                        true,
                    ) {
                        Err(Stop::Pending) => deferred = true,
                        Err(other) => return Err(other),
                        Ok(values) => {
                            rows.insert(key, merged(base, values));
                        }
                    }
                }
            }
        }
        if deferred {
            return Err(Stop::Pending);
        }
        Ok(rows.into_values().collect())
    }
}

// ------------------------------------------------------------------------------------------------ the arrays of /2

/// Why a speed or priority row is `unsupported`, or the answer of a speed-order query.
enum Order {
    Answer(Value),
    Unsupported(String),
}

fn fainted(member: &Value) -> R<bool> {
    let condition = text_of(&member["condition"], "condition")?;
    Ok(condition.ends_with(" fnt"))
}

impl Pass<'_> {
    /// One `speed_order` query: `own` and `foes` declared, the given actions asked, the field declared with the own side first.
    fn order(
        &mut self,
        own: &[(&Fighter, bool)],
        foes: &[&Fighter],
        actions: Vec<Value>,
    ) -> R<Order> {
        let sides = json!([
            own.iter()
                .map(|(f, mega)| f.combatant(*mega))
                .collect::<Vec<_>>(),
            foes.iter().map(|f| f.combatant(f.mega)).collect::<Vec<_>>(),
        ]);
        let body = json!({"kind": "speed_order", "sides": sides, "actions": actions, "state": self.field(true)});
        let asked = match self.ask(body) {
            Err(Stop::Probe) => return Ok(Order::Unsupported("query_kind".to_owned())),
            other => other?,
        };
        let result = match asked {
            Asked::Limit(limit) => return Ok(Order::Unsupported(limit.to_owned())),
            Asked::Result(result) => result,
        };
        if result["kind"] == "unsupported" {
            let reason = text_of(&result["reason"], "a reason")?;
            if reason == "history_unknown" {
                return Err(Stop::Refuse(refusal(
                    "MechanicsResultError",
                    "history_unknown answers a query that declares an unknown history fact",
                )));
            }
            return Ok(Order::Unsupported(reason.to_owned()));
        }
        if result["kind"] != "computed" || result["answer"]["kind"] != "speed_order" {
            return Err(damage_error(
                "the probe gave no speed order to a speed-order query",
            ));
        }
        Ok(Order::Answer(result["answer"].clone()))
    }
}

/// The index of the tie group that holds `action`.
fn group(answer: &Value, action: usize) -> Option<usize> {
    let wanted = u64::try_from(action).ok()?;
    answer["groups"].as_array()?.iter().position(|members| {
        members
            .as_array()
            .is_some_and(|m| m.iter().any(|a| a.as_u64() == Some(wanted)))
    })
}

fn switch_actions(own: usize, foes: usize) -> Vec<Value> {
    let mut out = Vec::new();
    for position in 0..own {
        out.push(json!({"side": 0, "position": position, "move": null, "mega": false}));
    }
    for position in 0..foes {
        out.push(json!({"side": 1, "position": position, "move": null, "mega": false}));
    }
    out
}

/// A part of the request an own Pokemon plays (`Entry` of the reference).
struct OwnPart {
    entry: usize,
    mega: bool,
}

impl Pass<'_> {
    /// One `threats` row per (own Pokemon and variant, foe, revealed damaging move that reaches an opposing Pokemon).
    fn threats(&mut self, entries: &[Entry], megas: &BTreeSet<usize>) -> R<Vec<Value>> {
        let mut out: Vec<(usize, bool, i64, String, Value)> = Vec::new();
        let mut deferred = false;
        for entry in entries {
            let variants: &[bool] = match entry.slot {
                Some(slot) if megas.contains(&slot) => &[false, true],
                _ => &[false],
            };
            for &mega in variants {
                for foe_at in 0..self.foes().len() {
                    let (theirs, loc, revealed) = {
                        let foe = &self.foes()[foe_at];
                        (foe.fighter.clone(), foe.loc, foe.moves.clone())
                    };
                    for mv in revealed {
                        let Some((category, kind)) = self.env.moves.get(&mv).cloned() else {
                            continue;
                        };
                        if category == "Status"
                            || target::kind_of(Some(kind.as_str())).map_err(damage_error)?
                                == Kind::None
                        {
                            continue;
                        }
                        let mine = entry.fighter.clone();
                        match self.damage_values_of(
                            &theirs,
                            theirs.mega,
                            &mine,
                            mine.mega || mega,
                            &mv,
                            false,
                        ) {
                            Err(Stop::Pending) => deferred = true,
                            Err(other) => return Err(other),
                            Ok(values) => {
                                let base = keyed(&[
                                    ("own", json!(entry.position)),
                                    ("mega", json!(mega)),
                                    ("foe", json!(loc)),
                                    ("move", json!(mv)),
                                ]);
                                out.push((
                                    entry.position,
                                    mega,
                                    loc,
                                    mv.clone(),
                                    merged(base, values),
                                ));
                            }
                        }
                    }
                }
            }
        }
        if deferred {
            return Err(Stop::Pending);
        }
        out.sort_by(|a, b| (a.0, a.1, a.2, &a.3).cmp(&(b.0, b.1, b.2, &b.3)));
        Ok(out.into_iter().map(|row| row.4).collect())
    }

    /// One `speeds` row per (own position, own Mega flag, foe location).
    fn speeds(&mut self, entries: &[Entry], megas: &BTreeSet<usize>) -> R<Vec<Value>> {
        if self.foes().is_empty() {
            return Ok(Vec::new());
        }
        let foe_fighters: Vec<Fighter> = self.foes().iter().map(|f| f.fighter.clone()).collect();
        let foe_locs: Vec<i64> = self.foes().iter().map(|f| f.loc).collect();
        let foe_refs: Vec<&Fighter> = foe_fighters.iter().collect();
        let mut out: Vec<(usize, bool, i64, Value)> = Vec::new();
        let mut deferred = false;
        let mut groups: Vec<Vec<OwnPart>> = Vec::new();
        for at in (0..entries.len()).step_by(2) {
            groups.push(
                (at..entries.len().min(at + 2))
                    .map(|entry| OwnPart { entry, mega: false })
                    .collect(),
            );
        }
        for (entry_at, entry) in entries.iter().enumerate() {
            if matches!(entry.slot, Some(slot) if megas.contains(&slot)) {
                groups.push(vec![OwnPart {
                    entry: entry_at,
                    mega: true,
                }]);
            }
        }
        for owns in groups {
            let rows = |owns: &[&OwnPart], asked: &Order| -> R<Vec<(usize, bool, i64, Value)>> {
                let mut rows = Vec::new();
                for (index, own) in owns.iter().enumerate() {
                    for (other, loc) in foe_locs.iter().enumerate() {
                        let position = entries[own.entry].position;
                        let key = keyed(&[
                            ("own", json!(position)),
                            ("mega", json!(own.mega)),
                            ("foe", json!(loc)),
                        ]);
                        let row = match asked {
                            Order::Unsupported(reason) => merged(
                                key,
                                keyed(&[("kind", json!("unsupported")), ("reason", json!(reason))]),
                            ),
                            Order::Answer(answer) => {
                                let (Some(mine), Some(theirs)) =
                                    (group(answer, index), group(answer, owns.len() + other))
                                else {
                                    return Err(damage_error(
                                        "a speed order names every action in some group",
                                    ));
                                };
                                let relation = if mine < theirs {
                                    "own_first"
                                } else if mine == theirs {
                                    "tie"
                                } else {
                                    "foe_first"
                                };
                                merged(
                                    key,
                                    keyed(&[
                                        ("kind", json!("computed")),
                                        ("relation", json!(relation)),
                                    ]),
                                )
                            }
                        };
                        rows.push((position, own.mega, *loc, row));
                    }
                }
                Ok(rows)
            };
            let fighters = |list: &[&OwnPart]| -> Vec<(Fighter, bool)> {
                list.iter()
                    .map(|p| {
                        let f = entries[p.entry].fighter.clone();
                        let mega = f.mega || p.mega;
                        (f, mega)
                    })
                    .collect()
            };
            let refs: Vec<&OwnPart> = owns.iter().collect();
            let own_fighters = fighters(&refs);
            let own_refs: Vec<(&Fighter, bool)> =
                own_fighters.iter().map(|(f, m)| (f, *m)).collect();
            let asked = match self.order(
                &own_refs,
                &foe_refs,
                switch_actions(refs.len(), foe_refs.len()),
            ) {
                Err(Stop::Pending) => {
                    deferred = true;
                    continue;
                }
                other => other?,
            };
            if matches!(asked, Order::Answer(_)) || refs.len() == 1 {
                out.extend(rows(&refs, &asked)?);
                continue;
            }
            for single in &refs {
                let one = [*single];
                let own_one = fighters(&one);
                let own_one_refs: Vec<(&Fighter, bool)> =
                    own_one.iter().map(|(f, m)| (f, *m)).collect();
                match self.order(&own_one_refs, &foe_refs, switch_actions(1, foe_refs.len())) {
                    Err(Stop::Pending) => deferred = true,
                    Err(other) => return Err(other),
                    Ok(asked) => out.extend(rows(&one, &asked)?),
                }
            }
        }
        if deferred {
            return Err(Stop::Pending);
        }
        out.sort_by_key(|a| (a.0, a.1, a.2));
        Ok(out.into_iter().map(|row| row.3).collect())
    }
}

/// An own move part of the candidates and where its priority goes.
struct Pending {
    action: Value,
    own: Option<(usize, u64, bool)>,
    foe: Option<(i64, String)>,
}

fn priority_value(order: &Order, index: usize) -> Map<String, Value> {
    match order {
        Order::Unsupported(reason) => {
            keyed(&[("kind", json!("unsupported")), ("reason", json!(reason))])
        }
        Order::Answer(answer) => keyed(&[
            ("kind", json!("computed")),
            ("priority", answer["actions"][index]["priority"].clone()),
        ]),
    }
}

impl Pass<'_> {
    /// `own_priorities` and `foe_priorities`: the engine's priority key of each move asked, from batched `speed_order` queries.
    fn priorities(
        &mut self,
        parsed: &[Vec<Part>],
        entries: &[Entry],
    ) -> R<(Vec<Value>, Vec<Value>)> {
        let none = (Vec::new(), Vec::new());
        let body = self.body;
        if !body["active"].is_array() {
            return Ok(none);
        }
        // Every distinct own move part of the candidates, by slot and Mega flag.
        let mut parts: Vec<(usize, u64, bool, String)> = Vec::new();
        let mut seen: BTreeSet<(usize, u64, bool)> = BTreeSet::new();
        let mut own_rows: Vec<(usize, u64, bool, Value)> = Vec::new();
        for list in parsed {
            for (slot, part) in list.iter().enumerate() {
                let Part::Move { index, mega, .. } = *part else {
                    continue;
                };
                if !seen.insert((slot, index, mega)) {
                    continue;
                }
                let (id, _) = self.request_move(slot, index)?;
                if self.env.moves.contains_key(&id) {
                    parts.push((slot, index, mega, id));
                } else {
                    let base = keyed(&[
                        ("slot", json!(slot)),
                        ("move", json!(index)),
                        ("mega", json!(mega)),
                    ]);
                    let values = keyed(&[
                        ("kind", json!("unsupported")),
                        ("reason", json!("query_kind")),
                    ]);
                    own_rows.push((slot, index, mega, merged(base, values)));
                }
            }
        }
        let actives: Vec<&Entry> = entries.iter().filter(|e| e.slot.is_some()).collect();
        if actives.is_empty() {
            return Ok(none);
        }
        let own_fighters: Vec<Fighter> = actives.iter().map(|e| e.fighter.clone()).collect();
        let foe_fighters: Vec<Fighter> = if self.foes().is_empty() {
            vec![own_fighters[0].clone()]
        } else {
            self.foes().iter().map(|f| f.fighter.clone()).collect()
        };
        let foe_locs: Vec<i64> = self.foes().iter().map(|f| f.loc).collect();
        let foe_moves: Vec<Vec<String>> = self.foes().iter().map(|foe| foe.moves.clone()).collect();
        let foe_refs: Vec<&Fighter> = foe_fighters.iter().collect();
        let mut foe_rows: Vec<(i64, String, Value)> = Vec::new();
        let mut deferred = false;

        // The batch, then one action at a time if the batch is not answered: (the action, its order, its index in that order).
        let ask_pending = |this: &mut Self,
                           own: &[&Fighter],
                           pending: &[Pending]|
         -> R<Vec<(usize, Order, usize)>> {
            let own_refs: Vec<(&Fighter, bool)> = own.iter().map(|f| (*f, f.mega)).collect();
            let actions: Vec<Value> = pending.iter().map(|p| p.action.clone()).collect();
            let asked = this.order(&own_refs, &foe_refs, actions)?;
            if matches!(asked, Order::Answer(_)) || pending.len() == 1 {
                return Ok((0..pending.len())
                    .map(|i| (i, clone_order(&asked), i))
                    .collect());
            }
            let mut each = Vec::new();
            for (i, single) in pending.iter().enumerate() {
                let one = this.order(&own_refs, &foe_refs, vec![single.action.clone()])?;
                each.push((i, one, 0));
            }
            Ok(each)
        };

        let own_queues: Vec<Vec<&(usize, u64, bool, String)>> = actives
            .iter()
            .map(|entry| {
                let mut queue: Vec<_> = parts
                    .iter()
                    .filter(|p| Some(p.0) == entry.slot && !p.2)
                    .collect();
                queue.sort_by_key(|p| p.1);
                queue
            })
            .collect();
        let rounds = own_queues
            .iter()
            .map(Vec::len)
            .chain(foe_moves.iter().map(Vec::len))
            .max()
            .unwrap_or(0);
        for k in 0..rounds {
            let mut pending: Vec<Pending> = Vec::new();
            for (index, queue) in own_queues.iter().enumerate() {
                if let Some(part) = queue.get(k) {
                    pending.push(Pending {
                        action: json!({"side": 0, "position": index, "move": part.3, "mega": false}),
                        own: Some((part.0, part.1, false)),
                        foe: None,
                    });
                }
            }
            for (index, queue) in foe_moves.iter().enumerate() {
                if let Some(mv) = queue.get(k) {
                    pending.push(Pending {
                        action: json!({"side": 1, "position": index, "move": mv, "mega": false}),
                        own: None,
                        foe: Some((foe_locs[index], mv.clone())),
                    });
                }
            }
            if pending.is_empty() {
                continue;
            }
            let own_refs: Vec<&Fighter> = own_fighters.iter().collect();
            match ask_pending(self, &own_refs, &pending) {
                Err(Stop::Pending) => deferred = true,
                Err(other) => return Err(other),
                Ok(answers) => {
                    for (i, order, at) in answers {
                        place(
                            &pending[i],
                            priority_value(&order, at),
                            &mut own_rows,
                            &mut foe_rows,
                        );
                    }
                }
            }
        }
        // The Mega variant of a slot: its Pokemon alone, each move asked with the Mega Evolution this turn.
        for entry in &actives {
            let mut queue: Vec<_> = parts
                .iter()
                .filter(|p| Some(p.0) == entry.slot && p.2)
                .collect();
            queue.sort_by_key(|p| p.1);
            for part in queue {
                let pending = [Pending {
                    action: json!({"side": 0, "position": 0, "move": part.3, "mega": true}),
                    own: Some((part.0, part.1, true)),
                    foe: None,
                }];
                match ask_pending(self, &[&entry.fighter], &pending) {
                    Err(Stop::Pending) => deferred = true,
                    Err(other) => return Err(other),
                    Ok(answers) => {
                        for (i, order, at) in answers {
                            place(
                                &pending[i],
                                priority_value(&order, at),
                                &mut own_rows,
                                &mut foe_rows,
                            );
                        }
                    }
                }
            }
        }
        if deferred {
            return Err(Stop::Pending);
        }
        own_rows.sort_by_key(|a| (a.0, a.1, a.2));
        foe_rows.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
        Ok((
            own_rows.into_iter().map(|r| r.3).collect(),
            foe_rows.into_iter().map(|r| r.2).collect(),
        ))
    }
}

fn clone_order(order: &Order) -> Order {
    match order {
        Order::Answer(a) => Order::Answer(a.clone()),
        Order::Unsupported(r) => Order::Unsupported(r.clone()),
    }
}

/// File one action's priority value under its row.
fn place(
    pending: &Pending,
    values: Map<String, Value>,
    own_rows: &mut Vec<(usize, u64, bool, Value)>,
    foe_rows: &mut Vec<(i64, String, Value)>,
) {
    if let Some((slot, index, mega)) = pending.own {
        let base = keyed(&[
            ("slot", json!(slot)),
            ("move", json!(index)),
            ("mega", json!(mega)),
        ]);
        own_rows.push((slot, index, mega, merged(base, values)));
    } else if let Some((loc, mv)) = &pending.foe {
        let base = keyed(&[("foe", json!(loc)), ("move", json!(mv))]);
        foe_rows.push((*loc, mv.clone(), merged(base, values)));
    }
}

// ------------------------------------------------------------------------------------------------ the builders

impl Pass<'_> {
    /// The features of the request under `probe-damage/1` (`candidateFeaturesG`).
    fn features_1(&mut self, hash: &str, candidates: &[String]) -> R<Value> {
        self.foes = None;
        let body = self.body;
        let slots = array_of(&body["active"], "active")?.len();
        let own = (0..slots)
            .map(|slot| self.own_slot(self.team, slot, false))
            .collect::<R<Vec<_>>>()?;
        let parsed = parsed_candidates(candidates, slots)?;
        let rows = self.damage_rows(&own, &parsed)?;
        Ok(json!({"feature_set": SET_1, "feature_set_hash": hash, "rows": rows}))
    }

    /// The features of the request under `probe-damage/2` (`buildArrays`).
    fn features_2(&mut self, hash: &str, candidates: &[String]) -> R<Value> {
        self.foes = None;
        let body = self.body;
        let side = object_of(&body["side"], "side")?;
        let pokemon: Vec<Value> =
            array_of(side.get("pokemon").unwrap_or(&Value::Null), "side.pokemon")?.clone();
        for member in &pokemon {
            object_of(member, "a side Pokemon")?;
        }
        let slots = array_of(&body["active"], "active")?.len();
        let parsed = parsed_candidates(candidates, slots)?;
        self.foes_now()?; // every array but the rows needs the foes
        let own = (0..slots)
            .map(|slot| self.own_slot(self.team, slot, false))
            .collect::<R<Vec<_>>>()?;
        let rows = self.damage_rows(&own, &parsed)?;

        // The own Pokemon the arrays are about: the living actives and every benched Pokemon a `switch N` candidate names.
        let mut entries: Vec<Entry> = Vec::new();
        for (index, slot) in own.iter().enumerate() {
            let member = pokemon
                .get(index)
                .ok_or_else(|| damage_error("an active slot has no Pokemon"))?;
            if !fainted(member)? {
                entries.push(Entry {
                    position: index,
                    fighter: slot.fighter.clone(),
                    slot: Some(index),
                });
            }
        }
        let mut benched: BTreeSet<u64> = BTreeSet::new();
        for parts in &parsed {
            for part in parts {
                if let Part::Switch(to) = part {
                    benched.insert(to - 1);
                }
            }
        }
        for position in benched {
            let at = usize::try_from(position).unwrap_or(usize::MAX);
            let member = pokemon.get(at).ok_or_else(|| {
                damage_error("a switch candidate names a Pokemon the request does not list")
            })?;
            if !fainted(member)? {
                let slot = self.own_slot(self.team, at, true)?;
                entries.push(Entry {
                    position: at,
                    fighter: slot.fighter,
                    slot: None,
                });
            }
        }
        entries.sort_by_key(|e| e.position);
        // An own Mega variant exists for an active slot where some candidate Mega Evolves.
        let mut megas: BTreeSet<usize> = BTreeSet::new();
        for parts in &parsed {
            for (slot, part) in parts.iter().enumerate() {
                if matches!(part, Part::Move { mega: true, .. }) {
                    megas.insert(slot);
                }
            }
        }
        // The parts are asked one after another, so a round holds the queries of every part the pass reaches.
        let mut deferred = false;
        let threats = defer(self.threats(&entries, &megas), &mut deferred)?;
        let speeds = defer(self.speeds(&entries, &megas), &mut deferred)?;
        let priorities = match self.priorities(&parsed, &entries) {
            Err(Stop::Pending) => {
                deferred = true;
                None
            }
            Err(other) => return Err(other),
            Ok(pair) => Some(pair),
        };
        if deferred {
            return Err(Stop::Pending);
        }
        let (own_priorities, foe_priorities) = priorities.unwrap_or_default();
        Ok(json!({
            "feature_set": SET_2,
            "feature_set_hash": hash,
            "rows": rows,
            "threats": threats.unwrap_or_default(),
            "speeds": speeds.unwrap_or_default(),
            "own_priorities": own_priorities,
            "foe_priorities": foe_priorities,
        }))
    }
}

/// A part of the arrays: a query still to come is noted and the next part is reached too (their queries share the round).
fn defer<T>(result: R<T>, deferred: &mut bool) -> R<Option<T>> {
    match result {
        Err(Stop::Pending) => {
            *deferred = true;
            Ok(None)
        }
        Err(other) => Err(other),
        Ok(value) => Ok(Some(value)),
    }
}

/// The reference's refusal a stop stands for (`refusing`: the baseline's fall-back signals become `FeatureBuildError`).
fn refusal_of(stop: Stop) -> Result<Refusal, RowsError> {
    match stop {
        Stop::Refuse(refusal) => Ok(refusal),
        Stop::Probe => Ok(build_error("probe_refused")),
        Stop::Gap => Ok(build_error("reader_gap")),
        Stop::Assumed => Ok(build_error("assumed_set")),
        Stop::Fatal(error) => Err(error),
        Stop::Pending => Err(RowsError::Data(
            "a pass ended pending with no query".to_owned(),
        )),
    }
}

/// How many rounds a request may take: a pass that asks a new query each round ends long before.
const MAX_ROUNDS: usize = 100_000;

/// What a seat's builds keep from one request to the next: the reference's memo of one game and seat.
#[derive(Debug, Default)]
pub struct Kept {
    /// The probe's answers so far, by query hash.
    pub memo: HashMap<String, Reply>,
    pub pastes: HashMap<String, String>,
    /// Rounds taken and queries asked of the probe, for the report.
    pub rounds: usize,
    pub asked: usize,
    /// The rows of the corrected sets, and those without a number by cause.
    pub state_rows: usize,
    pub unpriced: BTreeMap<&'static str, usize>,
}

/// Everything the builds of one call share.
pub struct Game<'g> {
    pub env: &'g RowsEnv,
    /// The feature sets to build.
    pub sets: Sets,
    /// Where the opposing actives' sets come from.
    pub foe_sets: &'g mut dyn FoeSets,
    pub probe: &'g mut dyn Probe,
    pub exporter: &'g mut dyn Exporter,
    /// `feature_set_hash` of each set built (a run reads them once from its configuration).
    pub hashes: &'g BTreeMap<String, String>,
    /// The candidates the engine enumerates, by the index of the request line.
    pub candidates: &'g BTreeMap<usize, Vec<String>>,
    pub kept: &'g mut Kept,
}

impl Game<'_> {
    /// The features of one move request under each set asked for, as query rounds: `Ok(Err(refusal))` is the reference's refusal.
    fn request(
        &mut self,
        index: usize,
        team: &[Value],
        state: &Value,
        body: &Value,
        actives: &[(char, MonFacts)],
        seen: Option<Seen<'_>>,
    ) -> Result<Result<Value, Refusal>, RowsError> {
        let candidates = self
            .candidates
            .get(&index)
            .ok_or_else(|| {
                RowsError::Data(format!("no candidates for the request at line {index}"))
            })?
            .clone();
        let hash_of = |set: &str, wanted: bool| -> Result<Option<String>, RowsError> {
            if !wanted {
                return Ok(None);
            }
            self.hashes
                .get(set)
                .cloned()
                .map(Some)
                .ok_or_else(|| RowsError::Data(format!("no feature_set_hash for {set}")))
        };
        let hash_1 = hash_of(SET_1, matches!(self.sets, Sets::One | Sets::Both))?;
        let hash_2 = hash_of(SET_2, matches!(self.sets, Sets::Two | Sets::Both))?;
        // Without a source for it, a set would read a sheet it does not name.
        let (set_now, seen) = match self.sets {
            Sets::Four => (
                SET_4,
                seen.map(|seen| Seen {
                    sheet: None,
                    ..seen
                }),
            ),
            Sets::Sheet => (SET_SHEET, seen),
            Sets::One | Sets::Two | Sets::Both => ("", None),
        };
        let hash_now = hash_of(set_now, seen.is_some())?;
        let (mut given, mut settled) = (None, Settled::default());
        for _ in 0..MAX_ROUNDS {
            let mut pass = Pass {
                settled: &mut settled,
                env: self.env,
                memo: &self.kept.memo,
                state,
                body,
                team,
                actives,
                index,
                foe_sets: &mut *self.foe_sets,
                given: &mut given,
                exporter: &mut *self.exporter,
                pastes: &mut self.kept.pastes,
                pending: Vec::new(),
                foes: None,
                seen,
                unpriced: BTreeMap::new(),
                state_rows: 0,
            };
            let now = hash_now
                .as_ref()
                .map(|hash| pass.features_now(set_now, hash, &candidates));
            let first = hash_1
                .as_ref()
                .map(|hash| pass.features_1(hash, &candidates));
            let second = match (&first, &hash_2) {
                (None | Some(Ok(_) | Err(Stop::Pending)), Some(hash)) => {
                    Some(pass.features_2(hash, &candidates))
                }
                _ => None,
            };
            let pending = std::mem::take(&mut pass.pending);
            let (unpriced, state_rows) = (std::mem::take(&mut pass.unpriced), pass.state_rows);
            drop(pass);
            if !pending.is_empty() {
                let replies = self.probe.answer(&pending).map_err(RowsError::Source)?;
                if replies.len() != pending.len() {
                    return Err(RowsError::Source(
                        "the probe answered another number of queries".to_owned(),
                    ));
                }
                self.kept.rounds += 1;
                self.kept.asked += pending.len();
                for (query, reply) in pending.into_iter().zip(replies) {
                    self.kept.memo.insert(query.hash, reply);
                }
                continue;
            }
            let mut value = Map::new();
            for (set, built) in [(SET_1, first), (SET_2, second), (set_now, now)] {
                match built {
                    Some(Ok(features)) => {
                        value.insert(set.to_owned(), features);
                    }
                    Some(Err(stop)) => return refusal_of(stop).map(Err),
                    None => {}
                }
            }
            self.kept.state_rows += state_rows;
            for (cause, count) in unpriced {
                *self.kept.unpriced.entry(cause).or_default() += count;
            }
            return Ok(Ok(Value::Object(value)));
        }
        Err(RowsError::Data(
            "a request did not settle in the rounds allowed".to_owned(),
        ))
    }
}

fn render<F>(f: F) -> Result<String, RowsError>
where
    F: FnOnce(&mut JsonWriter<'_, String>) -> Result<(), WriteError>,
{
    let mut out = String::new();
    let mut writer = JsonWriter::new(&mut out);
    f(&mut writer).map_err(|e| RowsError::Data(format!("{e:?}")))?;
    writer
        .finish()
        .map_err(|e| RowsError::Data(format!("{e:?}")))?;
    Ok(out)
}

fn state_of(reader: &PublicReader<'_>) -> Result<Value, RowsError> {
    serde_json::from_str(&render(|w| reader.write_state(w))?)
        .map_err(|e| RowsError::Data(e.to_string()))
}

fn record(index: usize, value: &Value) -> Result<Record, RowsError> {
    let jcs = canonicalize(&json!({"index": index, "value": value}))
        .map_err(|e| RowsError::Data(format!("{e:?}")))?;
    Ok(Record { index, jcs })
}

/// What was built for one move request.
#[derive(Clone, Debug, PartialEq)]
pub struct Built {
    /// The line of the request in the channel.
    pub index: usize,
    /// The features by feature set id, or the reference's refusal of the request.
    pub features: Result<Value, Refusal>,
}

/// One seat's channel, read forward once: each call goes on where the last one stopped, so a game costs its lines once and not once
/// per decision.
pub struct SeatRows<'p> {
    reader: Box<PublicReader<'p>>,
    seat: &'static str,
    /// Lines read.
    fed: usize,
    /// The line of the last request read, of any kind.
    previous: Option<usize>,
    /// A call failed: what was read is no longer known to be whole.
    failed: bool,
    /// A request was refused: the reference's stream ends there, and a seat in play forfeits.
    ended: bool,
    /// What the corrected sets read beside the reader's state: what each opposing Pokemon holds and which ability is in force on it, and the
    /// opponent's sheet in an open-sheet game.
    held: Option<Box<HeldFacts<'p>>>,
    sheet: Option<Vec<SheetEntry>>,
}

impl<'p> SeatRows<'p> {
    /// A reader at the start of the channel of `seat` (`p1` or `p2`), for the feature sets `tables` are of.
    ///
    /// # Errors
    /// [`RowsError::Reader`] for any other seat.
    #[inline(never)]
    pub fn new(seat: &str, tables: ReaderTables<'p>) -> Result<Self, RowsError> {
        let (player, seat) = match seat {
            "p1" => (0, "p1"),
            "p2" => (1, "p2"),
            _ => return Err(RowsError::Reader("unsupported player".to_owned())),
        };
        let reader = PublicReader::new(player, tables.public)
            .map(Box::new)
            .map_err(|_| RowsError::Reader("unsupported player".to_owned()))?;
        let held = tables
            .abilities
            .map(|abilities| HeldFacts::new(seat, abilities).map(Box::new))
            .transpose()
            .map_err(|_| RowsError::Reader("unsupported player".to_owned()))?;
        Ok(Self {
            reader,
            seat,
            fed: 0,
            previous: None,
            failed: false,
            ended: false,
            held,
            sheet: None,
        })
    }

    /// Read on in `lines`, the whole channel so far, to the next request that asks for a move, and build its features; `None` when the
    /// lines end first. A refusal ends the seat's rows, as it ends the reference's stream: every later call is an error.
    ///
    /// # Errors
    /// [`RowsError`]: a channel shorter than what was read, a line the public reader refuses, a missing table or answer, a probe that
    /// cannot answer. The request may already count as read, so every later call is an error too: the caller falls back to the
    /// references for the rest of the game.
    pub fn next_request(
        &mut self,
        game: &mut Game<'_>,
        lines: &[String],
        team: &[Value],
    ) -> Result<Option<Built>, RowsError> {
        if self.failed {
            return Err(RowsError::Reader(
                "the seat's reader failed before and reads no further".to_owned(),
            ));
        }
        if self.ended {
            return Err(RowsError::Reader(
                "the seat's rows ended at a refused request".to_owned(),
            ));
        }
        let built = self.read_on(game, lines, team);
        self.failed = built.is_err();
        self.ended = matches!(
            &built,
            Ok(Some(Built {
                features: Err(_),
                ..
            }))
        );
        built
    }

    fn read_on(
        &mut self,
        game: &mut Game<'_>,
        lines: &[String],
        team: &[Value],
    ) -> Result<Option<Built>, RowsError> {
        if game.sets.corrected() != self.held.is_some() {
            return Err(RowsError::Data(
                "the seat's readers were opened for another kind of feature set".to_owned(),
            ));
        }
        let rest = lines.get(self.fed..).ok_or_else(|| {
            RowsError::Reader("a seat reads one growing channel forward".to_owned())
        })?;
        for line in rest {
            let index = self.fed;
            self.note(line)?;
            self.feed(index, line)?;
            self.fed += 1;
            if !line.starts_with("|request|") {
                continue;
            }
            let since = self.previous.replace(index);
            let body: Value = serde_json::from_str(line.strip_prefix("|request|").unwrap_or(""))
                .unwrap_or(Value::Null);
            // The phase (`request.ts`): exactly one marker, and it is `active`.
            let markers = [
                body["teamPreview"] == Value::Bool(true),
                body["wait"] == Value::Bool(true),
                body["forceSwitch"].is_array(),
                body["active"].is_array(),
            ];
            if markers != [false, false, false, true] {
                continue;
            }
            // `openRequest`: a line the reader could not take since the previous request makes the state untrustworthy.
            let flagged = self
                .reader
                .flags()
                .any(|(at, _)| since.is_none_or(|s| at > s));
            let features = if flagged {
                Err(build_error("reader_flagged"))
            } else {
                let state = state_of(&self.reader)?;
                let mut actives = Vec::new();
                for (n, letter) in ('a'..='c').enumerate().take(POSITIONS) {
                    if let Some(mon) = self.reader.opponent_active(n).filter(|m| !m.fainted) {
                        actives.push((letter, mon));
                    }
                }
                let seen = self.held.as_deref().map(|held| Seen {
                    held,
                    sheet: self.sheet.as_deref(),
                });
                game.request(index, team, &state, &body, &actives, seen)?
            };
            return Ok(Some(Built { index, features }));
        }
        Ok(None)
    }

    /// What the corrected sets keep of a line beside the reader.
    fn note(&mut self, line: &str) -> Result<(), RowsError> {
        let Some(held) = &mut self.held else {
            return Ok(());
        };
        let foe = if self.seat == "p1" { "p2" } else { "p1" };
        let packed = line
            .strip_prefix("|showteam|")
            .and_then(|rest| rest.strip_prefix(foe)?.strip_prefix('|'));
        if let Some(packed) = packed {
            let sheet = parse_sheet(packed).map_err(|why| RowsError::Reader(why.to_owned()))?;
            self.sheet = Some(sheet);
        }
        held.feed(line).map_err(|_| {
            RowsError::Reader("the held facts do not take a line of the channel".to_owned())
        })
    }

    fn feed(&mut self, index: usize, line: &str) -> Result<(), RowsError> {
        let reader = &mut self.reader;
        let fed = if Line::new(line).kind() == Some("request") {
            let body = Line::new(line).rest().unwrap_or("");
            with_request(self.seat, body, |input| reader.feed(line, Some(&input)))
                .map_err(|_| RowsError::Reader(SHAPE_MESSAGE.to_owned()))?
        } else {
            reader.feed(line, None)
        };
        match fed {
            Err(CoreError::Overflow(field)) => Err(RowsError::Reader(format!(
                "capacity {} at line {index}",
                field.name()
            ))),
            _ => Ok(()),
        }
    }
}

/// The rows view of one channel for `seat`: at each `|request|` line that asks for a move, the features of the sets asked for, until
/// the first refusal, which ends the stream as a record of its own (the reference's `rowRecords`).
///
/// # Errors
/// [`RowsError`]: a line the public reader refuses, a missing table or answer, a probe that cannot answer. The caller falls
/// back to the references.
pub fn records(
    game: &mut Game<'_>,
    seat: &str,
    lines: &[String],
    team: &[Value],
) -> Result<Vec<Record>, RowsError> {
    let env = game.env;
    env.with_readers(game.sets, |tables| {
        let mut rows = SeatRows::new(seat, tables)?;
        let mut out = Vec::new();
        while let Some(Built { index, features }) = rows.next_request(game, lines, team)? {
            match features {
                Ok(value) => out.push(record(index, &value)?),
                Err(refusal) => {
                    let jcs = canonicalize(&json!({"index": index, "refusal": {"class": refusal.class, "line": null, "message": refusal.message}}))
                        .map_err(|e| RowsError::Data(format!("{e:?}")))?;
                    out.push(Record { index, jcs });
                    break;
                }
            }
        }
        Ok(out)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env() -> RowsEnv {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        RowsEnv::load(&root).unwrap()
    }

    #[test]
    fn a_damage_query_has_the_hit_steps_only_when_they_are_asked() {
        let (mon, state) = (json!({"set": "A"}), json!({"weather": null}));
        let plain = damage_query(&mon, &mon, "tackle", &state, false);
        assert_eq!(
            plain,
            json!({"kind": "damage", "attacker": mon, "defender": mon, "move": "tackle", "state": state})
        );
        let mut steps = damage_query(&mon, &mon, "tackle", &state, true);
        assert_eq!(
            steps.as_object_mut().unwrap().remove("hit_steps"),
            Some(json!(true))
        );
        assert_eq!(steps, plain);
    }

    #[test]
    fn the_errors_and_refusals_have_the_references_words() {
        for error in [
            RowsError::Reader("r".to_owned()),
            RowsError::Data("d".to_owned()),
            RowsError::Source("s".to_owned()),
        ] {
            assert!(error.to_string().starts_with("rows "));
        }
        let boxed: Box<dyn std::error::Error> = Box::new(RowsError::Data("d".to_owned()));
        assert!(boxed.to_string().contains('d'));
        for code in [
            "reader_flagged",
            "reader_gap",
            "assumed_set",
            "probe_refused",
        ] {
            let refusal = build_error(code);
            assert_eq!(refusal.class, "FeatureBuildError");
            assert!(!refusal.message.is_empty());
        }
        assert_eq!(
            refusal_of(Stop::Probe).unwrap(),
            build_error("probe_refused")
        );
        assert_eq!(refusal_of(Stop::Gap).unwrap(), build_error("reader_gap"));
        assert_eq!(
            refusal_of(Stop::Assumed).unwrap(),
            build_error("assumed_set")
        );
        assert_eq!(
            refusal_of(damage_error("x")).unwrap(),
            refusal("DamageAwareError", "x")
        );
        assert!(refusal_of(Stop::Pending).is_err());
        assert!(refusal_of(Stop::Fatal(RowsError::Data("d".to_owned()))).is_err());
        assert!(fatal::<()>("why").is_err());
    }

    #[test]
    fn a_condition_is_hit_points_and_maybe_a_status() {
        assert_eq!(condition("139/139"), Some((139, Some(139), None)));
        assert_eq!(condition("50/139 par"), Some((50, Some(139), Some("par"))));
        assert_eq!(condition("0 fnt"), Some((0, None, Some("fnt"))));
        assert_eq!(condition("7"), Some((7, None, None)));
        for bad in ["", "a/1", "1/", "1/2/3", "1 PAR", "1 ", "1 par x"] {
            assert_eq!(condition(bad), None, "{bad}");
        }
    }

    #[test]
    fn the_shown_percentage_rounds_as_the_record_states() {
        let hp = |p, m, r| assumed_hp(p, m, r).ok();
        assert_eq!(hp(50, 101, "floor"), Some(50));
        assert_eq!(hp(50, 101, "ceil"), Some(51));
        assert_eq!(hp(50, 101, "nearest"), Some(51));
        assert_eq!(hp(1, 10, "floor"), Some(1));
        assert_eq!(hp(100, 7, "ceil"), Some(7));
        assert_eq!(hp(0, 7, "floor"), Some(0));
        assert_eq!(hp(101, 7, "floor"), None);
        assert_eq!(hp(-1, 7, "floor"), None);
        assert_eq!(hp(5, 0, "floor"), None);
        // An absurd denominator is a refusal on every rounding, never an overflow.
        for rounding in ["floor", "ceil", "nearest"] {
            assert_eq!(hp(100, i64::MAX, rounding), None, "{rounding}");
            assert_eq!(hp(2, i64::MAX, rounding), None, "{rounding}");
        }
        // The product fits but the rounding's own sum does not.
        assert_eq!(hp(1, i64::MAX, "ceil"), None);
        assert_eq!(hp(1, i64::MAX, "nearest"), None);
        assert_eq!(hp(1, i64::MAX, "floor"), Some(i64::MAX / 100));
    }

    #[test]
    fn ids_and_texts_are_read_as_the_references_read_them() {
        assert_eq!(to_id("Mr. Mime-Galar"), "mrmimegalar");
        let value = json!({"a": "x", "b": 1, "c": [1], "d": {}});
        assert!(text_of(&value["a"], "a").is_ok());
        assert!(text_of(&value["b"], "b").is_err());
        assert!(array_of(&value["c"], "c").is_ok());
        assert!(array_of(&value["a"], "a").is_err());
        assert!(object_of(&value["d"], "d").is_ok());
        assert!(object_of(&value["c"], "c").is_err());
        assert!(string_of(&value["b"], "b").is_err());
    }

    #[test]
    fn a_damage_answer_becomes_integers_or_the_probes_closed_reason() {
        let computed = |ko: Value, rolls: Vec<i64>, hp: i64| json!({"kind": "computed", "answer": {"kind": "damage", "no_crit": rolls, "hp_current": hp, "ko": ko}});
        let counts =
            json!({"kind": "counts", "ohko_no_crit": 3, "ohko_crit": 4, "thko_no_crit": 5});
        let got = damage_values(&computed(counts, vec![10; 16], 100))
            .ok()
            .unwrap();
        assert_eq!(got["mean_ppm"], 100_000);
        assert_eq!(got["ohko_rolls"], 3);
        let got = damage_values(&computed(json!({"kind": "unsupported"}), vec![10; 16], 100))
            .ok()
            .unwrap();
        assert!(got["ohko_rolls"].is_null());
        let unsupported = json!({"kind": "unsupported", "reason": "random_effect"});
        assert_eq!(
            damage_values(&unsupported).ok().unwrap()["reason"],
            "random_effect"
        );
        let unknown = json!({"kind": "unsupported", "reason": "history_unknown"});
        assert!(damage_values(&unknown).is_err());
        assert!(damage_values(&json!({"kind": "computed", "answer": {"kind": "stats"}})).is_err());
        assert!(damage_values(&computed(json!(null), vec![1; 15], 10)).is_err());
    }

    #[test]
    fn candidates_are_parsed_per_slot_or_refused() {
        let ok = parsed_candidates(&["move 1 1, switch 3".to_owned()], 2)
            .ok()
            .unwrap();
        assert_eq!(ok[0].len(), 2);
        assert!(parsed_candidates(&["move 1 1".to_owned()], 2).is_err());
        assert!(parsed_candidates(&["dance".to_owned()], 1).is_err());
    }

    #[test]
    fn a_tie_group_and_the_switch_actions_are_what_the_reference_reads() {
        let answer =
            json!({"groups": [[0], [1, 2]], "actions": [{"priority": 1}, {"priority": -1}]});
        assert_eq!(group(&answer, 0), Some(0));
        assert_eq!(group(&answer, 2), Some(1));
        assert_eq!(group(&answer, 5), None);
        assert_eq!(group(&json!({}), 0), None);
        assert_eq!(switch_actions(2, 1).len(), 3);
        let computed = priority_value(&Order::Answer(answer), 1);
        assert_eq!(computed["priority"], -1);
        let refused = priority_value(&Order::Unsupported("unqueueable".to_owned()), 0);
        assert_eq!(refused["reason"], "unqueueable");
        assert!(matches!(
            clone_order(&Order::Unsupported("x".to_owned())),
            Order::Unsupported(_)
        ));
        assert!(matches!(
            clone_order(&Order::Answer(json!(1))),
            Order::Answer(_)
        ));
        assert!(fainted(&json!({"condition": "0 fnt"})).ok().unwrap());
        assert!(!fainted(&json!({"condition": "5/9"})).ok().unwrap());
        assert!(fainted(&json!({})).is_err());
    }

    #[test]
    fn the_declared_field_falls_back_to_the_terrain_condition() {
        let env = env();
        let state = json!({
            "own": {"conditions": {"reflect": 5}}, "opponent": {"conditions": {"tailwind": 3}},
            "weather": "raindance", "terrain": null, "field_conditions": ["trickroom", "grassyterrain"],
        });
        let field = field_of(&env, &state, true);
        assert_eq!(field["terrain"], "grassyterrain");
        assert_eq!(field["trick_room"], true);
        assert_eq!(field["sides"][0]["reflect"], true);
        assert_eq!(field["sides"][1]["tailwind"], true);
        let field = field_of(&env, &state, false);
        assert_eq!(field["sides"][0]["tailwind"], true);
        let shown =
            json!({"own": {}, "opponent": {}, "terrain": "mistyterrain", "field_conditions": []});
        assert_eq!(field_of(&env, &shown, true)["terrain"], "mistyterrain");
    }

    #[test]
    fn the_tables_are_missing_files_are_data_errors() {
        let error = RowsEnv::load(std::path::Path::new("/nonexistent")).unwrap_err();
        assert!(matches!(error, RowsError::Data(_)));
        assert!(!env().moves.is_empty());
    }
}
