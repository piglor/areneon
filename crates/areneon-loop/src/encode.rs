//! The encoder rows of the wave (ADR-032 step L3c, #1537 and #1538; ADR-033 sections 4 and 5.4).
//!
//! A policy seat's request is encoded where it is parked: [`SeatRows`] keeps the seat's own validated channel
//! ([`SeatChannel`], the loop's only source of a seat's lines) and the native reducer over it, feeds only the lines
//! that arrived since the last decision, and writes the tensors of one `EncodedQuery` into the half-wave's
//! [`RowArena`] with the whole-query digest of ADR-033 section 5.4 (the digest `tensor_sha256` records).
//!
//! * **Player perspective only.** The only inputs are the seat's own channel lines, its own team (by the plan's team
//!   index) and the engine-data tables of the format. The opponent's team, the battle seed and the engine's state
//!   never reach this module: the channel is read through [`SeatChannel`], which refuses anything that is not a
//!   player's own line.
//! * **Bit equality.** The reducer, the encoder and the digest are those of `areneon-observe-core` and
//!   `areneon-observe`, held equal to the Python `Encoder` by the encoder-view gate; `tests/rows_gate.rs` holds this
//!   path (incremental feed, arena layout) equal to a fresh Python run in CI.
//! * **Fail closed.** An option set outside the native predicate ([`EncodeError::Options`], from the encoder's own
//!   refusal) and every feature set with more than the damage rows ([`EncodeError::Features`]: this arena has no
//!   tensors for them) are refused when the [`RowEncoder`] is built. A line the validator or the reader refuses, a
//!   request the encoder cannot read and an arena that is too small fail the attempt.
//! * **Layout.** The state tensors have a fixed stride per row ordinal (`mon_*` hold [`MAX_ROWS`] token rows of
//!   which the first `mon_rows` are written, the rest zero); the candidate tensors are ragged, a row's candidates
//!   starting at its answer offset, so the arena holds the smaller of the candidate budget and the answer buffer's candidates. The reader of the arena (the
//!   Python extension) pads them into its bucket rows from [`RowRef`]. [`RowArena::tensors`] gives each buffer's
//!   address, which never changes.
//!
//! The one place the module differs from a plain use of the observation crates: the encoder is built once and leaked
//! (`Box::leak`) so that per-game readers can hold it across waves; its vocabulary is a deep copy of the reducer
//! data's, made once per process for each engine-data root and configuration (a later [`RowEncoder::load`] of the same
//! root and configuration shares it and takes only its own teams; [`static_loads`] counts the builds). The sheet belief is
//! shared in the same way but not leaked: a process holds at most [`SERVINGS_LIMIT`] of them ([`SheetServing::shared`]).

#![allow(clippy::pedantic)]

use std::collections::BTreeSet;
use std::fmt;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use areneon_observe::encoder_driver::EncoderData;
use areneon_observe::history_driver::Record;
use areneon_observe::player_view::Regime;
use areneon_observe::public_driver::with_request;
use areneon_observe::query_digest::{Data, DigestError, Tensor, query_digest};
use areneon_observe::reducer_driver::{fail_record, feed_line, make_reducer};
use areneon_observe_core::encoder::options::FeatureSetId;
use areneon_observe_core::encoder::sha256::first4;
use areneon_observe_core::encoder::sheet::Sheet;
use areneon_observe_core::encoder::{
    Candidate as EncCandidate, Chart, Config, Encoder, Input, Layout, MAX_ROWS, Out,
    Request as EncRequest, SLOTS,
};
use areneon_observe_core::held_facts::{HeldFact, HeldFacts};
use areneon_observe_core::history::{HistoryData, SlotCondition};
use areneon_observe_core::public::{PublicData, PublicReader, VolatileCopy};
use areneon_observe_core::reducer::state::Mon;
use areneon_observe_core::reducer::vocab::PROTOCOL_VOLATILES;
use areneon_observe_core::reducer::{Reducer, Vocab};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::engine::Request;
use crate::features::{FeatureError, FeatureServing, SeatFeatures};
use crate::observed::{on_big_stack, state_json};
use crate::policy::{NULL_DIGEST, Observer};
use crate::record::StateRows;
use crate::sampler::Player;
use crate::seat_log::{SeatChannel, SeatLogError, seat_of};
use crate::sheet_open::{EngineSheet, SheetBuildError, engine_sheet_of};

use crate::belief::recent::MemoCounts;
use crate::belief::sheet::{BeliefSetup, SheetBelief, refusal_of, refused_block};
use crate::belief::slot::{BeliefError, SheetEntry, SlotEvidence};
use crate::belief::solve::{BeliefSolver, OpponentMon, Outcome, SlotShares, Trapping};
use crate::belief::trapping::TrapCandidate;
use crate::belief::trapping::{OwnMon, ProbedCheck, TrapInput, TrapLevel, TrapMon, TrapProbe};
use crate::routing::RoutingLedger;

const REQUEST: &str = "|request|";
const SHOWTEAM: &str = "|showteam|";

/// Why a seat's request could not become a row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EncodeError {
    /// The engine-data table or the reducer data is missing or of another shape.
    Data(String),
    /// The encoder options are outside the native predicate (the encoder's own refusal).
    Options(String),
    /// The `candidate_features` set is not one the arena has tensors for. Carries the set's id.
    Features(&'static str),
    /// The seat is not `p1` or `p2`.
    Seat(String),
    /// The plan names a team the pool lacks.
    Team(usize),
    /// A line is not a player's own (the validator's refusal) or not protocol text.
    Channel(SeatLogError),
    /// The reducer refused a line or the channel shrank. Carries the reader's record of the refusal.
    Reader(String),
    /// The game holds more than there is a place for: the reducer refused a line for want of capacity (the refusal class
    /// `CapacityOverflow`), or a Pokemon has shown more moves than the encoder's `max_moves`. The one refusal of either a wave
    /// may skip a game for, within its cap; any other fails closed. Carries the record of the refusal.
    ReaderCapacity(String),
    /// The seat's last request is missing or not one the encoder reads.
    Request(&'static str),
    /// The encoder refused the query.
    Encoder(String),
    /// The query has no digest (a NaN).
    Digest(String),
    /// The arena cannot hold the row.
    Capacity {
        what: &'static str,
        want: usize,
        have: usize,
    },
    /// The `opponent_sheet` block of a request could not be built or did not fit the option. A game of a native wave is only
    /// started when [`RowEncoder::serves`] guarantees its blocks, so this is a loud failure of the attempt (never a silent
    /// fallback to another block or to Showdown for the one game): the engine declined a scenario the routing ledger had
    /// admitted, or the block is of another shape than the option names. Carries the rule that failed.
    Sheet(String),
    /// The feature rows of a request could not be built (a service, a table or the reader failed): a loud failure of the attempt.
    /// Carries the rule.
    FeatureRows(String),
    /// The feature builder refuses the request, so the seat forfeits the game, as it does in the reference. Carries the code.
    FeatureRefused(&'static str),
    /// A game is not guaranteed servable: the routing ledger does not admit an engine entity of the game's blocks (carries
    /// the entity's id) or the block's belief cannot name the opponent's formes. Raised only for a game that was not
    /// screened out at its start.
    Unrouted(String),
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Data(why) => write!(f, "rows: data: {why}"),
            Self::Options(why) => write!(f, "rows: encoder options: {why}"),
            Self::Features(set) => write!(f, "rows: feature set {set} is not wired into the loop"),
            Self::Seat(seat) => write!(f, "rows: {seat:?} is not a seat"),
            Self::Team(index) => write!(f, "rows: the pool has no team {index}"),
            Self::Channel(error) => write!(f, "rows: {error}"),
            Self::Reader(why) => write!(f, "rows: reader: {why}"),
            Self::ReaderCapacity(why) => write!(f, "rows: reader capacity: {why}"),
            Self::Request(why) => write!(f, "rows: request: {why}"),
            Self::Encoder(why) => write!(f, "rows: encoder: {why}"),
            Self::Digest(why) => write!(f, "rows: digest: {why}"),
            Self::Capacity { what, want, have } => {
                write!(f, "rows: {what}: {want} wanted, {have} held")
            }
            Self::Sheet(why) => write!(f, "rows: opponent sheet: {why}"),
            Self::FeatureRows(why) => write!(f, "rows: {why}"),
            Self::FeatureRefused(code) => write!(f, "rows: no candidate features: {code}"),
            Self::Unrouted(why) => write!(f, "rows: opponent sheet: game is not servable: {why}"),
        }
    }
}

impl std::error::Error for EncodeError {}

fn data(why: &str) -> EncodeError {
    EncodeError::Data(why.to_owned())
}

/// The refusal class the reader gives a line it cannot hold (`reducer_driver`).
const CAPACITY_CLASS: &str = "CapacityOverflow";

/// The reader's refusal of a line as a typed error: a capacity refusal is [`EncodeError::ReaderCapacity`], every other
/// one [`EncodeError::Reader`]. The class is read from the record's `refusal.class`, never from its text.
fn reader_error(record: &Record) -> EncodeError {
    let value = record.value();
    if value["refusal"]["class"].as_str() == Some(CAPACITY_CLASS) {
        EncodeError::ReaderCapacity(record.jcs.clone())
    } else {
        EncodeError::Reader(record.jcs.clone())
    }
}

// ---- the leaked vocabulary and tables ----

fn leak_str(text: &str) -> &'static str {
    Box::leak(text.to_owned().into_boxed_str())
}

fn leak_list(list: &[&str]) -> &'static [&'static str] {
    let owned: Vec<&'static str> = list.iter().map(|s| leak_str(s)).collect();
    Box::leak(owned.into_boxed_slice())
}

fn leak_some(list: Option<&[&str]>) -> Option<&'static [&'static str]> {
    list.map(leak_list)
}

fn leak_history(h: &HistoryData<'_>) -> &'static HistoryData<'static> {
    let conditions: Vec<SlotCondition<'static>> = h
        .slot_conditions
        .iter()
        .map(|c| SlotCondition {
            id: leak_str(c.id),
            moves: leak_list(c.moves),
            residual_turns: c.residual_turns,
        })
        .collect();
    Box::leak(Box::new(HistoryData {
        stall_moves: leak_list(h.stall_moves),
        ally_side_moves: leak_list(h.ally_side_moves),
        stall_counter: h.stall_counter,
        action_source_ids: leak_list(h.action_source_ids),
        external_action_source_ids: leak_list(h.external_action_source_ids),
        eat_tags: leak_list(h.eat_tags),
        steal_eat_tags: leak_list(h.steal_eat_tags),
        gem_tags: leak_list(h.gem_tags),
        direct_end_items: leak_list(h.direct_end_items),
        eaten_berries: leak_list(h.eaten_berries),
        last_item_restorer_ids: leak_list(h.last_item_restorer_ids),
        last_item_taker_ids: leak_list(h.last_item_taker_ids),
        item_use_source_ids: leak_list(h.item_use_source_ids),
        slot_conditions: Box::leak(conditions.into_boxed_slice()),
        null_cant_reasons: leak_list(h.null_cant_reasons),
        protect_breaker_moves: leak_list(h.protect_breaker_moves),
        volatile_not_copied: leak_list(h.volatile_not_copied),
        shed_tail_copies: leak_list(h.shed_tail_copies),
        smart_target_moves: leak_list(h.smart_target_moves),
        multiaccuracy_moves: Box::leak(
            h.multiaccuracy_moves
                .iter()
                .map(|(m, n)| (leak_str(m), *n))
                .collect::<Vec<(&'static str, i64)>>()
                .into_boxed_slice(),
        ),
        field_activations: Box::leak(
            h.field_activations
                .iter()
                .map(|(m, n)| (leak_str(m), *n))
                .collect::<Vec<(&'static str, i64)>>()
                .into_boxed_slice(),
        ),
        protocol_starts: leak_list(h.protocol_starts),
        volatile_overwrites: Box::leak(
            h.volatile_overwrites
                .iter()
                .map(|(m, ids)| (leak_str(m), leak_list(ids)))
                .collect::<Vec<(&'static str, &'static [&'static str])>>()
                .into_boxed_slice(),
        ),
        field_removals: Box::leak(
            h.field_removals
                .iter()
                .map(|(m, ids)| (leak_str(m), leak_list(ids)))
                .collect::<Vec<(&'static str, &'static [&'static str])>>()
                .into_boxed_slice(),
        ),
    }))
}

fn leak_vocab(v: &Vocab<'_>) -> &'static Vocab<'static> {
    let pairs = |list: &[(&str, &str)]| -> &'static [(&'static str, &'static str)] {
        Box::leak(
            list.iter()
                .map(|(id, other)| (leak_str(id), leak_str(other)))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        )
    };
    Box::leak(Box::new(Vocab {
        species: pairs(v.species),
        moves: leak_list(v.moves),
        items: leak_list(v.items),
        abilities: leak_list(v.abilities),
        statuses: leak_list(v.statuses),
        weathers: leak_list(v.weathers),
        terrains: leak_list(v.terrains),
        types: leak_list(v.types),
        conditions: leak_some(v.conditions),
        not_copied: leak_some(v.not_copied),
        shed_tail_copies: leak_some(v.shed_tail_copies),
        stall_moves: leak_some(v.stall_moves),
        ally_side_moves: leak_list(v.ally_side_moves),
        form_abilities: pairs(v.form_abilities),
        history: v.history.map(leak_history),
    }))
}

/// What the encoder reads of the engine-data export besides its vocabularies: `move_base_pp` and, for
/// `candidate_matchup`, the type chart and the types of the species and moves, aligned with the export's lists.
#[derive(Debug, PartialEq, Eq)]
struct Tables {
    base_pp: Vec<i64>,
    damage_taken: Vec<Vec<i64>>,
    species_types: Vec<Vec<usize>>,
    move_type: Vec<usize>,
    move_status: Vec<bool>,
}

fn list<'v>(table: &'v Value, key: &str) -> Result<&'v Vec<Value>, EncodeError> {
    table
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| EncodeError::Data(format!("engine data: {key} is not a list")))
}

fn text<'v>(entry: &'v Value, key: &str) -> Result<&'v str, EncodeError> {
    entry
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| EncodeError::Data(format!("engine data: {key} is not text")))
}

impl Tables {
    fn load(table: &Value) -> Result<Self, EncodeError> {
        let mut positions: Vec<&str> = Vec::new();
        let mut damage_taken = Vec::new();
        for entry in list(table, "types")? {
            positions.push(text(entry, "id")?);
            let row = entry
                .get("damage_taken")
                .and_then(Value::as_array)
                .ok_or_else(|| data("engine data: damage_taken is not a list"))?
                .iter()
                .map(|code| code.as_i64().ok_or_else(|| data("engine data: a code")))
                .collect::<Result<Vec<_>, _>>()?;
            damage_taken.push(row);
        }
        let position = |id: &str| {
            positions
                .iter()
                .position(|known| *known == id)
                .ok_or_else(|| EncodeError::Data(format!("engine data: {id:?} is not a type")))
        };
        let mut species_types = Vec::new();
        for entry in list(table, "species")? {
            let names = entry
                .get("types")
                .and_then(Value::as_array)
                .ok_or_else(|| data("engine data: types is not a list"))?;
            let mut found = Vec::new();
            for name in names {
                found.push(position(
                    name.as_str().ok_or_else(|| data("engine data: a type"))?,
                )?);
            }
            species_types.push(found);
        }
        let (mut base_pp, mut move_type, mut move_status) = (Vec::new(), Vec::new(), Vec::new());
        for entry in list(table, "moves")? {
            base_pp.push(
                entry
                    .get("pp")
                    .and_then(Value::as_i64)
                    .ok_or_else(|| data("engine data: a move pp is not an integer"))?,
            );
            move_type.push(position(text(entry, "type")?)?);
            // "Status" is the export's own category name (the schema enum), not a rule value.
            move_status.push(text(entry, "category")? == "Status");
        }
        Ok(Self {
            base_pp,
            damage_taken,
            species_types,
            move_type,
            move_status,
        })
    }
}

fn leak_slice<T>(list: Vec<T>) -> &'static [T] {
    Box::leak(list.into_boxed_slice())
}

// ---- the encoder ----

/// What [`RowEncoder::load`] leaks: the encoder and its vocabulary, for one engine-data root and one configuration.
#[derive(Clone, Copy)]
struct Statics {
    encoder: &'static Encoder<'static>,
    vocab: &'static Vocab<'static>,
    public: &'static PublicData<'static>,
}

/// One build: its engine-data root, its configuration and what it leaked.
type Built = (PathBuf, Config, Statics);

/// The encoders this process has built, by root and configuration. Each is built, and leaked, once: a process that
/// serves many requests (the worker's session mode) loads the same data for each of them and must not grow.
static STATICS: Mutex<Vec<Built>> = Mutex::new(Vec::new());

/// How many times this process has leaked an encoder's data.
static LOADS: AtomicUsize = AtomicUsize::new(0);

/// How many times this process has built (and leaked) the data of an encoder: once per distinct root and
/// configuration, however many [`RowEncoder`]s it has loaded.
#[must_use]
pub fn static_loads() -> usize {
    LOADS.load(Ordering::Relaxed)
}

fn statics(root: &Path, config: Config) -> Result<Statics, EncodeError> {
    let mut cache = STATICS.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((_, _, found)) = cache
        .iter()
        .find(|(known, set, _)| known.as_path() == root && *set == config)
    {
        return Ok(*found);
    }
    let built = build_statics(root, config)?;
    LOADS.fetch_add(1, Ordering::Relaxed);
    cache.push((root.to_path_buf(), config, built));
    Ok(built)
}

fn build_statics(root: &Path, config: Config) -> Result<Statics, EncodeError> {
    let loaded = EncoderData::load(root, config).map_err(EncodeError::Data)?;
    let config = *loaded.config();
    let vocab = loaded
        .run(|encoder| leak_vocab(encoder.vocab()))
        .map_err(EncodeError::Options)?;
    let tables = Tables::load(loaded.table())?;
    let mut ids: BTreeSet<&str> = BTreeSet::new();
    for list in [vocab.moves, vocab.items, vocab.abilities] {
        ids.extend(list.iter().copied());
    }
    ids.extend(vocab.conditions.unwrap_or(&[]).iter().copied());
    ids.extend(PROTOCOL_VOLATILES);
    // The hashes are an optimisation of the encoder (an id outside them is hashed when read).
    let buckets: Vec<(&'static str, u32)> = ids
        .into_iter()
        .filter_map(|id| first4(id).map(|hash| (leak_str(id), hash)))
        .collect();
    let rows: Vec<&'static [i64]> = tables.damage_taken.into_iter().map(leak_slice).collect();
    let species: Vec<&'static [usize]> = tables.species_types.into_iter().map(leak_slice).collect();
    let chart: &'static Chart<'static> = Box::leak(Box::new(Chart {
        damage_taken: leak_slice(rows),
        species_types: leak_slice(species),
        move_type: leak_slice(tables.move_type),
        move_status: leak_slice(tables.move_status),
    }));
    let encoder = Encoder::new(
        vocab,
        config,
        leak_slice(tables.base_pp),
        leak_slice(buckets),
        Some(chart),
    )
    .map_err(|why| EncodeError::Options(why.0.to_owned()))?;
    let encoder: &'static Encoder<'static> = Box::leak(Box::new(encoder));
    // As the bridge's trapping check has its reader: no species table and no terrain ids.
    let public: &'static PublicData<'static> = Box::leak(Box::new(PublicData {
        species: &[],
        terrains: &[],
        volatile_copy: vocab.not_copied.zip(vocab.shed_tail_copies).map(
            |(not_copied, shed_tail_copies)| VolatileCopy {
                not_copied,
                shed_tail_copies,
            },
        ),
    }));
    Ok(Statics {
        encoder,
        vocab,
        public,
    })
}

/// The encoder, the teams of the pool and the regime of the format: what every game of a run shares. Built once;
/// it is also the wave's [`Observer`], whose digest is the placeholder the row's digest replaces.
pub struct RowEncoder {
    encoder: &'static Encoder<'static>,
    vocab: &'static Vocab<'static>,
    public: &'static PublicData<'static>,
    teams: Vec<Vec<Value>>,
    regime: Regime,
    candidate_budget: usize,
    sheets: Option<Arc<SheetServing>>,
    features: Option<Arc<FeatureServing>>,
}

/// What a run needs to give the encoder the `opponent_sheet` block: the belief's setup, the engine probe the own trapping check
/// reads, and the routing ledger that decides, per game, whether every request of the game can be served natively.
pub struct SheetServing {
    belief: SheetBelief,
    probe: Box<dyn TrapProbe + Send + Sync>,
    ledger: RoutingLedger,
}

/// A serving this process holds, with the key of everything it was read from.
type HeldServing = (String, Arc<SheetServing>);

/// At most this many servings are held by a process: a mixed run uses one per sheet regime.
pub const SERVINGS_LIMIT: usize = 4;

/// The servings of this process, the most recently asked for last. A process that serves many requests (the worker's session mode)
/// builds an encoder for each: they share the serving of their configuration, so its records are read into memory once and what
/// its solver has worked out in one generation is there in the next. Past [`SERVINGS_LIMIT`] the one unused for longest is
/// dropped, and its memory is freed with the last encoder that uses it.
static SERVINGS: Mutex<Vec<HeldServing>> = Mutex::new(Vec::new());

/// How many servings this process has built.
static SERVING_BUILDS: AtomicUsize = AtomicUsize::new(0);

/// How many servings this process has built, and how many it holds.
#[must_use]
pub fn serving_counts() -> (usize, usize) {
    let held = SERVINGS.lock().unwrap_or_else(PoisonError::into_inner);
    (SERVING_BUILDS.load(Ordering::Relaxed), held.len())
}

impl SheetServing {
    /// The process's serving under `key`, built by `build` when it holds none. The key names everything `build` reads: the
    /// engine-data root, the configuration and the content of every file.
    ///
    /// # Errors
    /// Those of `build`: a serving that could not be built is not held.
    pub fn shared<E>(key: &str, build: impl FnOnce() -> Result<Self, E>) -> Result<Arc<Self>, E> {
        // Held while building: two requests of one configuration at once build it once.
        let mut held = SERVINGS.lock().unwrap_or_else(PoisonError::into_inner);
        let found = held.iter().position(|(known, _)| known == key);
        let (key, serving) = match found {
            Some(at) => held.remove(at),
            None => (key.to_owned(), Arc::new(build()?)),
        };
        if found.is_none() {
            SERVING_BUILDS.fetch_add(1, Ordering::Relaxed);
            if held.len() == SERVINGS_LIMIT {
                held.remove(0);
            }
        }
        held.push((key, Arc::clone(&serving)));
        Ok(serving)
    }

    #[must_use]
    pub fn new(
        setup: BeliefSetup,
        probe: Box<dyn TrapProbe + Send + Sync>,
        ledger: RoutingLedger,
    ) -> Self {
        Self {
            belief: SheetBelief::new(setup),
            probe,
            ledger,
        }
    }

    /// The `source.hash` of the blocks of `regime`: the belief's feature set hash (closed), or the engine sheet's derived one
    /// (open). The encoder option names the belief's feature set hash in both regimes; the observe encoder is given that hash
    /// for the block once the block's own source has been checked against this one.
    ///
    /// # Errors
    /// The belief's feature set hash is not a SHA-256 in lower-case hexadecimal.
    pub fn source_hash(&self, regime: Regime) -> Result<String, EncodeError> {
        match regime {
            Regime::Closed => Ok(self.belief.features_hash.clone()),
            Regime::Open => engine_sheet_hash_of(&self.belief.features_hash)
                .map_err(|_| EncodeError::Sheet("the belief feature set hash is a SHA-256".into())),
        }
    }

    /// The first engine entity of a game's blocks the routing ledger does not admit, or `None` when the native engine serves
    /// them all. The game's blocks ask the engine about the own side (the seat's team, as the request shows it) and about every
    /// forme the opponent's team can show: each of the opponent species' formes of the belief's vocabulary, its abilities, the
    /// item it requires and the one move the scenario gives it ([`TrapCandidate::entities`]).
    ///
    /// # Errors
    /// A species of the opponent's team the belief's prior or vocabulary does not know ([`EncodeError::Unrouted`]): the game
    /// is not one the block can be guaranteed for.
    pub fn first_unadmitted(
        &self,
        own: &[Value],
        foe: &[Value],
    ) -> Result<Option<String>, EncodeError> {
        let mut wanted: BTreeSet<String> = BTreeSet::new();
        for set in own {
            wanted.extend(set_entities(set));
        }
        for set in foe {
            wanted.extend(self.foe_entities(set)?);
        }
        Ok(self
            .ledger
            .first_unadmitted(wanted.iter().map(String::as_str)))
    }

    fn foe_entities(&self, set: &Value) -> Result<BTreeSet<String>, EncodeError> {
        let unknown = || {
            EncodeError::Unrouted(
                "a species of the opponent's team is not in the belief's data".into(),
            )
        };
        let species = species_id(set).ok_or_else(unknown)?;
        let formes: Vec<&str> = match self.belief.solver.records().prior.species_of(&species) {
            Some(found) => found.formes.iter().map(|f| f.id.as_str()).collect(),
            None => vec![species.as_str()],
        };
        let mut found = BTreeSet::new();
        for id in formes {
            let entry = self
                .belief
                .solver
                .records()
                .vocabulary
                .roster
                .iter()
                .find(|r| r.id == id)
                .ok_or_else(unknown)?;
            for ability in &entry.abilities {
                found.extend(
                    TrapCandidate {
                        species: entry.id.clone(),
                        ability: ability.clone(),
                        item: entry.required_item.clone(),
                    }
                    .entities(),
                );
            }
            if entry.abilities.is_empty() {
                found.insert(format!("species:{}", entry.id));
            }
            if let Some(first) = entry.moves.first() {
                found.insert(format!("move:{}", crate::routing::to_id(first)));
            }
        }
        Ok(found)
    }
}

/// The id of a set's species (`toId` of its `species`, else its `name`).
fn species_id(set: &Value) -> Option<String> {
    let name = set
        .get("species")
        .or_else(|| set.get("name"))
        .and_then(Value::as_str)?;
    let id = crate::routing::to_id(name);
    (!id.is_empty()).then_some(id)
}

/// The engine entities of one set as built: its species, ability, item and moves.
fn set_entities(set: &Value) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    if let Some(id) = species_id(set) {
        found.insert(format!("species:{id}"));
    }
    for (key, kind) in [("ability", "ability"), ("item", "item")] {
        if let Some(name) = set.get(key).and_then(Value::as_str) {
            let id = crate::routing::to_id(name);
            if !id.is_empty() {
                found.insert(format!("{kind}:{id}"));
            }
        }
    }
    let moves = set.get("moves").and_then(Value::as_array);
    for name in moves.into_iter().flatten().filter_map(Value::as_str) {
        found.insert(format!("move:{}", crate::routing::to_id(name)));
    }
    found
}

impl RowEncoder {
    /// An encoder over the committed engine data of `root`. The leaked tables are built once per process for each
    /// `root` and `config` (a later load of the same two shares them, so a process that serves many requests does not
    /// grow); the teams and the regime are the encoder's own.
    ///
    /// `teams` is the pool the plan's team indices point into (each a list of sets); `candidate_budget` bounds the
    /// candidates one half-wave's arena holds at once (the arena is allocated once, at the smaller of this and the
    /// widest the half could need).
    ///
    /// # Errors
    /// The data cannot be loaded, `config` names a feature set the arena has no tensors for ([`EncodeError::Features`]) or an option the
    /// native encoder refuses ([`EncodeError::Options`]).
    pub fn load(
        root: &Path,
        config: Config,
        teams: Vec<Vec<Value>>,
        regime: Regime,
        candidate_budget: usize,
    ) -> Result<Self, EncodeError> {
        // the rows alone have a tensor here: not the arrays of the wider sets, nor the belief's rows, which no builder here makes
        if let Some(set) = &config.options.candidate_features
            && (set.id.reads_arrays() || set.id == FeatureSetId::DamageBelief1)
        {
            return Err(EncodeError::Features(set.id.name()));
        }
        let shared = statics(root, config)?;
        Ok(Self {
            encoder: shared.encoder,
            vocab: shared.vocab,
            public: shared.public,
            teams,
            regime,
            candidate_budget,
            sheets: None,
            features: None,
        })
    }

    /// Serve the `candidate_features` option: each query carries the rows `serving` builds. An encoder with the option and no
    /// serving fails every row with [`EncodeError::FeatureRows`].
    ///
    /// # Errors
    /// The configuration has no such option, or it names another feature set or hash.
    pub fn with_features(mut self, serving: Arc<FeatureServing>) -> Result<Self, EncodeError> {
        let Some(named) = &self.encoder.config().options.candidate_features else {
            return Err(EncodeError::Options(
                "a feature serving needs the candidate_features encoder option".to_owned(),
            ));
        };
        let (set, hash) = serving.names();
        if named.id.name() != set || hash.map(str::as_bytes) != Some(named.hash.as_slice()) {
            return Err(EncodeError::Options(
                "the candidate_features option names another feature set than the one served"
                    .to_owned(),
            ));
        }
        self.features = Some(serving);
        Ok(self)
    }

    /// Whether this encoder has a feature set.
    #[must_use]
    pub const fn reads_features(&self) -> bool {
        self.encoder.config().options.candidate_features.is_some()
    }

    /// Serve the `opponent_sheet` option: each request's block is built from the belief (closed regime) or the engine's
    /// sheet with the belief's share brought (open regime). An encoder whose option is on and that has no serving fails every
    /// row with [`EncodeError::Sheet`].
    ///
    /// # Errors
    /// The configuration has no `opponent_sheet` option, or the option names another hash than the blocks' source.
    pub fn with_sheets(
        mut self,
        serving: impl Into<Arc<SheetServing>>,
    ) -> Result<Self, EncodeError> {
        let serving = serving.into();
        let Some(named) = self.encoder.config().options.opponent_sheet else {
            return Err(EncodeError::Options(
                "a sheet belief needs the opponent_sheet encoder option".to_owned(),
            ));
        };
        if named.as_slice() != serving.belief.features_hash.as_bytes() {
            return Err(EncodeError::Options(
                "the opponent_sheet hash is not the sheet belief's feature set hash".to_owned(),
            ));
        }
        self.sheets = Some(serving);
        Ok(self)
    }

    /// Whether this encoder builds a block for each request.
    #[must_use]
    pub const fn serves_sheets(&self) -> bool {
        self.sheets.is_some()
    }

    /// How often the blocks' belief asked for a Pokemon's evidence work and made it, `None` without blocks (a diagnostic, in no
    /// record).
    #[must_use]
    pub fn sheet_memo(&self) -> Option<MemoCounts> {
        self.sheets.as_ref().map(|s| s.belief.solver.memo())
    }

    /// Per-game routing: `Ok(None)` when every block of a game between the pool's teams `own` and `foe` is guaranteed servable
    /// by the native engine (or the encoder builds no block), else the first engine entity the ledger does not admit. A game
    /// that is not guaranteed must not start natively. See [`SheetServing::first_unadmitted`].
    ///
    /// # Errors
    /// A team the pool lacks, or a species the belief does not know.
    pub fn unadmitted(&self, own: usize, foe: usize) -> Result<Option<String>, EncodeError> {
        // The teams first: an index the pool lacks is an error whether or not blocks are built.
        let (own, foe) = (self.team(own)?, self.team(foe)?);
        let Some(serving) = &self.sheets else {
            return Ok(None);
        };
        serving.first_unadmitted(own, foe)
    }

    /// The widths of the tensors' columns.
    #[must_use]
    pub fn layout(&self) -> &Layout {
        self.encoder.layout()
    }

    /// The encoder's configuration.
    #[must_use]
    pub fn config(&self) -> &Config {
        self.encoder.config()
    }

    /// The candidates one half-wave's arena may hold at most.
    #[must_use]
    pub const fn candidate_budget(&self) -> usize {
        self.candidate_budget
    }

    /// The team the pool holds at `index`.
    ///
    /// # Errors
    /// [`EncodeError::Team`] when there is none.
    pub fn team(&self, index: usize) -> Result<&[Value], EncodeError> {
        self.teams
            .get(index)
            .map(Vec::as_slice)
            .ok_or(EncodeError::Team(index))
    }
}

impl Observer for RowEncoder {
    /// The placeholder a decision record carries until its row is encoded.
    fn digest(&self, _request: &Request, _seat: Player) -> String {
        NULL_DIGEST.to_owned()
    }

    fn rows(&self) -> Option<&RowEncoder> {
        Some(self)
    }
}

// ---- the arena ----

/// How a tensor of the arena is indexed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Per {
    /// One block of `stride` values per row ordinal.
    Row,
    /// One block of `stride` values per candidate, a row's candidates starting at its answer offset.
    Candidate,
}

/// One buffer of the arena: its address (stable for the arena's life), its capacity and how it is indexed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowTensor {
    pub name: &'static str,
    /// `int64` or `float32`.
    pub dtype: &'static str,
    pub address: usize,
    /// Capacity in values.
    pub capacity: usize,
    /// Values per row or per candidate.
    pub stride: usize,
    pub per: Per,
}

/// Where a parked row's tensors are in the arena and how much of them is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowRef {
    /// The row's ordinal: the index of its state tensors.
    pub ordinal: usize,
    /// Where its candidates start (the answer buffer's offset).
    pub offset: usize,
    pub candidates: usize,
    /// Token rows of `mon_*` written (own first), then zero padding to [`MAX_ROWS`].
    pub mon_rows: usize,
    /// How many of them are the player's own.
    pub n_own: usize,
    pub preview: bool,
}

/// The slices one row is written into.
pub struct RowOut<'o> {
    pub mon_cat: &'o mut [i64],
    pub mon_num: &'o mut [f32],
    pub field_cat: &'o mut [i64],
    pub field_num: &'o mut [f32],
    pub cand_cat: &'o mut [i64],
    pub cand_tok: &'o mut [i64],
    pub team_tok: &'o mut [i64],
    pub pending: &'o mut [f32],
    /// The numbers of the candidate slots; empty without a feature set.
    pub cand_num: &'o mut [f32],
}

impl RowOut<'_> {
    /// Zero every slice: a row is written whole each time it is parked.
    fn clear(&mut self) {
        self.mon_cat.fill(0);
        self.mon_num.fill(0.0);
        self.field_cat.fill(0);
        self.field_num.fill(0.0);
        self.cand_cat.fill(0);
        self.cand_tok.fill(0);
        self.team_tok.fill(0);
        self.pending.fill(0.0);
        self.cand_num.fill(0.0);
    }
}

/// Cut `buffer` into consecutive pieces of the given sizes, with the safe split of a slice: the pieces are disjoint,
/// so each can be written from another thread.
fn carve<'a, T>(
    buffer: &'a mut [T],
    what: &'static str,
    sizes: impl Iterator<Item = usize>,
) -> Result<Vec<&'a mut [T]>, EncodeError> {
    let (mut rest, mut pieces) = (buffer, Vec::new());
    for size in sizes {
        let have = rest.len();
        let (piece, tail) =
            std::mem::take(&mut rest)
                .split_at_mut_checked(size)
                .ok_or(EncodeError::Capacity {
                    what,
                    want: size,
                    have,
                })?;
        pieces.push(piece);
        rest = tail;
    }
    Ok(pieces)
}

fn part<'a, T: Copy + Default>(
    buffer: &'a mut [T],
    what: &'static str,
    start: usize,
    len: usize,
) -> Result<&'a mut [T], EncodeError> {
    let have = buffer.len();
    let found = buffer
        .get_mut(start..start + len)
        .ok_or(EncodeError::Capacity {
            what,
            want: start + len,
            have,
        })?;
    found.fill(T::default());
    Ok(found)
}

fn held<'a, T: Copy>(
    buffer: &'a [T],
    what: &'static str,
    start: usize,
    len: usize,
) -> Result<&'a [T], EncodeError> {
    buffer.get(start..start + len).ok_or(EncodeError::Capacity {
        what,
        want: start + len,
        have: buffer.len(),
    })
}

/// The pinned rows of one half-wave, allocated once and never reallocated.
pub struct RowArena {
    layout: Layout,
    picks: usize,
    rows: usize,
    candidates: usize,
    mon_cat: Vec<i64>,
    mon_num: Vec<f32>,
    field_cat: Vec<i64>,
    field_num: Vec<f32>,
    cand_cat: Vec<i64>,
    cand_tok: Vec<i64>,
    team_tok: Vec<i64>,
    pending: Vec<f32>,
    /// Empty without a feature set, and then no tensor of the arena.
    cand_num: Vec<f32>,
}

impl RowArena {
    /// An arena for `rows` row ordinals and `candidates` candidates.
    #[must_use]
    pub fn new(encoder: &RowEncoder, rows: usize, candidates: usize) -> Self {
        let layout = *encoder.layout();
        let picks = encoder.config().max_picks;
        Self {
            layout,
            picks,
            rows,
            candidates,
            mon_cat: vec![0; rows * MAX_ROWS * layout.mon_cat],
            mon_num: vec![0.0; rows * MAX_ROWS * layout.mon_num],
            field_cat: vec![0; rows * layout.field_cat],
            field_num: vec![0.0; rows * layout.field_num],
            cand_cat: vec![0; candidates * SLOTS * layout.cand_cat],
            cand_tok: vec![0; candidates * SLOTS * layout.cand_tok],
            team_tok: vec![0; candidates * picks],
            pending: vec![0.0; candidates],
            cand_num: vec![0.0; candidates * SLOTS * layout.cand_num],
        }
    }

    /// The row ordinals the arena holds.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// The candidates the arena holds.
    #[must_use]
    pub const fn candidates(&self) -> usize {
        self.candidates
    }

    /// Every buffer's address, capacity and indexing.
    #[must_use]
    pub fn tensors(&self) -> Vec<RowTensor> {
        let l = &self.layout;
        let int = |name, buffer: &Vec<i64>, stride, per| RowTensor {
            name,
            dtype: "int64",
            address: buffer.as_ptr() as usize,
            capacity: buffer.len(),
            stride,
            per,
        };
        let float = |name, buffer: &Vec<f32>, stride, per| RowTensor {
            name,
            dtype: "float32",
            address: buffer.as_ptr() as usize,
            capacity: buffer.len(),
            stride,
            per,
        };
        let mut tensors = vec![
            int("mon_cat", &self.mon_cat, MAX_ROWS * l.mon_cat, Per::Row),
            float("mon_num", &self.mon_num, MAX_ROWS * l.mon_num, Per::Row),
            int("field_cat", &self.field_cat, l.field_cat, Per::Row),
            float("field_num", &self.field_num, l.field_num, Per::Row),
            int(
                "cand_cat",
                &self.cand_cat,
                SLOTS * l.cand_cat,
                Per::Candidate,
            ),
            int(
                "cand_tok",
                &self.cand_tok,
                SLOTS * l.cand_tok,
                Per::Candidate,
            ),
            int("team_tok", &self.team_tok, self.picks, Per::Candidate),
            float("pending", &self.pending, 1, Per::Candidate),
        ];
        // the one tensor a feature set adds, last: an arena without one is the arena it was
        if l.cand_num > 0 {
            tensors.push(float(
                "cand_num",
                &self.cand_num,
                SLOTS * l.cand_num,
                Per::Candidate,
            ));
        }
        tensors
    }

    /// The row's slices, cleared. A row is written whole each time it is parked.
    ///
    /// # Errors
    /// [`EncodeError::Capacity`] when the ordinal or the candidates do not fit.
    pub fn slices(
        &mut self,
        ordinal: usize,
        offset: usize,
        candidates: usize,
    ) -> Result<RowOut<'_>, EncodeError> {
        let l = self.layout;
        if ordinal >= self.rows {
            return Err(EncodeError::Capacity {
                what: "row ordinals",
                want: ordinal + 1,
                have: self.rows,
            });
        }
        if offset + candidates > self.candidates {
            return Err(EncodeError::Capacity {
                what: "candidates",
                want: offset + candidates,
                have: self.candidates,
            });
        }
        let (mc, mn) = (MAX_ROWS * l.mon_cat, MAX_ROWS * l.mon_num);
        let (cc, ct) = (SLOTS * l.cand_cat, SLOTS * l.cand_tok);
        let cn = SLOTS * l.cand_num;
        Ok(RowOut {
            mon_cat: part(&mut self.mon_cat, "mon_cat", ordinal * mc, mc)?,
            mon_num: part(&mut self.mon_num, "mon_num", ordinal * mn, mn)?,
            field_cat: part(
                &mut self.field_cat,
                "field_cat",
                ordinal * l.field_cat,
                l.field_cat,
            )?,
            field_num: part(
                &mut self.field_num,
                "field_num",
                ordinal * l.field_num,
                l.field_num,
            )?,
            cand_cat: part(&mut self.cand_cat, "cand_cat", offset * cc, candidates * cc)?,
            cand_tok: part(&mut self.cand_tok, "cand_tok", offset * ct, candidates * ct)?,
            team_tok: part(
                &mut self.team_tok,
                "team_tok",
                offset * self.picks,
                candidates * self.picks,
            )?,
            pending: part(&mut self.pending, "pending", offset, candidates)?,
            cand_num: part(&mut self.cand_num, "cand_num", offset * cn, candidates * cn)?,
        })
    }

    /// The slices of the first `candidates.len()` row ordinals, row `i` with `candidates[i]` candidates starting
    /// where the rows before it end: the places [`RowArena::slices`] gives for those ordinals and offsets, but all
    /// at once and disjoint, so rows may be written from several threads. The slices are not cleared;
    /// [`SeatRows::encode_into`] clears the row it writes.
    ///
    /// # Errors
    /// [`EncodeError::Capacity`] when the rows or their candidates do not fit.
    pub fn split(&mut self, candidates: &[usize]) -> Result<Vec<RowOut<'_>>, EncodeError> {
        let l = self.layout;
        let (mc, mn) = (MAX_ROWS * l.mon_cat, MAX_ROWS * l.mon_num);
        let (cc, ct) = (SLOTS * l.cand_cat, SLOTS * l.cand_tok);
        let picks = self.picks;
        let each = move |size: usize| candidates.iter().map(move |_| size);
        let per = move |size: usize| candidates.iter().map(move |n| n * size);
        let mut mon_cat = carve(&mut self.mon_cat, "mon_cat", each(mc))?.into_iter();
        let mut mon_num = carve(&mut self.mon_num, "mon_num", each(mn))?.into_iter();
        let mut field_cat = carve(&mut self.field_cat, "field_cat", each(l.field_cat))?.into_iter();
        let mut field_num = carve(&mut self.field_num, "field_num", each(l.field_num))?.into_iter();
        let mut cand_cat = carve(&mut self.cand_cat, "cand_cat", per(cc))?.into_iter();
        let mut cand_tok = carve(&mut self.cand_tok, "cand_tok", per(ct))?.into_iter();
        let mut team_tok = carve(&mut self.team_tok, "team_tok", per(picks))?.into_iter();
        let mut pending = carve(&mut self.pending, "pending", per(1))?.into_iter();
        let mut cand_num =
            carve(&mut self.cand_num, "cand_num", per(SLOTS * l.cand_num))?.into_iter();
        let mut out = Vec::with_capacity(candidates.len());
        while let (
            Some(mon_cat),
            Some(mon_num),
            Some(field_cat),
            Some(field_num),
            Some(cand_cat),
            Some(cand_tok),
            Some(team_tok),
            Some(pending),
            Some(cand_num),
        ) = (
            mon_cat.next(),
            mon_num.next(),
            field_cat.next(),
            field_num.next(),
            cand_cat.next(),
            cand_tok.next(),
            team_tok.next(),
            pending.next(),
            cand_num.next(),
        ) {
            out.push(RowOut {
                mon_cat,
                mon_num,
                field_cat,
                field_num,
                cand_cat,
                cand_tok,
                team_tok,
                pending,
                cand_num,
            });
        }
        Ok(out)
    }

    /// The whole-query digest (ADR-033 section 5.4) of the unpadded tensors of `row`.
    ///
    /// # Errors
    /// The row is not inside the arena, or a value is a NaN.
    pub fn digest(&self, row: &RowRef) -> Result<String, EncodeError> {
        let l = &self.layout;
        let (n, offset, rows, ordinal) = (row.candidates, row.offset, row.mon_rows, row.ordinal);
        let (cc, ct) = (SLOTS * l.cand_cat, SLOTS * l.cand_tok);
        let held_row = RowTensors {
            cand_cat: held(&self.cand_cat, "cand_cat", offset * cc, n * cc)?,
            cand_tok: held(&self.cand_tok, "cand_tok", offset * ct, n * ct)?,
            field_cat: held(
                &self.field_cat,
                "field_cat",
                ordinal * l.field_cat,
                l.field_cat,
            )?,
            field_num: held(
                &self.field_num,
                "field_num",
                ordinal * l.field_num,
                l.field_num,
            )?,
            mon_cat: held(
                &self.mon_cat,
                "mon_cat",
                ordinal * MAX_ROWS * l.mon_cat,
                rows * l.mon_cat,
            )?,
            mon_num: held(
                &self.mon_num,
                "mon_num",
                ordinal * MAX_ROWS * l.mon_num,
                rows * l.mon_num,
            )?,
            pending: held(&self.pending, "pending", offset, n)?,
            cand_num: held(
                &self.cand_num,
                "cand_num",
                offset * SLOTS * l.cand_num,
                n * SLOTS * l.cand_num,
            )?,
            team_tok: held(
                &self.team_tok,
                "team_tok",
                offset * self.picks,
                n * self.picks,
            )?,
        };
        digest_row(l, self.picks, row, &held_row)
    }
}

/// One row's tensors, each starting at the row's first value (what the digest reads).
struct RowTensors<'a> {
    cand_cat: &'a [i64],
    cand_tok: &'a [i64],
    field_cat: &'a [i64],
    field_num: &'a [f32],
    mon_cat: &'a [i64],
    mon_num: &'a [f32],
    pending: &'a [f32],
    team_tok: &'a [i64],
    cand_num: &'a [f32],
}

/// The whole-query digest of `row` over its own tensors.
fn digest_row(
    l: &Layout,
    picks: usize,
    row: &RowRef,
    held_row: &RowTensors<'_>,
) -> Result<String, EncodeError> {
    let (n, rows) = (row.candidates, row.mon_rows);
    let cand_cat = [n, SLOTS, l.cand_cat];
    let cand_tok = [n, SLOTS, l.cand_tok];
    let field_cat = [l.field_cat];
    let field_num = [l.field_num];
    let mon_cat = [rows, l.mon_cat];
    let mon_num = [rows, l.mon_num];
    let pending = [n];
    let team_tok = [n, picks];
    let cand_num = [n, SLOTS, l.cand_num];
    let mut tensors = vec![
        Tensor {
            name: "cand_cat",
            shape: &cand_cat,
            data: Data::I64(held_row.cand_cat),
        },
        Tensor {
            name: "cand_tok",
            shape: &cand_tok,
            data: Data::I64(held_row.cand_tok),
        },
        Tensor {
            name: "field_cat",
            shape: &field_cat,
            data: Data::I64(held_row.field_cat),
        },
        Tensor {
            name: "field_num",
            shape: &field_num,
            data: Data::F32(held_row.field_num),
        },
        Tensor {
            name: "mon_cat",
            shape: &mon_cat,
            data: Data::I64(held_row.mon_cat),
        },
        Tensor {
            name: "mon_num",
            shape: &mon_num,
            data: Data::F32(held_row.mon_num),
        },
        Tensor {
            name: "pending",
            shape: &pending,
            data: Data::F32(held_row.pending),
        },
        Tensor {
            name: "team_tok",
            shape: &team_tok,
            data: Data::I64(held_row.team_tok),
        },
    ];
    if l.cand_num > 0 {
        tensors.push(Tensor {
            name: "cand_num",
            shape: &cand_num,
            data: Data::F32(held_row.cand_num),
        });
    }
    query_digest(&tensors).map_err(|error: DigestError| EncodeError::Digest(error.to_string()))
}

// ---- the seat ----

type Parts<'v> = (Vec<&'v str>, Vec<Vec<&'v str>>, Vec<Vec<Option<&'v str>>>);

/// The ids of a request body the encoder reads: each `side.pokemon` ident, and per `active` entry its move ids and the
/// target type of each move.
fn request_parts(body: &Value) -> Option<Parts<'_>> {
    let idents = body
        .get("side")?
        .get("pokemon")
        .and_then(Value::as_array)
        .map_or(Some(Vec::new()), |list| {
            list.iter()
                .map(|p| p.get("ident").and_then(Value::as_str))
                .collect::<Option<Vec<_>>>()
        })?;
    let (mut moves, mut targets) = (Vec::new(), Vec::new());
    if let Some(active) = body.get("active") {
        for entry in active.as_array()? {
            let listed = entry.get("moves")?.as_array()?;
            moves.push(
                listed
                    .iter()
                    .map(|m| m.get("id").and_then(Value::as_str))
                    .collect::<Option<Vec<_>>>()?,
            );
            targets.push(
                listed
                    .iter()
                    .map(|m| m.get("target").and_then(Value::as_str))
                    .collect::<Vec<_>>(),
            );
        }
    }
    Some((idents, moves, targets))
}

/// The preview entries a belief was asked about, and what it gave.
type Believed = (Vec<OpponentMon>, Result<Outcome<SlotShares>, BeliefError>);

/// What one encoded row is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoded {
    /// The whole-query digest, lowercase hex.
    pub digest: String,
    pub row: RowRef,
    /// The SHA-256 of the canonical bytes of the `opponent_sheet` block the row was encoded over, lowercase hex; `None` without
    /// the option.
    pub sheet_sha256: Option<String>,
    /// Wall-clock nanoseconds this thread spent on that block: building it, reading it into the row's input and hashing it; 0
    /// without the option. A measurement: it never enters a record or a hashed output.
    pub sheet_ns: u64,
}

/// One seat's reader of its own channel: the validated lines and the reducer fed from them, kept for the game.
pub struct SeatRows {
    channel: SeatChannel,
    reducer: Box<Reducer<'static>>,
    player: String,
    /// The own team as brought (the trapping scenario's own side is built from its sets).
    team: Vec<Value>,
    fed: usize,
    last: Option<String>,
    /// The line number of `last`.
    last_at: Option<usize>,
    /// The opponent's team preview formes as the `|poke|` lines show them, in order (what the bridge's reader keeps as the
    /// preview entry's species: it has no species table, so the entry is the shown forme, not the engine's base species).
    shown: Vec<String>,
    /// What the lines say of the opposing Pokemon's sets, for the belief (`setFactsSide` of the reference).
    held: Box<HeldFacts<'static>>,
    /// The seat's feature rows, for an encoder with a feature set.
    features: Option<SeatFeatures>,
    /// What the shared reader is given ([`shared_state`]).
    public: &'static PublicData<'static>,
}

/// The state of the bridge's shared reader over a seat's own channel, made by its native port. The trapping check decides from this reader's state which
/// requests and which own Pokemon it judges, so what that reader keeps longer than the battle does (a terrain another one replaced, a
/// volatile that ends under another name than it started) decides here as well.
///
/// The reader is large (its capacities are fixed), so no seat keeps one: it is made for a question that needs it and reads the whole
/// channel, as the TypeScript check's caller does.
fn shared_state(
    player: &str,
    data: &'static PublicData<'static>,
    lines: &[String],
) -> Result<Value, BlockError> {
    // a large value before it is boxed, and a worker of the loop has a small stack
    let mut reader =
        on_big_stack(|| PublicReader::new(usize::from(player == "p2"), data).map(Box::new))
            .ok()
            .and_then(Result::ok)
            .ok_or(BlockError::Unserved("the shared reader could not be built"))?;
    for line in lines {
        // A team sheet is the sheet layer's, not the reader's: the bridge gives its reader an inert line in its place.
        if line.starts_with(SHOWTEAM) {
            continue;
        }
        let fed = match line.strip_prefix(REQUEST) {
            Some(body) => with_request(player, body, |input| reader.feed(line, Some(&input)))
                .map_err(|_| BlockError::Unserved("a request the shared reader cannot take"))?,
            None => reader.feed(line, None),
        };
        fed.map_err(|_| BlockError::Unserved("a capacity of the shared reader was exceeded"))?;
    }
    state_json(&reader)
        .map_err(|_| BlockError::Unserved("the shared reader's state could not be written"))
}

fn is_empty(list: &Value) -> bool {
    list.as_array().is_some_and(Vec::is_empty)
}

fn feature_error(error: &FeatureError) -> EncodeError {
    match error {
        FeatureError::Refused(code) => EncodeError::FeatureRefused(code),
        FeatureError::Failed(_) => EncodeError::FeatureRows(error.to_string()),
    }
}

/// Why the block of a request was not given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockError {
    /// The channel does not end in a request.
    NotAtRequest,
    /// The channel is not one the native belief serves: the run plays it on Showdown. Never a refusal of the block.
    Unserved(&'static str),
    /// A defect of the run (a prior of another format, an Item Clause the engine does not have).
    Defect(BeliefError),
    /// The open regime's sheet is not one the builder gives a block for (the bridge's `SheetBuildError`).
    Sheet(SheetBuildError),
}

impl fmt::Display for BlockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAtRequest => f.write_str("the channel does not end in a request"),
            Self::Unserved(why) => write!(f, "not served: {why}"),
            Self::Defect(_) => f.write_str("a defect of the run's belief data"),
            Self::Sheet(_) => f.write_str("the engine's sheet is not one the builder serves"),
        }
    }
}

fn sha256_hex(text: &str) -> String {
    Sha256::digest(text.as_bytes())
        .iter()
        .fold(String::with_capacity(64), |mut hex, b| {
            let _ = write!(hex, "{b:02x}");
            hex
        })
}

/// The SHA-256 of a block's canonical bytes, lowercase hex: what the record names the played block by.
fn block_sha256(block: &Value) -> Result<String, EncodeError> {
    let text = areneon_observe::jcs::canonicalize(block)
        .map_err(|_| EncodeError::Sheet("the block has no canonical form".into()))?;
    Ok(sha256_hex(&text))
}

/// The source hash of an open-regime block whose share brought comes from the belief (`engineSheetHashOf`): the SHA-256 of the
/// JCS of the belief's feature set hash, the feature set and the builders format.
fn engine_sheet_hash_of(belief_features_hash: &str) -> Result<String, BlockError> {
    if belief_features_hash.len() != 64
        || !belief_features_hash
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(BlockError::Unserved(
            "the belief feature set hash is a SHA-256 in lower-case hexadecimal",
        ));
    }
    let text = format!(
        "{{\"belief_features_hash\":\"{belief_features_hash}\",\"feature_set\":\"engine-sheet/1\",\"sheet_builders_format\":\"sheet-builders/1\"}}"
    );
    Ok(sha256_hex(&text))
}

/// The id of a forme name (`toId`): lower-case letters and digits only.
fn id_of_name(name: &str) -> String {
    crate::routing::to_id(name)
}

impl SeatRows {
    /// A reader for `player` (`p1` or `p2`) with its own `team`.
    ///
    /// # Errors
    /// The seat is not a seat, or the team is not one the reducer takes.
    pub fn open(encoder: &RowEncoder, player: &str, team: &[Value]) -> Result<Self, EncodeError> {
        let seat = match player {
            "p1" => seat_of(Player::P1),
            "p2" => seat_of(Player::P2),
            _ => return Err(EncodeError::Seat(player.to_owned())),
        };
        let reducer = make_reducer(player, team, encoder.vocab)
            .map_err(|record| EncodeError::Reader(record.jcs))?;
        Ok(Self {
            channel: SeatChannel::open(seat, encoder.regime),
            reducer,
            player: player.to_owned(),
            team: team.to_vec(),
            fed: 0,
            last: None,
            last_at: None,
            shown: Vec::new(),
            // The belief knows the ability of each Mega form itself, so the tracker is given none: it tells what a line showed.
            held: HeldFacts::new(player, &[])
                .map(Box::new)
                .map_err(|fail| reader_error(&fail_record(0, &fail, None)))?,
            features: encoder
                .features
                .as_ref()
                .map(|serving| SeatFeatures::open(serving, player))
                .transpose()
                .map_err(|e| feature_error(&e))?,
            public: encoder.public,
        })
    }

    /// The turn the seat's channel has come to, 0 before the first.
    #[must_use]
    pub fn turn(&self) -> u32 {
        self.channel
            .lines()
            .iter()
            .rev()
            .find_map(|line| line.strip_prefix("|turn|")?.parse().ok())
            .unwrap_or(0)
    }

    /// Add the seat's state counts of the rows it was given so far to `total`, for a feature set that counts them.
    pub fn add_state_rows(&self, encoder: &RowEncoder, total: &mut Option<StateRows>) {
        if let (Some(serving), Some(seat)) = (&encoder.features, &self.features)
            && serving.counts_state()
        {
            let (rows, unpriced) = seat.state_rows();
            total.get_or_insert_default().add(rows, unpriced);
        }
    }

    /// The `candidate_features` object of the request the channel ends in, `None` for an encoder without a feature set.
    /// `candidates` are the request's choices in the engine's order, the pending ones too.
    ///
    /// # Errors
    /// [`EncodeError::FeatureRefused`] when the seat forfeits, [`EncodeError::FeatureRows`] when the rows cannot be built.
    pub fn features(
        &mut self,
        encoder: &RowEncoder,
        candidates: &[EncCandidate<'_>],
    ) -> Result<Option<Value>, EncodeError> {
        if !encoder.reads_features() {
            return Ok(None);
        }
        let (Some(serving), Some(seat)) = (&encoder.features, &mut self.features) else {
            return Err(EncodeError::FeatureRows(
                "the encoder has a feature set and no serving".to_owned(),
            ));
        };
        let choices = candidates.iter().map(|c| c.choice.to_owned()).collect();
        seat.next(serving, self.channel.lines(), &self.team, choices)
            .map(Some)
            .map_err(|e| feature_error(&e))
    }

    /// Keep the opponent's preview formes: a `|poke|` line of the other seat adds one, `|clearpoke` clears them.
    fn note_preview(&mut self, line: &str) {
        if line.starts_with("|clearpoke") {
            self.shown.clear();
            return;
        }
        let mut parts = line.split('|').skip(1);
        if parts.next() != Some("poke") {
            return;
        }
        let (Some(side), Some(details)) = (parts.next(), parts.next()) else {
            return;
        };
        if side == self.player {
            return;
        }
        let name = details.split(", ").next().unwrap_or("");
        let name = name.strip_suffix("-*").unwrap_or(name);
        self.shown.push(id_of_name(name));
    }

    /// A reader for the plan's `player` with the pool's team at `team_index`.
    ///
    /// # Errors
    /// The pool has no such team, or [`SeatRows::open`] fails.
    pub fn for_game(
        encoder: &RowEncoder,
        player: Player,
        team_index: usize,
    ) -> Result<Self, EncodeError> {
        Self::open(encoder, player.wire(), encoder.team(team_index)?)
    }

    /// Take the lines of `lines` past those already fed: each goes through the validator, then to the reducer.
    ///
    /// # Errors
    /// The channel shrank, the validator refused a line, or the reducer did.
    pub fn sync(&mut self, lines: &[String]) -> Result<(), EncodeError> {
        self.sync_tail(0, lines)
    }

    /// [`SeatRows::sync`] for the lines of the channel from line `start` on (`tail`): the lines already fed are skipped,
    /// so a caller that asks the engine for `fed()` onward reads each line once. The result is the one `sync` gives
    /// the whole channel.
    ///
    /// # Errors
    /// The tail starts after the lines taken (a gap), the channel shrank, the validator refused a line, or the reducer
    /// did.
    pub fn sync_tail(&mut self, start: usize, tail: &[String]) -> Result<(), EncodeError> {
        if start > self.fed {
            return Err(EncodeError::Reader("the channel skips lines".into()));
        }
        if start + tail.len() < self.fed {
            return Err(EncodeError::Reader(
                "the channel is shorter than it was".into(),
            ));
        }
        for (at, line) in tail.iter().enumerate().skip(self.fed - start) {
            let at = start + at;
            self.channel.push(line).map_err(EncodeError::Channel)?;
            feed_line(&mut self.reducer, &self.player, at, line)
                .map_err(|record| reader_error(&record))?;
            self.note_preview(line);
            self.held
                .feed(line)
                .map_err(|fail| reader_error(&fail_record(at, &fail, Some(line))))?;
            if line.starts_with(REQUEST) {
                self.last = Some(line.clone());
                self.last_at = Some(at);
            }
            self.fed = at + 1;
        }
        Ok(())
    }

    /// The `engine-sheet/1` block at the request the seat's channel ends in: the opponent's engine-sent sheet, read from
    /// the seat's own channel (open regime), every field at source `sheet`, the brought share unknown.
    ///
    /// # Errors
    /// The channel does not end in a request, or has no sheet (a closed-format channel), or the sheet is not one this
    /// builder gives a block for ([`SheetBuildError`]).
    pub fn engine_sheet(&self) -> Result<EngineSheet, SheetBuildError> {
        if !self.ends_in_request() {
            return Err(SheetBuildError::new(
                "the channel does not end in a request",
            ));
        }
        let (_, sides) = self.reducer.view();
        let opponent = sides.get(1).ok_or(SheetBuildError::new(
            "the channel holds no opponent team sheet",
        ))?;
        engine_sheet_of(opponent, &self.shown)
    }

    /// The closed-regime `opponent_sheet` block at the request the seat's channel ends in, from the belief over the run's
    /// prior, or a refused block with the fixed code of the belief's refusal.
    ///
    /// A move request's block reads the own request's trapping flags through the engine (`probe`, see [`SeatRows::trap_input`]):
    /// where the check declines (no information) the block needs no engine; otherwise it is served only with a probe.
    ///
    /// A line the reader flags makes the reducer refuse the channel when it is taken in, so such a game never reaches this
    /// call: it fails closed and the game goes to Showdown (the belief's `reader_flagged` is not a block here).
    ///
    /// # Errors
    /// The channel does not end in a request; the channel is one the native belief does not serve (an engine-sent sheet, or a
    /// move request whose trapping check needs an engine and no `probe` was given); a defect of the run.
    pub fn belief_sheet(
        &self,
        belief: &SheetBelief,
        probe: Option<&dyn TrapProbe>,
    ) -> Result<Value, BlockError> {
        if !self.ends_in_request() {
            return Err(BlockError::NotAtRequest);
        }
        let (_, sides) = self.reducer.view();
        let opponent = sides.get(1).ok_or(BlockError::NotAtRequest)?;
        if opponent.sheet.is_some() {
            return Err(BlockError::Unserved(
                "an engine-sent sheet belongs to the open regime's builder",
            ));
        }
        let (mons, found) = self.believe(&belief.solver, probe, opponent)?;
        Ok(match found {
            Ok(outcome) => belief.block(&outcome, &mons),
            Err(e) => match refusal_of(e) {
                Ok(code) => refused_block(&mons, code, &belief.features_hash),
                Err(defect) => return Err(BlockError::Defect(defect)),
            },
        })
    }

    /// The open regime's `opponent_sheet` block at the request the seat's channel ends in (`sheetWithBrought` over
    /// `engineSheetOf`): the engine-sent sheet, every item, ability, nature and move field at source `sheet`, and the share
    /// brought from the belief that holds the sheet as hard evidence. A refused belief (a code of the model, a disguise mixture)
    /// leaves every share unknown; the block's source names the belief (`engine_sheet_hash_of`), refused or not.
    ///
    /// The own request's trapping flags are read as the closed block reads them (`probe`).
    ///
    /// # Errors
    /// The channel does not end in a request, holds no sheet the builder gives a block for, or its belief block lists other
    /// slots than the sheet ([`BlockError::Sheet`], [`BlockError::Unserved`]); a move request whose trapping check needs an
    /// engine and no `probe` was given, or the engine declined a candidate; a defect of the run.
    pub fn open_sheet(
        &self,
        belief: &SheetBelief,
        probe: Option<&dyn TrapProbe>,
    ) -> Result<Value, BlockError> {
        let sheet = self.engine_sheet().map_err(BlockError::Sheet)?;
        let (_, sides) = self.reducer.view();
        let opponent = sides.get(1).ok_or(BlockError::NotAtRequest)?;
        let (mons, found) = self.believe(&belief.solver, probe, opponent)?;
        let believed = match found {
            Ok(Outcome::Slots(slots)) => Some(slots),
            // A disguise mixture is refused by the block (`disguise_unsettled`): every share unknown.
            Ok(Outcome::Mixture(_)) => None,
            Err(e) => match refusal_of(e) {
                Ok(_) => None,
                Err(defect) => return Err(BlockError::Defect(defect)),
            },
        };
        let mut block = sheet.to_json();
        block["source"]["hash"] = Value::String(engine_sheet_hash_of(&belief.features_hash)?);
        if let Some(slots) = believed {
            if slots.len() != sheet.slots.len()
                || slots
                    .iter()
                    .zip(&sheet.slots)
                    .any(|(belief, slot)| belief.species != slot.species)
            {
                return Err(BlockError::Unserved(
                    "the belief block lists other preview slots than the sheet",
                ));
            }
            debug_assert_eq!(slots.len(), mons.len());
            if let Some(list) = block["slots"].as_array_mut() {
                for (slot, belief) in list.iter_mut().zip(&slots) {
                    slot["brought_ppm"] = Value::from(belief.p_brought.round_ppm().unwrap_or(0));
                    slot["brought_source"] = Value::from("predicted");
                }
            }
        }
        Ok(block)
    }

    /// What the lines say of an opposing Pokemon's set; an added entry (Illusion) has facts only on the field.
    fn facts_of(&self, mon: &Mon) -> Option<HeldFact<'_>> {
        if mon.phantom {
            let shown = mon.active_slot.and_then(|at| self.held.at(at));
            return shown.filter(|one| one.phantom);
        }
        self.held.named(mon.name.as_ref()?.as_str())
    }

    /// The belief over the opponent half of the channel, with the engine-sent sheet as evidence when it has one, and the
    /// preview entries it was given.
    fn believe(
        &self,
        solver: &BeliefSolver,
        probe: Option<&dyn TrapProbe>,
        opponent: &areneon_observe_core::reducer::state::Side,
    ) -> Result<Believed, BlockError> {
        let foes: Vec<TrapMon> = opponent
            .roster
            .as_slice()
            .iter()
            .map(|mon| {
                let own_ability = !self.facts_of(mon).is_some_and(|one| one.ability_borrowed)
                    && !mon.ability_suppressed
                    && !mon
                        .volatiles
                        .as_slice()
                        .iter()
                        .any(|v| v.as_str() == "transform");
                TrapMon {
                    active: mon.active_slot.is_some() && !mon.fainted,
                    species: mon
                        .temp_species
                        .as_ref()
                        .or(mon.species.as_ref())
                        .map(|i| i.as_str().to_owned()),
                    own_ability,
                }
            })
            .collect();
        let sheet = opponent.sheet.as_ref().map(|list| list.as_slice());
        let mons: Vec<OpponentMon> = opponent
            .roster
            .as_slice()
            .iter()
            .enumerate()
            .map(|(at, mon)| {
                let transformed = mon
                    .volatiles
                    .as_slice()
                    .iter()
                    .any(|v| v.as_str() == "transform");
                let text = |id: &Option<areneon_observe_core::reducer::text::Id>| {
                    id.as_ref().map(|i| i.as_str().to_owned())
                };
                let facts = self.facts_of(mon);
                // The moves of its set: what a Transform copied is not among them. No set holds Struggle.
                let moves = mon.moves_base.as_ref().unwrap_or(&mon.moves_revealed);
                OpponentMon {
                    // The shown `|poke|` forme; an entry the preview did not list (an Illusion twin) is the forme it shows.
                    base_species: self
                        .shown
                        .get(at)
                        .cloned()
                        .unwrap_or_else(|| id_of_name(&text(&mon.species).unwrap_or_default())),
                    species: text(&mon.species),
                    phantom: mon.phantom,
                    evidence: SlotEvidence {
                        shown: text(&mon.species),
                        settled: mon.brought == Some(true)
                            || mon.fainted
                            || mon.active_slot.is_some(),
                        item: facts.and_then(|one| one.own_item).map(str::to_owned),
                        // Of a Mega Evolved Pokemon its form's, once shown.
                        ability: facts
                            .and_then(|one| match (mon.mega, one.ability_borrowed) {
                                (false, _) => one.own_ability,
                                (true, false) => one.ability,
                                (true, true) => None,
                            })
                            .map(str::to_owned),
                        moves: moves
                            .as_slice()
                            .iter()
                            .map(|id| id.as_str())
                            .filter(|id| *id != "struggle")
                            .map(str::to_owned)
                            .collect(),
                        transformed,
                        mega: mon.mega,
                        mega_stone: if mon.mega {
                            text(&mon.mega_stone)
                        } else {
                            None
                        },
                        level: mon.level,
                        gender: mon.gender.as_ref().map(|g| g.as_str().to_owned()),
                    },
                    sheet: sheet.and_then(|list| list.get(at)).map(|entry| SheetEntry {
                        species: entry.species.as_str().to_owned(),
                        item: text(&entry.item),
                        ability: entry.ability.as_str().to_owned(),
                        moves: entry
                            .moves
                            .as_slice()
                            .iter()
                            .map(|m| m.as_str().to_owned())
                            .collect(),
                        nature: text(&entry.nature),
                        gender: entry.gender.as_ref().map(|g| g.as_str().to_owned()),
                        level: entry.level,
                    }),
                }
            })
            .collect();
        let ask = |input: Option<&TrapInput>| {
            let check = input
                .zip(probe)
                .map(|(input, probe)| ProbedCheck::new(input, probe));
            let trapping = check.as_ref().map(|check| Trapping { check, mons: &foes });
            let found = solver.values(&mons, trapping);
            let (declined, told) = check
                .as_ref()
                .map_or((false, false), |check| (check.declined(), check.told()));
            (found, declined, told)
        };
        // Almost never can a foe trap, and then the check excludes nothing, whichever own actives it judges. So it is asked first
        // about all it could judge, and the shared reader's state is made only when an answer said more than nothing.
        if probe.is_some() {
            let (found, declined, told) = ask(self.trap_input_of(None).as_ref());
            if !declined && !told {
                return Ok((mons, found));
            }
        }
        let input = self.trap_input()?;
        if input.is_some() && probe.is_none() {
            return Err(BlockError::Unserved(
                "the own trapping flags of a move request are read through the engine",
            ));
        }
        let (found, declined, _) = ask(input.as_ref());
        // A candidate the engine would not judge showed what was observed: that can differ from the TypeScript block, so the
        // block is not served (the game's routing keeps such a request out of a native game).
        if declined {
            return Err(BlockError::Unserved(
                "the engine cannot model the own side of the trapping check",
            ));
        }
        Ok((mons, found))
    }

    /// The own side of the move request the channel ends in, as the trapping scenario needs it: the own team's sets matched to the
    /// request's Pokemon, and the own actives whose flags carry information, with the level each showed.
    ///
    /// `None` exactly where the TypeScript check declines (no information): a request that is not a move request, a field
    /// condition in play (Gravity, Magic Room and the like change who is grounded), an own team that cannot be matched to the
    /// request, or no informative own active. An own active is informative only when the request says no `trapped: true` (a lock
    /// or a trap of its own raises it) and the reader shows it with no volatile and not fainted. The reader is the native port of
    /// the one the TypeScript check is given, not this seat's reducer: the two keep some conditions differently.
    ///
    /// # Errors
    /// [`BlockError::Unserved`]: that reader cannot take the channel.
    pub fn trap_input(&self) -> Result<Option<TrapInput>, BlockError> {
        if self.trap_input_of(None).is_none() {
            return Ok(None);
        }
        let shown = shared_state(&self.player, self.public, self.channel.lines())?;
        Ok(self.trap_input_of(Some(&shown)))
    }

    /// [`SeatRows::trap_input`] from the state of the shared reader; without one, as if that state held nothing that keeps the check
    /// from judging: every own active then counts that counts with any state, and maybe more.
    fn trap_input_of(&self, shown: Option<&Value>) -> Option<TrapInput> {
        if !self.is_move_request() {
            return None;
        }
        let request: Value =
            serde_json::from_str(self.last.as_deref()?.strip_prefix(REQUEST)?).ok()?;
        // A terrain is a field condition here (the reader is not given the terrain ids).
        if shown.is_some_and(|state| !is_empty(&state["field_conditions"])) {
            return None;
        }
        let side = request.get("side")?;
        if side.get("id")?.as_str()? != self.player {
            return None;
        }
        let shown_name = |entry: &Value| -> Option<String> {
            let ident = entry.get("ident")?.as_str()?;
            Some(
                ident
                    .get(ident.find(": ").map_or(1, |at| at + 2)..)?
                    .to_owned(),
            )
        };
        let team_name = |set: &Value| -> String {
            let name = set.get("name").and_then(Value::as_str).unwrap_or("");
            let name = if name.is_empty() {
                set.get("species").and_then(Value::as_str).unwrap_or("")
            } else {
                name
            };
            name.to_owned()
        };
        let pokemon = side.get("pokemon")?.as_array()?;
        let mut used: Vec<usize> = Vec::new();
        let mut own = Vec::with_capacity(pokemon.len());
        for entry in pokemon {
            let name = shown_name(entry)?;
            let mut matches = self
                .team
                .iter()
                .enumerate()
                .filter(|(_, set)| team_name(set) == name);
            let (at, set) = matches.next()?;
            if matches.next().is_some() || used.contains(&at) {
                return None;
            }
            used.push(at);
            let details = entry.get("details")?.as_str()?;
            let text = |key: &str| entry.get(key).and_then(Value::as_str);
            own.push(OwnMon {
                set: set.clone(),
                gender: details
                    .split(", ")
                    .skip(1)
                    .find(|part| matches!(*part, "M" | "F"))
                    .map(str::to_owned),
                item: text("item").unwrap_or("").to_owned(),
                ability: text("ability")
                    .or_else(|| text("baseAbility"))
                    .unwrap_or("")
                    .to_owned(),
                species: id_of_name(details.split(',').next().unwrap_or("")),
                fainted: text("condition") == Some("0 fnt"),
            });
        }
        if own.is_empty() {
            return None;
        }
        let truthy = |value: &Value, key: &str| value.get(key) == Some(&Value::Bool(true));
        let (mut indices, mut observed) = (Vec::new(), Vec::new());
        for (index, slot) in request.get("active")?.as_array()?.iter().enumerate() {
            let (Some(entry), Some(mon)) = (pokemon.get(index), own.get(index)) else {
                continue;
            };
            if !truthy(entry, "active") || mon.fainted || truthy(slot, "trapped") {
                continue;
            }
            let name = shown_name(entry)?;
            if shown.is_some_and(|state| {
                let own = state["own"]["roster"]
                    .as_array()
                    .and_then(|roster| roster.iter().find(|mon| mon["name"] == name.as_str()));
                !own.is_some_and(|mon| mon["fainted"] == false && is_empty(&mon["volatiles"]))
            }) {
                continue;
            }
            indices.push(index);
            observed.push(if truthy(slot, "maybeTrapped") {
                TrapLevel::Maybe
            } else {
                TrapLevel::No
            });
        }
        (!indices.is_empty()).then_some(TrapInput {
            seat: usize::from(self.player == "p2"),
            own,
            indices,
            observed,
        })
    }

    /// Whether the last request is a move request: it has `active` and is not a wait, a team preview or a forced switch.
    fn is_move_request(&self) -> bool {
        let Some(raw) = self.last.as_deref().and_then(|l| l.strip_prefix(REQUEST)) else {
            return false;
        };
        let Ok(Value::Object(map)) = serde_json::from_str::<Value>(raw) else {
            return false;
        };
        let truthy = |k: &str| map.get(k).is_some_and(|v| v == &Value::Bool(true));
        map.contains_key("active")
            && !truthy("wait")
            && !truthy("teamPreview")
            && !map.contains_key("forceSwitch")
    }

    /// Whether the last line taken is a request: the channel of a parked seat ends in its request.
    #[must_use]
    pub fn ends_in_request(&self) -> bool {
        self.fed > 0 && self.last_at == Some(self.fed - 1)
    }

    /// The number of lines taken.
    #[must_use]
    pub const fn fed(&self) -> usize {
        self.fed
    }

    /// The kind of the last request: `preview` or `battle`.
    ///
    /// # Errors
    /// There is none, or it is a wait request.
    pub fn kind(&self) -> Result<&'static str, EncodeError> {
        let raw = self
            .last
            .as_deref()
            .ok_or(EncodeError::Request("the channel holds no request"))?;
        areneon_observe::encoder_driver::decision_kind(raw)
            .ok_or(EncodeError::Request("the last request is a wait"))
    }

    /// The `opponent_sheet` block of the request the channel ends in, when the encoder's option asks for one: `None` without
    /// the option. With the option, a block that cannot be served is [`EncodeError::Sheet`]: a game of a native wave was
    /// screened by [`RowEncoder::unadmitted`] at its start, so a residual refusal (the engine declined a scenario of the own
    /// trapping check, the belief lists other slots than the sheet) fails the attempt loudly; it never turns into a block
    /// that shows less, nor into a fallback for this one game.
    fn sheet_block(&self, encoder: &RowEncoder) -> Result<Option<Value>, EncodeError> {
        if encoder.encoder.config().options.opponent_sheet.is_none() {
            return Ok(None);
        }
        let serving = encoder.sheets.as_ref().ok_or_else(|| {
            EncodeError::Sheet("the encoder has the option and no sheet belief".into())
        })?;
        let probe: &dyn TrapProbe = serving.probe.as_ref();
        let built = match encoder.regime {
            Regime::Closed => self.belief_sheet(&serving.belief, Some(probe)),
            Regime::Open => self.open_sheet(&serving.belief, Some(probe)),
        };
        let block = built.map_err(|e| EncodeError::Sheet(format!("{e}")))?;
        let want = serving.source_hash(encoder.regime)?;
        if block["source"]["hash"].as_str() != Some(want.as_str()) {
            return Err(EncodeError::Sheet(
                "the block's source hash is not the regime's".into(),
            ));
        }
        Ok(Some(block))
    }

    /// Encode the query the channel makes, with `candidates`, into `arena` at row `ordinal` and candidate `offset`.
    ///
    /// # Errors
    /// The request is unreadable, the arena is too small, the encoder refuses or the digest does not exist.
    pub fn encode(
        &self,
        encoder: &RowEncoder,
        kind: &str,
        candidates: &[EncCandidate<'_>],
        arena: &mut RowArena,
        ordinal: usize,
        offset: usize,
    ) -> Result<Encoded, EncodeError> {
        let out = arena.slices(ordinal, offset, candidates.len())?;
        self.encode_into(encoder, kind, candidates, out, ordinal, offset)
    }

    /// [`SeatRows::encode_with`] of a query that carries no feature rows.
    ///
    /// # Errors
    /// As [`SeatRows::encode_with`].
    pub fn encode_into(
        &self,
        encoder: &RowEncoder,
        kind: &str,
        candidates: &[EncCandidate<'_>],
        out: RowOut<'_>,
        ordinal: usize,
        offset: usize,
    ) -> Result<Encoded, EncodeError> {
        self.encode_with(encoder, kind, candidates, None, out, ordinal, offset)
    }

    /// [`SeatRows::encode`] into the slices of one row ([`RowArena::slices`] or [`RowArena::split`]), which is
    /// cleared first. Reads the seat, writes only `out`: rows of different seats may be encoded from several threads.
    /// `features` is the query's `candidate_features` object ([`crate::features`]), which a move request of an encoder with a
    /// feature set needs and any other query must not carry: the encoder refuses either.
    ///
    /// # Errors
    /// The request is unreadable, the encoder refuses or the digest does not exist.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_with(
        &self,
        encoder: &RowEncoder,
        kind: &str,
        candidates: &[EncCandidate<'_>],
        features: Option<&Value>,
        mut out: RowOut<'_>,
        ordinal: usize,
        offset: usize,
    ) -> Result<Encoded, EncodeError> {
        let text = self
            .last
            .as_deref()
            .and_then(|raw| raw.strip_prefix(REQUEST))
            .ok_or(EncodeError::Request("the channel holds no request"))?;
        let body: Value = serde_json::from_str(text)
            .map_err(|_| EncodeError::Request("the request is not JSON"))?;
        let (idents, moves, targets) = request_parts(&body).ok_or(EncodeError::Request(
            "the request has a shape the encoder cannot read",
        ))?;
        let move_slices: Vec<&[&str]> = moves.iter().map(Vec::as_slice).collect();
        let target_slices: Vec<&[Option<&str>]> = targets.iter().map(Vec::as_slice).collect();
        let request = EncRequest {
            idents: &idents,
            moves: &move_slices,
            targets: &target_slices,
        };
        let building = Instant::now();
        let block = self.sheet_block(encoder)?;
        let parsed = match &block {
            Some(value) => Some(areneon_observe::sheet_block::parse(value).map_err(|_| {
                EncodeError::Sheet("the block is not of the contract's closed shape".into())
            })?),
            None => None,
        };
        let block_slots = parsed
            .as_ref()
            .map(areneon_observe::sheet_block::Parsed::slots)
            .unwrap_or_default();
        let sheet_sha256 = block.as_ref().map(block_sha256).transpose()?;
        let sheet_ns = if block.is_some() {
            u64::try_from(building.elapsed().as_nanos()).unwrap_or(u64::MAX)
        } else {
            0
        };
        // The block's source was checked against the regime's (`sheet_block`); the observe encoder compares it with the option's
        // hash, which in the open regime is the belief's, not the block's derived one.
        let named = encoder.encoder.config().options.opponent_sheet;
        let named_text = named
            .as_ref()
            .and_then(|hash| std::str::from_utf8(hash).ok());
        let sheet = parsed.as_ref().map(|found| {
            let sheet = found.sheet(&block_slots);
            Sheet {
                hash: named_text.unwrap_or(sheet.hash),
                ..sheet
            }
        });
        let rows = features
            .map(areneon_observe::feature_rows::parse)
            .transpose()
            .map_err(|_| {
                EncodeError::Request("the feature rows are not of the contract's closed shape")
            })?;
        let rows = rows
            .as_ref()
            .map(areneon_observe::feature_rows::Parsed::features);
        let (state, sides) = self.reducer.view();
        let input = Input {
            state,
            sides,
            request: Some(&request),
            kind,
            candidates,
            features_sent: features.is_some(),
            features: rows.as_ref(),
            sheet_sent: sheet.is_some(),
            sheet: sheet.as_ref(),
            value_only: false,
            history: self.reducer.history(),
        };
        out.clear();
        let shape = {
            let mut sink = Out {
                mon_cat: &mut *out.mon_cat,
                mon_num: &mut *out.mon_num,
                field_cat: &mut *out.field_cat,
                field_num: &mut *out.field_num,
                cand_cat: &mut *out.cand_cat,
                cand_tok: &mut *out.cand_tok,
                team_tok: &mut *out.team_tok,
                pending: &mut *out.pending,
                cand_num: &mut *out.cand_num,
                thr_idx: &mut [],
                thr_cat: &mut [],
                thr_num: &mut [],
                foe_idx: &mut [],
                foe_cat: &mut [],
                foe_num: &mut [],
            };
            encoder.encoder.encode(&input, &mut sink).map_err(|fail| {
                let why = format!("{fail:?}");
                if encoder.encoder.holds(sides) {
                    EncodeError::Encoder(why)
                } else {
                    EncodeError::ReaderCapacity(why)
                }
            })?
        };
        let row = RowRef {
            ordinal,
            offset,
            candidates: shape.candidates,
            mon_rows: shape.rows,
            n_own: shape.n_own,
            preview: shape.preview,
        };
        let l = encoder.layout();
        let (n, rows) = (row.candidates, row.mon_rows);
        let (cc, ct) = (SLOTS * l.cand_cat, SLOTS * l.cand_tok);
        let tensors = RowTensors {
            cand_cat: held(&*out.cand_cat, "cand_cat", 0, n * cc)?,
            cand_tok: held(&*out.cand_tok, "cand_tok", 0, n * ct)?,
            field_cat: held(&*out.field_cat, "field_cat", 0, l.field_cat)?,
            field_num: held(&*out.field_num, "field_num", 0, l.field_num)?,
            mon_cat: held(&*out.mon_cat, "mon_cat", 0, rows * l.mon_cat)?,
            mon_num: held(&*out.mon_num, "mon_num", 0, rows * l.mon_num)?,
            pending: held(&*out.pending, "pending", 0, n)?,
            team_tok: held(
                &*out.team_tok,
                "team_tok",
                0,
                n * encoder.config().max_picks,
            )?,
            cand_num: held(&*out.cand_num, "cand_num", 0, n * SLOTS * l.cand_num)?,
        };
        Ok(Encoded {
            digest: digest_row(l, encoder.config().max_picks, &row, &tensors)?,
            row,
            sheet_sha256,
            sheet_ns,
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn table() -> Value {
        json!({
            "types": [
                {"id": "a", "damage_taken": [0, 1]},
                {"id": "b", "damage_taken": [2, 3]}
            ],
            "species": [{"types": ["a", "b"]}, {"types": ["a"]}],
            "moves": [
                {"pp": 10, "type": "a", "category": "Status"},
                {"pp": 5, "type": "b", "category": "Physical"}
            ]
        })
    }

    #[test]
    fn the_tables_are_read_aligned_with_the_export() {
        let found = Tables::load(&table()).unwrap();
        assert_eq!(found.base_pp, [10, 5]);
        assert_eq!(found.damage_taken, [vec![0, 1], vec![2, 3]]);
        assert_eq!(found.species_types, [vec![0, 1], vec![0]]);
        assert_eq!(found.move_type, [0, 1]);
        assert_eq!(found.move_status, [true, false]);
    }

    #[test]
    fn a_table_of_another_shape_is_a_typed_error_that_names_the_field() {
        type Change = fn(&mut Value);
        let breaks: [(&str, Change); 10] = [
            ("types is not a list", |t| {
                t["types"] = json!(3);
            }),
            ("id is not text", |t| {
                t["types"][0]["id"] = json!(3);
            }),
            ("damage_taken is not a list", |t| {
                t["types"][0]["damage_taken"] = json!("x");
            }),
            ("a code", |t| {
                t["types"][0]["damage_taken"] = json!(["x"]);
            }),
            ("types is not a list", |t| {
                t["species"][0]["types"] = json!(3);
            }),
            ("a type", |t| {
                t["species"][0]["types"] = json!([3]);
            }),
            ("\"c\" is not a type", |t| {
                t["species"][0]["types"] = json!(["c"]);
            }),
            ("a move pp", |t| {
                t["moves"][0]["pp"] = json!("x");
            }),
            ("\"c\" is not a type", |t| {
                t["moves"][0]["type"] = json!("c");
            }),
            ("category is not text", |t| {
                t["moves"][0]["category"] = json!(3);
            }),
        ];
        for (named, change) in breaks {
            let mut broken = table();
            change(&mut broken);
            let error = Tables::load(&broken).unwrap_err();
            assert!(
                matches!(&error, EncodeError::Data(why) if why.contains(named)),
                "{named}: {error:?}"
            );
        }
        let mut no_list = table();
        no_list["moves"] = json!(null);
        assert!(Tables::load(&no_list).is_err());
    }

    #[test]
    fn a_request_the_encoder_cannot_read_has_no_parts() {
        let body = json!({"side": {"pokemon": [{"ident": "p1: A"}]}, "active": [
            {"moves": [{"id": "tackle", "target": "normal"}, {"id": "growl"}]}
        ]});
        let (idents, moves, targets) = request_parts(&body).unwrap();
        assert_eq!(idents, ["p1: A"]);
        assert_eq!(moves, [["tackle", "growl"]]);
        assert_eq!(targets, [[Some("normal"), None]]);
        assert!(request_parts(&json!({})).is_none());
        assert!(request_parts(&json!({"side": {"pokemon": [{}]}})).is_none());
        assert!(request_parts(&json!({"side": {}, "active": 3})).is_none());
        assert!(request_parts(&json!({"side": {}, "active": [{"moves": 3}]})).is_none());
        assert!(request_parts(&json!({"side": {}, "active": [{"moves": [{}]}]})).is_none());
        let bare = json!({"side": {}});
        let none = request_parts(&bare).unwrap();
        assert!(none.0.is_empty() && none.1.is_empty());
    }
}
