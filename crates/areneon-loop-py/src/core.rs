//! The extension's logic without Python: the setup of a play host over the Ninjask engine port, and the plain
//! views of its answers (tuples of integers and words) that the binding hands to Python.
//!
//! Nothing here decides mechanics or legality (the engine does) and nothing returns engine state, a channel, the
//! opponent's team or a hidden verdict: the host's own rules (`areneon_loop::host`) carry over unchanged.

use std::fmt::{self, Write as _};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use crate::features_config::feature_serving;
use areneon_loop::belief::prior::{BeliefConfig, UsagePrior};
use areneon_loop::belief::sheet::{BeliefSetup, SHEET_K};
use areneon_loop::belief::vocab::BeliefVocabulary;
use areneon_loop::damage_seat::{
    AdmissionExpect, DamageAwareError, LazyLine, LazyService, NativeSeatMaker, SeatAdmission,
    SeatMaker, SeatParts, Seated, SharedSource, SharedTransport, pinned_probe,
};
use areneon_loop::encode::{EncodeError, Per, RowEncoder, RowTensor, SheetServing};
use areneon_loop::engine::{
    Channel, Engine, EngineError, Outcome, Picked, Request, Role, Slot, Start, Tail,
};
use areneon_loop::host::{Host, HostError, RowInfo};
use areneon_loop::native_port::NativeProbe;
use areneon_loop::native_probe::{
    LedgerAdmission, NativeProbeProcess, ProcessSpec, START_TIMEOUT, read_ko_blockers,
};
use areneon_loop::observed::{SeatTables, seat_tables_sha256};
use areneon_loop::plan::{PlanEntry, Scripted, SeatKind};
use areneon_loop::policy::{DEFAULT_BUCKETS, NullObserver, Observer};
use areneon_loop::policy_id::Bucket;
use areneon_loop::priors::{Priored, PriorsSink};
use areneon_loop::routing::RoutingLedger;
use areneon_loop::sampler::Player;
use areneon_loop::shadow::ShadowPolicy;
use areneon_loop::wave::{Config, RecordMode, SamplingMode, Stats};
use areneon_loop_ninjask::trap::NinjaskTrap;
use areneon_observe::encoder_options::config_with;
use areneon_observe::player_view::Regime;
use areneon_observe_core::encoder::Config as EncoderConfig;
use ninjask::Dex;
use serde_json::Value;
use sha2::{Digest, Sha256};

/// The Ninjask engine port with its construction result kept: [`Host::new`] builds the engines with an infallible
/// closure, so a failure is held here and every call answers it as the attempt's engine error.
pub struct PortEngine {
    inner: Result<areneon_loop_ninjask::NinjaskEngine, EngineError>,
}

impl PortEngine {
    /// `slots` empty slots over the shared pool of packed teams. `channels` keeps each seat's stream.
    #[must_use]
    pub fn new(
        dex: &Arc<Dex>,
        pool: &Arc<Vec<String>>,
        slots: usize,
        channels: bool,
        max_turns: u32,
    ) -> Self {
        Self {
            inner: areneon_loop_ninjask::NinjaskEngine::new(
                dex.clone(),
                pool.clone(),
                slots,
                channels,
                max_turns,
            ),
        }
    }

    fn live(&mut self) -> Result<&mut areneon_loop_ninjask::NinjaskEngine, EngineError> {
        self.inner.as_mut().map_err(|e| e.clone())
    }
}

impl Engine for PortEngine {
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), EngineError> {
        self.live()?.start(starts)
    }

    fn pending(&self) -> Vec<(Slot, Player)> {
        self.inner
            .as_ref()
            .map_or_else(|_| Vec::new(), Engine::pending)
    }

    fn requests(&mut self, which: &[(Slot, Player)]) -> Result<Vec<Request>, EngineError> {
        self.live()?.requests(which)
    }

    fn choose(&mut self, picks: &[(Slot, Player, usize)]) -> Result<Vec<Picked>, EngineError> {
        self.live()?.choose(picks)
    }

    fn outcome(&self, slot: Slot) -> Option<Outcome> {
        self.inner.as_ref().ok().and_then(|e| e.outcome(slot))
    }

    fn channel(&mut self, slot: Slot, seat: Player) -> Result<Channel, EngineError> {
        self.live()?.channel(slot, seat)
    }

    fn channel_from(
        &mut self,
        slot: Slot,
        seat: Player,
        start: usize,
    ) -> Result<Tail, EngineError> {
        self.live()?.channel_from(slot, seat, start)
    }
}

/// Why a host could not be set up. Messages state the rule, never a path or a team.
#[derive(Debug, PartialEq, Eq)]
pub enum SetupError {
    /// The format export could not be read or loaded.
    Dex(String),
    /// The pool of packed teams is empty.
    NoTeams,
    /// A plan entry names a team outside the pool.
    TeamIndex { plan_index: u32 },
    /// A plan entry names a seat kind that does not exist.
    SeatKind { plan_index: u32, code: u8 },
    /// A plan entry's baseline seed is missing for a random-legal seat, or given with none.
    BaselineSeed { plan_index: u32 },
    /// The record mode is not `null`, `closed` or `open`.
    RecordMode,
    /// The thread count is zero or the pool cannot be built.
    Threads,
    /// The buckets are empty, not strictly ascending, or hold a bucket without rows.
    Buckets,
    /// The encoder cannot be built: its configuration, the team sets, the engine data, or a record mode that
    /// validates no channels. Carries the rule, never a path or a team.
    Encoder(String),
    /// The native damage-aware seat is not admitted or cannot be built (`MissingAdmission` first among them).
    DamageAware(DamageAwareError),
    /// The damage-aware configuration is not what the seat is built from. Carries the rule, never a path.
    DamageAwareConfig(String),
    /// The played-priors file cannot be made. Carries the rule, never a path.
    Priors(String),
    /// The host refused the configuration.
    Host(HostError),
}

impl fmt::Display for SetupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dex(why) => write!(f, "the format export cannot be loaded: {why}"),
            Self::NoTeams => f.write_str("the team pool is empty"),
            Self::TeamIndex { plan_index } => {
                write!(f, "plan entry {plan_index} names a team outside the pool")
            }
            Self::SeatKind { plan_index, code } => {
                write!(
                    f,
                    "plan entry {plan_index} has seat kind {code}: 0, 1, 2 or 3 expected"
                )
            }
            Self::BaselineSeed { plan_index } => write!(
                f,
                "plan entry {plan_index}: a baseline seed is given exactly when a seat is 2 (random-legal)"
            ),
            Self::RecordMode => f.write_str("record mode is null, closed or open"),
            Self::Threads => f.write_str("the thread pool needs at least one thread"),
            Self::Buckets => f.write_str("buckets are strictly ascending with rows"),
            Self::Encoder(why) => write!(f, "the encoder cannot be built: {why}"),
            Self::DamageAware(e) => e.fmt(f),
            Self::DamageAwareConfig(why) => {
                write!(f, "the damage-aware seat's configuration: {why}")
            }
            Self::Priors(why) => write!(f, "the played-priors file cannot be made: {why}"),
            Self::Host(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for SetupError {}

impl From<HostError> for SetupError {
    fn from(e: HostError) -> Self {
        Self::Host(e)
    }
}

/// A plan entry as the extension takes it: the index, the battle seed, the attempt, the ledger hash, the team
/// indices into the pool, the team hashes, the seat kinds (0 policy, 1 the scripted actor rule, 2 the random-legal
/// seat, 3 the native `damage-aware@v3` seat) and the entry's baseline seed: given exactly when a seat is 2, and the stream of every such seat.
pub type PlanRow = (
    u32,
    String,
    u32,
    String,
    [usize; 2],
    [String; 2],
    [u8; 2],
    Option<u32>,
);

/// Where a parked row is in the row buffers: its ordinal in the state tensors, the written token rows
/// (`mon_rows`), the own mons among them (`n_own`) and whether it is a Team Preview row (`RowRef`).
pub type RowPlace = (usize, usize, usize, bool);

/// A parked row, as the extension returns it: the role word, the bucket, the slot, the seat (0 is p1), the
/// `request_seq`, the candidate count, the offset in the answer buffer and its place in the row buffers (`None`
/// when the configuration encodes no rows).
pub type RowTuple = (
    &'static str,
    u32,
    usize,
    usize,
    u32,
    usize,
    usize,
    Option<RowPlace>,
);

/// A row buffer, as the extension returns it: the name, the dtype word, the address, the capacity in values, the
/// values per block and how it is indexed (`row` or `candidate`).
pub type TensorTuple = (
    &'static str,
    &'static str,
    usize,
    usize,
    usize,
    &'static str,
);

/// What the host's encoder is built from: the committed engine data, the encoder's configuration and the pool's
/// teams as sets, so a parked policy request becomes a row of the half-wave's arena (ADR-032 L3c).
pub struct EncoderSetup {
    /// The root holding the committed engine data (`RowEncoder::load`).
    pub root: String,
    /// The `EncoderConfig` as JSON: `volatile_buckets`, `condition_buckets`, `max_moves`, `max_team`, `max_picks`,
    /// `stat_scale` and `turn_scale`, and optionally `options` (as `read_options`); no other key.
    pub config: String,
    /// The pool's teams as Showdown set JSON: an array with one array of sets per team of the pool, in its order.
    pub team_sets: String,
    /// The candidates one half-wave's arena holds at most.
    pub candidate_budget: usize,
}

/// Everything a host is built from. Operational values (slots, threads) and the configuration of the generation
/// (policy identity, sampling, buckets, record mode) are separate in meaning, as in `wave::Config`.
pub struct Setup {
    /// The format export (`dex.json`, from the pinned Showdown), read once.
    pub dex_path: String,
    /// The pool of packed teams the plan's indices refer to.
    pub teams: Vec<String>,
    pub plan: Vec<PlanRow>,
    pub slots: usize,
    pub threads: usize,
    /// The turn at which the engine stops a game, with no result line (no winner): the run config's `max_turns`.
    pub max_turns: u32,
    pub policy_id: String,
    /// `null`, `closed` or `open`: the last two record the seats' channels, validated.
    pub record: String,
    pub argmax: bool,
    pub truncation_min_ppm: Option<u32>,
    /// `(max_candidates, rows)` ascending; `None` is the default buckets.
    pub buckets: Option<Vec<(u32, u32)>>,
    /// `None` encodes no rows (the null observation); `Some` builds a [`RowEncoder`], which needs a `closed` or
    /// `open` record.
    pub encoder: Option<EncoderSetup>,
    /// The attempt's `rescore-priors/<attempt>/` directory: the host then leaves the probabilities its policy played with, for a
    /// deterministic sample of its policy decisions, in a file of its own there (`areneon_loop::priors`, format `native-priors/2`).
    /// `None` leaves no sidecar.
    pub priors_dir: Option<String>,
}

/// The record mode of a word.
///
/// # Errors
/// [`SetupError::RecordMode`] for any other word.
pub fn record_mode(word: &str) -> Result<RecordMode, SetupError> {
    if word == "null" {
        return Ok(RecordMode::Null);
    }
    Regime::parse(word)
        .map(RecordMode::Branded)
        .ok_or(SetupError::RecordMode)
}

/// The buckets of `(max_candidates, rows)` pairs, or the defaults for `None`.
///
/// # Errors
/// [`SetupError::Buckets`] unless the list is non-empty, strictly ascending and every bucket has rows.
pub fn buckets_of(pairs: Option<&[(u32, u32)]>) -> Result<Vec<Bucket>, SetupError> {
    let Some(pairs) = pairs else {
        return Ok(DEFAULT_BUCKETS.to_vec());
    };
    let ascending = pairs.windows(2).all(|w| w[0].0 < w[1].0);
    if pairs.is_empty() || !ascending || pairs.iter().any(|&(max, rows)| max == 0 || rows == 0) {
        return Err(SetupError::Buckets);
    }
    Ok(pairs
        .iter()
        .map(|&(max_candidates, rows)| Bucket {
            max_candidates,
            rows,
        })
        .collect())
}

fn is_random_legal(kind: SeatKind) -> bool {
    matches!(kind, SeatKind::Scripted(Scripted::RandomLegal { .. }))
}

/// The plan's entries, checked against the pool.
///
/// # Errors
/// A team index outside the pool, a seat kind that does not exist, or a baseline seed that does not fit the seats.
pub fn plan_of(rows: Vec<PlanRow>, pool: usize) -> Result<Vec<Arc<PlanEntry>>, SetupError> {
    let kind = |plan_index: u32, code: u8, seed: Option<u32>| match (code, seed) {
        (0, _) => Ok(SeatKind::Policy),
        (1, _) => Ok(SeatKind::Scripted(Scripted::ActorRule)),
        (2, Some(seed)) => Ok(SeatKind::Scripted(Scripted::RandomLegal { seed })),
        (2, None) => Err(SetupError::BaselineSeed { plan_index }),
        (3, _) => Ok(SeatKind::DamageAware),
        _ => Err(SetupError::SeatKind { plan_index, code }),
    };
    rows.into_iter()
        .map(
            |(
                index,
                seed,
                attempt,
                ledger_hash,
                team_indices,
                team_hashes,
                seats,
                baseline_seed,
            )| {
                if team_indices.iter().any(|&t| t >= pool) {
                    return Err(SetupError::TeamIndex { plan_index: index });
                }
                let seats = [
                    kind(index, seats[0], baseline_seed)?,
                    kind(index, seats[1], baseline_seed)?,
                ];
                if baseline_seed.is_some() && !seats.iter().copied().any(is_random_legal) {
                    return Err(SetupError::BaselineSeed { plan_index: index });
                }
                Ok(Arc::new(PlanEntry {
                    index,
                    seed,
                    attempt,
                    ledger_hash,
                    team_indices,
                    team_hashes,
                    seats,
                }))
            },
        )
        .collect()
}

/// The encoder setup of the binding's tuple: the root, the config JSON, the team sets JSON and the budget.
#[must_use]
pub fn encoder_setup(
    (root, config, team_sets, candidate_budget): (String, String, String, usize),
) -> EncoderSetup {
    EncoderSetup {
        root,
        config,
        team_sets,
        candidate_budget,
    }
}

fn encoder_error(error: &EncodeError) -> SetupError {
    // the data error names a file; every other message states a rule
    SetupError::Encoder(match error {
        EncodeError::Data(_) => "the engine data cannot be loaded".to_owned(),
        other => other.to_string(),
    })
}

fn refuse(why: &str) -> SetupError {
    SetupError::Encoder(why.to_owned())
}

fn count(value: &Value, key: &str) -> Result<usize, SetupError> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| SetupError::Encoder(format!("config {key} is a non-negative integer")))
}

fn scale(value: &Value, key: &str) -> Result<f64, SetupError> {
    value
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| SetupError::Encoder(format!("config {key} is a number")))
}

const CONFIG_KEYS: [&str; 10] = [
    "volatile_buckets",
    "condition_buckets",
    "max_moves",
    "max_team",
    "max_picks",
    "stat_scale",
    "turn_scale",
    "options",
    "sheet",
    "features",
];

/// The members of the encoder configuration's `sheet`: the files, relative to the engine-data root, that the `opponent_sheet`
/// option's blocks are built from, the hash the blocks name as their source, and the SHA-256 of every file read.
const SHEET_KEYS: [&str; 6] = [
    "prior",
    "vocabulary",
    "belief_config",
    "features_hash",
    "routing_ledger",
    "sha256",
];

/// The files `sheet.sha256` names, each by the SHA-256 of its bytes: the paths above, and the shown-species table read beside
/// the vocabulary, which has no path of its own.
const SHEET_FILES: [&str; 5] = [
    "prior",
    "vocabulary",
    "shown_species",
    "belief_config",
    "routing_ledger",
];

/// The encoder configuration of its JSON.
///
/// # Errors
/// [`SetupError::Encoder`] for text that is not an object of exactly the known keys, a value outside the
/// encoder's limits, or an option set the native encoder does not take.
pub fn encoder_config(text: &str) -> Result<EncoderConfig, SetupError> {
    let value: Value = serde_json::from_str(text).map_err(|_| refuse("config is not JSON"))?;
    let Value::Object(map) = &value else {
        return Err(refuse("config is an object"));
    };
    if map.keys().any(|key| !CONFIG_KEYS.contains(&key.as_str())) {
        return Err(refuse("config holds an unknown key"));
    }
    let base = EncoderConfig::new(
        count(&value, "volatile_buckets")?,
        count(&value, "condition_buckets")?,
        count(&value, "max_moves")?,
        count(&value, "max_team")?,
        count(&value, "max_picks")?,
        scale(&value, "stat_scale")?,
        scale(&value, "turn_scale")?,
    )
    .map_err(|e| SetupError::Encoder(format!("config {} is outside the encoder's limits", e.0)))?;
    match map.get("options") {
        None => Ok(base),
        Some(options) => config_with(base, options).map_err(|r| SetupError::Encoder(r.message)),
    }
}

/// The row encoder of a setup, for a pool of `pool` teams. The tables it leaks (`Box::leak`) are built once per process
/// for each root and configuration, as `RowEncoder::load` documents, so a process that builds a host per request does
/// not grow; the teams are the only per-request part.
///
/// # Errors
/// [`SetupError::Encoder`]: a configuration or option set the encoder refuses (`candidate_features` among them),
/// team sets that are not one array of sets per team of the pool, or engine data that cannot be loaded; an
/// `opponent_sheet` option, which needs the format export ([`row_encoder_on`]).
pub fn row_encoder(
    setup: &EncoderSetup,
    regime: Regime,
    pool: usize,
) -> Result<RowEncoder, SetupError> {
    row_encoder_on(setup, regime, pool, None)
}

/// A belief record of another shape than its reader takes; the message states the rule, never a value of the file.
fn shape<E>(_: E) -> SetupError {
    refuse("a sheet belief file is not of its record's shape")
}

/// The text of a file whose bytes have the SHA-256 the configuration names for it.
fn read_pinned(path: &Path, sha256: &str) -> Result<String, SetupError> {
    let bytes = std::fs::read(path).map_err(|_| refuse("a sheet belief file cannot be read"))?;
    let found = Sha256::digest(&bytes)
        .iter()
        .fold(String::with_capacity(64), |mut hex, byte| {
            let _ = write!(hex, "{byte:02x}");
            hex
        });
    if found != sha256 {
        return Err(refuse(
            "a sheet belief file is not the one the configuration names",
        ));
    }
    String::from_utf8(bytes).map_err(|_| refuse("a sheet belief file is not text"))
}

fn json(text: &str) -> Result<Value, SetupError> {
    serde_json::from_str(text).map_err(|_| refuse("a sheet belief file is not JSON"))
}

/// The content of every file a sheet belief is read from.
struct SheetFiles {
    prior: String,
    vocabulary: String,
    shown_species: String,
    belief_config: String,
    routing_ledger: String,
    /// The format export the engine probe reads.
    export: String,
}

/// The key of a serving: the SHA-256 over all it is built from, the engine-data root, the `sheet` member and each file's content.
fn serving_key(root: &Path, sheet: &Value, files: &SheetFiles) -> String {
    let (root, sheet) = (root.to_string_lossy(), sheet.to_string());
    let mut whole = Sha256::new();
    for part in [
        root.as_bytes(),
        sheet.as_bytes(),
        files.prior.as_bytes(),
        files.vocabulary.as_bytes(),
        files.shown_species.as_bytes(),
        files.belief_config.as_bytes(),
        files.routing_ledger.as_bytes(),
        files.export.as_bytes(),
    ] {
        whole.update(Sha256::digest(part));
    }
    whole
        .finalize()
        .iter()
        .fold(String::with_capacity(64), |mut hex, b| {
            let _ = write!(hex, "{b:02x}");
            hex
        })
}

/// The sheet belief of an encoder configuration's `sheet` member: the belief's setup, the engine probe over the format export
/// at `dex_path` and the routing ledger, all from files under the engine-data root, each held to the hash the member names. The
/// process builds it once for as long as it holds it ([`SheetServing::shared`]): for each encoder the files are read and held to
/// their hashes, and what was read is parsed when its content is new.
fn sheet_serving(
    root: &Path,
    sheet: &Value,
    dex_path: &str,
) -> Result<Arc<SheetServing>, SetupError> {
    let holds = |value: &Value, keys: &[&str]| {
        value
            .as_object()
            .map(|map| map.len() == keys.len() && keys.iter().all(|key| map.contains_key(*key)))
    };
    match holds(sheet, &SHEET_KEYS) {
        None => return Err(refuse("config sheet is an object")),
        Some(false) => return Err(refuse("config sheet holds exactly its known keys")),
        Some(true) => {}
    }
    let hashes = &sheet["sha256"];
    if holds(hashes, &SHEET_FILES) != Some(true) {
        return Err(refuse("config sheet sha256 names exactly the files read"));
    }
    let member = |of: &'_ Value, key: &str| {
        of.get(key)
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| refuse("config sheet members are strings"))
    };
    let read = |key: &str| read_pinned(&root.join(member(sheet, key)?), &member(hashes, key)?);
    let features_hash = member(sheet, "features_hash")?;
    let files = SheetFiles {
        // The shown-species table of the vocabulary's format sits beside the vocabulary.
        shown_species: read_pinned(
            &root
                .join(member(sheet, "vocabulary")?)
                .with_file_name("shown-species.json"),
            &member(hashes, "shown_species")?,
        )?,
        vocabulary: read("vocabulary")?,
        prior: read("prior")?,
        belief_config: read("belief_config")?,
        routing_ledger: read("routing_ledger")?,
        export: std::fs::read_to_string(dex_path)
            .map_err(|e| SetupError::Dex(format!("{:?}", e.kind())))?,
    };
    SheetServing::shared(&serving_key(root, sheet, &files), || {
        build_serving(&files, &features_hash)
    })
}

fn build_serving(files: &SheetFiles, features_hash: &str) -> Result<SheetServing, SetupError> {
    let shown = json(&files.shown_species)?;
    let vocabulary = BeliefVocabulary::read(&json(&files.vocabulary)?, &shown).map_err(shape)?;
    let setup = BeliefSetup {
        prior: UsagePrior::read(&json(&files.prior)?).map_err(shape)?,
        vocabulary: vocabulary.clone(),
        config: BeliefConfig::read(&json(&files.belief_config)?).map_err(shape)?,
        features_hash: features_hash.to_owned(),
        k: SHEET_K,
    };
    let ledger = RoutingLedger::read(&files.routing_ledger)
        .map_err(|e| SetupError::Encoder(e.to_string()))?;
    let dex = Arc::new(Dex::from_json(&files.export).map_err(SetupError::Dex)?);
    Ok(SheetServing::new(
        setup,
        Box::new(NinjaskTrap::owned(dex, vocabulary)),
        ledger,
    ))
}

/// [`row_encoder`] over the format export at `dex_path`, which the `opponent_sheet` option's engine probe reads. With the
/// option, the configuration's `sheet` member is required (and without it, refused), and the encoder builds each request's
/// block; the open regime's `dex_path` is the open format's export.
///
/// # Errors
/// As [`row_encoder`], and [`SetupError::Encoder`] for an option without a `sheet` (or the reverse), a `sheet` that is not
/// readable or of its shape, or an option hash that is not the blocks' source hash.
pub fn row_encoder_on(
    setup: &EncoderSetup,
    regime: Regime,
    pool: usize,
    dex_path: Option<&str>,
) -> Result<RowEncoder, SetupError> {
    let config = encoder_config(&setup.config)?;
    let teams: Vec<Vec<Value>> = serde_json::from_str(&setup.team_sets)
        .map_err(|_| refuse("team sets are an array of arrays of sets"))?;
    if teams.len() != pool {
        return Err(refuse("team sets are one team per team of the pool"));
    }
    let root = Path::new(&setup.root);
    let member = serde_json::from_str::<Value>(&setup.config).unwrap_or_default();
    let sheet = member.get("sheet").cloned();
    let named = config.options.candidate_features.as_ref().map(|set| {
        (
            set.id.name(),
            String::from_utf8_lossy(set.hash.as_slice()).into_owned(),
        )
    });
    let wants = config.options.opponent_sheet.is_some();
    let mut encoder = RowEncoder::load(root, config, teams, regime, setup.candidate_budget)
        .map_err(|e| encoder_error(&e))?;
    match (named, member.get("features")) {
        (None, None) => {}
        (Some((set, hash)), Some(features)) => {
            let serving =
                feature_serving(root, features, set, &hash).map_err(SetupError::Encoder)?;
            encoder = encoder
                .with_features(serving)
                .map_err(|e| encoder_error(&e))?;
        }
        (None, Some(_)) => {
            return Err(refuse(
                "config features needs the candidate_features option",
            ));
        }
        (Some(_), None) => {
            return Err(refuse(
                "the candidate_features option needs the config's features",
            ));
        }
    }
    match (wants, sheet, dex_path) {
        (false, None, _) => Ok(encoder),
        (false, Some(_), _) => Err(refuse("config sheet needs the opponent_sheet option")),
        (true, None, _) => Err(refuse(
            "the opponent_sheet option needs the config's sheet belief",
        )),
        (true, Some(_), None) => Err(refuse(
            "the opponent_sheet option needs the format export of the host",
        )),
        (true, Some(sheet), Some(dex)) => encoder
            .with_sheets(sheet_serving(root, &sheet, dex)?)
            .map_err(|e| encoder_error(&e)),
    }
}

const DAMAGE_AWARE_KEYS: [&str; 12] = [
    "root",
    "backend_commit",
    "probe_commit",
    "showdown_commit",
    "probe_bin",
    "probe_dex",
    "mechanics",
    "ledger",
    "admission",
    "pinned",
    "legality",
    "team_sets",
];

/// The seconds a native probe request, a pinned probe call or a legality batch may take.
const SERVICE_TIMEOUT: Duration = Duration::from_mins(2);

fn config_error(rule: &str) -> SetupError {
    SetupError::DamageAwareConfig(rule.to_owned())
}

fn config_text<'v>(value: &'v Value, key: &str) -> Result<&'v str, SetupError> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| SetupError::DamageAwareConfig(format!("{key} is a string")))
}

fn config_service(value: &Value, key: &str) -> Result<(String, Vec<String>), SetupError> {
    let service = value
        .get(key)
        .filter(|v| v.is_object())
        .ok_or_else(|| SetupError::DamageAwareConfig(format!("{key} is an object")))?;
    let args = service
        .get("args")
        .and_then(Value::as_array)
        .ok_or_else(|| SetupError::DamageAwareConfig(format!("{key}.args is a list of strings")))?
        .iter()
        .map(|a| a.as_str().map(str::to_owned))
        .collect::<Option<Vec<String>>>()
        .ok_or_else(|| SetupError::DamageAwareConfig(format!("{key}.args is a list of strings")))?;
    Ok((config_text(service, "program")?.to_owned(), args))
}

/// The seat maker of a damage-aware configuration (a JSON object of exactly `DAMAGE_AWARE_KEYS`, plus the optional shadow
/// settings `shadow_seed` and `shadow_rate_ppm`, default every decision): the repository root, the backend version (the ninjask
/// fork's commit, the pinned engine's, this repository's), the probe process and the format export it reads, the mechanics
/// config, the ledger in force and the admission record, the pinned probe and legality services (programs and arguments), and the
/// pool's teams as sets. `form_table` (the engine's forme table) is required too, and refused by a rule of its own when absent.
///
/// **Fails closed**: a configuration without the admission record, or with one that does not exist, is
/// `DamageAwareError::MissingAdmission`; a record that does not admit is `AdmissionRefused`. Nothing else is read first.
///
/// A ledger that does not verify for the fork's commit and the pinned engine is a configuration error; a ledger that verifies but
/// admits few queries routes those queries to the pinned probe. The shadow check samples at least one decision in a million. A
/// service that times out under load turns its answer into a counted `native:process` abstention, so routing counts are
/// deterministic only when no service times out; the choices stay deterministic.
///
/// # Errors
/// [`SetupError::DamageAware`] for the admission, [`SetupError::DamageAwareConfig`] for anything else (a rule, never a path).
#[allow(clippy::too_many_lines)]
pub fn damage_maker(
    text: &str,
    regime: Regime,
    pool: usize,
) -> Result<Arc<dyn SeatMaker>, SetupError> {
    let value: Value = serde_json::from_str(text).map_err(|_| config_error("config is JSON"))?;
    let Value::Object(map) = &value else {
        return Err(config_error("config is an object"));
    };
    let known = ["shadow_seed", "shadow_rate_ppm", "form_table"];
    if map
        .keys()
        .any(|k| !DAMAGE_AWARE_KEYS.contains(&k.as_str()) && !known.contains(&k.as_str()))
    {
        return Err(config_error("config holds an unknown key"));
    }
    // the first thing a run that seats the damage-aware native needs is its admission
    let Some(admission) = value.get("admission").and_then(Value::as_str) else {
        return Err(SetupError::DamageAware(DamageAwareError::MissingAdmission));
    };
    // a configured admission that is not there is the missing admission too, before the rest of the config is read
    if !std::path::Path::new(admission).exists() {
        return Err(SetupError::DamageAware(DamageAwareError::MissingAdmission));
    }
    // without the engine's forme table the seat would play on, with every Mega query sent to the pinned probe: refused, not slow
    let Some(forms) = map.get("form_table") else {
        return Err(config_error(
            "form_table is required: without the engine's forme table every query that declares a Mega Evolution would go to Showdown",
        ));
    };
    let forms = forms
        .as_str()
        .ok_or_else(|| config_error("form_table is a string"))?;
    let seed = map.get("shadow_seed").map_or(Some("00"), Value::as_str);
    let rate = map
        .get("shadow_rate_ppm")
        .map_or(Some(1_000_000), Value::as_u64);
    let (Some(seed), Some(rate)) = (seed, rate) else {
        return Err(config_error(
            "shadow_seed is a string and shadow_rate_ppm an integer",
        ));
    };
    if rate == 0 {
        return Err(config_error(
            "the shadow check samples at least one decision in a million",
        ));
    }
    let shadow = ShadowPolicy::new(seed, rate).map_err(|_| {
        config_error("the shadow seed is lower-case hex and the rate at most 1000000 ppm")
    })?;
    let root = std::path::Path::new(config_text(&value, "root")?);
    let (backend, probe, engine) = (
        config_text(&value, "backend_commit")?,
        config_text(&value, "probe_commit")?,
        config_text(&value, "showdown_commit")?,
    );
    let ledger = LedgerAdmission::read(
        std::path::Path::new(config_text(&value, "ledger")?),
        probe,
        engine,
    )
    .map_err(|_| {
        config_error("the ledger does not verify for the fork's commit and the pinned engine")
    })?;
    // the engine's forme table: a declared Mega Evolution is named by its Mega forme and answered natively where the ledger admits it
    let ledger = ledger
        .with_form_table(std::path::Path::new(forms), engine)
        .map_err(|_| config_error("the form table does not read for the pinned engine"))?;
    let mechanics = std::path::Path::new(config_text(&value, "mechanics")?);
    let tables_sha256 = seat_tables_sha256(root, mechanics)
        .map_err(|_| config_error("the seat's tables cannot be read"))?;
    let record = SeatAdmission::read(
        std::path::Path::new(admission),
        &AdmissionExpect {
            backend_commit: backend,
            probe_commit: probe,
            showdown_commit: engine,
            ledger_sha256: ledger.sha256(),
            forms_sha256: ledger.forms_sha256(),
            tables_sha256: &tables_sha256,
        },
    )
    .map_err(SetupError::DamageAware)?;
    let teams: Vec<Vec<Value>> = serde_json::from_value(
        value
            .get("team_sets")
            .cloned()
            .ok_or_else(|| config_error("team_sets is an array of arrays of sets"))?,
    )
    .map_err(|_| config_error("team_sets is an array of arrays of sets"))?;
    if teams.len() != pool {
        return Err(config_error("team_sets is one team per team of the pool"));
    }
    let blockers = read_ko_blockers(mechanics)
        .map_err(|_| config_error("the mechanics config cannot be read"))?;
    let spec = ProcessSpec {
        bin: config_text(&value, "probe_bin")?.into(),
        prefix: Vec::new(),
        dex: config_text(&value, "probe_dex")?.into(),
        timeout: SERVICE_TIMEOUT,
        start: START_TIMEOUT,
    };
    let (program, args) = config_service(&value, "pinned")?;
    let pinned = SharedTransport::new(Box::new(LazyLine::new(program, args, SERVICE_TIMEOUT)));
    let (program, args) = config_service(&value, "legality")?;
    let source = SharedSource::new(Box::new(LazyService::new(
        program,
        args,
        root.to_path_buf(),
        SERVICE_TIMEOUT,
    )));
    let tables = SeatTables::shared(root)
        .map_err(|_| config_error("the seat tables cannot be loaded from the root"))?;
    let parts = SeatParts {
        tables,
        teams,
        regime,
        admission: Arc::new(ledger),
        native: Box::new(move || -> Box<dyn NativeProbe + Send> {
            Box::new(NativeProbeProcess::new(spec.clone(), blockers.clone()))
        }),
        pinned: Box::new(move || pinned_probe(pinned.clone())),
        source: Box::new(move || -> Box<dyn areneon_observe::cache::Source + Send> {
            Box::new(source.clone())
        }),
        shadow,
    };
    Ok(Arc::new(
        NativeSeatMaker::new(parts, Some(&record)).map_err(SetupError::DamageAware)?,
    ))
}

impl Setup {
    /// Check the setup, read the format export and build the host. Nothing runs until `advance`.
    ///
    /// # Errors
    /// [`SetupError`]: a malformed plan, record mode, bucket list or thread count, an export that cannot be
    /// loaded, or a configuration the host refuses.
    pub fn build(self) -> Result<Host<PortEngine>, SetupError> {
        self.build_with(None)
    }

    /// [`Setup::build`] with the native damage-aware seat's configuration (`damage_maker`): the plan may then seat it (seat
    /// kind 3). A plan that seats it without the configuration is refused by the host.
    ///
    /// # Errors
    /// As [`Setup::build`], and [`SetupError::DamageAware`] / [`SetupError::DamageAwareConfig`] for the seat: the admission
    /// record is the first thing checked.
    pub fn build_with(self, damage_aware: Option<&str>) -> Result<Host<PortEngine>, SetupError> {
        self.build_on(damage_aware, None, |engine| engine)
    }

    /// [`Setup::build_with`] over an engine of the caller's making from each port engine (a timing or counting wrapper
    /// of a profile): the wrapper sees every call and the host plays exactly as it does over the port itself.
    ///
    /// # Errors
    /// As [`Setup::build_with`].
    pub fn build_wrapped<E: Engine>(
        self,
        damage_aware: Option<&str>,
        wrap: impl Fn(PortEngine) -> E,
    ) -> Result<Host<E>, SetupError> {
        self.build_on(damage_aware, None, wrap)
    }

    /// [`Setup::build_wrapped`] on `pool`, so that hosts played at the same time share its threads; `None` starts a pool of
    /// the setup's `threads`.
    ///
    /// # Errors
    /// As [`Setup::build_with`].
    pub fn build_on<E: Engine>(
        self,
        damage_aware: Option<&str>,
        pool: Option<Arc<rayon::ThreadPool>>,
        wrap: impl Fn(PortEngine) -> E,
    ) -> Result<Host<E>, SetupError> {
        if self.teams.is_empty() {
            return Err(SetupError::NoTeams);
        }
        let record = record_mode(&self.record)?;
        let buckets = buckets_of(self.buckets.as_deref())?;
        let plan = plan_of(self.plan, self.teams.len())?;
        if self.threads == 0 {
            return Err(SetupError::Threads);
        }
        let mut observer: Arc<dyn Observer> = match &self.encoder {
            None => Arc::new(NullObserver),
            Some(spec) => {
                let RecordMode::Branded(regime) = record else {
                    return Err(refuse("rows need a closed or open record"));
                };
                Arc::new(row_encoder_on(
                    spec,
                    regime,
                    self.teams.len(),
                    Some(&self.dex_path),
                )?)
            }
        };
        if let Some(text) = damage_aware {
            let RecordMode::Branded(regime) = record else {
                return Err(config_error(
                    "a damage-aware seat needs a closed or open record",
                ));
            };
            observer = Arc::new(Seated::new(
                observer,
                damage_maker(text, regime, self.teams.len())?,
            ));
        }
        let mut made = None;
        if let Some(dir) = &self.priors_dir {
            // One file per host: the process and the host's number in it (a process may build several hosts).
            static HOSTS: AtomicU32 = AtomicU32::new(0);
            let name = format!(
                "host-{}-{}",
                std::process::id(),
                HOSTS.fetch_add(1, Ordering::Relaxed)
            );
            let sink = PriorsSink::create(Path::new(dir), &name)
                .map_err(|e| SetupError::Priors(e.0.to_owned()))?;
            made = Some(Path::new(dir).join(format!("{name}.jsonl")));
            observer = Arc::new(Priored::new(observer, sink));
        }
        let construct = || -> Result<Host<E>, SetupError> {
            let text = std::fs::read_to_string(&self.dex_path)
                .map_err(|e| SetupError::Dex(format!("{:?}", e.kind())))?;
            let dex = Arc::new(Dex::from_json(&text).map_err(SetupError::Dex)?);
            let pool = match pool {
                Some(pool) => pool,
                None => Arc::new(worker_pool(self.threads).map_err(|_| SetupError::Threads)?),
            };
            let sampling = if self.argmax {
                SamplingMode::Argmax
            } else {
                SamplingMode::Sample {
                    truncation_min_ppm: self.truncation_min_ppm,
                }
            };
            let cfg = Arc::new(Config {
                policy_id: self.policy_id,
                sampling,
                buckets,
                record,
                observer,
            });
            let teams = Arc::new(self.teams);
            let channels = !matches!(record, RecordMode::Null);
            let max_turns = self.max_turns;
            Ok(Host::new(pool, &cfg, plan, self.slots, move |n| {
                wrap(PortEngine::new(&dex, &teams, n, channels, max_turns))
            })?)
        };
        let result = construct();
        // A host that was not built leaves no file behind.
        if let Some(path) = made.filter(|_| result.is_err()) {
            let _ = std::fs::remove_file(path);
        }
        result
    }
}

/// The stack of a pool worker: it holds the observation readers while it plays, large fixed-capacity values, so a worker
/// gets a stack of its own, not the default 2 MB.
pub const WORKER_STACK: usize = 16 << 20;

/// The rayon pool a host plays on.
///
/// # Errors
///
/// The pool could not start its threads.
pub fn worker_pool(threads: usize) -> Result<rayon::ThreadPool, rayon::ThreadPoolBuildError> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .stack_size(WORKER_STACK)
        .build()
}

/// A parked row as a tuple of words and integers; no candidate text.
#[must_use]
pub fn row_tuple(row: &RowInfo) -> RowTuple {
    let role = match row.role {
        Role::Preview => "preview",
        Role::Battle => "battle",
    };
    (
        role,
        row.bucket,
        row.slot,
        row.seat.index(),
        row.request_seq,
        row.candidates,
        row.offset,
        row.row.map(|r| (r.ordinal, r.mon_rows, r.n_own, r.preview)),
    )
}

/// A row buffer as a tuple of words and integers.
#[must_use]
pub const fn tensor_tuple(tensor: &RowTensor) -> TensorTuple {
    let per = match tensor.per {
        Per::Row => "row",
        Per::Candidate => "candidate",
    };
    (
        tensor.name,
        tensor.dtype,
        tensor.address,
        tensor.capacity,
        tensor.stride,
        per,
    )
}

/// The counts of the retired half-waves, by name; the last four are nanoseconds (operational, never hashed).
#[must_use]
pub fn stats_pairs(stats: &Stats) -> Vec<(&'static str, u64)> {
    vec![
        ("games_started", stats.games_started),
        ("games_finished", stats.games_finished),
        ("policy_decisions", stats.policy_decisions),
        ("scripted_decisions", stats.scripted_decisions),
        ("refusals", stats.refusals),
        ("advances", stats.advances),
        ("live_slots", stats.live_slots),
        ("total_slots", stats.total_slots),
        ("advances_under_quarter", stats.advances_under_quarter),
        ("engine_ns", stats.engine_ns),
        ("reducer_encoder_ns", stats.reducer_encoder_ns),
        ("sampler_ns", stats.sampler_ns),
        ("sheet_build_ns", stats.sheet_build_ns),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use areneon_loop::encode::RowRef;

    const CONFIG: &str = r#"{"volatile_buckets":4,"condition_buckets":4,"max_moves":4,"max_team":6,"max_picks":4,"stat_scale":500.0,"turn_scale":100.0}"#;

    fn root() -> String {
        concat!(env!("CARGO_MANIFEST_DIR"), "/../..").to_owned()
    }

    fn spec(config: &str, team_sets: &str) -> EncoderSetup {
        EncoderSetup {
            root: root(),
            config: config.to_owned(),
            team_sets: team_sets.to_owned(),
            candidate_budget: 100,
        }
    }

    fn refused(setup: &EncoderSetup, pool: usize) -> String {
        match row_encoder(setup, Regime::Closed, pool) {
            Err(SetupError::Encoder(why)) => why,
            other => panic!("a refusal expected: {:?}", other.err()),
        }
    }

    fn row(seats: [u8; 2], teams: [usize; 2]) -> PlanRow {
        (
            7,
            "sodium,00".to_owned(),
            0,
            "ledger".to_owned(),
            teams,
            ["a".to_owned(), "b".to_owned()],
            seats,
            None,
        )
    }

    fn row_with_seed(seats: [u8; 2], baseline_seed: Option<u32>) -> PlanRow {
        let mut entry = row(seats, [0, 1]);
        entry.7 = baseline_seed;
        entry
    }

    #[test]
    fn record_modes_are_null_or_a_regime() {
        assert_eq!(record_mode("null"), Ok(RecordMode::Null));
        assert_eq!(
            record_mode("closed"),
            Ok(RecordMode::Branded(Regime::Closed))
        );
        assert_eq!(record_mode("open"), Ok(RecordMode::Branded(Regime::Open)));
        assert_eq!(record_mode("full"), Err(SetupError::RecordMode));
    }

    #[test]
    fn buckets_default_or_strictly_ascending_with_rows() {
        assert_eq!(buckets_of(None).unwrap().len(), DEFAULT_BUCKETS.len());
        let got = buckets_of(Some(&[(16, 4), (32, 2)])).unwrap();
        assert_eq!(
            got,
            [
                Bucket {
                    max_candidates: 16,
                    rows: 4
                },
                Bucket {
                    max_candidates: 32,
                    rows: 2
                }
            ]
        );
        for bad in [
            vec![],
            vec![(16, 4), (16, 4)],
            vec![(32, 4), (16, 4)],
            vec![(16, 0)],
            vec![(0, 4)],
        ] {
            assert_eq!(buckets_of(Some(&bad)), Err(SetupError::Buckets));
        }
    }

    #[test]
    fn a_plan_names_teams_in_the_pool_and_known_seat_kinds() {
        let plan = plan_of(vec![row([0, 1], [0, 1])], 2).unwrap();
        assert_eq!(plan[0].index, 7);
        assert_eq!(plan[0].seats[0], SeatKind::Policy);
        assert_eq!(plan[0].seats[1], SeatKind::Scripted(Scripted::ActorRule));
        assert_eq!(
            plan_of(vec![row([0, 0], [0, 2])], 2).unwrap_err(),
            SetupError::TeamIndex { plan_index: 7 }
        );
        let err = plan_of(vec![row([0, 9], [0, 1])], 2).unwrap_err();
        assert_eq!(
            err,
            SetupError::SeatKind {
                plan_index: 7,
                code: 9
            }
        );
        assert!(err.to_string().contains("seat kind 9"));
        assert!(err.to_string().contains("0, 1, 2 or 3 expected"));
    }

    #[test]
    fn seat_code_two_is_random_legal_from_the_entry_baseline_seed() {
        let plan = plan_of(vec![row_with_seed([0, 2], Some(77))], 2).unwrap();
        assert_eq!(plan[0].seats[0], SeatKind::Policy);
        assert_eq!(
            plan[0].seats[1],
            SeatKind::Scripted(Scripted::RandomLegal { seed: 77 })
        );
        // both seats random-legal share the entry's seed; a zero seed is a seed
        let both = plan_of(vec![row_with_seed([2, 2], Some(0))], 2).unwrap();
        assert_eq!(
            both[0].seats,
            [SeatKind::Scripted(Scripted::RandomLegal { seed: 0 }); 2]
        );
    }

    #[test]
    fn a_missing_or_extra_baseline_seed_is_refused() {
        let missing = plan_of(vec![row_with_seed([0, 2], None)], 2).unwrap_err();
        assert_eq!(missing, SetupError::BaselineSeed { plan_index: 7 });
        let extra = plan_of(vec![row_with_seed([0, 1], Some(5))], 2).unwrap_err();
        assert_eq!(extra, SetupError::BaselineSeed { plan_index: 7 });
        let policy = plan_of(vec![row_with_seed([0, 0], Some(5))], 2).unwrap_err();
        assert_eq!(policy, SetupError::BaselineSeed { plan_index: 7 });
        assert!(missing.to_string().contains("exactly when a seat is 2"));
        // an unknown code is named before the seed is judged
        let unknown = plan_of(vec![row_with_seed([0, 9], Some(5))], 2).unwrap_err();
        assert!(matches!(unknown, SetupError::SeatKind { code: 9, .. }));
    }

    fn setup() -> Setup {
        Setup {
            priors_dir: None,
            dex_path: "no/such/export.json".to_owned(),
            teams: vec!["t".to_owned()],
            plan: vec![row([0, 0], [0, 0])],
            slots: 2,
            threads: 1,
            max_turns: 100,
            policy_id: "policy:test".to_owned(),
            record: "null".to_owned(),
            argmax: true,
            truncation_min_ppm: None,
            buckets: None,
            encoder: None,
        }
    }

    #[test]
    fn a_setup_fails_closed_before_it_reads_the_export() {
        let no_teams = Setup {
            teams: vec![],
            ..setup()
        };
        assert_eq!(
            no_teams.build().err().expect("a setup error"),
            SetupError::NoTeams
        );
        let record = Setup {
            record: "full".to_owned(),
            ..setup()
        };
        assert_eq!(
            record.build().err().expect("a setup error"),
            SetupError::RecordMode
        );
        let buckets = Setup {
            buckets: Some(vec![]),
            ..setup()
        };
        assert_eq!(
            buckets.build().err().expect("a setup error"),
            SetupError::Buckets
        );
        let plan = Setup {
            plan: vec![row([0, 0], [0, 5])],
            ..setup()
        };
        assert!(matches!(
            plan.build().err().expect("a setup error"),
            SetupError::TeamIndex { .. }
        ));
        let threads = Setup {
            threads: 0,
            ..setup()
        };
        assert_eq!(
            threads.build().err().expect("a setup error"),
            SetupError::Threads
        );
    }

    #[test]
    fn an_unreadable_export_states_the_rule_not_the_path() {
        let error = setup().build().err().expect("a setup error");
        let SetupError::Dex(why) = &error else {
            panic!("{error:?}");
        };
        assert_eq!(why, "NotFound");
        assert!(!error.to_string().contains("no/such"));
    }

    #[test]
    fn a_dex_that_is_not_an_export_is_refused() {
        let path = std::env::temp_dir().join("areneon-loop-py-not-a-dex.json");
        std::fs::write(&path, "{}").unwrap();
        let bad = Setup {
            dex_path: path.to_string_lossy().into_owned(),
            ..setup()
        };
        assert!(matches!(
            bad.build().err().expect("a setup error"),
            SetupError::Dex(_)
        ));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_priors_directory_is_made_before_the_export_is_read_and_a_failed_host_leaves_no_file() {
        let dir =
            std::env::temp_dir().join(format!("areneon-loop-py-priors-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let put = |at: &std::path::Path| Setup {
            priors_dir: Some(at.to_string_lossy().into_owned()),
            ..setup()
        };
        // The export is missing, so the build fails after the sidecar was made.
        let dex = put(&dir.join("attempt-1"))
            .build()
            .err()
            .expect("a setup error");
        assert!(matches!(dex, SetupError::Dex(_)));
        let files = || -> Vec<std::path::PathBuf> {
            std::fs::read_dir(dir.join("attempt-1"))
                .unwrap()
                .map(|e| e.unwrap().path())
                .collect()
        };
        // The host was not built, so the header-only file it made is gone (a built host's file is the ninjask tests').
        assert!(files().is_empty());
        let again = put(&dir.join("attempt-1"))
            .build()
            .err()
            .expect("a setup error");
        assert!(matches!(again, SetupError::Dex(_)));
        assert!(files().is_empty());
        // A directory that cannot be made (a file is in the way) states the rule.
        std::fs::write(dir.join("attempt-1/blocker"), "x").unwrap();
        let blocked = put(&dir.join("attempt-1/blocker").join("inside"))
            .build()
            .err()
            .expect("a setup error");
        assert_eq!(
            blocked,
            SetupError::Priors("the directory cannot be made".to_owned())
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn every_setup_error_has_a_message() {
        let all = [
            SetupError::Dex("x".into()),
            SetupError::NoTeams,
            SetupError::TeamIndex { plan_index: 1 },
            SetupError::SeatKind {
                plan_index: 1,
                code: 3,
            },
            SetupError::BaselineSeed { plan_index: 1 },
            SetupError::RecordMode,
            SetupError::Threads,
            SetupError::Buckets,
            SetupError::Encoder("x".into()),
            SetupError::Priors("x".into()),
            SetupError::from(HostError::Unbranded),
        ];
        for e in &all {
            assert!(!e.to_string().is_empty());
        }
    }

    #[test]
    fn rows_and_stats_become_plain_tuples() {
        let info = RowInfo {
            role: Role::Battle,
            bucket: 32,
            slot: 3,
            seat: Player::P2,
            request_seq: 5,
            candidates: 9,
            offset: 40,
            row: None,
        };
        assert_eq!(row_tuple(&info), ("battle", 32, 3, 1, 5, 9, 40, None));
        let placed = RowInfo {
            row: Some(RowRef {
                ordinal: 2,
                offset: 40,
                candidates: 9,
                mon_rows: 12,
                n_own: 6,
                preview: true,
            }),
            ..info
        };
        assert_eq!(row_tuple(&placed).7, Some((2, 12, 6, true)));
        let preview = RowInfo {
            role: Role::Preview,
            ..info
        };
        assert_eq!(row_tuple(&preview).0, "preview");
        let tensor = |per| RowTensor {
            name: "mon",
            dtype: "int64",
            address: 8,
            capacity: 64,
            stride: 4,
            per,
        };
        assert_eq!(
            tensor_tuple(&tensor(Per::Row)),
            ("mon", "int64", 8, 64, 4, "row")
        );
        assert_eq!(tensor_tuple(&tensor(Per::Candidate)).5, "candidate");
        let stats = Stats {
            games_started: 4,
            ..Stats::default()
        };
        let pairs = stats_pairs(&stats);
        assert_eq!(pairs[0], ("games_started", 4));
        assert_eq!(pairs.len(), 13);
        let timed = Stats {
            engine_ns: 11,
            reducer_encoder_ns: 12,
            sampler_ns: 13,
            sheet_build_ns: 14,
            ..Stats::default()
        };
        let named: std::collections::BTreeMap<_, _> = stats_pairs(&timed).into_iter().collect();
        assert_eq!(
            [
                named["engine_ns"],
                named["reducer_encoder_ns"],
                named["sampler_ns"],
                named["sheet_build_ns"]
            ],
            [11, 12, 13, 14]
        );
    }

    #[test]
    fn the_binding_tuple_is_the_encoder_setup() {
        let made = encoder_setup(("r".into(), "c".into(), "t".into(), 7));
        assert_eq!(
            (
                made.root.as_str(),
                made.config.as_str(),
                made.team_sets.as_str()
            ),
            ("r", "c", "t")
        );
        assert_eq!(made.candidate_budget, 7);
    }

    #[test]
    fn an_encoder_config_is_the_known_keys_within_the_limits() {
        let config = encoder_config(CONFIG).unwrap();
        assert_eq!((config.max_moves, config.max_team), (4, 6));
        let options = CONFIG.replace('}', r#","options":{"candidate_matchup":true}}"#);
        assert!(encoder_config(&options).unwrap().options.candidate_matchup);
        let bad = |text: &str| match encoder_config(text) {
            Err(SetupError::Encoder(why)) => why,
            other => panic!("a refusal expected: {other:?}"),
        };
        assert_eq!(bad("{"), "config is not JSON");
        assert_eq!(bad("[]"), "config is an object");
        assert_eq!(
            bad(&CONFIG.replace('}', r#","extra":1}"#)),
            "config holds an unknown key"
        );
        assert!(bad(&CONFIG.replace("\"max_moves\":4,", "")).contains("max_moves"));
        assert!(bad(&CONFIG.replace("\"stat_scale\":500.0,", "")).contains("stat_scale"));
        assert!(bad(&CONFIG.replace("\"max_moves\":4", "\"max_moves\":0")).contains("limits"));
        let unknown = CONFIG.replace('}', r#","options":{"nope":true}}"#);
        assert!(bad(&unknown).contains("unknown encoder option"));
    }

    #[test]
    fn the_row_encoder_takes_the_pools_sets_and_refuses_the_rest() {
        let sets = r"[[],[]]";
        let encoder = row_encoder(&spec(CONFIG, sets), Regime::Closed, 2).unwrap();
        assert_eq!(encoder.candidate_budget(), 100);
        assert!(encoder.team(1).unwrap().is_empty());
        assert_eq!(
            refused(&spec(CONFIG, "{}"), 2),
            "team sets are an array of arrays of sets"
        );
        assert_eq!(
            refused(&spec(CONFIG, sets), 3),
            "team sets are one team per team of the pool"
        );
        let hash = "0".repeat(64);
        let features = CONFIG.replace(
            '}',
            &format!(
                r#","options":{{"candidate_features":{{"feature_set":"probe-outcome/1","feature_set_hash":"{hash}"}}}}}}"#
            ),
        );
        assert!(refused(&spec(&features, sets), 2).contains("probe-outcome/1"));
        let nowhere = EncoderSetup {
            root: format!("{}/no/such/root", root()),
            ..spec(CONFIG, sets)
        };
        let why = refused(&nowhere, 2);
        assert_eq!(why, "the engine data cannot be loaded");
        assert!(!why.contains("no/such"));
    }

    #[test]
    fn the_sheet_option_and_the_sheet_belief_come_together_or_not_at_all() {
        let hash = "a".repeat(64);
        let option = format!(
            r#""options":{{"opponent_sheet":{{"feature_set":"opponent-sheet/1","feature_set_hash":"{hash}"}}}}"#
        );
        let hashes = SHEET_FILES
            .map(|key| format!(r#""{key}":"{hash}""#))
            .join(",");
        let sheet = |extra: &str| {
            format!(
                r#""sheet":{{"prior":"p","vocabulary":"v","belief_config":"c","features_hash":"{hash}","routing_ledger":"l","sha256":{{{hashes}}}{extra}}}"#
            )
        };
        let with = |parts: &[&str]| CONFIG.replace('}', &format!(",{}}}", parts.join(",")));
        let sets = r"[[],[]]";
        let on = |config: &str, dex: Option<&str>| match row_encoder_on(
            &spec(config, sets),
            Regime::Closed,
            2,
            dex,
        ) {
            Err(SetupError::Encoder(why)) => why,
            Err(other) => panic!("{other}"),
            Ok(_) => panic!("the encoder was built"),
        };
        assert_eq!(
            on(&with(&[&option]), Some("d")),
            "the opponent_sheet option needs the config's sheet belief"
        );
        assert_eq!(
            on(&with(&[&sheet("")]), Some("d")),
            "config sheet needs the opponent_sheet option"
        );
        assert_eq!(
            on(&with(&[&option, &sheet("")]), None),
            "the opponent_sheet option needs the format export of the host"
        );
        assert_eq!(
            on(&with(&[&option, &sheet(r#","more":"x""#)]), Some("d")),
            "config sheet holds exactly its known keys"
        );
        assert_eq!(
            on(&with(&[&option, r#""sheet":3"#]), Some("d")),
            "config sheet is an object"
        );
        assert_eq!(
            on(&with(&[&option, &sheet("")]), Some("d")),
            "a sheet belief file cannot be read"
        );
        // a member that is not text
        let numbers = sheet("").replace(r#""vocabulary":"v""#, r#""vocabulary":1"#);
        assert_eq!(
            on(&with(&[&option, &numbers]), Some("d")),
            "config sheet members are strings"
        );
        // a file the configuration gives no hash for, the shown-species table among them
        let unnamed = sheet("").replace(&format!(r#""shown_species":"{hash}","#), "");
        assert_eq!(
            on(&with(&[&option, &unnamed]), Some("d")),
            "config sheet sha256 names exactly the files read"
        );
        // a file whose bytes are not the ones named
        assert_eq!(
            read_pinned(&Path::new(&root()).join("Cargo.toml"), &hash)
                .unwrap_err()
                .to_string(),
            SetupError::Encoder(
                "a sheet belief file is not the one the configuration names".to_owned()
            )
            .to_string()
        );
    }

    fn damage_config(mend: impl FnOnce(&mut Value)) -> String {
        let mut config = serde_json::json!({
            "root": root(),
            "backend_commit": "a".repeat(40),
            "probe_commit": "b".repeat(40),
            "showdown_commit": "c".repeat(40),
            "probe_bin": "no/such/ninjask-probe",
            "probe_dex": "no/such/format.json",
            "mechanics": "no/such/mechanics.json",
            "ledger": "no/such/ledger.jsonl",
            "form_table": "no/such/form-table.json",
            "admission": format!("{}/Cargo.toml", env!("CARGO_MANIFEST_DIR")),
            "pinned": {"program": "no/such/pinned", "args": []},
            "legality": {"program": "no/such/legality", "args": []},
            "team_sets": [[]],
        });
        mend(&mut config);
        config.to_string()
    }

    fn damage_error(config: &str, record: &str) -> SetupError {
        Setup {
            record: record.to_owned(),
            ..setup()
        }
        .build_with(Some(config))
        .err()
        .expect("a setup error")
    }

    #[test]
    fn seat_kind_three_is_the_native_damage_aware_seat() {
        let plan = plan_of(vec![row([0, 3], [0, 1]), row([3, 3], [0, 1])], 2).unwrap();
        assert_eq!(plan[0].seats, [SeatKind::Policy, SeatKind::DamageAware]);
        assert_eq!(plan[1].seats, [SeatKind::DamageAware; 2]);
        assert_eq!(
            plan_of(vec![row([0, 4], [0, 1])], 2).unwrap_err(),
            SetupError::SeatKind {
                plan_index: 7,
                code: 4
            }
        );
    }

    #[test]
    fn a_damage_aware_run_without_its_admission_fails_closed_before_anything_else_is_read() {
        let absent = damage_config(|c| {
            c.as_object_mut().unwrap().remove("admission");
        });
        let error = damage_error(&absent, "closed");
        assert_eq!(
            error,
            SetupError::DamageAware(DamageAwareError::MissingAdmission)
        );
        assert!(error.to_string().contains("admission"));
        // even a configuration that is wrong in every other way names the admission first
        let bare = damage_error("{\"root\":1}", "closed");
        assert_eq!(
            bare,
            SetupError::DamageAware(DamageAwareError::MissingAdmission)
        );
        // a path that is not there is the missing admission, whatever else is wrong
        let gone = damage_config(|c| {
            c["root"] = 5.into();
            c["admission"] = "no/such/admission.json".into();
        });
        assert_eq!(
            damage_error(&gone, "closed"),
            SetupError::DamageAware(DamageAwareError::MissingAdmission)
        );
        let null = damage_config(|c| c["admission"] = Value::Null);
        assert_eq!(
            damage_error(&null, "closed"),
            SetupError::DamageAware(DamageAwareError::MissingAdmission)
        );
    }

    #[test]
    fn a_damage_aware_configuration_states_the_rule_it_breaks() {
        let rule = |config: &str, record: &str| match damage_error(config, record) {
            SetupError::DamageAwareConfig(rule) => rule,
            other => panic!("a configuration error expected: {other:?}"),
        };
        let good = damage_config(|_| {});
        assert!(rule("not json", "closed").contains("JSON"));
        assert!(rule("[]", "closed").contains("object"));
        let unknown = damage_config(|c| c["extra"] = 1.into());
        assert!(rule(&unknown, "closed").contains("unknown key"));
        // rows of a null record keep no channel for the seat to read
        assert!(rule(&good, "null").contains("closed or open record"));
        let no_root = damage_config(|c| {
            c.as_object_mut().unwrap().remove("root");
        });
        assert!(rule(&no_root, "closed").contains("root is a string"));
        // a run without the forme table would send every Mega query to Showdown and say nothing: it is refused, and says why
        let no_forms = damage_config(|c| {
            c.as_object_mut().unwrap().remove("form_table");
        });
        let said = rule(&no_forms, "closed");
        assert!(said.contains("form_table is required"), "{said}");
        assert!(said.contains("Mega Evolution"), "{said}");
        let not_text = damage_config(|c| c["form_table"] = 7.into());
        assert!(rule(&not_text, "closed").contains("form_table is a string"));
        let off = damage_config(|c| c["shadow_rate_ppm"] = 0.into());
        assert!(rule(&off, "closed").contains("at least one decision"));
        let rate = damage_config(|c| c["shadow_rate_ppm"] = "all".into());
        assert!(rule(&rate, "closed").contains("shadow_rate_ppm"));
        let seed = damage_config(|c| c["shadow_seed"] = "XYZ".into());
        assert!(rule(&seed, "closed").contains("lower-case hex"));
        // nothing names a path
        for config in [&good, &no_root] {
            assert!(!rule(config, "closed").contains("no/such"));
        }
        // the ledger is the next thing read: it does not verify
        assert!(rule(&good, "closed").contains("ledger does not verify"));
    }

    #[test]
    fn rows_need_a_branded_record_and_the_encoder_is_built_before_the_export_is_read() {
        let with = |record: &str, config: &str| Setup {
            record: record.to_owned(),
            encoder: Some(spec(config, "[[]]")),
            ..setup()
        };
        let null = with("null", CONFIG).build().err().expect("a setup error");
        assert_eq!(
            null,
            SetupError::Encoder("rows need a closed or open record".to_owned())
        );
        assert!(null.to_string().starts_with("the encoder cannot be built"));
        let bad = with("closed", "{").build().err().expect("a setup error");
        assert!(matches!(bad, SetupError::Encoder(_)));
        // a good encoder reaches the export, which is missing here
        let reached = with("open", CONFIG).build().err().expect("a setup error");
        assert!(matches!(reached, SetupError::Dex(_)), "{reached:?}");
    }
}
