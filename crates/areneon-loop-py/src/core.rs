//! The extension's logic without Python: the setup of a play host over the Ninjask engine port, and the plain
//! views of its answers (tuples of integers and words) that the binding hands to Python.
//!
//! Nothing here decides mechanics or legality (the engine does) and nothing returns engine state, a channel, the
//! opponent's team or a hidden verdict: the host's own rules (`areneon_loop::host`) carry over unchanged.

use std::fmt;
use std::sync::Arc;

use areneon_loop::encode::{EncodeError, Per, RowEncoder, RowTensor};
use areneon_loop::engine::{
    Channel, Engine, EngineError, Outcome, Picked, Request, Role, Slot, Start,
};
use areneon_loop::host::{Host, HostError, RowInfo};
use areneon_loop::plan::{PlanEntry, Scripted, SeatKind};
use areneon_loop::policy::{DEFAULT_BUCKETS, NullObserver, Observer};
use areneon_loop::policy_id::Bucket;
use areneon_loop::sampler::Player;
use areneon_loop::wave::{Config, RecordMode, SamplingMode, Stats};
use areneon_observe::encoder_options::config_with;
use areneon_observe::player_view::Regime;
use areneon_observe_core::encoder::Config as EncoderConfig;
use ninjask::Dex;
use serde_json::Value;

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
                    "plan entry {plan_index} has seat kind {code}: 0, 1 or 2 expected"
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
/// seat) and the entry's baseline seed: given exactly when a seat is 2, and the stream of every such seat.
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
    /// The turn after which a game is stopped as a tie: the run config's `max_turns`.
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

const CONFIG_KEYS: [&str; 8] = [
    "volatile_buckets",
    "condition_buckets",
    "max_moves",
    "max_team",
    "max_picks",
    "stat_scale",
    "turn_scale",
    "options",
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

/// The row encoder of a setup, for a pool of `pool` teams. It is built once per host and leaks (`Box::leak`)
/// its tables, as `RowEncoder::load` documents: one host lives per attempt process, so the leak is bounded.
///
/// # Errors
/// [`SetupError::Encoder`]: a configuration or option set the encoder refuses (`candidate_features` among them),
/// team sets that are not one array of sets per team of the pool, or engine data that cannot be loaded.
pub fn row_encoder(
    setup: &EncoderSetup,
    regime: Regime,
    pool: usize,
) -> Result<RowEncoder, SetupError> {
    let config = encoder_config(&setup.config)?;
    let teams: Vec<Vec<Value>> = serde_json::from_str(&setup.team_sets)
        .map_err(|_| refuse("team sets are an array of arrays of sets"))?;
    if teams.len() != pool {
        return Err(refuse("team sets are one team per team of the pool"));
    }
    RowEncoder::load(
        std::path::Path::new(&setup.root),
        config,
        teams,
        regime,
        setup.candidate_budget,
    )
    .map_err(|e| encoder_error(&e))
}

impl Setup {
    /// Check the setup, read the format export and build the host. Nothing runs until `advance`.
    ///
    /// # Errors
    /// [`SetupError`]: a malformed plan, record mode, bucket list or thread count, an export that cannot be
    /// loaded, or a configuration the host refuses.
    pub fn build(self) -> Result<Host<PortEngine>, SetupError> {
        if self.teams.is_empty() {
            return Err(SetupError::NoTeams);
        }
        let record = record_mode(&self.record)?;
        let buckets = buckets_of(self.buckets.as_deref())?;
        let plan = plan_of(self.plan, self.teams.len())?;
        if self.threads == 0 {
            return Err(SetupError::Threads);
        }
        let observer: Arc<dyn Observer> = match &self.encoder {
            None => Arc::new(NullObserver),
            Some(spec) => {
                let RecordMode::Branded(regime) = record else {
                    return Err(refuse("rows need a closed or open record"));
                };
                Arc::new(row_encoder(spec, regime, self.teams.len())?)
            }
        };
        let text = std::fs::read_to_string(&self.dex_path)
            .map_err(|e| SetupError::Dex(format!("{:?}", e.kind())))?;
        let dex = Arc::new(Dex::from_json(&text).map_err(SetupError::Dex)?);
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(self.threads)
                .build()
                .map_err(|_| SetupError::Threads)?,
        );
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
            PortEngine::new(&dex, &teams, n, channels, max_turns)
        })?)
    }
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

/// The counts of the retired half-waves, by name; the last three are wall-clock nanoseconds (operational, never hashed).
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
        assert!(err.to_string().contains("0, 1 or 2 expected"));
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
            dex_path: "no/such/export.json".to_owned(),
            teams: vec!["t".to_owned()],
            plan: vec![row([0, 0], [0, 0])],
            threads: 1,
            max_turns: 100,
            threads: 1,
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
        assert_eq!(pairs.len(), 12);
        let timed = Stats {
            engine_ns: 11,
            reducer_encoder_ns: 12,
            sampler_ns: 13,
            ..Stats::default()
        };
        let named: std::collections::BTreeMap<_, _> = stats_pairs(&timed).into_iter().collect();
        assert_eq!(
            [
                named["engine_ns"],
                named["reducer_encoder_ns"],
                named["sampler_ns"]
            ],
            [11, 12, 13]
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
