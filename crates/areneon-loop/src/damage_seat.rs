//! The native `damage-aware@v3` seat as a scripted seat of the wave (ADR-032 step L4b, #1588, slice MC-DA).
//!
//! The wave answers a [`crate::plan::SeatKind::DamageAware`] seat inline, like the other scripted seats, but from the seat's own
//! channel: [`GameSeat::decide`] takes the seat's own channel lines, the request's legal set and nothing else (no plan entry, no
//! opponent team, no seed), and plays it through a [`ShadowedSeat`] (the [`DamageAwareSeat`] on the routed probe, and the ADR-031
//! shadow check on every generation). A [`SeatMaker`] opens one such seat per game; the run's [`Observer`] hands it to the wave
//! (`Observer::damage_aware`), so a run that seats damage-aware without one fails closed at its start ([`check_plan`]).
//!
//! * [`NativeSeatMaker`] is the maker the loop uses. It exists only for a verified admission record ([`SeatAdmission`], the ADR-031
//!   `admission/1` record of `examples/native_seat_admission.rs`): without one, [`NativeSeatMaker::new`] fails with
//!   [`DamageAwareError::MissingAdmission`], so a run cannot seat damage-aware natively before the admission has run.
//! * The probe of each seat is [`Routed`]: the admitted native probe where the ledger in force admits a query and it models it,
//!   the pinned TypeScript probe for every other query, counted ([`SeatReport::routing`]). When the ledger refuses the pin (it admits
//!   nothing), every probe query goes to the pinned probe.
//! * The factories ([`SeatParts`]) are the host's: one pinned probe service and one legality service serve the whole run
//!   ([`SharedTransport`], [`SharedSource`]: both are functions of their query alone), the native probe is a process per game.
//!
//! No game rule is written here; the seat's choice is the scorer's, equal to the TypeScript actor's.

#![allow(clippy::pedantic)]

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use areneon_observe::cache::{Key, LegalityCache, LegalityError, Limits, Outcome, Source};
use areneon_observe::jcs::canonicalize;
use areneon_observe::player_view::Regime;
use areneon_observe::service::ProcessClient;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::damage_aware::Counts;
use crate::encode::RowEncoder;
use crate::engine::Request;
use crate::json::Json;
use crate::native_port::{
    Admission, NativeFailure, NativeProbe, Probe, ProbeFailure, ProbeQuery, ProbeResult,
    RouteCounts, Routed,
};
use crate::observed::{DamageAwareSeat, SeatTables};
use crate::plan::{PlanEntry, SeatKind};
use crate::policy::Observer;
use crate::priors::PriorsSink;
use crate::sampler::Player;
use crate::seat_log::{SeatChannel, seat_of};
use crate::shadow::{ShadowPolicy, ShadowReport, ShadowedSeat};
use crate::wire::{LineTransport, Transport, TransportError, WireProbe};

/// The least number of fresh decisions an admission needs (ADR-031 `admission/1`; `ADMISSION_FLOOR` of
/// `differential-native-seat.ts`).
pub const ADMISSION_FLOOR: u64 = 200_000;
/// The rule the admission record names.
pub const SEAT_RULE: &str = "admission/1";
/// The native probe must have answered at least this share (ppm) of the queries it was asked, the rest abstaining at the layer.
pub const MIN_NATIVE_SHARE_PPM: u64 = 500_000;
/// A probe that never started or died is at most this share (ppm) of those queries.
pub const MAX_PROCESS_FAILURE_PPM: u64 = 10_000;

/// Why the damage-aware seat could not be set up or could not answer. A message states a rule, never a path or a value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DamageAwareError {
    /// No admission record of the native `damage-aware@v3` seat exists: it cannot be seated natively.
    MissingAdmission,
    /// An admission record exists and does not admit the seat (or is not of this ledger, engine or backend version).
    AdmissionRefused(String),
    /// A plan seats `damage-aware@v3` but the run has no seat maker (and so no admitted seat).
    NotConfigured,
    /// The seat's tables, teams or services could not be set up.
    Setup(String),
    /// A plan entry names a team outside the maker's teams.
    Team { plan_index: u32 },
    /// A line of the seat's own channel was refused (not a player's own view) or the channel shrank.
    Channel(String),
    /// The seat met a defect of the run (a line or request the reader cannot take, a query nobody answers).
    Seat(String),
    /// The seat answered something that is not one of the request's candidates.
    NotACandidate,
}

impl fmt::Display for DamageAwareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingAdmission => f.write_str(
                "damage-aware@v3 is seated natively but its admission record (admission/1) does not exist",
            ),
            Self::AdmissionRefused(why) => {
                write!(f, "the damage-aware@v3 admission record does not admit the seat: {why}")
            }
            Self::NotConfigured => f.write_str(
                "a plan seats damage-aware@v3 natively but the run has no admitted native seat (admission/1 record missing)",
            ),
            Self::Setup(why) => write!(f, "the damage-aware seat cannot be set up: {why}"),
            Self::Team { plan_index } => {
                write!(f, "plan entry {plan_index} names a team the seat does not have")
            }
            Self::Channel(why) => write!(f, "the damage-aware seat's channel: {why}"),
            Self::Seat(why) => write!(f, "the damage-aware seat: {why}"),
            Self::NotACandidate => {
                f.write_str("the damage-aware seat chose something that is not a candidate")
            }
        }
    }
}

impl std::error::Error for DamageAwareError {}

/// Everything one game's seat is opened from: the game's number (the shadow key), the seat and its own team's index. The
/// opponent's team and the battle seed are not here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeatOpen {
    pub game: u32,
    pub player: Player,
    pub team: usize,
}

/// What one seat counted over a game.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SeatReport {
    /// The nine `DamageAwareCounts` (the tenth, `decisions`, included as the scorer keeps them).
    pub counts: Counts,
    /// How the routed probe answered: native, not admitted by the ledger, abstained by entity.
    pub routing: RouteCounts,
    /// The ADR-031 shadow check of the game.
    pub shadow: ShadowReport,
}

/// A finished game's seat report, by plan index and seat.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameReport {
    pub plan_index: u32,
    pub seat: Player,
    pub report: SeatReport,
}

impl GameReport {
    /// The report as integers and words only, for the host's export: the plan index, the seat, the scorer's counts, the probe
    /// routing and the shadow check (its differences by number).
    #[must_use]
    pub fn to_json(&self) -> Json {
        fn int(n: u64) -> Json {
            Json::Int(i64::try_from(n).unwrap_or(i64::MAX))
        }
        let (c, route, shadow) = (
            &self.report.counts,
            &self.report.routing,
            &self.report.shadow,
        );
        let counts = Json::obj([
            ("decisions", int(c.decisions)),
            ("preview_decisions", int(c.preview_decisions)),
            ("scored_decisions", int(c.scored_decisions)),
            ("queries", int(c.queries)),
            ("probe_runs", int(c.probe_runs)),
            ("unsupported_queries", int(c.unsupported_queries)),
            ("reader_fallbacks", int(c.reader_fallbacks)),
            ("assumed_set_fallbacks", int(c.assumed_set_fallbacks)),
            ("epsilon_plays", int(c.epsilon_plays)),
            ("probe_refusals", int(c.probe_refusals)),
        ]);
        let abstained = route
            .abstained
            .iter()
            .map(|(entity, n)| (entity.clone(), int(*n)))
            .collect();
        Json::obj([
            ("plan_index", Json::Int(i64::from(self.plan_index))),
            ("seat", Json::str(self.seat.wire())),
            ("counts", counts),
            (
                "routing",
                Json::obj([
                    ("native", int(route.native)),
                    ("unadmitted", int(route.unadmitted)),
                    ("abstained", Json::Obj(abstained)),
                ]),
            ),
            (
                "shadow",
                Json::obj([
                    ("decisions", int(shadow.decisions)),
                    ("sampled", int(shadow.sampled)),
                    ("equal", int(shadow.equal)),
                    ("reference_errors", int(shadow.reference_errors)),
                    ("differences", int(shadow.differences.len() as u64)),
                ]),
            ),
        ])
    }
}

/// One game's seat, answering requests of its own channel.
pub trait GameSeat: Send {
    /// Answer the request the seat's own channel `lines` end in. `choices` are the legal set's non-pending candidates in canonical
    /// order and `pending` its pending ones; the answer is one of them.
    ///
    /// # Errors
    /// A line the seat's channel refuses, or a defect of the run.
    fn decide(
        &mut self,
        request_seq: u32,
        lines: &[String],
        choices: &[String],
        pending: &[String],
    ) -> Result<String, DamageAwareError>;

    /// What the seat counted so far.
    fn report(&self) -> SeatReport;
}

/// Opens the damage-aware seat of a game.
pub trait SeatMaker: Send + Sync {
    /// # Errors
    /// The seat cannot be built for this game.
    fn open(&self, at: &SeatOpen) -> Result<Box<dyn GameSeat>, DamageAwareError>;
}

/// A plan that seats `damage-aware@v3` needs a maker: fail closed at the start, before any game.
///
/// # Errors
/// [`DamageAwareError::NotConfigured`] when an entry seats it and the run has no maker.
pub fn check_plan(configured: bool, plan: &[Arc<PlanEntry>]) -> Result<(), DamageAwareError> {
    let seated = plan.iter().any(|entry| {
        entry
            .seats
            .iter()
            .any(|s| matches!(s, SeatKind::DamageAware))
    });
    if seated && !configured {
        return Err(DamageAwareError::NotConfigured);
    }
    Ok(())
}

/// An [`Observer`] with a damage-aware seat maker: everything else is the inner observer's.
pub struct Seated {
    inner: Arc<dyn Observer>,
    maker: Arc<dyn SeatMaker>,
}

impl Seated {
    #[must_use]
    pub fn new(inner: Arc<dyn Observer>, maker: Arc<dyn SeatMaker>) -> Self {
        Self { inner, maker }
    }
}

impl Observer for Seated {
    fn digest(&self, request: &Request, seat: Player) -> String {
        self.inner.digest(request, seat)
    }

    fn rows(&self) -> Option<&RowEncoder> {
        self.inner.rows()
    }

    fn damage_aware(&self) -> Option<&dyn SeatMaker> {
        Some(&*self.maker)
    }

    fn priors(&self) -> Option<&PriorsSink> {
        self.inner.priors()
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// The admission record
// ---------------------------------------------------------------------------------------------------------------------------

/// What the admission record is held to: the backend version it admits and the ledger and engine it was made under.
#[derive(Clone, Copy, Debug)]
pub struct AdmissionExpect<'a> {
    pub backend_commit: &'a str,
    pub probe_commit: &'a str,
    pub showdown_commit: &'a str,
    pub ledger_sha256: &'a str,
    /// SHA-256 of the engine's form table the record was made under; empty for a record made without one (no Mega Evolution named).
    pub forms_sha256: &'a str,
    /// The hash of the tables this seat reads (`observed::seat_tables_sha256`). A record that names its tables is held to it; one
    /// made before records named them is not.
    pub tables_sha256: &'a str,
}

/// A verified admission record of the native `damage-aware@v3` seat: the one line `{record, record_hash}` that
/// `examples/native_seat_admission.rs` writes, read back under the floors of `readSeatAdmission`
/// (`packages/team-dataset/src/differential-native-seat.ts`): its hash, its rule and backend, the ledger it was made under, the
/// pinned engine, zero differences of any kind, the decision floor and the evidence that the native probe took part. The fresh
/// corpus and the ledger's own evidence are checked by the TypeScript reader when the routing is flipped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeatAdmission {
    record_hash: String,
    decisions: u64,
}

fn refused(why: &str) -> DamageAwareError {
    DamageAwareError::AdmissionRefused(why.to_owned())
}

fn field<'v>(value: &'v Value, path: &[&str]) -> Result<&'v Value, DamageAwareError> {
    let mut here = value;
    for key in path {
        here = here
            .get(key)
            .ok_or_else(|| refused("a field of the record is missing"))?;
    }
    Ok(here)
}

fn number(value: &Value, path: &[&str]) -> Result<u64, DamageAwareError> {
    field(value, path)?
        .as_u64()
        .ok_or_else(|| refused("a count of the record is not a non-negative integer"))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

impl SeatAdmission {
    /// The record's hash.
    #[must_use]
    pub fn record_hash(&self) -> &str {
        &self.record_hash
    }

    /// The decisions the admission compared.
    #[must_use]
    pub const fn decisions(&self) -> u64 {
        self.decisions
    }

    /// Read the record at `path`.
    ///
    /// # Errors
    /// [`DamageAwareError::MissingAdmission`] when there is no such file; [`DamageAwareError::AdmissionRefused`] for a record that
    /// is unreadable or does not admit.
    pub fn read(path: &Path, expect: &AdmissionExpect<'_>) -> Result<Self, DamageAwareError> {
        match fs::read_to_string(path) {
            Ok(text) => Self::parse(&text, expect),
            Err(e) if e.kind() == ErrorKind::NotFound => Err(DamageAwareError::MissingAdmission),
            Err(_) => Err(refused("the record is unreadable")),
        }
    }

    /// Read the record from its text.
    ///
    /// # Errors
    /// [`DamageAwareError::AdmissionRefused`] for a record that is not one line `{record, record_hash}`, does not hash to its hash,
    /// is of another rule, backend version, ledger, engine or tables, or whose counts do not admit.
    pub fn parse(text: &str, expect: &AdmissionExpect<'_>) -> Result<Self, DamageAwareError> {
        let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
        let [line] = lines.as_slice() else {
            return Err(refused("an admission record is one line"));
        };
        let wrapped: Value =
            serde_json::from_str(line).map_err(|_| refused("the record is not JSON"))?;
        let record = field(&wrapped, &["record"])?;
        let canonical =
            canonicalize(record).map_err(|_| refused("the record cannot be canonicalised"))?;
        let hash = hex(&Sha256::digest(canonical.as_bytes()));
        if field(&wrapped, &["record_hash"])?.as_str() != Some(hash.as_str()) {
            return Err(refused("the record does not match its hash"));
        }
        let text_is = |path: &[&str], want: &str| -> Result<bool, DamageAwareError> {
            Ok(field(record, path)?.as_str() == Some(want))
        };
        if !text_is(&["rule"], SEAT_RULE)?
            || !text_is(&["policy_id"], "damage-aware@v3")?
            || !text_is(&["backend", "kind"], "native-damage-aware")?
        {
            return Err(refused("the record is of another backend or rule"));
        }
        if !text_is(&["backend", "backend_commit"], expect.backend_commit)?
            || !text_is(&["backend", "probe_commit"], expect.probe_commit)?
            || !text_is(&["showdown_commit"], expect.showdown_commit)?
        {
            return Err(refused("the record is of another backend version"));
        }
        if !text_is(&["ledger_sha256"], expect.ledger_sha256)? {
            return Err(refused("the record was made under another ledger"));
        }
        let forms = record
            .get("form_table_sha256")
            .and_then(Value::as_str)
            .unwrap_or("");
        if forms != expect.forms_sha256 {
            return Err(refused("the record was made under another form table"));
        }
        if record
            .get("seat_tables_sha256")
            .is_some_and(|tables| tables.as_str() != Some(expect.tables_sha256))
        {
            return Err(refused("the record was made with other seat tables"));
        }
        let mut differences: u64 = 0;
        for path in [
            &["choice_differences"][..],
            &["count_differences"],
            &["query_sequence_differences"],
            &["structure_differences"],
            &["queries", "differing"],
            &["shadow", "differences"],
        ] {
            differences = differences.saturating_add(number(record, path)?);
        }
        let decisions = number(record, &["decisions"])?;
        let native = number(record, &["routing", "native"])?;
        let mut abstained: u64 = 0;
        for count in field(record, &["routing", "abstained"])?
            .as_object()
            .ok_or_else(|| refused("routing.abstained is not an object"))?
            .values()
        {
            let count = count
                .as_u64()
                .ok_or_else(|| refused("routing.abstained holds a count that is not a number"))?;
            abstained = abstained.saturating_add(count);
        }
        let process = field(record, &["routing", "abstained"])?
            .get("native:process")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let attempted = u128::from(native) + u128::from(abstained);
        let participated = number(record, &["queries", "compared"])? > 0
            && native > 0
            && number(record, &["shadow", "sampled"])? > 0
            && u128::from(native) * 1_000_000 >= attempted * u128::from(MIN_NATIVE_SHARE_PPM)
            && u128::from(process) * 1_000_000 <= attempted * u128::from(MAX_PROCESS_FAILURE_PPM);
        let admitted = differences == 0
            && decisions >= ADMISSION_FLOOR
            && number(record, &["min_decisions"])? >= ADMISSION_FLOOR
            && participated;
        if field(record, &["admitted"])?.as_bool() != Some(admitted) {
            return Err(refused("the record's verdict is not what its counts say"));
        }
        if !admitted {
            return Err(refused("the record does not admit the seat"));
        }
        Ok(Self {
            record_hash: hash,
            decisions,
        })
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// The services the seats share
// ---------------------------------------------------------------------------------------------------------------------------

/// A [`Transport`] that starts its line service on the first call, and a new one on the first call after a failure: a process that
/// hung, ended or answered nonsense is killed and its pipe is never read again. The call that failed stays failed.
pub struct LazyLine {
    program: String,
    args: Vec<String>,
    timeout: Duration,
    live: Option<LineTransport>,
}

impl LazyLine {
    #[must_use]
    pub const fn new(program: String, args: Vec<String>, timeout: Duration) -> Self {
        Self {
            program,
            args,
            timeout,
            live: None,
        }
    }
}

impl Transport for LazyLine {
    fn call(&mut self, query: &Value) -> Result<Value, TransportError> {
        if self.live.is_none() {
            self.live = Some(LineTransport::spawn(
                &self.program,
                &self.args,
                self.timeout,
            )?);
        }
        let answer = match self.live.as_mut() {
            Some(live) => live.call(query),
            None => Err(TransportError("the service is not running".to_owned())),
        };
        if answer.is_err() {
            self.live = None;
        }
        answer
    }
}

/// The bytes the answers of a [`SharedTransport`] may be charged in all; past it nothing more is remembered, which changes no
/// answer, only whether one is asked again. The cap is approximate: an entry is charged [`MEMO_OVERHEAD`] times its key and its
/// serialised answer, an estimate of the map's and the value tree's own memory, not a measurement.
pub const SHARED_MEMO_BUDGET: usize = 256 << 20;

/// The factor on an entry's key and serialised answer that stands for the memory the map and the parsed answer take besides them.
const MEMO_OVERHEAD: usize = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoStats {
    pub hits: u64,
    pub misses: u64,
    pub entries: u64,
    pub bytes: u64,
}

#[derive(Default)]
struct SharedMemo {
    answers: RwLock<HashMap<String, Value>>,
    bytes: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
}

/// One transport behind a lock, shared by every seat of the run (the pinned probe is a function of its query alone), with an exact
/// memo in front of the lock: a query already answered, equal to the byte as the service is sent it, is answered from the memo
/// without the lock, the pipe or the service. The pinned probe has no state a query can reach, so the answer is the service's;
/// a failed call is never remembered, nothing is approximated, and the memo is charged at most [`SHARED_MEMO_BUDGET`] bytes. The key omits the format and the pin on purpose: a `SharedTransport` is bound to one pinned service for its whole life, so every key is a query of that service.
#[derive(Clone)]
pub struct SharedTransport {
    inner: Arc<[Mutex<Box<dyn Transport + Send>>]>,
    /// The transport a call waits for when all of them are busy, in turn.
    turn: Arc<AtomicUsize>,
    memo: Arc<SharedMemo>,
    budget: usize,
}

impl SharedTransport {
    #[must_use]
    pub fn new(transport: Box<dyn Transport + Send>) -> Self {
        Self::with_budget(transport, SHARED_MEMO_BUDGET)
    }

    /// A shared transport whose memo holds at most `budget` bytes.
    #[must_use]
    pub fn with_budget(transport: Box<dyn Transport + Send>, budget: usize) -> Self {
        Self::pool(vec![transport], budget)
    }

    /// One memo in front of several transports to equal services: a call takes a free one, so as many calls run at once. Which one
    /// answers changes nothing, as the answer is a function of the query. With none given, every call fails.
    #[must_use]
    pub fn over(transports: Vec<Box<dyn Transport + Send>>) -> Self {
        Self::pool(transports, SHARED_MEMO_BUDGET)
    }

    fn pool(transports: Vec<Box<dyn Transport + Send>>, budget: usize) -> Self {
        Self {
            inner: transports.into_iter().map(Mutex::new).collect(),
            turn: Arc::new(AtomicUsize::new(0)),
            memo: Arc::new(SharedMemo::default()),
            budget,
        }
    }

    /// The memo's counts so far (for the run's report; no record holds them).
    #[must_use]
    pub fn stats(&self) -> MemoStats {
        MemoStats {
            hits: self.memo.hits.load(Ordering::Relaxed),
            misses: self.memo.misses.load(Ordering::Relaxed),
            entries: self
                .memo
                .answers
                .read()
                .map_or(0, |a| u64::try_from(a.len()).unwrap_or(u64::MAX)),
            bytes: self.memo.bytes.load(Ordering::Relaxed),
        }
    }
}

impl Transport for SharedTransport {
    fn call(&mut self, query: &Value) -> Result<Value, TransportError> {
        let poisoned = || TransportError("the pinned probe service is poisoned".to_owned());
        let key = serde_json::to_string(query).map_err(|e| TransportError(e.to_string()))?;
        if let Some(answer) = self.memo.answers.read().map_err(|_| poisoned())?.get(&key) {
            self.memo.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(answer.clone());
        }
        self.memo.misses.fetch_add(1, Ordering::Relaxed);
        let answer = {
            let free = self.inner.iter().find_map(|one| one.try_lock().ok());
            let mut guard = match free {
                Some(guard) => guard,
                None => {
                    let turn = self.turn.fetch_add(1, Ordering::Relaxed);
                    let one = self
                        .inner
                        .get(turn % self.inner.len().max(1))
                        .ok_or_else(|| TransportError("no service is configured".to_owned()))?;
                    one.lock().map_err(|_| poisoned())?
                }
            };
            guard.call(query)?
        };
        // charge the entry before it is inserted, so concurrent inserts cannot overshoot the cap together; give the charge back when
        // it does not fit or the key is already there
        let size = u64::try_from(
            key.len()
                .saturating_add(answer.to_string().len())
                .saturating_mul(MEMO_OVERHEAD),
        )
        .unwrap_or(u64::MAX);
        let before = self.memo.bytes.fetch_add(size, Ordering::Relaxed);
        if usize::try_from(before.saturating_add(size)).unwrap_or(usize::MAX) > self.budget {
            self.memo.bytes.fetch_sub(size, Ordering::Relaxed);
        } else {
            let mut answers = self.memo.answers.write().map_err(|_| poisoned())?;
            if answers.insert(key, answer.clone()).is_some() {
                self.memo.bytes.fetch_sub(size, Ordering::Relaxed);
            }
        }
        Ok(answer)
    }
}

/// The legality service as a [`Source`] that starts on the first batch.
pub struct LazyService {
    program: String,
    args: Vec<String>,
    cwd: PathBuf,
    timeout: Duration,
    live: Option<ProcessClient>,
}

impl LazyService {
    #[must_use]
    pub const fn new(program: String, args: Vec<String>, cwd: PathBuf, timeout: Duration) -> Self {
        Self {
            program,
            args,
            cwd,
            timeout,
            live: None,
        }
    }
}

impl Source for LazyService {
    fn resolve(
        &mut self,
        format_id: &str,
        commit: &str,
        sets: &[Value],
    ) -> Result<Vec<Outcome>, LegalityError> {
        if self.live.is_none() {
            self.live = Some(ProcessClient::spawn(
                &self.program,
                &self.args,
                &self.cwd,
                Limits::default(),
                self.timeout,
            )?);
        }
        match self.live.as_mut() {
            Some(live) => live.resolve(format_id, commit, sets),
            None => Err(LegalityError::Service(
                "the service is not running".to_owned(),
            )),
        }
    }
}

struct Memo {
    source: Box<dyn Source + Send>,
    known: HashMap<String, Outcome>,
}

/// One legality source behind a lock with a memo by set key, shared by every seat of the run: a set's verdict is a function of
/// the set alone, so a set the service has answered is not asked again by another game.
#[derive(Clone)]
pub struct SharedSource(Arc<Mutex<Memo>>);

impl SharedSource {
    #[must_use]
    pub fn new(source: Box<dyn Source + Send>) -> Self {
        Self(Arc::new(Mutex::new(Memo {
            source,
            known: HashMap::new(),
        })))
    }
}

impl Source for SharedSource {
    fn resolve(
        &mut self,
        format_id: &str,
        commit: &str,
        sets: &[Value],
    ) -> Result<Vec<Outcome>, LegalityError> {
        let mut memo = self
            .0
            .lock()
            .map_err(|_| LegalityError::Service("the legality service is poisoned".to_owned()))?;
        let keys = sets
            .iter()
            .map(|set| Key::of(format_id, commit, set).map(|key| key.hex()))
            .collect::<Result<Vec<String>, LegalityError>>()?;
        let mut asked = Vec::new();
        let mut asked_keys: Vec<&String> = Vec::new();
        for (key, set) in keys.iter().zip(sets) {
            if !memo.known.contains_key(key) && !asked_keys.contains(&key) {
                asked_keys.push(key);
                asked.push(set.clone());
            }
        }
        if !asked.is_empty() {
            let answers = memo.source.resolve(format_id, commit, &asked)?;
            if answers.len() != asked.len() {
                return Err(LegalityError::Service(
                    "the legality service answered another number of sets".to_owned(),
                ));
            }
            for (key, answer) in asked_keys.into_iter().zip(answers) {
                memo.known.insert(key.clone(), answer);
            }
        }
        keys.iter()
            .map(|key| {
                memo.known.get(key).cloned().ok_or_else(|| {
                    LegalityError::Service("the legality service left a set unanswered".to_owned())
                })
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// The maker
// ---------------------------------------------------------------------------------------------------------------------------

/// A boxed native probe.
pub struct BoxNative(pub Box<dyn NativeProbe + Send>);

impl NativeProbe for BoxNative {
    fn ask(&mut self, query: &ProbeQuery) -> Result<ProbeResult, NativeFailure> {
        self.0.ask(query)
    }
}

/// A boxed pinned probe.
pub struct BoxProbe(pub Box<dyn Probe + Send>);

impl Probe for BoxProbe {
    fn ask(&mut self, query: &ProbeQuery) -> Result<ProbeResult, ProbeFailure> {
        self.0.ask(query)
    }
}

/// The wire probe over a shared transport, boxed.
#[must_use]
pub fn pinned_probe(transport: SharedTransport) -> Box<dyn Probe + Send> {
    Box::new(WireProbe::new(transport))
}

/// A ledger (or any admission) shared by every seat of the run.
#[derive(Clone)]
pub struct SharedAdmission(pub Arc<dyn Admission + Send + Sync>);

impl Admission for SharedAdmission {
    fn admitted(&self, query: &ProbeQuery) -> bool {
        self.0.admitted(query)
    }

    fn refusal(&self, query: &ProbeQuery) -> String {
        self.0.refusal(query)
    }
}

/// The routed probe of a seat.
pub type SeatProbe = Routed<BoxNative, BoxProbe, SharedAdmission>;

/// A factory the host gives: called once per seat (or per probe) of a game.
pub type Factory<T> = Box<dyn Fn() -> T + Send + Sync>;

/// What a [`NativeSeatMaker`] is built from.
pub struct SeatParts {
    /// The run's tables (`SeatTables::shared`): the reader's data, the assumed-set tables, the baseline's weights.
    pub tables: &'static SeatTables,
    /// The pool's teams as Showdown set JSON, by the plan's team index.
    pub teams: Vec<Vec<Value>>,
    /// The regime the seat's channel is validated under (`team_sheets` of the rules snapshot).
    pub regime: Regime,
    /// The differential ledger in force.
    pub admission: Arc<dyn Admission + Send + Sync>,
    /// A native probe for one game (a process each).
    pub native: Factory<Box<dyn NativeProbe + Send>>,
    /// A pinned probe for one seat (a handle on the run's service).
    pub pinned: Factory<Box<dyn Probe + Send>>,
    /// A legality source for one seat (a handle on the run's service).
    pub source: Factory<Box<dyn Source + Send>>,
    pub shadow: ShadowPolicy,
}

/// The seat maker of the loop: one [`ShadowedSeat`] over a [`SeatProbe`] per game and seat.
pub struct NativeSeatMaker {
    parts: SeatParts,
    admission: SeatAdmission,
}

impl NativeSeatMaker {
    /// A maker for an admitted seat.
    ///
    /// # Errors
    /// [`DamageAwareError::MissingAdmission`] without an admission record: the seat is never played unadmitted.
    pub fn new(
        parts: SeatParts,
        admission: Option<&SeatAdmission>,
    ) -> Result<Self, DamageAwareError> {
        let admission = admission.ok_or(DamageAwareError::MissingAdmission)?.clone();
        Ok(Self { parts, admission })
    }

    /// The admission the maker plays under.
    #[must_use]
    pub const fn admission(&self) -> &SeatAdmission {
        &self.admission
    }

    fn cache(&self) -> Result<LegalityCache, DamageAwareError> {
        let tables = self.parts.tables.assumed();
        LegalityCache::in_memory(&tables.format_id, &tables.commit, Limits::default())
            .map_err(|e| DamageAwareError::Setup(e.to_string()))
    }
}

struct NativeGame {
    seat: ShadowedSeat<'static, 'static, SeatProbe, BoxProbe>,
    channel: Box<SeatChannel>,
    pushed: usize,
    cache: LegalityCache,
    source: Box<dyn Source + Send>,
}

impl GameSeat for NativeGame {
    fn decide(
        &mut self,
        request_seq: u32,
        lines: &[String],
        choices: &[String],
        pending: &[String],
    ) -> Result<String, DamageAwareError> {
        if lines.len() < self.pushed {
            return Err(DamageAwareError::Channel(
                "a seat's channel only grows".to_owned(),
            ));
        }
        for line in &lines[self.pushed..] {
            self.channel
                .push(line)
                .map_err(|e| DamageAwareError::Channel(e.to_string()))?;
        }
        self.pushed = lines.len();
        let upto = self.channel.lines().len();
        self.seat
            .decide(
                u64::from(request_seq),
                &self.channel,
                upto,
                choices,
                pending,
                &mut self.cache,
                &mut *self.source,
            )
            .map_err(|e| DamageAwareError::Seat(e.to_string()))
    }

    fn report(&self) -> SeatReport {
        SeatReport {
            counts: *self.seat.primary().counts(),
            routing: self.seat.primary().session().probe().counts().clone(),
            shadow: self.seat.report().clone(),
        }
    }
}

impl SeatMaker for NativeSeatMaker {
    fn open(&self, at: &SeatOpen) -> Result<Box<dyn GameSeat>, DamageAwareError> {
        let parts = &self.parts;
        let team = parts
            .teams
            .get(at.team)
            .ok_or(DamageAwareError::Team {
                plan_index: at.game,
            })?
            .clone();
        let seat = seat_of(at.player);
        let setup = |e: &dyn fmt::Display| DamageAwareError::Setup(e.to_string());
        let probe = Routed::new(
            BoxNative((parts.native)()),
            BoxProbe((parts.pinned)()),
            SharedAdmission(parts.admission.clone()),
        );
        let primary =
            DamageAwareSeat::new(parts.tables, seat, team.clone(), probe).map_err(|e| setup(&e))?;
        let reference = DamageAwareSeat::new(parts.tables, seat, team, BoxProbe((parts.pinned)()))
            .map_err(|e| setup(&e))?;
        let backing = (self.cache()?, (parts.source)());
        let shadowed = ShadowedSeat::new(
            primary,
            reference,
            backing,
            parts.shadow.clone(),
            u64::from(at.game),
        );
        Ok(Box::new(NativeGame {
            seat: shadowed,
            channel: Box::new(SeatChannel::open(seat, parts.regime)),
            pushed: 0,
            cache: self.cache()?,
            source: (parts.source)(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    fn expect() -> AdmissionExpect<'static> {
        AdmissionExpect {
            backend_commit: COMMIT,
            probe_commit: COMMIT,
            showdown_commit: COMMIT,
            ledger_sha256: "ledger",
            forms_sha256: "",
            tables_sha256: "tables",
        }
    }

    /// A self-consistent record, `mend` applied to it before it is hashed.
    fn record_line(mend: impl FnOnce(&mut Value)) -> String {
        let mut record = serde_json::json!({
            "rule": SEAT_RULE,
            "policy_id": "damage-aware@v3",
            "backend": {"kind": "native-damage-aware", "backend_commit": COMMIT, "probe_commit": COMMIT},
            "ledger_sha256": "ledger",
            "showdown_commit": COMMIT,
            "decisions": 200_000,
            "choice_differences": 0,
            "count_differences": 0,
            "query_sequence_differences": 0,
            "structure_differences": 0,
            "queries": {"compared": 10, "abstained": 1, "differing": 0},
            "routing": {"native": 90, "unadmitted": 5, "abstained": {"move:counter": 10}},
            "shadow": {"sampled": 100, "equal": 100, "differences": 0, "reference_errors": 0},
            "min_decisions": 200_000,
            "admitted": true,
        });
        mend(&mut record);
        let hash = hex(&Sha256::digest(canonicalize(&record).unwrap().as_bytes()));
        serde_json::json!({"record": record, "record_hash": hash}).to_string()
    }

    fn why(result: Result<SeatAdmission, DamageAwareError>) -> String {
        match result {
            Err(DamageAwareError::AdmissionRefused(why)) => why,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_consistent_record_that_admits_is_read() {
        let line = record_line(|_| {});
        let read = SeatAdmission::parse(&format!("{line}\n"), &expect()).unwrap();
        assert_eq!(read.decisions(), 200_000);
        assert_eq!(read.record_hash().len(), 64);
    }

    #[test]
    fn a_missing_file_is_a_missing_admission() {
        let path = std::env::temp_dir().join("areneon-no-such-admission-record.json");
        assert_eq!(
            SeatAdmission::read(&path, &expect()),
            Err(DamageAwareError::MissingAdmission)
        );
    }

    #[test]
    fn a_record_is_read_from_its_file() {
        let dir =
            std::env::temp_dir().join(format!("areneon-seat-admission-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("record.json");
        fs::write(&path, record_line(|_| {})).unwrap();
        assert!(SeatAdmission::read(&path, &expect()).is_ok());
        // a directory is not a record: unreadable, not missing
        let unreadable = SeatAdmission::read(&dir, &expect());
        assert!(matches!(
            unreadable,
            Err(DamageAwareError::AdmissionRefused(_))
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_record_that_does_not_hold_is_refused_with_its_reason() {
        let check = |mend: fn(&mut Value), want: &str| {
            assert!(
                why(SeatAdmission::parse(&record_line(mend), &expect())).contains(want),
                "{want}"
            );
        };
        check(|r| r["decisions"] = 199_999.into(), "verdict");
        check(
            |r| {
                r["decisions"] = 199_999.into();
                r["admitted"] = false.into();
            },
            "does not admit",
        );
        check(
            |r| {
                r["choice_differences"] = 1.into();
                r["admitted"] = false.into();
            },
            "does not admit",
        );
        check(
            |r| {
                r["routing"]["native"] = 1.into();
                r["admitted"] = false.into();
            },
            "does not admit",
        );
        check(
            |r| {
                r["routing"]["abstained"]["native:process"] = 50.into();
                r["admitted"] = false.into();
            },
            "does not admit",
        );
        check(
            |r| r["rule"] = "admission/2".into(),
            "another backend or rule",
        );
        check(
            |r| r["policy_id"] = "damage-aware@v2".into(),
            "another backend or rule",
        );
        check(
            |r| r["backend"]["backend_commit"] = "f".repeat(40).into(),
            "another backend version",
        );
        check(
            |r| r["showdown_commit"] = "e".repeat(40).into(),
            "another backend version",
        );
        check(|r| r["ledger_sha256"] = "other".into(), "another ledger");
        // a record made under an engine forme table is not one for a run without it (nor the other way round)
        check(
            |r| r["form_table_sha256"] = "table".into(),
            "another form table",
        );
        check(
            |r| r["queries"]["compared"] = (-1).into(),
            "not a non-negative integer",
        );
        check(|r| r["shadow"] = Value::Null, "missing");
        check(|r| r["routing"]["abstained"] = 3.into(), "not an object");
    }

    #[test]
    fn a_record_that_names_its_tables_is_held_to_them() {
        let named = |value: Value| {
            SeatAdmission::parse(&record_line(|r| r["seat_tables_sha256"] = value), &expect())
        };
        assert!(named("tables".into()).is_ok());
        assert!(why(named("others".into())).contains("other seat tables"));
        assert!(why(named(Value::Null)).contains("other seat tables"));
        // a record from before the field stays an admission
        assert!(SeatAdmission::parse(&record_line(|_| {}), &expect()).is_ok());
    }

    #[test]
    fn a_record_that_is_not_one_hashed_line_is_refused() {
        let line = record_line(|_| {});
        assert!(why(SeatAdmission::parse("", &expect())).contains("one line"));
        assert!(
            why(SeatAdmission::parse(&format!("{line}\n{line}"), &expect())).contains("one line")
        );
        assert!(why(SeatAdmission::parse("not json", &expect())).contains("not JSON"));
        assert!(why(SeatAdmission::parse("{}", &expect())).contains("missing"));
        let mut wrapped: Value = serde_json::from_str(&line).unwrap();
        wrapped["record"]["decisions"] = 300_000.into();
        assert!(why(SeatAdmission::parse(&wrapped.to_string(), &expect())).contains("hash"));
    }

    #[test]
    fn a_maker_needs_an_admission_record() {
        let parts = || SeatParts {
            tables: SeatTables::shared(
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../..")
                    .as_path(),
            )
            .unwrap(),
            teams: Vec::new(),
            regime: Regime::Closed,
            admission: Arc::new(crate::native_port::AllAdmitted),
            native: Box::new(|| -> Box<dyn NativeProbe + Send> { unreachable!() }),
            pinned: Box::new(|| -> Box<dyn Probe + Send> { unreachable!() }),
            source: Box::new(|| -> Box<dyn Source + Send> { unreachable!() }),
            shadow: ShadowPolicy::new("fedc210b07b5ce31", 0).unwrap(),
        };
        // the tables are large fixed-capacity values built on first use
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(move || {
                assert!(matches!(
                    NativeSeatMaker::new(parts(), None),
                    Err(DamageAwareError::MissingAdmission)
                ));
                let admission = SeatAdmission::parse(&record_line(|_| {}), &expect()).unwrap();
                let maker = NativeSeatMaker::new(parts(), Some(&admission)).unwrap();
                assert_eq!(maker.admission(), &admission);
                // no team of the pool: refused before any seat is built
                let open = SeatOpen {
                    game: 3,
                    player: Player::P1,
                    team: 0,
                };
                assert!(matches!(
                    maker.open(&open),
                    Err(DamageAwareError::Team { plan_index: 3 })
                ));
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn errors_state_a_rule_and_never_a_path() {
        for error in [
            DamageAwareError::MissingAdmission,
            DamageAwareError::AdmissionRefused("why".to_owned()),
            DamageAwareError::NotConfigured,
            DamageAwareError::Setup("why".to_owned()),
            DamageAwareError::Team { plan_index: 4 },
            DamageAwareError::Channel("why".to_owned()),
            DamageAwareError::Seat("why".to_owned()),
            DamageAwareError::NotACandidate,
        ] {
            let text = error.to_string();
            assert!(
                text.contains("damage-aware") || text.contains("plan entry"),
                "{text}"
            );
        }
        assert!(
            DamageAwareError::MissingAdmission
                .to_string()
                .contains("admission")
        );
        assert!(
            DamageAwareError::NotConfigured
                .to_string()
                .contains("admission")
        );
    }

    struct Counting(Arc<Mutex<Vec<usize>>>);

    impl Source for Counting {
        fn resolve(
            &mut self,
            _format_id: &str,
            _commit: &str,
            sets: &[Value],
        ) -> Result<Vec<Outcome>, LegalityError> {
            self.0.lock().unwrap().push(sets.len());
            Ok(sets
                .iter()
                .map(|set| Outcome {
                    verdict: areneon_observe::cache::Verdict::Refused,
                    problems: vec![set.to_string()],
                    paste: None,
                    round_trip_ok: false,
                })
                .collect())
        }
    }

    #[test]
    fn a_shared_source_asks_the_service_once_per_distinct_set() {
        let asked = Arc::new(Mutex::new(Vec::new()));
        let shared = SharedSource::new(Box::new(Counting(asked.clone())));
        let (mut one, mut two) = (shared.clone(), shared);
        let a = serde_json::json!({"species": "a"});
        let b = serde_json::json!({"species": "b"});
        let commit = "a".repeat(40);
        // a duplicate inside a batch is asked once, and answered in position
        let first = one
            .resolve("gen9", &commit, &[a.clone(), b.clone(), a.clone()])
            .unwrap();
        assert_eq!(first.len(), 3);
        assert_eq!(first[0], first[2]);
        assert_ne!(first[0], first[1]);
        // another seat finds both in the memo; only the new set goes to the service
        let c = serde_json::json!({"species": "c"});
        let second = two.resolve("gen9", &commit, &[b.clone(), c]).unwrap();
        assert_eq!(second[0], first[1]);
        assert_eq!(*asked.lock().unwrap(), vec![2, 1]);
        assert_eq!(two.resolve("gen9", &commit, &[]).unwrap(), vec![]);
        assert_eq!(asked.lock().unwrap().len(), 2);
    }

    struct Short;

    impl Source for Short {
        fn resolve(
            &mut self,
            _format_id: &str,
            _commit: &str,
            _sets: &[Value],
        ) -> Result<Vec<Outcome>, LegalityError> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn a_service_that_answers_the_wrong_number_of_sets_is_refused() {
        let mut shared = SharedSource::new(Box::new(Short));
        let error = shared
            .resolve(
                "gen9",
                &"a".repeat(40),
                &[serde_json::json!({"species": "a"})],
            )
            .unwrap_err();
        assert!(error.to_string().contains("another number"));
    }

    #[test]
    fn a_lazy_line_starts_its_service_on_the_first_call_and_reports_one_that_cannot_start() {
        let mut lazy = LazyLine::new(
            "/nonexistent/areneon-probe-service".to_owned(),
            Vec::new(),
            WAIT,
        );
        let error = lazy.call(&serde_json::json!({})).unwrap_err();
        assert!(error.to_string().contains("could not start"), "{error}");
        let mut shared = SharedTransport::new(Box::new(lazy));
        assert!(shared.call(&serde_json::json!({})).is_err());
        // `cat` answers each line with itself
        let mut echo =
            SharedTransport::new(Box::new(LazyLine::new("cat".to_owned(), Vec::new(), WAIT)));
        let query = serde_json::json!({"kind": "stats"});
        assert_eq!(echo.call(&query).unwrap(), query);
    }

    /// Answers each query with itself and counts the calls that reach it; `fail` makes the call fail.
    struct CountingTransport {
        calls: Arc<AtomicU64>,
        fail: Arc<AtomicBool>,
    }

    impl Transport for CountingTransport {
        fn call(&mut self, query: &Value) -> Result<Value, TransportError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if self.fail.load(Ordering::Relaxed) {
                return Err(TransportError("down".to_owned()));
            }
            Ok(serde_json::json!({"echo": query}))
        }
    }

    fn counting(budget: usize) -> (SharedTransport, Arc<AtomicU64>, Arc<AtomicBool>) {
        let (calls, fail) = (
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        );
        let transport = CountingTransport {
            calls: calls.clone(),
            fail: fail.clone(),
        };
        (
            SharedTransport::with_budget(Box::new(transport), budget),
            calls,
            fail,
        )
    }

    #[test]
    fn the_shared_transport_answers_an_equal_query_from_its_memo_and_never_a_failure() {
        let (mut shared, calls, fail) = counting(SHARED_MEMO_BUDGET);
        let (a, b) = (
            serde_json::json!({"kind": "stats", "set": "a"}),
            serde_json::json!({"kind": "stats", "set": "b"}),
        );
        let first = shared.call(&a).unwrap();
        // a clone (another game's handle) shares the memo; the answer is the service's, byte for byte
        let mut other = shared.clone();
        assert_eq!(other.call(&a).unwrap(), first);
        assert_eq!(shared.call(&a).unwrap(), first);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_ne!(shared.call(&b).unwrap(), first);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        let stats = shared.stats();
        assert_eq!((stats.hits, stats.misses, stats.entries), (2, 2, 2));
        assert!(stats.bytes > 0);
        // a failed call is an error and is not remembered: the next call asks the service again
        let c = serde_json::json!({"kind": "stats", "set": "c"});
        fail.store(true, Ordering::Relaxed);
        assert!(shared.call(&c).is_err());
        fail.store(false, Ordering::Relaxed);
        assert!(shared.call(&c).is_ok());
        assert_eq!(calls.load(Ordering::Relaxed), 4);
        assert_eq!(shared.stats().entries, 3);
    }

    #[test]
    fn the_shared_transport_memo_stops_at_its_budget_and_still_answers() {
        let (mut shared, calls, _) = counting(0);
        let a = serde_json::json!({"kind": "stats", "set": "a"});
        let first = shared.call(&a).unwrap();
        assert_eq!(shared.call(&a).unwrap(), first);
        // nothing fits: every call reaches the service, none is remembered
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert_eq!(
            shared.stats(),
            MemoStats {
                hits: 0,
                misses: 2,
                entries: 0,
                bytes: 0
            }
        );
    }

    #[test]
    fn a_lazy_service_that_cannot_start_is_an_error_not_a_guess() {
        let mut lazy = LazyService::new(
            "/nonexistent/areneon-legality-service".to_owned(),
            Vec::new(),
            std::env::temp_dir(),
            Duration::from_secs(1),
        );
        assert!(
            lazy.resolve(
                "gen9",
                &"a".repeat(40),
                &[serde_json::json!({"species": "a"})]
            )
            .is_err()
        );
    }

    #[test]
    fn a_record_cannot_hide_differences_by_overflow_or_a_malformed_count() {
        let wrap = record_line(|r| {
            r["choice_differences"] = serde_json::json!(u64::MAX);
            r["count_differences"] = serde_json::json!(1);
        });
        assert!(why(SeatAdmission::parse(&wrap, &expect())).contains("verdict"));
        let bad = record_line(|r| r["routing"]["abstained"]["move:counter"] = "ten".into());
        assert!(why(SeatAdmission::parse(&bad, &expect())).contains("not a number"));
    }

    #[test]
    fn a_game_report_is_integers_and_words_in_canonical_form() {
        let mut report = SeatReport::default();
        report.counts.decisions = 3;
        report.counts.probe_runs = 5;
        report.routing.native = 2;
        report.routing.unadmitted = 1;
        report
            .routing
            .abstained
            .insert("move:counter".to_owned(), 4);
        report.shadow.decisions = 3;
        report.shadow.sampled = 3;
        report.shadow.equal = 2;
        report.shadow.differences.push(crate::shadow::Difference {
            game: 7,
            request_seq: 1,
            played: "a".to_owned(),
            reference: "b".to_owned(),
        });
        let game = GameReport {
            plan_index: 7,
            seat: Player::P2,
            report,
        };
        assert_eq!(
            game.to_json().jcs(),
            concat!(
                r#"{"counts":{"assumed_set_fallbacks":0,"decisions":3,"epsilon_plays":0,"preview_decisions":0,"#,
                r#""probe_refusals":0,"probe_runs":5,"queries":0,"reader_fallbacks":0,"scored_decisions":0,"unsupported_queries":0},"#,
                r#""plan_index":7,"routing":{"abstained":{"move:counter":4},"native":2,"unadmitted":1},"seat":"p2","#,
                r#""shadow":{"decisions":3,"differences":1,"equal":2,"reference_errors":0,"sampled":3}}"#
            )
        );
    }

    #[test]
    fn a_plan_that_seats_the_damage_aware_needs_a_maker() {
        let entry = |seats| {
            Arc::new(PlanEntry {
                index: 0,
                seed: String::new(),
                attempt: 0,
                ledger_hash: String::new(),
                team_indices: [0, 0],
                team_hashes: [String::new(), String::new()],
                seats,
            })
        };
        let seated = [entry([SeatKind::Policy, SeatKind::DamageAware])];
        let plain = [entry([SeatKind::Policy, SeatKind::Policy])];
        assert_eq!(
            check_plan(false, &seated),
            Err(DamageAwareError::NotConfigured)
        );
        assert_eq!(check_plan(true, &seated), Ok(()));
        assert_eq!(check_plan(false, &plain), Ok(()));
        assert_eq!(check_plan(false, &[]), Ok(()));
    }

    const WAIT: Duration = Duration::from_mins(1);

    /// A service whose first process runs `first` (with its input and output) and every later one answers each line with itself.
    fn flawed(name: &str, first: &str, timeout: Duration) -> SharedTransport {
        let mark = std::env::temp_dir().join(format!("areneon-{name}-{}", std::process::id()));
        let _ = std::fs::remove_file(&mark);
        let script = format!(r#"if [ -e "$0" ]; then rm "$0"; exec cat; fi; : > "$0"; {first}"#);
        let args = vec!["-c".to_owned(), script, mark.to_string_lossy().into_owned()];
        SharedTransport::new(Box::new(LazyLine::new("sh".to_owned(), args, timeout)))
    }

    #[test]
    fn a_service_that_hangs_costs_the_query_that_waited_and_the_next_one_gets_a_new_process() {
        let shared = flawed("hangs", "exec sleep 600", Duration::from_millis(500));
        let started = std::time::Instant::now();
        // another seat waits for the same process: it is served by the new one
        let answers: Vec<_> = (0..2)
            .map(|n| {
                let mut mine = shared.clone();
                std::thread::spawn(move || (n, mine.call(&serde_json::json!(n))))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect();
        assert!(started.elapsed() < Duration::from_secs(60));
        let failed: Vec<_> = answers
            .iter()
            .filter_map(|(_, a)| a.as_ref().err())
            .collect();
        assert_eq!(failed.len(), 1);
        assert!(failed[0].0.contains("in time"), "{}", failed[0].0);
        for (n, answer) in &answers {
            assert!(answer.as_ref().map_or(true, |a| a == &serde_json::json!(n)));
        }
        // the failed query was not remembered
        for n in 0..2 {
            let mut mine = shared.clone();
            assert_eq!(
                mine.call(&serde_json::json!(n)).unwrap(),
                serde_json::json!(n)
            );
        }
    }

    #[test]
    fn an_answer_that_comes_late_is_never_another_querys() {
        let late = r#"read x; sleep 1; echo "$x"; exec cat"#;
        let mut shared = flawed("late", late, Duration::from_millis(300));
        assert!(shared.call(&serde_json::json!("first")).is_err());
        assert_eq!(shared.call(&serde_json::json!("second")).unwrap(), "second");
        std::thread::sleep(Duration::from_millis(1500));
        assert_eq!(shared.call(&serde_json::json!("third")).unwrap(), "third");
        assert_eq!(shared.call(&serde_json::json!("first")).unwrap(), "first");
    }

    /// A service that answers once another call is being answered too.
    struct Together(Arc<std::sync::Barrier>);

    impl Transport for Together {
        fn call(&mut self, query: &Value) -> Result<Value, TransportError> {
            self.0.wait();
            Ok(query.clone())
        }
    }

    #[test]
    fn several_services_behind_one_memo_answer_at_once_and_none_is_an_error() {
        let both = Arc::new(std::sync::Barrier::new(2));
        let shared = SharedTransport::over(
            (0..2)
                .map(|_| Box::new(Together(Arc::clone(&both))) as Box<dyn Transport + Send>)
                .collect(),
        );
        // four different queries from two threads: with one service the first call would wait for ever
        let threads: Vec<_> = (0..2)
            .map(|n| {
                let mut mine = shared.clone();
                std::thread::spawn(move || {
                    [n, n + 2].map(|q| mine.call(&serde_json::json!(q)).unwrap())
                })
            })
            .collect();
        for (n, thread) in threads.into_iter().enumerate() {
            assert_eq!(
                thread.join().unwrap(),
                [n, n + 2].map(|q| serde_json::json!(q))
            );
        }
        assert_eq!(shared.stats().misses, 4);
        // the memo is one for all of them
        assert!(shared.clone().call(&serde_json::json!(3)).is_ok());
        assert_eq!(shared.stats().hits, 1);
        let mut none = SharedTransport::over(Vec::new());
        assert_eq!(
            none.call(&serde_json::json!(1)).unwrap_err().0,
            "no service is configured"
        );
    }
}
