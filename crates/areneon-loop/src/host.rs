//! The play host (ADR-032 sections 3 and 5, step L3): what the Python extension exports, as plain Rust.
//!
//! The Python host drives two half-waves with one issuing thread: `advance(A)`, issue B's forward on the GPU
//! stream, `wait(B)`, `apply(B)`, `wait(A)`, swap. Every call here returns at once or blocks only the calling
//! thread. The extension is a thin binding of the methods of [`Host`] and nothing else: [`EXPORTS`] is its
//! allowlist, and `tests/surface.rs` scans this file to hold the public methods to it. No method returns
//! engine state, a channel, the opponent's team or a hidden verdict; the host hands out counts, row
//! descriptions without candidate text, one answer buffer per half-wave and finished [`NativeGameRecord`]s,
//! whose channels are the players' own (the engine's channels go through [`crate::seat_log`] when the
//! configuration says [`crate::wave::RecordMode::Branded`]).
//!
//! **Validated channels only.** [`Host::new`] refuses a configuration whose record mode is
//! [`crate::wave::RecordMode::Full`] (the engine's channels recorded as they come): a host records
//! [`crate::wave::RecordMode::Branded`] channels, which are validated when a game ends and fail the whole
//! attempt if any line is not a player's own, or [`crate::wave::RecordMode::Null`], which records none.
//!
//! **Pinned answer buffers.** Each half-wave has one answer buffer, allocated once at its largest possible size
//! and never reallocated, page-aligned and padded to whole pages (4096 bytes) so no two buffers share a page,
//! so its address is stable and the Python side can register it with the CUDA driver once
//! (`cudaHostRegister`, ADR-032 section 3, gate G-0). The policy writes the row probabilities into it in place
//! ([`Host::answers`]); [`Host::apply`] reads them from there. The registration itself, and the observation
//! rows that fill the policy's input buffers, are the Python side's.
//!
//! **Encoder rows (step L3c).** When the configuration's observer encodes rows ([`crate::encode::RowEncoder`]),
//! each policy seat's request is encoded where it is parked, from the seat's own validated channel and own team, into
//! the half-wave's [`crate::encode::RowArena`]: allocated once like the answer buffer, never reallocated, its buffers'
//! addresses given by [`Host::row_tensors`] and each parked row's place by [`RowInfo::row`]. The state tensors are
//! indexed by the row's ordinal, the candidate tensors by the row's answer offset, so the Python side pads them into
//! its bucket rows. The row's whole-query digest (ADR-033 section 5.4) is the decision's `tensor_sha256`.

use std::fmt;
use std::sync::Arc;

use crate::damage_seat::GameReport;
use crate::encode::{EncodeError, RowRef, RowTensor};
use crate::engine::{Engine, Role, Slot};
use crate::plan::{PlanEntry, SeatKind};
use crate::policy::{Observer, Policy};
use crate::record::{Forfeit, NativeGameRecord, RefusedGame};
use crate::sampler::Player;
use crate::wave::{AttemptError, Config, Half, Handle, RecordMode, Skip, Stats, infer_half};

/// The methods the extension may export, in the order of the host's loop. A source scan of this file requires
/// the public methods of [`Host`] to be exactly these.
pub const EXPORTS: [&str; 11] = [
    "new",
    "advance",
    "wait",
    "rows",
    "answers",
    "buffer",
    "row_tensors",
    "apply",
    "take_records",
    "stats",
    "seat_reports",
];

/// The methods of [`Host`] the Rust worker calls and the extension does not export: the opt-ins to skipping a game that
/// cannot be played on and to half-waves that go on by themselves, and the games skipped and forfeited. A source scan
/// holds the public methods to [`EXPORTS`] and these.
pub const WORKER_ONLY: [&str; 5] = [
    "skipping",
    "going_on",
    "skipped",
    "refused_games",
    "forfeits",
];

/// Why a call on the host failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostError {
    /// The attempt failed as a whole: nothing is committed.
    Attempt(AttemptError),
    /// The call does not fit the half-wave's state.
    State {
        half: usize,
        call: &'static str,
        state: &'static str,
    },
    /// There is no such half-wave (0 is A, 1 is B).
    NoHalf(usize),
    /// The configuration would record channels that did not go through the `PlayerView` validator.
    Unbranded,
    /// The answer buffer cannot hold the parked rows' probabilities.
    Buffer { want: usize, capacity: usize },
    /// The configuration encodes no rows, so there are no row buffers.
    NoRows,
}

impl fmt::Display for HostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Attempt(e) => e.fmt(f),
            Self::State { half, call, state } => {
                write!(f, "half {half}: {call} while {state}")
            }
            Self::NoHalf(half) => write!(f, "no half-wave {half}"),
            Self::Unbranded => f.write_str("the host records only validated channels"),
            Self::Buffer { want, capacity } => {
                write!(f, "answer buffer of {capacity} values, {want} wanted")
            }
            Self::NoRows => f.write_str("the configuration encodes no rows"),
        }
    }
}

impl std::error::Error for HostError {}

impl From<AttemptError> for HostError {
    fn from(e: AttemptError) -> Self {
        Self::Attempt(e)
    }
}

/// A policy row of a parked half-wave, by counts and ids only: the candidate text and the request stay in the
/// engine's process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowInfo {
    pub role: Role,
    /// The row's bucket, by `max_candidates`.
    pub bucket: u32,
    pub slot: Slot,
    pub seat: Player,
    pub request_seq: u32,
    pub candidates: usize,
    /// Where this row's probabilities start in the answer buffer.
    pub offset: usize,
    /// Where this row's tensors are in the row buffers, `None` when the configuration encodes no rows.
    pub row: Option<RowRef>,
}

/// What [`Host::wait`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Waited {
    /// Policy rows waiting for probabilities (0 after an `apply`, or when every game ended).
    pub rows: usize,
    /// The number of probabilities to write: the sum of the rows' candidate counts.
    pub answer_len: usize,
    /// Games in flight in the half-wave.
    pub live: usize,
}

/// The page size the answer buffers are aligned and padded to, in bytes. CUDA registers whole pages and refuses a
/// page registered twice, so each buffer starts on a page boundary and owns every page it touches. 4096 is the
/// page size of every platform the host runs on (x86-64 and aarch64 Linux with 4 KiB pages); it is a named
/// constant rather than a query because the crate takes no `unsafe` and no libc dependency.
const PAGE_BYTES: usize = 4096;

const PAGE_VALUES: usize = PAGE_BYTES / std::mem::size_of::<f32>();

/// A zeroed `f32` buffer whose usable slice starts on a page boundary and spans whole pages, in safe code: the
/// `Vec` is over-allocated by one page and the slice starts at the first aligned offset. The `Vec` is never
/// resized, so the address is fixed for the buffer's life.
struct PageBuffer {
    storage: Vec<f32>,
    start: usize,
    len: usize,
}

impl PageBuffer {
    /// At least one page, so even an empty half-wave has a page of its own to register.
    fn new(values: usize) -> Self {
        let len = values.div_ceil(PAGE_VALUES).max(1) * PAGE_VALUES;
        let storage = vec![0.0_f32; len + PAGE_VALUES];
        let start = (PAGE_BYTES - storage.as_ptr() as usize % PAGE_BYTES) % PAGE_BYTES
            / std::mem::size_of::<f32>();
        Self {
            storage,
            start,
            len,
        }
    }

    fn slice(&self) -> &[f32] {
        self.storage
            .get(self.start..self.start + self.len)
            .unwrap_or(&[])
    }

    fn slice_mut(&mut self) -> &mut [f32] {
        self.storage
            .get_mut(self.start..self.start + self.len)
            .unwrap_or_default()
    }
}

/// The address and capacity of a half-wave's answer buffer, for registering it once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferHandle {
    pub address: usize,
    /// Capacity in `f32` values; fixed for the life of the host.
    pub capacity: usize,
}

enum Phase<E: Engine> {
    /// No job running and no rows parked; the next call is `advance`.
    Idle(Half<E>),
    Advancing(Handle<Half<E>>),
    /// Rows are parked; the next calls are `rows`, `answers`, `apply`.
    Parked(Half<E>),
    Applying(Handle<Half<E>>),
    Retired,
    /// A job failed; the attempt is over.
    Failed,
}

impl<E: Engine> Phase<E> {
    const fn name(&self) -> &'static str {
        match self {
            Self::Idle(_) => "idle",
            Self::Advancing(_) => "advancing",
            Self::Parked(_) => "parked",
            Self::Applying(_) => "applying",
            Self::Retired => "retired",
            Self::Failed => "failed",
        }
    }
}

/// Two half-waves over one plan, on one rayon pool.
pub struct Host<E: Engine> {
    pool: Arc<rayon::ThreadPool>,
    plan: Vec<Arc<PlanEntry>>,
    cursor: usize,
    halves: [Phase<E>; 2],
    buffers: [PageBuffer; 2],
    records: Vec<NativeGameRecord>,
    /// The games skipped.
    skipped: Vec<Skip>,
    /// What is left of the games skipped for a refused choice.
    refused_games: Vec<RefusedGame>,
    /// The games a seat forfeited.
    forfeits: Vec<Forfeit>,
    observer: Arc<dyn Observer>,
    stats: Stats,
    /// Whether a half-wave goes on by itself after its choices (see [`Host::going_on`]).
    goes_on: bool,
}

impl<E: Engine> Host<E> {
    /// A host for `plan` with `slots` games in flight at most (`G`), split into two half-waves; `make_engine(n)`
    /// builds an engine of `n` slots, once per half. Nothing runs until `advance`.
    ///
    /// # Errors
    /// [`HostError::Unbranded`] when the configuration records the engine's channels without validating them.
    pub fn new(
        pool: Arc<rayon::ThreadPool>,
        cfg: &Arc<Config>,
        plan: Vec<Arc<PlanEntry>>,
        slots: usize,
        make_engine: impl Fn(usize) -> E,
    ) -> Result<Self, HostError> {
        if matches!(cfg.record, RecordMode::Full) {
            return Err(HostError::Unbranded);
        }
        crate::damage_seat::check_plan(cfg.observer.damage_aware().is_some(), &plan)
            .map_err(|e| HostError::Attempt(e.into()))?;
        let total = slots.min(plan.len());
        let sizes = [total.div_ceil(2), total / 2];
        let widest = cfg
            .buckets
            .iter()
            .map(|b| b.max_candidates as usize)
            .max()
            .unwrap_or(0);
        let phase = |size: usize| {
            if size == 0 {
                Phase::Retired
            } else {
                Phase::Idle(Half::new(make_engine(size), cfg.clone(), size))
            }
        };
        Ok(Self {
            pool,
            plan,
            cursor: 0,
            halves: [phase(sizes[0]), phase(sizes[1])],
            buffers: [
                PageBuffer::new(sizes[0] * 2 * widest),
                PageBuffer::new(sizes[1] * 2 * widest),
            ],
            records: Vec::new(),
            skipped: Vec::new(),
            refused_games: Vec::new(),
            forfeits: Vec::new(),
            observer: cfg.observer.clone(),
            stats: Stats::default(),
            goes_on: false,
        })
    }

    /// Let a half-wave go on to its next policy rows in the job that submits its choices, instead of when the caller next turns
    /// to it: the other half-wave can then be answered meanwhile. Only once every game of the plan has started, since
    /// a free slot takes the next game in plan order and the caller's turn decides which half-wave has that slot. The records
    /// are the same either way; the order in which [`Host::take_records`] hands them over may differ. Call it before the first `advance`.
    #[must_use]
    pub const fn going_on(mut self) -> Self {
        self.goes_on = true;
        self
    }

    /// Let the attempt skip a game whose reader refuses a line for capacity, whose engine refuses a candidate it listed as
    /// legal, or whose feature rows cannot be built: the game has no record and no rows, the next game of the plan takes its slot and
    /// [`Host::skipped`] names it. Any other reader refusal still fails the attempt. There is no limit here: a host may hold only a share of
    /// a generation, so the caller counts the games of all its hosts against the generation's cap. Call it before the first `advance`.
    #[must_use]
    pub fn skipping(mut self) -> Self {
        for phase in &mut self.halves {
            if let Phase::Idle(half) = phase {
                half.allow_skips();
            }
        }
        self
    }

    /// The games a seat forfeited so far, in plan order: each has no record, and the next game of the plan took its slot. Only an
    /// encoder with a feature set can have any, so a caller that seats one must read them.
    #[must_use]
    pub fn forfeits(&self) -> Vec<Forfeit> {
        let mut forfeits = self.forfeits.clone();
        forfeits.sort_by_key(|f| f.plan_index);
        forfeits
    }

    /// The games skipped so far, in plan order.
    #[must_use]
    pub fn skipped(&self) -> Vec<Skip> {
        let mut skipped = self.skipped.clone();
        skipped.sort_by_key(|s| s.plan_index);
        skipped
    }

    /// What is left of the games skipped so far for a refused choice, by plan index: one for each skip of that cause.
    #[must_use]
    pub fn refused_games(&self) -> Vec<RefusedGame> {
        let mut refused = self.refused_games.clone();
        refused.sort_by_key(|game| game.plan_index);
        refused
    }

    /// Whether the game of `entry` may start natively: the first engine entity the ledger does not admit, if the game's blocks
    /// need one. A game whose blocks cannot be guaranteed at all (a species the belief does not know) is unrouted as well.
    fn screen(&self, entry: &PlanEntry) -> Result<Option<String>, EncodeError> {
        let Some(rows) = self.observer.rows() else {
            return Ok(None);
        };
        if !rows.serves_sheets() {
            return Ok(None);
        }
        let [t1, t2] = entry.team_indices;
        for (seat, own, foe) in [(0, t1, t2), (1, t2, t1)] {
            if entry.seats[seat] != SeatKind::Policy {
                continue;
            }
            match rows.unadmitted(own, foe) {
                Ok(None) => {}
                Ok(Some(entity)) => return Ok(Some(entity)),
                Err(EncodeError::Unrouted(why)) => return Ok(Some(why)),
                Err(other) => return Err(other),
            }
        }
        Ok(None)
    }

    fn phase(&self, half: usize) -> Result<&Phase<E>, HostError> {
        self.halves.get(half).ok_or(HostError::NoHalf(half))
    }

    fn state(&self, half: usize, call: &'static str) -> HostError {
        HostError::State {
            half,
            call,
            state: self.halves.get(half).map_or("missing", Phase::name),
        }
    }

    /// Take the half-wave's phase, leaving `Failed` until the caller puts one back.
    fn take(&mut self, half: usize) -> Result<Phase<E>, HostError> {
        let slot = self.halves.get_mut(half).ok_or(HostError::NoHalf(half))?;
        Ok(std::mem::replace(slot, Phase::Failed))
    }

    fn put(&mut self, half: usize, phase: Phase<E>) {
        if let Some(slot) = self.halves.get_mut(half) {
            *slot = phase;
        }
    }

    /// Put a phase back after a call that did not fit it, and say so.
    fn refuse(&mut self, half: usize, phase: Phase<E>, call: &'static str) -> HostError {
        self.put(half, phase);
        self.state(half, call)
    }

    /// Refill the half-wave's free slots from the plan, in plan order, and submit its step to the pool. Returns
    /// at once; `false` means there was nothing left to play and the half-wave is retired.
    ///
    /// # Errors
    /// The half-wave is not idle.
    pub fn advance(&mut self, half: usize) -> Result<bool, HostError> {
        let current = match self.take(half)? {
            Phase::Idle(current) => current,
            other => return Err(self.refuse(half, other, "advance")),
        };
        let mut starts = Vec::new();
        for slot in current.free_slots() {
            let Some(entry) = self.plan.get(self.cursor).cloned() else {
                break;
            };
            self.cursor += 1;
            // A game the ledger does not guarantee is never started natively and never dropped: the attempt fails, and the
            // driver plays it again on Showdown (a plan routes such games beforehand with `RowEncoder::unadmitted`).
            if let Some(entity) = self.screen(&entry).map_err(AttemptError::Rows)? {
                return Err(AttemptError::Rows(EncodeError::Unrouted(entity)).into());
            }
            starts.push((slot, entry));
        }
        if current.live() == 0 && starts.is_empty() {
            self.stats.merge(current.stats());
            self.put(half, Phase::Retired);
            return Ok(false);
        }
        let handle = current.advance(&self.pool, starts);
        self.put(half, Phase::Advancing(handle));
        Ok(true)
    }

    /// Block the calling thread (the extension releases the GIL around this) until the half-wave's submitted
    /// job is done. The half-wave is then parked with rows to answer, or idle when none are waiting. Games that
    /// ended are validated and recorded here, so a channel that is not a player's own fails the attempt.
    ///
    /// # Errors
    /// Nothing was submitted, or the job failed: the attempt is over.
    pub fn wait(&mut self, half: usize) -> Result<Waited, HostError> {
        let handle = match self.take(half)? {
            Phase::Advancing(handle) | Phase::Applying(handle) => handle,
            other => return Err(self.refuse(half, other, "wait")),
        };
        let mut done = handle.wait()?;
        self.records.extend(done.take_finished());
        self.skipped.extend(done.take_skipped());
        self.refused_games.extend(done.take_refused_games());
        self.forfeits.extend(done.take_forfeits());
        let waited = Waited {
            rows: done.row_count(),
            answer_len: done.answer_len(),
            live: done.live(),
        };
        self.put(
            half,
            if waited.rows == 0 {
                Phase::Idle(done)
            } else {
                Phase::Parked(done)
            },
        );
        Ok(waited)
    }

    /// The parked rows, by role, bucket and counts; none carries candidate text.
    ///
    /// # Errors
    /// The half-wave has no parked rows.
    pub fn rows(&self, half: usize) -> Result<Vec<RowInfo>, HostError> {
        let Phase::Parked(parked) = self.phase(half)? else {
            return Err(self.state(half, "rows"));
        };
        let mut rows: Vec<RowInfo> = parked
            .replays()
            .iter()
            .flat_map(|replay| {
                replay.rows.iter().map(move |row| RowInfo {
                    role: replay.role,
                    bucket: replay.bucket.max_candidates,
                    slot: row.slot,
                    seat: row.seat,
                    request_seq: row.request_seq,
                    candidates: row.candidates.len(),
                    offset: row.offset,
                    row: parked.row_ref(row.slot, row.seat),
                })
            })
            .collect();
        rows.sort_by_key(|r| r.offset);
        Ok(rows)
    }

    /// The parked rows' answer length and the buffer's capacity, checked.
    fn answer_len(&self, half: usize, call: &'static str) -> Result<usize, HostError> {
        let Phase::Parked(parked) = self.phase(half)? else {
            return Err(self.state(half, call));
        };
        let want = parked.answer_len();
        let capacity = self.buffers.get(half).map_or(0, |b| b.len);
        if want > capacity {
            return Err(HostError::Buffer { want, capacity });
        }
        Ok(want)
    }

    /// The first `answer_len` values of the half-wave's pinned buffer, to be filled with the rows'
    /// probabilities in place.
    ///
    /// # Errors
    /// The half-wave has no parked rows.
    pub fn answers(&mut self, half: usize) -> Result<&mut [f32], HostError> {
        let want = self.answer_len(half, "answers")?;
        let capacity = self.buffers.get(half).map_or(0, |b| b.len);
        self.buffers
            .get_mut(half)
            .and_then(|b| b.slice_mut().get_mut(..want))
            .ok_or(HostError::Buffer { want, capacity })
    }

    /// The address and capacity of the half-wave's buffer. The buffer is never reallocated.
    ///
    /// # Errors
    /// There is no such half-wave.
    pub fn buffer(&self, half: usize) -> Result<BufferHandle, HostError> {
        let buffer = self.buffers.get(half).ok_or(HostError::NoHalf(half))?;
        Ok(BufferHandle {
            address: buffer.slice().as_ptr() as usize,
            capacity: buffer.len,
        })
    }

    /// The addresses, capacities and indexing of the half-wave's row buffers. The buffers are never reallocated.
    ///
    /// # Errors
    /// There is no such half-wave, it is running or retired, or the configuration encodes no rows.
    pub fn row_tensors(&self, half: usize) -> Result<Vec<RowTensor>, HostError> {
        let (Phase::Idle(found) | Phase::Parked(found)) = self.phase(half)? else {
            return Err(self.state(half, "row_tensors"));
        };
        found
            .arena()
            .map(crate::encode::RowArena::tensors)
            .ok_or(HostError::NoRows)
    }

    /// Draw and submit one choice per parked row from the buffer's probabilities, on the pool. Returns at
    /// once; the next call on the half-wave is `wait`, which finds the next rows already parked when the host
    /// lets its half-waves go on ([`Host::going_on`]).
    ///
    /// # Errors
    /// The half-wave has no parked rows.
    pub fn apply(&mut self, half: usize) -> Result<(), HostError> {
        let want = self.answer_len(half, "apply")?;
        let capacity = self.buffers.get(half).map_or(0, |b| b.len);
        let answers = self
            .buffers
            .get(half)
            .and_then(|b| b.slice().get(..want))
            .map(<[f32]>::to_vec)
            .ok_or(HostError::Buffer { want, capacity })?;
        let Phase::Parked(parked) = self.take(half)? else {
            return Err(self.state(half, "apply"));
        };
        let handle = if self.goes_on && self.cursor == self.plan.len() {
            parked.apply_and_advance(&self.pool, answers)
        } else {
            parked.apply(&self.pool, answers)
        };
        self.put(half, Phase::Applying(handle));
        Ok(())
    }

    /// The finished games' records so far, emptying the list.
    pub fn take_records(&mut self) -> Vec<NativeGameRecord> {
        std::mem::take(&mut self.records)
    }

    /// The counts of the half-waves that have retired.
    #[must_use]
    pub const fn stats(&self) -> &Stats {
        &self.stats
    }

    /// The damage-aware seats of the retired half-waves' finished games: their counts, probe routing and shadow check, by plan
    /// index and seat (ADR-032 L4b).
    #[must_use]
    pub fn seat_reports(&self) -> &[GameReport] {
        &self.stats.damage_aware
    }

    fn is_retired(&self, half: usize) -> bool {
        matches!(self.halves.get(half), Some(Phase::Retired))
    }

    fn is_idle(&self, half: usize) -> bool {
        matches!(self.halves.get(half), Some(Phase::Idle(_)))
    }

    fn parked_answers(
        &mut self,
        half: usize,
        policy: &mut dyn Policy,
    ) -> Result<Vec<f32>, HostError> {
        let Some(Phase::Parked(parked)) = self.halves.get(half) else {
            return Err(self.state(half, "answers"));
        };
        Ok(infer_half(parked, policy, &mut self.stats)?)
    }
}

/// Play the whole plan through a host with a Rust policy, in the order the Python loop uses: the records, the
/// plan's own order, are the same as [`crate::wave::run_split`]'s. A measurement and test driver, not an export.
///
/// # Errors
/// Any [`HostError`]: the attempt fails as a whole.
pub fn run_with_policy<E: Engine>(
    host: &mut Host<E>,
    policy: &mut dyn Policy,
) -> Result<Vec<NativeGameRecord>, HostError> {
    for half in 0..2 {
        if host.is_idle(half) {
            host.advance(half)?;
        }
    }
    let mut turn = 0;
    let mut records = Vec::new();
    while !(host.is_retired(0) && host.is_retired(1)) {
        let half = turn % 2;
        turn += 1;
        if host.is_retired(half) {
            continue;
        }
        let waited = host.wait(half)?;
        records.extend(host.take_records());
        if waited.rows == 0 {
            host.advance(half)?;
        } else {
            let answers = host.parked_answers(half, policy)?;
            host.answers(half)?.copy_from_slice(&answers);
            host.apply(half)?;
        }
    }
    records.extend(host.take_records());
    records.sort_by_key(|r| r.plan_index);
    Ok(records)
}
