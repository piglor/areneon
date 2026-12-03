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
//! **Pinned answer buffers.** Each half-wave has one answer buffer, allocated once at its largest possible size
//! and never reallocated, so its address is stable and the Python side can register it with the CUDA driver once
//! (`cudaHostRegister`, ADR-032 section 3, gate G-0). The policy writes the row probabilities into it in place
//! ([`Host::answers`]); [`Host::apply`] reads them from there. The registration itself, and the observation
//! rows that fill the policy's input buffers, are the Python side's (the encoder crate is a later step).

use std::fmt;
use std::sync::Arc;

use crate::engine::{Engine, Role, Slot};
use crate::plan::PlanEntry;
use crate::policy::Policy;
use crate::record::NativeGameRecord;
use crate::sampler::Player;
use crate::wave::{AttemptError, Config, Half, Handle, Stats, infer_half};

/// The methods the extension may export, in the order of the host's loop. A source scan of this file requires
/// the public methods of [`Host`] to be exactly these.
pub const EXPORTS: [&str; 9] = [
    "new",
    "advance",
    "wait",
    "rows",
    "answers",
    "buffer",
    "apply",
    "take_records",
    "stats",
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
}

impl fmt::Display for HostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Attempt(e) => e.fmt(f),
            Self::State { half, call, state } => {
                write!(f, "half {half}: {call} while {state}")
            }
            Self::NoHalf(half) => write!(f, "no half-wave {half}"),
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
    buffers: [Vec<f32>; 2],
    records: Vec<NativeGameRecord>,
    stats: Stats,
}

impl<E: Engine> Host<E> {
    /// A host for `plan` with `slots` games in flight at most (`G`), split into two half-waves; `make_engine(n)`
    /// builds an engine of `n` slots, once per half. Nothing runs until `advance`.
    #[must_use]
    pub fn new(
        pool: Arc<rayon::ThreadPool>,
        cfg: &Arc<Config>,
        plan: Vec<Arc<PlanEntry>>,
        slots: usize,
        make_engine: impl Fn(usize) -> E,
    ) -> Self {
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
        Self {
            pool,
            plan,
            cursor: 0,
            halves: [phase(sizes[0]), phase(sizes[1])],
            buffers: [
                vec![0.0; sizes[0] * 2 * widest],
                vec![0.0; sizes[1] * 2 * widest],
            ],
            records: Vec::new(),
            stats: Stats::default(),
        }
    }

    fn check(&self, half: usize) -> Result<(), HostError> {
        if half < 2 {
            Ok(())
        } else {
            Err(HostError::NoHalf(half))
        }
    }

    fn state(&self, half: usize, call: &'static str) -> HostError {
        HostError::State {
            half,
            call,
            state: self.halves[half].name(),
        }
    }

    /// Take the half-wave's phase, leaving `Failed` until the caller puts one back.
    fn take(&mut self, half: usize) -> Phase<E> {
        std::mem::replace(&mut self.halves[half], Phase::Failed)
    }

    /// Refill the half-wave's free slots from the plan, in plan order, and submit its step to the pool. Returns
    /// at once; `false` means there was nothing left to play and the half-wave is retired.
    ///
    /// # Errors
    /// The half-wave is not idle.
    pub fn advance(&mut self, half: usize) -> Result<bool, HostError> {
        self.check(half)?;
        let current = match self.take(half) {
            Phase::Idle(current) => current,
            other => {
                self.halves[half] = other;
                return Err(self.state(half, "advance"));
            }
        };
        let mut starts = Vec::new();
        for slot in current.free_slots() {
            let Some(entry) = self.plan.get(self.cursor) else {
                break;
            };
            self.cursor += 1;
            starts.push((slot, entry.clone()));
        }
        if current.live() == 0 && starts.is_empty() {
            self.stats.merge(current.stats());
            self.halves[half] = Phase::Retired;
            return Ok(false);
        }
        self.halves[half] = Phase::Advancing(current.advance(&self.pool, starts));
        Ok(true)
    }

    /// Block the calling thread (the extension releases the GIL around this) until the half-wave's submitted
    /// job is done. The half-wave is then parked with rows to answer, or idle when none are waiting.
    ///
    /// # Errors
    /// Nothing was submitted, or the job failed: the attempt is over.
    pub fn wait(&mut self, half: usize) -> Result<Waited, HostError> {
        self.check(half)?;
        let handle = match self.take(half) {
            Phase::Advancing(handle) | Phase::Applying(handle) => handle,
            other => {
                self.halves[half] = other;
                return Err(self.state(half, "wait"));
            }
        };
        let mut done = handle.wait()?;
        self.records.extend(done.take_finished());
        let waited = Waited {
            rows: done.row_count(),
            answer_len: done.answer_len(),
            live: done.live(),
        };
        self.halves[half] = if waited.rows == 0 {
            Phase::Idle(done)
        } else {
            Phase::Parked(done)
        };
        Ok(waited)
    }

    /// The parked rows, by role, bucket and counts; none carries candidate text.
    ///
    /// # Errors
    /// The half-wave has no parked rows.
    pub fn rows(&self, half: usize) -> Result<Vec<RowInfo>, HostError> {
        self.check(half)?;
        let Phase::Parked(parked) = &self.halves[half] else {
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
                })
            })
            .collect();
        rows.sort_by_key(|r| r.offset);
        Ok(rows)
    }

    /// The first `answer_len` values of the half-wave's pinned buffer, to be filled with the rows'
    /// probabilities in place.
    ///
    /// # Errors
    /// The half-wave has no parked rows.
    pub fn answers(&mut self, half: usize) -> Result<&mut [f32], HostError> {
        self.check(half)?;
        let len = match &self.halves[half] {
            Phase::Parked(parked) => parked.answer_len(),
            _ => return Err(self.state(half, "answers")),
        };
        self.buffers[half]
            .get_mut(..len)
            .ok_or(HostError::Attempt(AttemptError::BadAnswer {
                want: len,
                got: 0,
            }))
    }

    /// The address and capacity of the half-wave's buffer. The buffer is never reallocated.
    ///
    /// # Errors
    /// There is no such half-wave.
    pub fn buffer(&self, half: usize) -> Result<BufferHandle, HostError> {
        self.check(half)?;
        let buffer = &self.buffers[half];
        Ok(BufferHandle {
            address: buffer.as_ptr() as usize,
            capacity: buffer.len(),
        })
    }

    /// Draw and submit one choice per parked row from the buffer's probabilities, on the pool. Returns at
    /// once; the next call on the half-wave is `wait`.
    ///
    /// # Errors
    /// The half-wave has no parked rows.
    pub fn apply(&mut self, half: usize) -> Result<(), HostError> {
        self.check(half)?;
        let parked = match self.take(half) {
            Phase::Parked(parked) => parked,
            other => {
                self.halves[half] = other;
                return Err(self.state(half, "apply"));
            }
        };
        let len = parked.answer_len();
        let answers = self.buffers[half][..len].to_vec();
        self.halves[half] = Phase::Applying(parked.apply(&self.pool, answers));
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

    fn all_retired(&self) -> bool {
        self.halves.iter().all(|p| matches!(p, Phase::Retired))
    }

    fn parked_answers(
        &mut self,
        half: usize,
        policy: &mut dyn Policy,
    ) -> Result<Vec<f32>, HostError> {
        let Phase::Parked(parked) = &self.halves[half] else {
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
        if matches!(host.halves[half], Phase::Idle(_)) {
            host.advance(half)?;
        }
    }
    let mut turn = 0;
    let mut records = Vec::new();
    while !host.all_retired() {
        let half = turn % 2;
        turn += 1;
        if matches!(host.halves[half], Phase::Retired) {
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
