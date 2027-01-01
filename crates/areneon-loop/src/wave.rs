//! The wave scheduler (ADR-032 sections 2 and 3).
//!
//! * **Slots** in flight are `min(G, plan entries)`, split into two half-waves, A and B. Each half owns
//!   its engine and its games.
//! * **Step of a half-wave**: [`Half::advance`] runs every game of the half until it ends or reaches a
//!   request that needs a policy answer; scripted seats are answered inline, a pending candidate the
//!   engine refuses brings a new request (`request_seq` + 1) and the game stays in its slot, and one
//!   policy row per waiting seat is parked. [`Half::apply`] takes the probabilities, draws each choice
//!   with the deterministic sampler and submits it.
//! * **Asynchronous**: both return a [`Handle`] at once and run on the rayon pool; [`Handle::wait`]
//!   blocks the calling thread only.
//! * **Refill**: a finished game's slot takes the next plan entry, in plan order, decided by the driver
//!   thread when it submits the half's next advance, so the order is a function of the plan alone.
//! * **Tail**: near the end few slots stay live; [`Stats`] counts it, it is not hidden.
//!
//! A game's record is a function of its plan entry alone (the engine and the policy being
//! deterministic and batch-invariant), so the sorted records are byte-identical for any slot count, half
//! split or thread count.

use std::collections::BTreeMap;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use areneon_observe::player_view::Regime;
use rayon::prelude::*;

use areneon_observe_core::encoder::Candidate as EncCandidate;

use crate::damage_seat::{self, DamageAwareError, GameReport, GameSeat, SeatOpen};
use crate::encode::{EncodeError, RowArena, RowEncoder, RowOut, RowRef, SeatRows};
use crate::engine::{Engine, EngineError, Picked, Request, Role, Slot, Start, Tail};
use crate::json::Json;
use crate::plan::{PlanEntry, SeatKind};
use crate::policy::{Observer, Policy, PolicyError, Replay, ReplayRow, bucket_for};
use crate::policy_id::Bucket;
use crate::priors::{PriorsError, rescore_key};
use crate::record::{
    ChoiceRecord, DecisionRecord, Forfeit, NativeGameRecord, OfferedList, Refusal, RefusedGame,
    StateRows,
};
use crate::sampler::{Player, SamplerError, Sampling, sample_u, select};
use crate::seat_log::{self, SeatLogError};

/// Argmax or a draw, as the policy id says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingMode {
    Argmax,
    Sample { truncation_min_ppm: Option<u32> },
}

/// Whether the record carries the seats' channels (the engine must keep them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordMode {
    Full,
    /// The channels the engine reports go through the `PlayerView` validator ([`seat_log`]) before they are
    /// recorded, and the record's request hashes are the validator's. A channel that carries a secret half, an
    /// opponent's exact hit points, the other seat's request or a line outside the player stream fails the
    /// attempt. The regime is the format's (`team_sheets` of the rules snapshot).
    Branded(Regime),
    /// Measurement only (gate G-a): no channels or request hashes, so the record cannot become an Episode.
    Null,
}

/// What a generation's native play is configured with. Operational values (slots, threads) are not here.
pub struct Config {
    /// The `policy:` identity of the frozen pair; part of every draw's label.
    pub policy_id: String,
    pub sampling: SamplingMode,
    pub buckets: Vec<Bucket>,
    pub record: RecordMode,
    pub observer: Arc<dyn Observer>,
}

/// Why a wave plays a game no further. The game has no record; every other game goes on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SkipCause {
    /// The reader refuses a line of the game for capacity ([`EncodeError::ReaderCapacity`]).
    ReaderCapacity,
    /// The engine refused a candidate its own list offered as legal ([`Picked::invalid`]).
    RefusedChoice,
    /// The feature rows of a request could not be built ([`EncodeError::FeatureRows`], which gives the rule): the game is the
    /// caller's to play on Showdown.
    FeatureRows(String),
}

impl SkipCause {
    /// The word the worker's lines name it by.
    #[must_use]
    pub const fn word(&self) -> &'static str {
        match self {
            Self::ReaderCapacity => "reader_capacity",
            Self::RefusedChoice => "refused_choice",
            Self::FeatureRows(_) => "feature_rows",
        }
    }

    /// The counter of the games skipped for it; none for a game that is played again elsewhere, which is not lost.
    #[must_use]
    pub const fn counter(&self) -> Option<&'static str> {
        match self {
            Self::ReaderCapacity => Some("reader_capacity_skips"),
            Self::RefusedChoice => Some("refused_choice_skips"),
            Self::FeatureRows(_) => None,
        }
    }
}

/// A game a wave skipped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Skip {
    pub plan_index: u32,
    pub cause: SkipCause,
}

/// An attempt fails as a whole: nothing is committed, the driver plays it again on the Showdown path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AttemptError {
    Engine(EngineError),
    Policy(PolicyError),
    Sampler(SamplerError),
    /// A request has more candidates than the largest bucket.
    NoBucket {
        candidates: usize,
    },
    /// A request has no candidate.
    NoCandidate,
    /// The answer buffer is not the sum of the rows' candidate counts.
    BadAnswer {
        want: usize,
        got: usize,
    },
    /// A game is live but no seat of it has anything to answer.
    Stalled,
    /// A job panicked or its handle was dropped.
    Panic,
    /// The engine answered fewer or more items than were asked.
    ShortReply {
        call: &'static str,
        want: usize,
        got: usize,
    },
    /// A seat's channel is not a player's own view.
    Channel {
        player: Player,
        error: SeatLogError,
    },
    /// A policy seat's request could not be encoded into a row (ADR-032 step L3c): fail closed.
    Rows(EncodeError),
    /// The native `damage-aware@v3` seat is not set up or met a defect (ADR-032 L4b): fail closed.
    DamageAware(DamageAwareError),
    /// A seat forfeits its game: the wave drops the game and reports the loss, so no caller of a wave meets this.
    Forfeited(Forfeit),
    /// The played-priors file could not be written: the re-score would find none (fail closed).
    Priors(PriorsError),
}

impl fmt::Display for AttemptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Engine(e) => e.fmt(f),
            Self::Policy(e) => e.fmt(f),
            Self::Sampler(e) => write!(f, "sampler: {e}"),
            Self::NoBucket { candidates } => write!(f, "no bucket holds {candidates} candidates"),
            Self::NoCandidate => f.write_str("a request has no candidate"),
            Self::BadAnswer { want, got } => write!(f, "{got} probabilities for {want} candidates"),
            Self::Stalled => f.write_str("a live game has no decision to answer"),
            Self::Panic => f.write_str("a loop job panicked"),
            Self::ShortReply { call, want, got } => {
                write!(f, "engine {call} answered {got} items for {want}")
            }
            Self::Channel { player, error } => write!(f, "{} channel: {error}", player.wire()),
            Self::Rows(e) => e.fmt(f),
            Self::DamageAware(e) => e.fmt(f),
            Self::Forfeited(lost) => {
                write!(f, "a seat forfeits: no candidate features: {}", lost.code)
            }
            Self::Priors(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for AttemptError {}

impl From<EngineError> for AttemptError {
    fn from(e: EngineError) -> Self {
        Self::Engine(e)
    }
}

impl From<DamageAwareError> for AttemptError {
    fn from(e: DamageAwareError) -> Self {
        Self::DamageAware(e)
    }
}

impl From<PriorsError> for AttemptError {
    fn from(e: PriorsError) -> Self {
        Self::Priors(e)
    }
}

impl From<EncodeError> for AttemptError {
    fn from(e: EncodeError) -> Self {
        Self::Rows(e)
    }
}

impl From<PolicyError> for AttemptError {
    fn from(e: PolicyError) -> Self {
        Self::Policy(e)
    }
}

impl From<SamplerError> for AttemptError {
    fn from(e: SamplerError) -> Self {
        Self::Sampler(e)
    }
}

fn short(call: &'static str, want: usize, got: usize) -> AttemptError {
    AttemptError::ShortReply { call, want, got }
}

/// Rows and padding of one (role, bucket).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplayStat {
    pub replays: u64,
    pub rows: u64,
    pub padding: u64,
}

/// Counts of a run: integers only, reported per generation. The `*_ns` timers are measurements, not
/// deterministic: never compare two `Stats` for equality across runs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub games_started: u64,
    pub games_finished: u64,
    pub policy_decisions: u64,
    pub scripted_decisions: u64,
    /// Pending candidates the engine refused (each brought a new request).
    pub refusals: u64,
    /// Per (role, bucket `max_candidates`).
    pub replays: BTreeMap<(Role, u32), ReplayStat>,
    /// Steps of a half-wave (`advance` calls).
    pub advances: u64,
    /// Sum over advances of the slots live after the step, and of the slots of the half.
    pub live_slots: u64,
    pub total_slots: u64,
    /// Advances that ended with fewer than a quarter of the half's slots live.
    pub advances_under_quarter: u64,
    /// Each finished game's damage-aware seat: its nine counts, probe routing and shadow check, by plan index and seat.
    pub damage_aware: Vec<GameReport>,
    /// Wall-clock nanoseconds summed over jobs and half-waves: the engine's start, pending, requests and
    /// choose, and the end-of-game outcome, channel validation and record (`finish_ended`). Timers never enter a record or any hashed output.
    pub engine_ns: u64,
    /// Nanoseconds in `build_rows` (reducer and encoder, including its `engine.channel` reads).
    pub reducer_encoder_ns: u64,
    /// Nanoseconds applying the policy's draw (the sampler).
    pub sampler_ns: u64,
    /// Nanoseconds spent on the opponent sheet blocks of the rows, summed over the threads that encode them (`reducer_encoder_ns` is
    /// the wall clock of the whole step, so this can be the larger one); 0 without the encoder option.
    pub sheet_build_ns: u64,
}

/// Nanoseconds since `start`, saturating.
fn elapsed_ns(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

impl Stats {
    /// Add another half's counts.
    pub fn merge(&mut self, other: &Self) {
        self.games_started += other.games_started;
        self.games_finished += other.games_finished;
        self.policy_decisions += other.policy_decisions;
        self.scripted_decisions += other.scripted_decisions;
        self.refusals += other.refusals;
        self.advances += other.advances;
        self.live_slots += other.live_slots;
        self.total_slots += other.total_slots;
        self.advances_under_quarter += other.advances_under_quarter;
        self.damage_aware.extend(other.damage_aware.iter().cloned());
        self.damage_aware
            .sort_by_key(|r| (r.plan_index, r.seat.index()));
        self.engine_ns = self.engine_ns.saturating_add(other.engine_ns);
        self.reducer_encoder_ns = self
            .reducer_encoder_ns
            .saturating_add(other.reducer_encoder_ns);
        self.sampler_ns = self.sampler_ns.saturating_add(other.sampler_ns);
        self.sheet_build_ns = self.sheet_build_ns.saturating_add(other.sheet_build_ns);
        for (key, stat) in &other.replays {
            let mine = self.replays.entry(*key).or_default();
            mine.replays += stat.replays;
            mine.rows += stat.rows;
            mine.padding += stat.padding;
        }
    }
}

/// The result of a pending job; [`Handle::wait`] blocks only the calling thread.
pub struct Handle<T>(mpsc::Receiver<Result<T, AttemptError>>);

impl<T> Handle<T> {
    /// Block until the job is done.
    ///
    /// # Errors
    /// The job's own error, or [`AttemptError::Panic`].
    pub fn wait(self) -> Result<T, AttemptError> {
        self.0.recv().unwrap_or(Err(AttemptError::Panic))
    }
}

fn spawn<T: Send + 'static>(
    pool: &rayon::ThreadPool,
    job: impl FnOnce() -> Result<T, AttemptError> + Send + 'static,
) -> Handle<T> {
    let (tx, rx) = mpsc::channel();
    pool.spawn(move || {
        let result = catch_unwind(AssertUnwindSafe(job)).unwrap_or(Err(AttemptError::Panic));
        let _ = tx.send(result);
    });
    Handle(rx)
}

struct Game {
    entry: Arc<PlanEntry>,
    /// A policy seat's request, parked until its probabilities arrive.
    parked: [Option<Request>; 2],
    choices: Vec<ChoiceRecord>,
    decisions: Vec<DecisionRecord>,
    /// The list of each forced switch so far.
    forced_lists: Vec<OfferedList>,
    /// Each policy seat's reader of its own channel, when the observer encodes rows (step L3c).
    seats: [Option<SeatRows>; 2],
    /// Each scripted seat's stream state (random-legal); a refused pick draws again from it.
    rng: [u32; 2],
    /// Each damage-aware seat's own reader and probe; locked only by the job that holds the half.
    damage: [Option<Mutex<Box<dyn GameSeat>>>; 2],
}

/// The damage-aware seat's pick for a request: the seat reads its own channel and the request's legal set, nothing else.
fn damage_choice<E: Engine>(
    engine: &mut E,
    slot: Slot,
    seat: Player,
    request: &Request,
    game: &mut Game,
) -> Result<(String, usize), AttemptError> {
    let channel = engine.channel(slot, seat)?;
    let split = |pending: bool| -> Vec<String> {
        request
            .candidates
            .iter()
            .filter(|c| c.pending == pending)
            .map(|c| c.choice.clone())
            .collect()
    };
    let chosen = game.damage[seat.index()]
        .as_mut()
        .ok_or(DamageAwareError::NotConfigured)?
        .get_mut()
        .map_err(|_| AttemptError::Panic)?
        .decide(
            request.request_seq,
            &channel.lines,
            &split(false),
            &split(true),
        )?;
    let index = request
        .candidates
        .iter()
        .position(|c| c.choice == chosen)
        .ok_or(DamageAwareError::NotACandidate)?;
    Ok((chosen, index))
}

/// Each seat's stream state at the start of a game: the scripted actor's, else unused zero.
fn scripted_streams(entry: &PlanEntry) -> [u32; 2] {
    Player::BOTH.map(|p| match entry.kind(p) {
        SeatKind::Scripted(actor) => actor.initial_state(),
        SeatKind::Policy | SeatKind::DamageAware => 0,
    })
}

/// One parked seat's row: everything its encoding reads or writes, so that a worker needs nothing of the half-wave.
struct SeatJob<'a> {
    seat: Player,
    request: &'a Request,
    /// `None` when the seat has no reader (and then no channel was asked for).
    reader: Option<&'a mut SeatRows>,
    channel: Option<Result<Tail, EngineError>>,
    out: RowOut<'a>,
    ordinal: usize,
    offset: usize,
}

/// The rows of one game, in seat order, and the decision records their digests go to.
struct GameJob<'a> {
    decisions: &'a mut Vec<DecisionRecord>,
    seats: Vec<SeatJob<'a>>,
}

/// One encoded row and the nanoseconds its opponent sheet block took.
type TimedRow = (RowRef, u64);

/// Encode the game's rows in seat order; the first error ends the game's rows.
fn encode_game(encoder: &RowEncoder, job: GameJob<'_>) -> Result<Vec<TimedRow>, AttemptError> {
    let GameJob { decisions, seats } = job;
    seats
        .into_iter()
        .map(|seat| encode_seat(encoder, seat, decisions))
        .collect()
}

/// One parked row: sync the seat's reader to its channel, check the request, encode into the row's slices and put the
/// digest in the decision record.
fn encode_seat(
    encoder: &RowEncoder,
    job: SeatJob<'_>,
    decisions: &mut [DecisionRecord],
) -> Result<TimedRow, AttemptError> {
    let SeatJob {
        seat,
        request,
        reader,
        channel,
        out,
        ordinal,
        offset,
    } = job;
    let (Some(reader), Some(channel)) = (reader, channel) else {
        return Err(EncodeError::Request("a policy seat has no rows to fill").into());
    };
    let channel = channel?;
    // Fail closed on a stream that shrank or a tail that is not the stream's end: the tail starts at the reader's cursor.
    if channel.total < reader.fed() || reader.fed() + channel.lines.len() != channel.total {
        return Err(EncodeError::Reader("the channel is shorter than it was".into()).into());
    }
    // The channel is the tail the reader has not taken (`build_rows` asked from `fed`): it ends in the seat's request, or
    // is empty and the reader's last line is that request.
    let ends_in_request = channel
        .lines
        .last()
        .map_or_else(|| reader.ends_in_request(), |l| l.starts_with("|request|"));
    if !ends_in_request {
        return Err(
            EncodeError::Reader("the channel does not end in the seat's request".into()).into(),
        );
    }
    reader.sync_tail(reader.fed(), &channel.lines)?;
    let kind = reader.kind()?;
    let want = match request.role {
        Role::Preview => "preview",
        Role::Battle => "battle",
    };
    if kind != want {
        return Err(EncodeError::Request(
            "the channel's request and the engine's request differ in kind",
        )
        .into());
    }
    let listed: Vec<EncCandidate<'_>> = request
        .candidates
        .iter()
        .map(|c| EncCandidate {
            choice: &c.choice,
            pending: c.pending,
        })
        .collect();
    let features = match reader.features(encoder, &listed) {
        // the game is the seat's loss, as in the reference; its place in the plan is known where the rows are gathered
        Err(EncodeError::FeatureRefused(code)) => {
            return Err(AttemptError::Forfeited(Forfeit {
                plan_index: 0,
                loser: seat,
                request_seq: request.request_seq,
                code,
                turns: reader.turn(),
                feature_state: None,
            }));
        }
        found => found?,
    };
    let done = reader.encode_with(
        encoder,
        kind,
        &listed,
        features.as_ref(),
        out,
        ordinal,
        offset,
    )?;
    let decision = decisions
        .iter_mut()
        .rev()
        .find(|d| d.player == seat && d.request_seq == request.request_seq)
        .ok_or(EncodeError::Request(
            "no decision record for the parked row",
        ))?;
    decision.tensor_sha256 = done.digest;
    decision.sheet_sha256 = done.sheet_sha256;
    decision.rows = features
        .as_ref()
        .map(|rows| {
            Json::from_value(rows).ok_or(EncodeError::FeatureRows(
                "the feature rows hold a number that is not whole".to_owned(),
            ))
        })
        .transpose()?;
    Ok((done.row, done.sheet_ns))
}

#[derive(Clone, Copy)]
struct RowMeta {
    slot: Slot,
    seat: Player,
    role: Role,
    bucket: usize,
    offset: usize,
    n: usize,
    /// Where the row's tensors are in the half-wave's arena, when the observer encodes rows.
    row: Option<RowRef>,
}

/// The state counts of the feature rows a game's policy seats were given; `None` without a feature set that counts them.
fn state_rows(cfg: &Config, game: &Game) -> Option<StateRows> {
    let encoder = cfg.observer.rows()?;
    let mut total = None;
    for seat in game.seats.iter().flatten() {
        seat.add_state_rows(encoder, &mut total);
    }
    total
}

/// A slot whose game stops, with the cause of the skip; without one when a seat forfeited it.
type Refused = (Slot, Option<SkipCause>);

/// A submitted choice with the request it answered and what the engine said to it.
type Answered = (Slot, Player, Request, String, Picked);

/// The turn a stream is in, by its last `|turn|` line; 0 before the first.
fn turn_of(lines: &[String]) -> u32 {
    let last = lines.iter().rev().find_map(|l| l.strip_prefix("|turn|"));
    last.and_then(|turn| turn.parse().ok()).unwrap_or(0)
}

/// One half-wave: its engine, its games and the policy rows waiting for answers.
pub struct Half<E: Engine> {
    engine: E,
    cfg: Arc<Config>,
    games: Vec<Option<Game>>,
    rows: Vec<RowMeta>,
    /// The pinned rows of the half-wave, allocated once (step L3c); `None` when the observer encodes none.
    arena: Option<RowArena>,
    finished: Vec<NativeGameRecord>,
    /// Whether a game that cannot go on is skipped (see [`Half::allow_skips`]).
    skips: bool,
    /// The games skipped, in the order they were.
    skipped: Vec<Skip>,
    /// What is left of the games skipped for a refused choice.
    refused_games: Vec<RefusedGame>,
    /// The games a seat forfeited to a refusal of the feature builder.
    forfeits: Vec<Forfeit>,
    stats: Stats,
}

impl<E: Engine> Half<E> {
    /// A half of `slots` empty slots on `engine`.
    #[must_use]
    pub fn new(engine: E, cfg: Arc<Config>, slots: usize) -> Self {
        let widest = cfg
            .buckets
            .iter()
            .map(|b| b.max_candidates as usize)
            .max()
            .unwrap_or(0);
        // Two policy seats per game at most, each with at most the widest bucket's candidates, within the budget.
        let arena = cfg.observer.rows().map(|encoder| {
            let candidates = encoder.candidate_budget().min(2 * slots * widest);
            RowArena::new(encoder, 2 * slots, candidates)
        });
        Self {
            engine,
            cfg,
            games: (0..slots).map(|_| None).collect(),
            rows: Vec::new(),
            arena,
            finished: Vec::new(),
            skips: false,
            skipped: Vec::new(),
            refused_games: Vec::new(),
            forfeits: Vec::new(),
            stats: Stats::default(),
        }
    }

    /// From now on a game that cannot go on for a [`SkipCause`] is
    /// dropped from its slot, with no record and no rows, and is kept as skipped ([`Half::take_skipped`]); the slot is free for
    /// the next game. Any other refusal still fails the attempt. Off by default, so a half fails closed on every refusal; the
    /// caller holds the number of skips to a cap.
    pub const fn allow_skips(&mut self) {
        self.skips = true;
    }

    /// The games skipped since the last call, emptying the list.
    pub fn take_skipped(&mut self) -> Vec<Skip> {
        std::mem::take(&mut self.skipped)
    }

    /// What is left of the games skipped for a refused choice since the last call, emptying the list.
    pub fn take_refused_games(&mut self) -> Vec<RefusedGame> {
        std::mem::take(&mut self.refused_games)
    }

    /// The games forfeited since the last call, emptying the list.
    pub fn take_forfeits(&mut self) -> Vec<Forfeit> {
        std::mem::take(&mut self.forfeits)
    }

    /// The empty slots, ascending.
    #[must_use]
    pub fn free_slots(&self) -> Vec<Slot> {
        (0..self.games.len())
            .filter(|s| self.games[*s].is_none())
            .collect()
    }

    /// Games in flight.
    #[must_use]
    pub fn live(&self) -> usize {
        self.games.iter().filter(|g| g.is_some()).count()
    }

    /// The policy rows waiting for answers.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.rows.len()
    }

    /// The pinned rows, when the observer encodes them.
    #[must_use]
    pub const fn arena(&self) -> Option<&RowArena> {
        self.arena.as_ref()
    }

    /// Where the parked row of `slot`'s `seat` is in the arena.
    #[must_use]
    pub fn row_ref(&self, slot: Slot, seat: Player) -> Option<RowRef> {
        self.rows
            .iter()
            .find(|r| r.slot == slot && r.seat == seat)
            .and_then(|r| r.row)
    }

    /// The total of the rows' candidate counts: the length of the answer buffer.
    #[must_use]
    pub fn answer_len(&self) -> usize {
        self.rows.iter().map(|r| r.n).sum()
    }

    /// The finished games' records, emptying the list.
    pub fn take_finished(&mut self) -> Vec<NativeGameRecord> {
        std::mem::take(&mut self.finished)
    }

    #[must_use]
    pub const fn stats(&self) -> &Stats {
        &self.stats
    }

    /// The waiting rows grouped into graph replays: by role, then bucket, in row order, at most
    /// `bucket.rows` rows each.
    #[must_use]
    pub fn replays(&self) -> Vec<Replay<'_>> {
        let mut groups: BTreeMap<(Role, usize), Vec<&RowMeta>> = BTreeMap::new();
        for row in &self.rows {
            groups.entry((row.role, row.bucket)).or_default().push(row);
        }
        let mut out = Vec::new();
        for ((role, bucket), rows) in groups {
            let bucket = self.cfg.buckets[bucket];
            for chunk in rows.chunks(bucket.rows as usize) {
                out.push(Replay {
                    role,
                    bucket,
                    rows: chunk.iter().map(|r| self.replay_row(r)).collect(),
                });
            }
        }
        out
    }

    fn replay_row(&self, row: &RowMeta) -> ReplayRow<'_> {
        let game = self.games[row.slot]
            .as_ref()
            .expect("a row belongs to a live game");
        let request = game.parked[row.seat.index()]
            .as_ref()
            .expect("a row is parked");
        ReplayRow {
            slot: row.slot,
            seat: row.seat,
            request_seq: request.request_seq,
            candidates: &request.candidates,
            offset: row.offset,
        }
    }

    /// Start the games in `starts`, then run every game to its next policy row or its end. Returns at
    /// once; the half comes back from [`Handle::wait`].
    pub fn advance(
        self,
        pool: &rayon::ThreadPool,
        starts: Vec<(Slot, Arc<PlanEntry>)>,
    ) -> Handle<Self>
    where
        E: 'static,
    {
        spawn(pool, move || {
            let mut half = self;
            half.advance_now(&starts)?;
            Ok(half)
        })
    }

    /// Draw and submit one choice per waiting row from `answers` (the rows' probabilities, row after row).
    /// Returns at once.
    pub fn apply(self, pool: &rayon::ThreadPool, answers: Vec<f32>) -> Handle<Self>
    where
        E: 'static,
    {
        spawn(pool, move || {
            let mut half = self;
            half.apply_now(&answers)?;
            Ok(half)
        })
    }

    /// [`Half::apply`], and in the same job the [`Half::advance`] after it that starts no game. A half whose games have all
    /// ended is not advanced. Returns at once.
    pub fn apply_and_advance(self, pool: &rayon::ThreadPool, answers: Vec<f32>) -> Handle<Self>
    where
        E: 'static,
    {
        spawn(pool, move || {
            let mut half = self;
            half.apply_now(&answers)?;
            if half.live() > 0 {
                half.advance_now(&[])?;
            }
            Ok(half)
        })
    }

    #[allow(clippy::too_many_lines)]
    fn advance_now(&mut self, starts: &[(Slot, Arc<PlanEntry>)]) -> Result<(), AttemptError> {
        if !starts.is_empty() {
            let list: Vec<Start<'_>> = starts
                .iter()
                .map(|(slot, entry)| Start { slot: *slot, entry })
                .collect();
            self.timed_start(&list)?;
            for (slot, entry) in starts {
                let seats = self.open_seats(entry)?;
                let damage = self.open_damage(entry)?;
                self.games[*slot] = Some(Game {
                    entry: entry.clone(),
                    rng: scripted_streams(entry),
                    parked: [None, None],
                    choices: Vec::new(),
                    decisions: Vec::new(),
                    forced_lists: Vec::new(),
                    seats,
                    damage,
                });
            }
            self.stats.games_started += starts.len() as u64;
        }
        loop {
            let t = Instant::now();
            let pending: Vec<(Slot, Player)> = self
                .engine
                .pending()
                .into_iter()
                .filter(|(slot, seat)| {
                    self.games[*slot]
                        .as_ref()
                        .is_some_and(|g| g.parked[seat.index()].is_none())
                })
                .collect();
            self.stats.engine_ns = self.stats.engine_ns.saturating_add(elapsed_ns(t));
            if pending.is_empty() {
                break;
            }
            let requests = self.timed_requests(&pending)?;
            if requests.len() != pending.len() {
                return Err(short("requests", pending.len(), requests.len()));
            }
            let mut picks = Vec::new();
            let mut notes = Vec::new();
            for ((slot, seat), request) in pending.iter().copied().zip(requests) {
                if request.candidates.is_empty() {
                    return Err(AttemptError::NoCandidate);
                }
                let game = self.games[slot].as_mut().expect("filtered to live games");
                game.forced_lists
                    .extend(OfferedList::at_forced_switch(seat, &request));
                match game.entry.kind(seat) {
                    SeatKind::Policy => {
                        if bucket_for(&self.cfg.buckets, request.candidates.len()).is_none() {
                            return Err(AttemptError::NoBucket {
                                candidates: request.candidates.len(),
                            });
                        }
                        game.decisions.push(DecisionRecord {
                            player: seat,
                            request_seq: request.request_seq,
                            rows: None,
                            tensor_sha256: self.cfg.observer.digest(&request, seat),
                            sheet_sha256: None,
                        });
                        game.parked[seat.index()] = Some(request);
                        self.stats.policy_decisions += 1;
                    }
                    SeatKind::Scripted(actor) => {
                        let index = actor
                            .choose(&request.candidates, &mut game.rng[seat.index()])
                            .ok_or(AttemptError::NoCandidate)?;
                        let chosen = request.candidates[index].choice.clone();
                        notes.push((request, chosen));
                        picks.push((slot, seat, index));
                        self.stats.scripted_decisions += 1;
                    }
                    SeatKind::DamageAware => {
                        let (chosen, index) =
                            damage_choice(&mut self.engine, slot, seat, &request, game)?;
                        notes.push((request, chosen));
                        picks.push((slot, seat, index));
                        self.stats.scripted_decisions += 1;
                    }
                }
            }
            if picks.is_empty() {
                break;
            }
            let picked = self.timed_choose(&picks)?;
            if picked.len() != picks.len() {
                return Err(short("choose", picks.len(), picked.len()));
            }
            let answered = picks.iter().zip(notes).zip(picked);
            self.take_answers(
                answered.map(|(((slot, seat, _), (request, choice)), answer)| {
                    (*slot, *seat, request, choice, answer)
                }),
            )?;
            self.finish_ended(picks.iter().map(|p| p.0))?;
        }
        self.timed_build_rows()?;
        let live = self.live() as u64;
        self.stats.advances += 1;
        self.stats.live_slots += live;
        self.stats.total_slots += self.games.len() as u64;
        if live * 4 < self.games.len() as u64 {
            self.stats.advances_under_quarter += 1;
        }
        if live > 0 && self.rows.is_empty() {
            return Err(AttemptError::Stalled);
        }
        Ok(())
    }

    /// `engine.start`, timed into `engine_ns`.
    fn timed_start(&mut self, list: &[Start<'_>]) -> Result<(), AttemptError> {
        let t = Instant::now();
        let started = self.engine.start(list);
        self.stats.engine_ns = self.stats.engine_ns.saturating_add(elapsed_ns(t));
        Ok(started?)
    }

    /// `engine.requests`, timed into `engine_ns`.
    fn timed_requests(&mut self, pending: &[(Slot, Player)]) -> Result<Vec<Request>, AttemptError> {
        let t = Instant::now();
        let requests = self.engine.requests(pending);
        self.stats.engine_ns = self.stats.engine_ns.saturating_add(elapsed_ns(t));
        Ok(requests?)
    }

    /// `build_rows`, timed into `reducer_encoder_ns`.
    fn timed_build_rows(&mut self) -> Result<(), AttemptError> {
        let t = Instant::now();
        let built = self.build_rows();
        self.stats.reducer_encoder_ns = self.stats.reducer_encoder_ns.saturating_add(elapsed_ns(t));
        built
    }

    /// `engine.choose`, timed into `engine_ns`.
    fn timed_choose(
        &mut self,
        picks: &[(Slot, Player, usize)],
    ) -> Result<Vec<Picked>, AttemptError> {
        let t = Instant::now();
        let picked = self.engine.choose(picks);
        self.stats.engine_ns = self.stats.engine_ns.saturating_add(elapsed_ns(t));
        Ok(picked?)
    }

    /// Record the choices the engine took and drop the games in which it refused one it had listed as legal.
    fn take_answers(
        &mut self,
        answered: impl Iterator<Item = Answered>,
    ) -> Result<(), AttemptError> {
        let mut refused = Vec::new();
        for (slot, seat, request, choice, answer) in answered {
            if answer.invalid {
                let list = OfferedList::of(seat, &request);
                refused.push((slot, Refusal { choice, list }));
            } else {
                self.record_choice(slot, seat, request.request_seq, choice, answer.refused);
            }
        }
        self.skip_refused(refused)
    }

    /// Drop the games whose engine refused a candidate it had listed as legal: they cannot go on. What is needed to play one
    /// again up to there is kept ([`Half::take_refused_games`]). The attempt fails instead when the half does not skip games.
    fn skip_refused(&mut self, refused: Vec<(Slot, Refusal)>) -> Result<(), AttemptError> {
        if refused.is_empty() {
            return Ok(());
        }
        if !self.skips {
            return Err(EngineError("the engine refused a candidate as invalid".to_owned()).into());
        }
        for (slot, refusal) in refused {
            // Both seats of a game can be refused at once, one after the other here: the game is dropped, and named, once.
            let Some(game) = self.games[slot].take() else {
                if let Some(last) = self.refused_games.last_mut() {
                    last.refusals.push(refusal);
                }
                continue;
            };
            let turn = turn_of(&self.engine.channel(slot, refusal.list.player)?.lines);
            self.skipped.push(Skip {
                plan_index: game.entry.index,
                cause: SkipCause::RefusedChoice,
            });
            self.refused_games.push(RefusedGame {
                plan_index: game.entry.index,
                turn,
                choices: game.choices,
                forced_lists: game.forced_lists,
                refusals: vec![refusal],
            });
        }
        Ok(())
    }

    fn record_choice(
        &mut self,
        slot: Slot,
        seat: Player,
        request_seq: u32,
        choice: String,
        refused: Option<String>,
    ) {
        if refused.is_some() {
            self.stats.refusals += 1;
        }
        if let Some(game) = self.games[slot].as_mut() {
            game.choices.push(ChoiceRecord {
                player: seat,
                request_seq,
                choice,
                refused,
            });
        }
    }

    /// The readers of a game's policy seats, when the observer encodes rows: the seat's own team by the plan's index.
    fn open_seats(&self, entry: &PlanEntry) -> Result<[Option<SeatRows>; 2], AttemptError> {
        let Some(encoder) = self.cfg.observer.rows() else {
            return Ok([None, None]);
        };
        let mut seats = [None, None];
        for player in Player::BOTH {
            if matches!(entry.kind(player), SeatKind::Policy) {
                let team = entry.team_indices[player.index()];
                seats[player.index()] = Some(SeatRows::for_game(encoder, player, team)?);
            }
        }
        Ok(seats)
    }

    /// The damage-aware seats of a game: each is opened from its own team's index only.
    #[allow(clippy::type_complexity)]
    fn open_damage(
        &self,
        entry: &PlanEntry,
    ) -> Result<[Option<Mutex<Box<dyn GameSeat>>>; 2], AttemptError> {
        let mut seats = [None, None];
        for player in Player::BOTH {
            if matches!(entry.kind(player), SeatKind::DamageAware) {
                let maker = self
                    .cfg
                    .observer
                    .damage_aware()
                    .ok_or(DamageAwareError::NotConfigured)?;
                seats[player.index()] = Some(Mutex::new(maker.open(&SeatOpen {
                    game: entry.index,
                    player,
                    team: entry.team_indices[player.index()],
                })?));
            }
        }
        Ok(seats)
    }

    /// Place every parked row, then encode them on the pool's workers: one job per game, each into slices of the
    /// arena no other job holds. The places, the answer offsets and every written value are those of encoding the
    /// rows one after the other in slot order, whatever the number of workers; the first error in that order is
    /// the attempt's (an arena too small for the rows is found before any row is encoded).
    ///
    /// A game of a [`SkipCause`] is dropped (when the half skips such games), and so is a game a seat
    /// forfeits ([`Half::take_forfeits`]); the rows are built again without it, so the places and offsets are those of a wave that never held the game.
    fn build_rows(&mut self) -> Result<(), AttemptError> {
        loop {
            let refused = self.build_rows_once()?;
            if refused.is_empty() {
                return Ok(());
            }
            for (slot, cause) in refused {
                if let (Some(game), Some(cause)) = (self.games[slot].take(), cause) {
                    self.skipped.push(Skip {
                        plan_index: game.entry.index,
                        cause,
                    });
                }
            }
        }
    }

    /// One pass of [`Half::build_rows`]: the slots of the games to skip, with the cause, and of those a seat forfeited, without one; none when
    /// every row is built.
    fn build_rows_once(&mut self) -> Result<Vec<Refused>, AttemptError> {
        self.rows.clear();
        let cfg = self.cfg.clone();
        let encoder = cfg.observer.rows();
        let mut channels = Vec::new();
        let mut offset = 0;
        for (slot, game) in self.games.iter().enumerate() {
            let Some(game) = game else { continue };
            for seat in Player::BOTH {
                let Some(request) = &game.parked[seat.index()] else {
                    continue;
                };
                let n = request.candidates.len();
                let bucket = bucket_for(&cfg.buckets, n).expect("checked when parked");
                // A parked seat's channel ends in its request: nothing moves until it is answered. The engine is
                // asked here, in row order; what it said is judged with the row.
                // Only the lines the seat's reader has not taken: each line of a channel is read once, not once per
                // decision (the reader's cursor is the start).
                let fed = game.seats[seat.index()].as_ref().map(SeatRows::fed);
                channels.push(
                    (encoder.is_some() && self.arena.is_some())
                        .then_some(fed)
                        .flatten()
                        .map(|fed| self.engine.channel_from(slot, seat, fed)),
                );
                self.rows.push(RowMeta {
                    slot,
                    seat,
                    role: request.role,
                    bucket,
                    offset,
                    n,
                    row: None,
                });
                offset += n;
            }
        }
        let Some(encoder) = encoder else {
            return Ok(Vec::new());
        };
        if self.rows.is_empty() {
            return Ok(Vec::new());
        }
        let no_rows = EncodeError::Request("a policy seat has no rows to fill");
        let arena = self.arena.as_mut().ok_or(no_rows)?;
        let counts: Vec<usize> = self.rows.iter().map(|r| r.n).collect();
        let mut outs = arena.split(&counts)?.into_iter();
        let mut channels = channels.into_iter();
        let (mut jobs, mut job_slots, mut ordinal, mut offset) = (Vec::new(), Vec::new(), 0, 0);
        for (slot, game) in self.games.iter_mut().enumerate() {
            let Some(game) = game else { continue };
            let Game {
                parked,
                decisions,
                seats,
                ..
            } = game;
            let [first, second] = seats;
            let mut readers = [first.as_mut(), second.as_mut()];
            let mut job = GameJob {
                decisions,
                seats: Vec::new(),
            };
            for seat in Player::BOTH {
                let Some(request) = &parked[seat.index()] else {
                    continue;
                };
                job.seats.push(SeatJob {
                    seat,
                    request,
                    reader: readers[seat.index()].take(),
                    channel: channels.next().expect("a channel per row"),
                    out: outs.next().expect("a slice per row"),
                    ordinal,
                    offset,
                });
                ordinal += 1;
                offset += request.candidates.len();
            }
            job_slots.push(slot);
            jobs.push(job);
        }
        let done: Vec<Result<Vec<TimedRow>, AttemptError>> = jobs
            .into_par_iter()
            .map(|job| encode_game(encoder, job))
            .collect();
        self.place_rows(job_slots, done)
    }

    /// Put the rows of the games in their places, in slot order; the slots of the games that are dropped are given back, and any
    /// other error is the attempt's.
    fn place_rows(
        &mut self,
        slots: Vec<Slot>,
        done: Vec<Result<Vec<TimedRow>, AttemptError>>,
    ) -> Result<Vec<Refused>, AttemptError> {
        let mut places = self.rows.iter_mut();
        let mut refused = Vec::new();
        for (slot, game) in slots.into_iter().zip(done) {
            match game {
                Ok(rows) => {
                    for (row, sheet_ns) in rows {
                        places.next().expect("a place per row").row = Some(row);
                        self.stats.sheet_build_ns =
                            self.stats.sheet_build_ns.saturating_add(sheet_ns);
                    }
                }
                Err(AttemptError::Rows(EncodeError::ReaderCapacity(_))) if self.skips => {
                    refused.push((slot, Some(SkipCause::ReaderCapacity)));
                }
                Err(AttemptError::Rows(EncodeError::FeatureRows(why))) if self.skips => {
                    refused.push((slot, Some(SkipCause::FeatureRows(why))));
                }
                Err(AttemptError::Forfeited(lost)) => {
                    let game = self.games[slot].as_ref().expect("a game per job");
                    self.forfeits.push(Forfeit {
                        plan_index: game.entry.index,
                        feature_state: state_rows(&self.cfg, game),
                        ..lost
                    });
                    refused.push((slot, None));
                }
                Err(error) => return Err(error),
            }
        }
        Ok(refused)
    }

    fn apply_now(&mut self, answers: &[f32]) -> Result<(), AttemptError> {
        let want = self.answer_len();
        if answers.len() != want {
            return Err(AttemptError::BadAnswer {
                want,
                got: answers.len(),
            });
        }
        let t = Instant::now();
        let cfg = &self.cfg;
        let games = &self.games;
        let indices: Result<Vec<usize>, SamplerError> = self
            .rows
            .par_iter()
            .map(|row| {
                let game = games[row.slot]
                    .as_ref()
                    .expect("a row belongs to a live game");
                let request = game.parked[row.seat.index()]
                    .as_ref()
                    .expect("a row is parked");
                let probabilities = &answers[row.offset..row.offset + row.n];
                let sampling = match cfg.sampling {
                    SamplingMode::Argmax => Sampling::Argmax,
                    SamplingMode::Sample { truncation_min_ppm } => Sampling::Sample {
                        u: sample_u(
                            &game.entry.seed,
                            game.entry.index,
                            row.seat,
                            &cfg.policy_id,
                            request.request_seq,
                        ),
                        truncation_min_ppm,
                    },
                };
                select(probabilities, sampling)
            })
            .collect();
        self.stats.sampler_ns = self.stats.sampler_ns.saturating_add(elapsed_ns(t));
        let indices = indices?;
        self.leave_priors(answers)?;
        let picks: Vec<(Slot, Player, usize)> = self
            .rows
            .iter()
            .zip(&indices)
            .map(|(row, index)| (row.slot, row.seat, *index))
            .collect();
        let picked = self.timed_choose(&picks)?;
        if picked.len() != picks.len() {
            return Err(short("choose", picks.len(), picked.len()));
        }
        let rows = std::mem::take(&mut self.rows);
        let mut answered = Vec::with_capacity(rows.len());
        for ((row, index), answer) in rows.iter().zip(indices).zip(picked) {
            let game = self.games[row.slot]
                .as_mut()
                .expect("a row belongs to a live game");
            let request = game.parked[row.seat.index()]
                .take()
                .expect("a row is parked");
            let choice = request.candidates[index].choice.clone();
            answered.push((row.slot, row.seat, request, choice, answer));
        }
        self.take_answers(answered.into_iter())?;
        self.finish_ended(rows.iter().map(|r| r.slot))
    }

    /// Offer each waiting row's played probabilities to the run's played-priors file (`crate::priors`), when it keeps one. The
    /// policy's own answers for its own seats' decisions and nothing else; no draw, record or hash reads them.
    fn leave_priors(&self, answers: &[f32]) -> Result<(), AttemptError> {
        let Some(priors) = self.cfg.observer.priors() else {
            return Ok(());
        };
        let games = &self.games;
        let keys: Vec<u64> = self
            .rows
            .par_iter()
            .map(|row| {
                let game = games[row.slot]
                    .as_ref()
                    .expect("a row belongs to a live game");
                let request = game.parked[row.seat.index()]
                    .as_ref()
                    .expect("a row is parked");
                rescore_key(
                    &game.entry.seed,
                    game.entry.index,
                    row.seat,
                    request.request_seq,
                )
            })
            .collect();
        for (row, key) in self.rows.iter().zip(keys) {
            let game = self.games[row.slot]
                .as_ref()
                .expect("a row belongs to a live game");
            let request = game.parked[row.seat.index()]
                .as_ref()
                .expect("a row is parked");
            priors.record(
                key,
                row.role,
                game.entry.index,
                row.seat,
                request.request_seq,
                &answers[row.offset..row.offset + row.n],
            )?;
        }
        Ok(())
    }

    /// `finish_ended_untimed`, timed into `engine_ns` (outcome and channel reads, the channel check and the
    /// record).
    fn finish_ended(&mut self, slots: impl Iterator<Item = Slot>) -> Result<(), AttemptError> {
        let t = Instant::now();
        let done = self.finish_ended_untimed(slots);
        self.stats.engine_ns = self.stats.engine_ns.saturating_add(elapsed_ns(t));
        done
    }

    fn finish_ended_untimed(
        &mut self,
        slots: impl Iterator<Item = Slot>,
    ) -> Result<(), AttemptError> {
        for slot in slots {
            if self.games[slot].is_none() {
                continue;
            }
            let Some(outcome) = self.engine.outcome(slot) else {
                continue;
            };
            let mut game = self.games[slot].take().expect("checked above");
            for player in Player::BOTH {
                if let Some(seat) = game.damage[player.index()].take() {
                    let seat = seat.into_inner().map_err(|_| AttemptError::Panic)?;
                    self.stats.damage_aware.push(GameReport {
                        plan_index: game.entry.index,
                        seat: player,
                        report: seat.report(),
                    });
                }
            }
            let (channels, request_hashes) = match self.cfg.record {
                RecordMode::Full => {
                    let p1 = self.engine.channel(slot, Player::P1)?;
                    let p2 = self.engine.channel(slot, Player::P2)?;
                    ([p1.lines, p2.lines], [p1.request_hashes, p2.request_hashes])
                }
                RecordMode::Branded(regime) => {
                    let mut lines = [Vec::new(), Vec::new()];
                    let mut hashes = [Vec::new(), Vec::new()];
                    for player in Player::BOTH {
                        let raw = self.engine.channel(slot, player)?;
                        let seat = seat_log::admit(player, regime, &raw)
                            .map_err(|error| AttemptError::Channel { player, error })?;
                        hashes[player.index()] = seat.request_hashes();
                        lines[player.index()] = seat.lines().to_vec();
                    }
                    (lines, hashes)
                }
                RecordMode::Null => ([Vec::new(), Vec::new()], [Vec::new(), Vec::new()]),
            };
            let entry = &game.entry;
            let feature_state = state_rows(&self.cfg, &game);
            self.finished.push(NativeGameRecord {
                plan_index: entry.index,
                seed: entry.seed.clone(),
                attempt: entry.attempt,
                ledger_hash: entry.ledger_hash.clone(),
                team_indices: entry.team_indices,
                channels,
                team_hashes: entry.team_hashes.clone(),
                request_hashes,
                choices: game.choices,
                decisions: game.decisions,
                forced_lists: game.forced_lists,
                winner: outcome.winner,
                turns: outcome.turns,
                feature_state,
            });
            self.stats.games_finished += 1;
        }
        Ok(())
    }
}

/// What a finished run holds.
#[derive(Debug)]
pub struct RunResult {
    /// Ascending by plan index.
    pub records: Vec<NativeGameRecord>,
    pub stats: Stats,
    /// The plan indices in the order the driver gave them to slots: the plan's own order.
    pub assigned: Vec<u32>,
}

enum Phase<E: Engine> {
    Advancing(Handle<Half<E>>),
    Applying(Handle<Half<E>>),
    Retired,
}

pub(crate) fn infer_half<E: Engine>(
    half: &Half<E>,
    policy: &mut dyn Policy,
    stats: &mut Stats,
) -> Result<Vec<f32>, AttemptError> {
    let mut answers = vec![0.0_f32; half.answer_len()];
    for replay in half.replays() {
        let mut out = vec![0.0_f32; replay.total()];
        catch_unwind(AssertUnwindSafe(|| policy.infer(&replay, &mut out)))
            .unwrap_or(Err(PolicyError("the policy panicked".into())))?;
        let mut at = 0;
        for row in &replay.rows {
            let n = row.candidates.len();
            answers[row.offset..row.offset + n].copy_from_slice(&out[at..at + n]);
            at += n;
        }
        let stat = stats
            .replays
            .entry((replay.role, replay.bucket.max_candidates))
            .or_default();
        stat.replays += 1;
        stat.rows += replay.rows.len() as u64;
        stat.padding += replay.padding() as u64;
    }
    Ok(answers)
}

/// Play `plan` to the end on two half-waves.
///
/// `slots` is G, the cap on games in flight; `make_engine(n)` builds an engine of `n` slots (called
/// once per half). The driver thread runs `policy` while the other half's job runs on `pool`.
///
/// # Errors
/// Any [`AttemptError`]: the attempt fails as a whole.
pub fn run<E: Engine>(
    pool: &rayon::ThreadPool,
    cfg: &Arc<Config>,
    plan: &[Arc<PlanEntry>],
    slots: usize,
    make_engine: impl Fn(usize) -> E,
    policy: &mut dyn Policy,
) -> Result<RunResult, AttemptError> {
    run_split([pool, pool], cfg, plan, slots, make_engine, policy)
}

/// [`run`] with a pool of its own for each half-wave, so the halves do not contend for the same workers.
///
/// # Errors
/// Any [`AttemptError`]: the attempt fails as a whole.
pub fn run_split<E: Engine>(
    pools: [&rayon::ThreadPool; 2],
    cfg: &Arc<Config>,
    plan: &[Arc<PlanEntry>],
    slots: usize,
    make_engine: impl Fn(usize) -> E,
    policy: &mut dyn Policy,
) -> Result<RunResult, AttemptError> {
    damage_seat::check_plan(cfg.observer.damage_aware().is_some(), plan)?;
    let total = slots.min(plan.len());
    let sizes = [total.div_ceil(2), total / 2];
    let mut cursor = 0;
    let mut assigned = Vec::with_capacity(plan.len());
    let mut refill = |half: &Half<E>| {
        let mut starts = Vec::new();
        for slot in half.free_slots() {
            let Some(entry) = plan.get(cursor) else { break };
            cursor += 1;
            assigned.push(entry.index);
            starts.push((slot, entry.clone()));
        }
        starts
    };
    let mut phases: Vec<Phase<E>> = Vec::new();
    for (index, size) in sizes.into_iter().enumerate() {
        if size == 0 {
            phases.push(Phase::Retired);
            continue;
        }
        let half = Half::new(make_engine(size), cfg.clone(), size);
        let starts = refill(&half);
        phases.push(Phase::Advancing(half.advance(pools[index], starts)));
    }
    let mut records = Vec::with_capacity(plan.len());
    let mut stats = Stats::default();
    let mut turn = 0;
    while phases.iter().any(|p| !matches!(p, Phase::Retired)) {
        let index = turn % phases.len();
        turn += 1;
        phases[index] = match std::mem::replace(&mut phases[index], Phase::Retired) {
            Phase::Retired => Phase::Retired,
            Phase::Advancing(handle) => {
                let mut half = handle.wait()?;
                records.extend(half.take_finished());
                if half.row_count() == 0 {
                    next_advance(pools[index], half, &mut refill, &mut stats)
                } else {
                    let answers = infer_half(&half, policy, &mut stats)?;
                    Phase::Applying(half.apply(pools[index], answers))
                }
            }
            Phase::Applying(handle) => {
                let mut half = handle.wait()?;
                records.extend(half.take_finished());
                next_advance(pools[index], half, &mut refill, &mut stats)
            }
        };
    }
    records.sort_by_key(|r| r.plan_index);
    Ok(RunResult {
        records,
        stats,
        assigned,
    })
}

/// Refill the half's free slots and advance it, or retire it when nothing is left to play.
fn next_advance<E: Engine>(
    pool: &rayon::ThreadPool,
    half: Half<E>,
    refill: &mut impl FnMut(&Half<E>) -> Vec<(Slot, Arc<PlanEntry>)>,
    totals: &mut Stats,
) -> Phase<E> {
    let starts = refill(&half);
    if half.live() == 0 && starts.is_empty() {
        totals.merge(half.stats());
        Phase::Retired
    } else {
        Phase::Advancing(half.advance(pool, starts))
    }
}
