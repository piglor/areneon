//! The issuing loop of one attempt: the Python driver's `_play` (`ml/areneon_ml/native_play/host.py`) in Rust.
//!
//! One thread drives the two half-waves of the host: `advance` both, then turn by turn `wait` on a half, take the
//! finished games, and either `advance` (nothing parked) or ask the policy for the parked rows' probabilities, written
//! in place into the half-wave's answer buffer, then `apply`. While one half-wave is answered the other one's last
//! submitted job runs on the host's pool, which is the overlap. An attempt with games of two sheet regimes has a host for
//! each: a turn waits for the half-wave of every host and asks the policy once for all of them.
//!
//! Fail closed (ADR-010 erratum A10): any host or policy error, or an answer that is not a probability row, fails the
//! attempt as a whole and nothing is committed. The one exception is a game whose reader refuses a line for capacity
//! (`CapacityOverflow`): a host that skips such games ([`Host::skipping`]) drops that game alone, within its cap, and the
//! attempt reports it. The loop reads no candidate text, channel or seed: only the rows'
//! counts and ids and the encoder's buffers of the players' own views.

use std::fmt;
use std::time::Instant;

use areneon_loop::engine::Engine;
use areneon_loop::host::{Host, HostError, RowInfo, Waited};
use areneon_loop::record::{Forfeit, NativeGameRecord, RefusedGame};
use areneon_loop::wave::Skip;

use super::policy::{Batch, PolicyPort, PortError};

const HALVES: usize = 2;
/// How far a row's probabilities may sum from one.
const SUM_TOLERANCE: f64 = 1e-3;

/// The attempt failed as a whole at `phase`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttemptFailed {
    pub phase: &'static str,
    pub message: String,
}

impl fmt::Display for AttemptFailed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "native attempt failed in {}: {}",
            self.phase, self.message
        )
    }
}

impl std::error::Error for AttemptFailed {}

fn failed<E: fmt::Display>(phase: &'static str) -> impl FnOnce(E) -> AttemptFailed {
    move |error| AttemptFailed {
        phase,
        message: error.to_string(),
    }
}

fn rule(phase: &'static str, message: &str) -> AttemptFailed {
    AttemptFailed {
        phase,
        message: message.to_owned(),
    }
}

/// What takes each record, with the place of its host, as soon as its game has ended, in the order the games end; an error
/// fails the attempt.
pub type TakeRecord<'a> = dyn FnMut(usize, NativeGameRecord) -> Result<(), String> + 'a;

/// A finished attempt. Its records went to the caller as their games ended.
pub struct Played {
    /// What each host did, in the order of the hosts.
    pub hosts: Vec<HostPlayed>,
    /// Nanoseconds spent in the policy port (the policy stage), for all hosts: they are answered together.
    pub policy_ns: u64,
}

/// What one host dropped, and the rows it had answered.
pub struct HostPlayed {
    /// The games the host skipped, by plan index (none unless the host skips them).
    pub skipped: Vec<Skip>,
    /// What is left of those skipped for a refused choice, by plan index.
    pub refused_games: Vec<RefusedGame>,
    /// The games a seat forfeited to a refusal of the feature builder, in plan order.
    pub forfeits: Vec<Forfeit>,
    /// Policy rows answered.
    pub rows: u64,
}

/// The parked rows as the loop checks them: contiguous offsets, one row per slot and seat, and as many
/// probabilities as the wait announced.
fn check_rows(rows: &[RowInfo], waited: &Waited) -> Result<(), AttemptFailed> {
    if rows.len() != waited.rows {
        return Err(rule("rows", "the rows do not match the wait"));
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut expected = 0;
    for row in rows {
        if !seen.insert((row.slot, row.seat.index())) {
            return Err(rule("rows", "two parked rows name the same slot and seat"));
        }
        if row.offset != expected || row.candidates < 1 {
            return Err(rule("rows", "the rows' offsets are not contiguous"));
        }
        if row.candidates > row.bucket as usize {
            return Err(rule("rows", "a row names a bucket that does not hold it"));
        }
        expected += row.candidates;
    }
    if expected != waited.answer_len {
        return Err(rule(
            "rows",
            "the rows' candidates do not add up to the answer length",
        ));
    }
    Ok(())
}

/// The answers as the loop accepts them: every value finite and not negative, every row summing to one.
fn check_answers(rows: &[RowInfo], answers: &[f32]) -> Result<(), AttemptFailed> {
    if answers.iter().any(|p| !p.is_finite() || *p < 0.0) {
        return Err(rule(
            "answers",
            "probabilities must be finite and not negative",
        ));
    }
    for row in rows {
        let total: f64 = answers
            .get(row.offset..row.offset + row.candidates)
            .ok_or_else(|| rule("answers", "a row lies outside the answer buffer"))?
            .iter()
            .map(|p| f64::from(*p))
            .sum();
        if (total - 1.0).abs() > SUM_TOLERANCE {
            return Err(rule("answers", "a row's probabilities do not sum to one"));
        }
    }
    Ok(())
}

/// Ask the policy for the probabilities of every parked half-wave of `parked` at once, then check them.
fn answer<E: Engine>(
    parked: &mut [(&mut Host<E>, Waited)],
    policy: &mut dyn PolicyPort,
    half: usize,
    temperature_ppm: u32,
    policy_ns: &mut u64,
) -> Result<(), AttemptFailed> {
    let mut asked = Vec::with_capacity(parked.len());
    for (host, waited) in parked.iter() {
        let rows = host.rows(half).map_err(failed("rows"))?;
        check_rows(&rows, waited)?;
        // a host that encodes no rows (a test double's) has no buffers; the policy then sees counts and ids only
        let tensors = match host.row_tensors(half) {
            Ok(tensors) => tensors,
            Err(HostError::NoRows) => Vec::new(),
            Err(e) => return Err(failed("rows")(e)),
        };
        asked.push((rows, tensors));
    }
    let mut batches = Vec::with_capacity(parked.len());
    for ((host, _), (rows, tensors)) in parked.iter_mut().zip(&asked) {
        let answers = host.answers(half).map_err(failed("answers"))?;
        answers.fill(0.0);
        // the batch holds the host's mutable borrow of the answer buffer: it cannot outlive the arena it points into
        batches.push(Batch::new(half, temperature_ppm, rows, tensors, answers));
    }
    let start = Instant::now();
    let result: Result<(), PortError> = policy.infer_together(&mut batches);
    *policy_ns += u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
    result.map_err(failed("answers"))?;
    batches
        .iter()
        .try_for_each(|batch| check_answers(batch.rows, batch.answers))
}

/// Whether an `advance` that failed is the first call on a half-wave that has no games from the start (a wave of one
/// or two games has one slot, and the host builds its second half-wave retired).
fn retired_from_the_start(error: &HostError) -> bool {
    matches!(
        error,
        HostError::State {
            call: "advance",
            state: "retired",
            ..
        }
    )
}

/// Advance a half-wave of a host that has been set up; whether it is retired.
fn start<E: Engine>(host: &mut Host<E>, half: usize) -> Result<bool, AttemptFailed> {
    match host.advance(half) {
        Ok(more) => Ok(!more),
        Err(e) if retired_from_the_start(&e) => Ok(true),
        Err(e) => Err(failed("advance")(e)),
    }
}

/// Play the whole plan of every host at the same time, answering every parked row through `policy` (which tempers with
/// `temperature_ppm`), and hand each record to `take`, with the place of its host, when its game has ended. The half-waves
/// of one turn, one of each host, are answered in one call. What a host plays does not depend on the hosts beside it. An
/// attempt that fails later has handed over records too: they count only once this returns.
///
/// # Errors
/// [`AttemptFailed`]: the attempt is over and nothing is committed.
pub fn play<E: Engine>(
    hosts: &mut [Host<E>],
    policy: &mut dyn PolicyPort,
    temperature_ppm: u32,
    take: &mut TakeRecord<'_>,
) -> Result<Played, AttemptFailed> {
    for host in hosts.iter() {
        // a host that encodes no rows (a test double's) has no buffers
        let first = match host.row_tensors(0) {
            Ok(tensors) => tensors,
            Err(HostError::NoRows) => Vec::new(),
            Err(e) => return Err(failed("ready")(e)),
        };
        policy.ready(&first).map_err(failed("ready"))?;
    }
    let mut hand_over = |place: usize, records: Vec<NativeGameRecord>| {
        records
            .into_iter()
            .try_for_each(|record| take(place, record))
            .map_err(failed("records"))
    };
    let mut rows = vec![0; hosts.len()];
    let mut policy_ns = 0;
    let mut retired = Vec::with_capacity(hosts.len());
    for host in hosts.iter_mut() {
        retired.push([start(host, 0)?, start(host, 1)?]);
    }
    let mut turn = 0;
    while !retired.iter().flatten().all(|r| *r) {
        let half = turn % HALVES;
        turn += 1;
        let mut parked = Vec::with_capacity(hosts.len());
        for (place, host) in hosts.iter_mut().enumerate() {
            if retired[place][half] {
                continue;
            }
            let waited = host.wait(half).map_err(failed("wait"))?;
            hand_over(place, host.take_records())?;
            if waited.rows == 0 {
                retired[place][half] = !host.advance(half).map_err(failed("advance"))?;
                continue;
            }
            rows[place] += waited.rows as u64;
            parked.push((host, waited));
        }
        if parked.is_empty() {
            continue;
        }
        answer(&mut parked, policy, half, temperature_ppm, &mut policy_ns)?;
        for (host, _) in parked {
            host.apply(half).map_err(failed("apply"))?;
        }
    }
    let mut each = Vec::with_capacity(hosts.len());
    for ((place, host), rows) in hosts.iter_mut().enumerate().zip(rows) {
        hand_over(place, host.take_records())?;
        each.push(HostPlayed {
            skipped: host.skipped(),
            refused_games: host.refused_games(),
            forfeits: host.forfeits(),
            rows,
        });
    }
    Ok(Played {
        hosts: each,
        policy_ns,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use areneon_loop::fake::FakeEngine;
    use areneon_loop::plan::{PlanEntry, SeatKind};
    use areneon_loop::policy::{DEFAULT_BUCKETS, NullObserver};
    use areneon_loop::sampler::Player;
    use areneon_loop::wave::{Config, RecordMode, SamplingMode};

    use super::*;
    use crate::worker::policy::FakePolicy;

    fn plan(n: u32) -> Vec<Arc<PlanEntry>> {
        (0..n)
            .map(|index| {
                Arc::new(PlanEntry {
                    index,
                    seed: format!("sodium,{:032x}", u128::from(index) + 1),
                    attempt: 0,
                    ledger_hash: "l".to_owned(),
                    team_indices: [0, 1],
                    team_hashes: ["a".to_owned(), "b".to_owned()],
                    seats: [SeatKind::Policy, SeatKind::Policy],
                })
            })
            .collect()
    }

    fn host(games: u32, slots: usize) -> Host<FakeEngine> {
        let cfg = Arc::new(Config {
            policy_id: "policy:test".to_owned(),
            sampling: SamplingMode::Argmax,
            buckets: DEFAULT_BUCKETS.to_vec(),
            record: RecordMode::Null,
            observer: Arc::new(NullObserver),
        });
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .stack_size(16 << 20)
                .build()
                .unwrap(),
        );
        Host::new(pool, &cfg, plan(games), slots, FakeEngine::new).unwrap()
    }

    /// The play's counters and the lines of its records in the order they came.
    fn played(host: &mut Host<FakeEngine>, policy: &mut FakePolicy) -> (Played, Vec<String>) {
        let mut lines = Vec::new();
        let hosts = std::slice::from_mut(host);
        let done = play(hosts, policy, 1_000_000, &mut |_, record| {
            lines.push(record.to_json().jcs());
            Ok(())
        });
        (done.unwrap(), lines)
    }

    #[test]
    fn a_plan_is_played_through_the_fake_policy_and_repeats() {
        let mut runs = Vec::new();
        for _ in 0..2 {
            let mut policy = FakePolicy::new(&DEFAULT_BUCKETS);
            let (done, lines) = played(&mut host(6, 4), &mut policy);
            assert_eq!(lines.len(), 6);
            assert!(done.hosts[0].rows > 0);
            assert!(policy.replays() > 0);
            runs.push(lines);
        }
        assert_eq!(runs[0], runs[1]);
    }

    #[test]
    fn a_single_slot_leaves_the_second_half_wave_retired_from_the_start() {
        let mut policy = FakePolicy::new(&DEFAULT_BUCKETS);
        assert_eq!(played(&mut host(2, 1), &mut policy).1.len(), 2);
    }

    /// The fake policy, counting its calls where a test can read them during the play.
    struct Counting(FakePolicy, std::rc::Rc<std::cell::Cell<u32>>);

    impl PolicyPort for Counting {
        fn environment(&mut self) -> Result<areneon_loop::json::Json, PortError> {
            self.0.environment()
        }
        fn infer(&mut self, batch: &mut Batch<'_>) -> Result<(), PortError> {
            self.0.infer(batch)
        }
        fn infer_together(&mut self, batches: &mut [Batch<'_>]) -> Result<(), PortError> {
            self.1.set(self.1.get() + 1);
            batches.iter_mut().try_for_each(|batch| self.infer(batch))
        }
        fn replays(&self) -> u64 {
            self.0.replays()
        }
    }

    #[test]
    fn a_record_is_handed_over_while_other_games_are_still_to_be_played() {
        let calls = std::rc::Rc::new(std::cell::Cell::new(0));
        let mut policy = Counting(FakePolicy::new(&DEFAULT_BUCKETS), calls.clone());
        // one slot: the second game starts when the first one has ended
        let mut at = Vec::new();
        let done = play(&mut [host(2, 1)], &mut policy, 1_000_000, &mut |_, _| {
            at.push(calls.get());
            Ok(())
        });
        assert!(done.is_ok() && policy.replays() > 0 && policy.environment().is_ok());
        assert!(at[0] < at[1] && at[1] <= calls.get(), "{at:?}");
    }

    #[test]
    fn hosts_played_together_play_what_each_plays_alone_with_fewer_calls() {
        let mut calls = Vec::new();
        let mut counted = |hosts: &mut [Host<FakeEngine>]| {
            let count = std::rc::Rc::new(std::cell::Cell::new(0));
            let mut policy = Counting(FakePolicy::new(&DEFAULT_BUCKETS), count.clone());
            let mut lines = vec![Vec::new(); hosts.len()];
            let done = play(hosts, &mut policy, 1_000_000, &mut |place, record| {
                lines[place].push(record.to_json().jcs());
                Ok(())
            })
            .unwrap();
            calls.push(count.get());
            let rows: Vec<u64> = done.hosts.iter().map(|h| h.rows).collect();
            (lines, rows, policy.replays())
        };
        // the shorter plan ends first; the longer one goes on alone
        let (short, short_rows, short_replays) = counted(&mut [host(3, 1)]);
        let (long, long_rows, long_replays) = counted(&mut [host(8, 4)]);
        let (both, rows, replays) = counted(&mut [host(3, 1), host(8, 4)]);
        assert_eq!(both, [short, long].concat());
        assert_eq!(rows, [short_rows, long_rows].concat());
        assert_eq!(replays, short_replays + long_replays);
        assert!(calls[2] < calls[0] + calls[1], "{calls:?}");
    }

    #[test]
    fn a_record_that_is_not_taken_fails_the_attempt() {
        let mut policy = FakePolicy::new(&DEFAULT_BUCKETS);
        let refused = play(&mut [host(2, 2)], &mut policy, 1_000_000, &mut |_, _| {
            Err("a rule".to_owned())
        });
        let error = refused.err().unwrap();
        assert_eq!((error.phase, error.message.as_str()), ("records", "a rule"));
    }

    struct Scripted(fn(usize, &mut [f32]) -> Result<(), PortError>);

    impl PolicyPort for Scripted {
        fn environment(&mut self) -> Result<areneon_loop::json::Json, PortError> {
            Ok(areneon_loop::json::Json::Null)
        }
        fn infer(&mut self, batch: &mut Batch<'_>) -> Result<(), PortError> {
            (self.0)(batch.half, &mut *batch.answers)
        }
        fn replays(&self) -> u64 {
            0
        }
    }

    fn refusal(play_with: fn(usize, &mut [f32]) -> Result<(), PortError>) -> AttemptFailed {
        match play(
            &mut [host(2, 2)],
            &mut Scripted(play_with),
            500_000,
            &mut |_, _| Ok(()),
        ) {
            Err(e) => e,
            Ok(_) => panic!("the attempt should fail"),
        }
    }

    #[test]
    fn an_answer_that_is_not_a_probability_row_fails_the_attempt() {
        let e = refusal(|_, _| Err(PortError("the service stopped".to_owned())));
        assert_eq!(
            (e.phase, e.message.as_str()),
            ("answers", "the service stopped")
        );
        let e = refusal(|_, a| {
            a.fill(f32::NAN);
            Ok(())
        });
        assert!(e.message.contains("finite"), "{e}");
        let e = refusal(|_, a| {
            a.fill(-1.0);
            Ok(())
        });
        assert!(e.message.contains("not negative"), "{e}");
        let e = refusal(|_, a| {
            a.fill(0.0001);
            Ok(())
        });
        assert!(e.message.contains("sum to one"), "{e}");
        assert!(
            e.to_string()
                .starts_with("native attempt failed in answers: ")
        );
    }

    fn row(slot: usize, offset: usize, candidates: usize, bucket: u32) -> RowInfo {
        RowInfo {
            role: areneon_loop::engine::Role::Battle,
            bucket,
            slot,
            seat: Player::P1,
            request_seq: 1,
            candidates,
            offset,
            row: None,
        }
    }

    #[test]
    fn the_rows_are_held_to_the_wait() {
        let waited = |rows, answer_len| Waited {
            rows,
            answer_len,
            live: 1,
        };
        let rule = |rows: &[RowInfo], w: &Waited| check_rows(rows, w).unwrap_err().message;
        assert!(check_rows(&[row(0, 0, 3, 16)], &waited(1, 3)).is_ok());
        assert!(rule(&[row(0, 0, 3, 16)], &waited(2, 3)).contains("match the wait"));
        assert!(rule(&[row(0, 0, 3, 16), row(0, 3, 3, 16)], &waited(2, 6)).contains("same slot"));
        assert!(rule(&[row(0, 1, 3, 16)], &waited(1, 3)).contains("contiguous"));
        assert!(rule(&[row(0, 0, 0, 16)], &waited(1, 0)).contains("contiguous"));
        assert!(rule(&[row(0, 0, 20, 16)], &waited(1, 20)).contains("bucket"));
        assert!(rule(&[row(0, 0, 3, 16)], &waited(1, 4)).contains("add up"));
        assert!(
            check_answers(&[row(0, 0, 3, 16)], &[0.5, 0.5])
                .unwrap_err()
                .message
                .contains("outside")
        );
    }
}
