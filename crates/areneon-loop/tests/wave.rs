//! The loop on a fake engine and a fake policy (ADR-032 section 8): exact counts, refill order, pending
//! refusals, the tail, the asynchronous API and byte-identical records for any slot count and thread
//! count. The reference is a plain sequential loop written here: only the scheduling is independent of `wave.rs`; it reuses
//! `FakeEngine`, `FakePolicy`, `Scripted`, the sampler and the `Replay` types.

use std::sync::Arc;

use areneon_loop::engine::{Engine, Request, Role, Slot, Start};
use areneon_loop::fake::{FakeEngine, FakePolicy, PREVIEW_CANDIDATES};
use areneon_loop::plan::{PlanEntry, Scripted, SeatKind};
use areneon_loop::policy::{
    DEFAULT_BUCKETS, NULL_DIGEST, NullObserver, NullPolicy, Observer, Policy, PolicyError, Replay,
    ReplayRow,
};
use areneon_loop::policy_id::Bucket;
use areneon_loop::record::{ChoiceRecord, DecisionRecord, NativeGameRecord};
use areneon_loop::sampler::{Player, Sampling, sample_u, select};
use areneon_loop::wave::{AttemptError, Config, Half, RecordMode, RunResult, SamplingMode, run};

const POLICY_ID: &str = "policy:test";

fn entry(index: u32, seats: [SeatKind; 2]) -> Arc<PlanEntry> {
    Arc::new(PlanEntry {
        index,
        seed: format!(
            "sodium,{:032x}",
            u128::from(index) * 0x9E37_79B9_7F4A_7C15 + 1
        ),
        attempt: 0,
        ledger_hash: format!("ledger-{index}"),
        team_indices: [index as usize % 5, (index as usize + 2) % 5],
        team_hashes: [format!("t{}", index % 5), format!("t{}", (index + 2) % 5)],
        seats,
    })
}

/// Mostly self-play, with scripted seats on either side now and then.
fn plan(n: u32) -> Vec<Arc<PlanEntry>> {
    let scripted = SeatKind::Scripted(Scripted::ActorRule);
    (0..n)
        .map(|i| {
            entry(
                i,
                match i % 5 {
                    1 => [SeatKind::Policy, scripted],
                    3 => [scripted, SeatKind::Policy],
                    _ => [SeatKind::Policy, SeatKind::Policy],
                },
            )
        })
        .collect()
}

/// The plan above with random-legal seats too (MC-3): one against the policy, one on each seat of a game, and
/// a stream seeded from the game's index.
fn random_plan(n: u32) -> Vec<Arc<PlanEntry>> {
    let random = |i: u32, k: u32| {
        SeatKind::Scripted(Scripted::RandomLegal {
            seed: i.wrapping_mul(2_654_435_761).wrapping_add(k),
        })
    };
    (0..n)
        .map(|i| {
            entry(
                i,
                match i % 4 {
                    0 => [SeatKind::Policy, random(i, 1)],
                    1 => [random(i, 2), SeatKind::Policy],
                    2 => [random(i, 3), random(i, 4)],
                    _ => [SeatKind::Scripted(Scripted::ActorRule), random(i, 5)],
                },
            )
        })
        .collect()
}

fn config(sampling: SamplingMode, record: RecordMode) -> Arc<Config> {
    Arc::new(Config {
        policy_id: POLICY_ID.to_owned(),
        sampling,
        buckets: DEFAULT_BUCKETS.to_vec(),
        record,
        observer: Arc::new(NullObserver),
    })
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .stack_size(16 << 20)
        .build()
        .unwrap()
}

fn play(plan: &[Arc<PlanEntry>], slots: usize, threads: usize, cfg: &Arc<Config>) -> RunResult {
    run(
        &pool(threads),
        cfg,
        plan,
        slots,
        FakeEngine::new,
        &mut FakePolicy,
    )
    .unwrap()
}

fn bytes(records: &[NativeGameRecord]) -> Vec<String> {
    records.iter().map(|r| r.to_json().jcs()).collect()
}

/// One game, one decision at a time, in the plainest order there is.
fn reference_game(entry: &PlanEntry, sampling: SamplingMode) -> NativeGameRecord {
    let mut engine = FakeEngine::new(1);
    engine.start(&[Start { slot: 0, entry }]).unwrap();
    let (mut choices, mut decisions) = (Vec::new(), Vec::new());
    // A scripted seat's own stream, carried across its requests (a refusal draws again).
    let mut rng = [0_u32; 2];
    for seat in Player::BOTH {
        if let SeatKind::Scripted(actor) = entry.kind(seat) {
            rng[seat.index()] = actor.initial_state();
        }
    }
    while engine.outcome(0).is_none() {
        // Scripted seats answer before the policy's seats are asked, as the loop's advance does.
        let pending = engine.pending();
        let scripted: Vec<_> = pending
            .iter()
            .copied()
            .filter(|(_, s)| matches!(entry.kind(*s), SeatKind::Scripted(_)))
            .collect();
        for (slot, seat) in if scripted.is_empty() {
            pending
        } else {
            scripted
        } {
            let request: Request = engine.requests(&[(slot, seat)]).unwrap().remove(0);
            let index = match entry.kind(seat) {
                SeatKind::Scripted(actor) => actor
                    .choose(&request.candidates, &mut rng[seat.index()])
                    .unwrap(),
                SeatKind::DamageAware => {
                    unreachable!("no plan of this reference seats the damage-aware")
                }
                SeatKind::Policy => {
                    decisions.push(DecisionRecord {
                        player: seat,
                        request_seq: request.request_seq,
                        rows: None,
                        tensor_sha256: NULL_DIGEST.to_owned(),
                        sheet_sha256: None,
                    });
                    let rows = [ReplayRow {
                        slot,
                        seat,
                        request_seq: request.request_seq,
                        candidates: &request.candidates,
                        offset: 0,
                    }];
                    let replay = Replay {
                        role: request.role,
                        bucket: DEFAULT_BUCKETS[4],
                        rows: rows.to_vec(),
                    };
                    let mut out = vec![0.0; request.candidates.len()];
                    FakePolicy.infer(&replay, &mut out).unwrap();
                    let sampling = match sampling {
                        SamplingMode::Argmax => Sampling::Argmax,
                        SamplingMode::Sample { truncation_min_ppm } => Sampling::Sample {
                            u: sample_u(
                                &entry.seed,
                                entry.index,
                                seat,
                                POLICY_ID,
                                request.request_seq,
                            ),
                            truncation_min_ppm,
                        },
                    };
                    select(&out, sampling).unwrap()
                }
            };
            let picked = engine.choose(&[(slot, seat, index)]).unwrap().remove(0);
            choices.push(ChoiceRecord {
                player: seat,
                request_seq: request.request_seq,
                choice: request.candidates[index].choice.clone(),
                refused: picked.refused,
            });
            if engine.outcome(0).is_some() {
                break;
            }
        }
    }
    let outcome = engine.outcome(0).unwrap();
    let (p1, p2) = (
        engine.channel(0, Player::P1).unwrap(),
        engine.channel(0, Player::P2).unwrap(),
    );
    NativeGameRecord {
        plan_index: entry.index,
        seed: entry.seed.clone(),
        attempt: entry.attempt,
        ledger_hash: entry.ledger_hash.clone(),
        team_indices: entry.team_indices,
        channels: [p1.lines, p2.lines],
        team_hashes: entry.team_hashes.clone(),
        request_hashes: [p1.request_hashes, p2.request_hashes],
        choices,
        decisions,
        forced_lists: Vec::new(),
        winner: outcome.winner,
        turns: outcome.turns,
        feature_state: None,
    }
}

#[test]
fn every_plan_entry_plays_once_and_equals_the_sequential_reference() {
    let plan = plan(40);
    for mode in [
        SamplingMode::Argmax,
        SamplingMode::Sample {
            truncation_min_ppm: None,
        },
    ] {
        let result = play(&plan, 8, 3, &config(mode, RecordMode::Full));
        let want: Vec<NativeGameRecord> = plan.iter().map(|e| reference_game(e, mode)).collect();
        assert_eq!(bytes(&result.records), bytes(&want));
    }
}

#[test]
fn the_sampler_uses_the_truncation_of_the_policy_id() {
    let plan = plan(12);
    let mode = SamplingMode::Sample {
        truncation_min_ppm: Some(30_000),
    };
    let result = play(&plan, 5, 2, &config(mode, RecordMode::Full));
    let want: Vec<NativeGameRecord> = plan.iter().map(|e| reference_game(e, mode)).collect();
    assert_eq!(bytes(&result.records), bytes(&want));
}

#[test]
fn records_are_byte_identical_for_any_slot_count_and_thread_count() {
    let plan = plan(37);
    let cfg = config(
        SamplingMode::Sample {
            truncation_min_ppm: None,
        },
        RecordMode::Full,
    );
    let first = bytes(&play(&plan, 64, 1, &cfg).records);
    for slots in [1, 2, 3, 7, 16, 37, 4096] {
        for threads in [1, 2, 5] {
            assert_eq!(
                bytes(&play(&plan, slots, threads, &cfg).records),
                first,
                "G {slots}, {threads} threads"
            );
        }
    }
}

#[test]
fn counts_are_exact() {
    let plan = plan(30);
    let cfg = config(
        SamplingMode::Sample {
            truncation_min_ppm: None,
        },
        RecordMode::Full,
    );
    let result = play(&plan, 6, 2, &cfg);
    let (mut policy, mut scripted, mut refusals) = (0_u64, 0_u64, 0_u64);
    for record in &result.records {
        let entry = &plan[record.plan_index as usize];
        for seat in Player::BOTH {
            let mine = record.choices.iter().filter(|c| c.player == seat).count() as u64;
            match entry.kind(seat) {
                SeatKind::Policy => policy += mine,
                SeatKind::Scripted(_) | SeatKind::DamageAware => scripted += mine,
            }
        }
        refusals += record
            .choices
            .iter()
            .filter(|c| c.refused.is_some())
            .count() as u64;
        // One decision per policy choice, one request per choice plus the turn's others.
        let decided = record.decisions.len();
        let policy_choices: usize = Player::BOTH
            .iter()
            .filter(|s| entry.kind(**s) == SeatKind::Policy)
            .map(|s| record.choices.iter().filter(|c| c.player == *s).count())
            .sum();
        assert_eq!(decided, policy_choices);
    }
    let stats = &result.stats;
    assert_eq!(stats.games_started, 30);
    assert_eq!(stats.games_finished, 30);
    assert_eq!(stats.policy_decisions, policy);
    assert_eq!(stats.scripted_decisions, scripted);
    assert_eq!(stats.refusals, refusals);
    assert!(
        refusals > 0,
        "the fake engine refuses some pending candidates"
    );
    let rows: u64 = stats.replays.values().map(|r| r.rows).sum();
    assert_eq!(rows, policy);
    assert_eq!(result.records.len(), 30);
}

#[test]
fn slots_refill_in_plan_order() {
    let plan = plan(23);
    for slots in [1, 2, 5, 9, 100] {
        let result = play(
            &plan,
            slots,
            2,
            &config(SamplingMode::Argmax, RecordMode::Null),
        );
        assert_eq!(result.assigned, (0..23).collect::<Vec<u32>>(), "G {slots}");
    }
}

#[test]
fn a_pending_refusal_brings_the_next_request_and_the_game_keeps_its_slot() {
    let plan = plan(30);
    let result = play(
        &plan,
        4,
        2,
        &config(
            SamplingMode::Sample {
                truncation_min_ppm: None,
            },
            RecordMode::Full,
        ),
    );
    let mut seen = 0;
    for record in &result.records {
        for (i, choice) in record.choices.iter().enumerate() {
            let Some(text) = &choice.refused else {
                continue;
            };
            seen += 1;
            assert!(text.starts_with("[Unavailable choice]"));
            // The player's own stream holds the error line, then the next request.
            let lines = &record.channels[choice.player.index()];
            let error = lines
                .iter()
                .position(|l| l == &format!("|error|{text}"))
                .unwrap();
            assert!(lines[error + 1].starts_with("|request|"));
            // The seat's next submitted choice answers request_seq + 1 of the same game.
            let next = record.choices[i + 1..]
                .iter()
                .find(|c| c.player == choice.player)
                .unwrap();
            assert_eq!(next.request_seq, choice.request_seq + 1);
            // The recorded request hashes are the channel's `|request|` lines, one each.
            let requests = lines.iter().filter(|l| l.starts_with("|request|")).count();
            assert_eq!(record.request_hashes[choice.player.index()].len(), requests);
        }
        // Each game started once: its plan index appears once among the records.
        assert_eq!(
            result
                .records
                .iter()
                .filter(|r| r.plan_index == record.plan_index)
                .count(),
            1
        );
    }
    assert!(seen > 0);
}

#[test]
fn the_tail_runs_to_the_end_with_few_slots_live() {
    let plan = plan(40);
    let result = play(
        &plan,
        40,
        2,
        &config(SamplingMode::Argmax, RecordMode::Null),
    );
    assert_eq!(result.records.len(), 40);
    assert!(
        result.stats.advances_under_quarter > 0,
        "the last games run alone"
    );
    assert!(result.stats.live_slots < result.stats.total_slots);
}

#[test]
fn a_single_entry_uses_one_slot_and_one_half() {
    let plan = plan(1);
    let result = play(
        &plan,
        4096,
        1,
        &config(SamplingMode::Argmax, RecordMode::Full),
    );
    assert_eq!(result.records.len(), 1);
    assert_eq!(result.assigned, vec![0]);
}

#[test]
fn an_empty_plan_plays_nothing() {
    let result = play(&[], 4, 1, &config(SamplingMode::Argmax, RecordMode::Full));
    assert!(result.records.is_empty());
    assert_eq!(result.stats.games_started, 0);
}

#[test]
fn rows_are_grouped_by_role_and_bucket_and_chunked_by_the_row_count() {
    let plan = plan(10);
    let tiny = [
        Bucket {
            max_candidates: 16,
            rows: 3,
        },
        Bucket {
            max_candidates: 64,
            rows: 3,
        },
        Bucket {
            max_candidates: 384,
            rows: 3,
        },
    ];
    let cfg = Arc::new(Config {
        policy_id: POLICY_ID.to_owned(),
        sampling: SamplingMode::Argmax,
        buckets: tiny.to_vec(),
        record: RecordMode::Null,
        observer: Arc::new(NullObserver),
    });
    let result = run(&pool(2), &cfg, &plan, 10, FakeEngine::new, &mut FakePolicy).unwrap();
    for ((role, max), stat) in &result.stats.replays {
        assert!(tiny.iter().any(|b| b.max_candidates == *max));
        assert!(stat.rows <= stat.replays * 3);
        assert_eq!(stat.padding, stat.replays * 3 - stat.rows);
        if *role == Role::Preview {
            assert_eq!(
                *max, 384,
                "{PREVIEW_CANDIDATES} candidates need the widest bucket"
            );
        } else {
            assert!(*max <= 64);
        }
    }
    // The first Team Preview decisions of all ten games (two seats each, less the scripted ones).
    let preview = result.stats.replays[&(Role::Preview, 384)];
    assert_eq!(
        preview.rows,
        plan.iter()
            .map(|e| e.seats.iter().filter(|s| **s == SeatKind::Policy).count() as u64)
            .sum::<u64>()
    );
}

#[test]
fn a_request_wider_than_every_bucket_fails_the_attempt() {
    let cfg = Arc::new(Config {
        policy_id: POLICY_ID.to_owned(),
        sampling: SamplingMode::Argmax,
        buckets: vec![Bucket {
            max_candidates: 16,
            rows: 4,
        }],
        record: RecordMode::Null,
        observer: Arc::new(NullObserver),
    });
    let err = run(
        &pool(1),
        &cfg,
        &plan(3),
        3,
        FakeEngine::new,
        &mut FakePolicy,
    )
    .unwrap_err();
    assert_eq!(
        err,
        AttemptError::NoBucket {
            candidates: PREVIEW_CANDIDATES
        }
    );
}

struct Broken(fn(&mut [f32]));

impl Policy for Broken {
    fn infer(&mut self, _replay: &Replay<'_>, out: &mut [f32]) -> Result<(), PolicyError> {
        out.fill(0.5);
        (self.0)(out);
        Ok(())
    }
}

#[test]
fn invalid_probabilities_fail_the_attempt_not_a_game() {
    let cfg = config(
        SamplingMode::Sample {
            truncation_min_ppm: None,
        },
        RecordMode::Null,
    );
    for broken in [
        (|out: &mut [f32]| out[0] = f32::NAN) as fn(&mut [f32]),
        |out| out[1] = -1.0,
        |out| out.fill(0.0),
    ] {
        let err = run(
            &pool(2),
            &cfg,
            &plan(6),
            6,
            FakeEngine::new,
            &mut Broken(broken),
        )
        .unwrap_err();
        assert!(matches!(err, AttemptError::Sampler(_)), "{err}");
    }
}

struct Failing;

impl Policy for Failing {
    fn infer(&mut self, _replay: &Replay<'_>, _out: &mut [f32]) -> Result<(), PolicyError> {
        Err(PolicyError("cuda".into()))
    }
}

#[test]
fn a_policy_failure_fails_the_attempt() {
    let cfg = config(SamplingMode::Argmax, RecordMode::Null);
    let err = run(&pool(1), &cfg, &plan(4), 4, FakeEngine::new, &mut Failing).unwrap_err();
    assert_eq!(err.to_string(), "policy: cuda");
}

struct Wrong;

impl Observer for Wrong {
    fn digest(&self, request: &Request, seat: Player) -> String {
        format!(
            "{}:{seat:?}:{}",
            request.request_seq,
            request.candidates.len()
        )
    }
}

#[test]
fn the_observer_digest_is_recorded_per_policy_decision() {
    let cfg = Arc::new(Config {
        policy_id: POLICY_ID.to_owned(),
        sampling: SamplingMode::Argmax,
        buckets: DEFAULT_BUCKETS.to_vec(),
        record: RecordMode::Null,
        observer: Arc::new(Wrong),
    });
    let result = run(
        &pool(1),
        &cfg,
        &plan(2),
        2,
        FakeEngine::new,
        &mut NullPolicy,
    )
    .unwrap();
    let first = &result.records[0].decisions[0];
    assert_eq!(
        first.tensor_sha256,
        format!("1:{:?}:{PREVIEW_CANDIDATES}", first.player)
    );
    // Null record mode: no channels and no request hashes.
    assert!(result.records.iter().all(
        |r| r.channels.iter().all(Vec::is_empty) && r.request_hashes.iter().all(Vec::is_empty)
    ));
}

#[test]
fn scripted_seats_play_the_actor_rule_inline_with_no_row() {
    let scripted = SeatKind::Scripted(Scripted::ActorRule);
    let plan = vec![entry(0, [scripted, scripted])];
    let result = play(&plan, 2, 1, &config(SamplingMode::Argmax, RecordMode::Full));
    let record = &result.records[0];
    assert!(record.decisions.is_empty());
    assert!(result.stats.replays.is_empty());
    assert_eq!(result.stats.policy_decisions, 0);
    // The first Team Preview choice is the first candidate (none is pending there).
    assert_eq!(record.choices[0].choice, "team 0");
}

#[test]
fn advance_wait_and_apply_are_the_asynchronous_api() {
    let cfg = config(SamplingMode::Argmax, RecordMode::Full);
    // Entries 0 and 2 are self-play: four Team Preview rows.
    let plan = [plan(3)[0].clone(), plan(3)[2].clone()];
    let pool = pool(2);
    let half = Half::new(FakeEngine::new(2), cfg, 2);
    let starts = half
        .free_slots()
        .into_iter()
        .zip(plan.iter().cloned())
        .collect();
    let handle = half.advance(&pool, starts);
    let mut half = handle.wait().unwrap();
    assert_eq!((half.live(), half.free_slots().len()), (2, 0));
    assert_eq!(half.stats().games_started, 2);
    let replays = half.replays();
    assert_eq!(
        replays.len(),
        1,
        "every row is a Team Preview row of the widest bucket"
    );
    assert_eq!(
        replays[0].rows.iter().map(|r| r.slot).collect::<Vec<_>>(),
        vec![0, 0, 1, 1]
    );
    assert_eq!(half.row_count(), 4);
    assert_eq!(half.answer_len(), 4 * PREVIEW_CANDIDATES);
    // A buffer of the wrong size is refused and nothing is submitted.
    let bad = half.apply(&pool, vec![0.0; 3]).wait().err().unwrap();
    assert_eq!(
        bad,
        AttemptError::BadAnswer {
            want: 4 * PREVIEW_CANDIDATES,
            got: 3
        }
    );
    // Rebuild and answer properly: argmax of a uniform row is its first candidate.
    let half2 = Half::new(
        FakeEngine::new(2),
        config(SamplingMode::Argmax, RecordMode::Full),
        2,
    );
    let starts = half2
        .free_slots()
        .into_iter()
        .zip(plan.iter().cloned())
        .collect();
    let half2 = half2.advance(&pool, starts).wait().unwrap();
    let uniform = vec![1.0 / 360.0_f32; half2.answer_len()];
    half = half2.apply(&pool, uniform).wait().unwrap();
    assert_eq!(
        half.row_count(),
        0,
        "answered rows are cleared until the next advance"
    );
    assert!(half.take_finished().is_empty());
    let half = half.advance(&pool, Vec::new()).wait().unwrap();
    assert!(half.row_count() > 0, "the next requests are parked");
}

struct Panicking;

impl Engine for Panicking {
    fn start(&mut self, _starts: &[Start<'_>]) -> Result<(), areneon_loop::engine::EngineError> {
        panic!("boom")
    }
    fn pending(&self) -> Vec<(Slot, Player)> {
        Vec::new()
    }
    fn requests(
        &mut self,
        _which: &[(Slot, Player)],
    ) -> Result<Vec<Request>, areneon_loop::engine::EngineError> {
        Ok(Vec::new())
    }
    fn choose(
        &mut self,
        _picks: &[(Slot, Player, usize)],
    ) -> Result<Vec<areneon_loop::engine::Picked>, areneon_loop::engine::EngineError> {
        Ok(Vec::new())
    }
    fn outcome(&self, _slot: Slot) -> Option<areneon_loop::engine::Outcome> {
        None
    }
    fn channel(
        &mut self,
        _slot: Slot,
        _seat: Player,
    ) -> Result<areneon_loop::engine::Channel, areneon_loop::engine::EngineError> {
        Ok(areneon_loop::engine::Channel::default())
    }
}

#[test]
fn a_panic_in_a_job_fails_the_attempt() {
    let cfg = config(SamplingMode::Argmax, RecordMode::Null);
    let err = run(&pool(1), &cfg, &plan(2), 2, |_| Panicking, &mut NullPolicy).unwrap_err();
    assert_eq!(err, AttemptError::Panic);
}

/// A live game with nothing to answer is an engine defect, not a hang.
struct Silent(FakeEngine);

impl Engine for Silent {
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), areneon_loop::engine::EngineError> {
        self.0.start(starts)
    }
    fn pending(&self) -> Vec<(Slot, Player)> {
        Vec::new()
    }
    fn requests(
        &mut self,
        which: &[(Slot, Player)],
    ) -> Result<Vec<Request>, areneon_loop::engine::EngineError> {
        self.0.requests(which)
    }
    fn choose(
        &mut self,
        picks: &[(Slot, Player, usize)],
    ) -> Result<Vec<areneon_loop::engine::Picked>, areneon_loop::engine::EngineError> {
        self.0.choose(picks)
    }
    fn outcome(&self, slot: Slot) -> Option<areneon_loop::engine::Outcome> {
        self.0.outcome(slot)
    }
    fn channel(
        &mut self,
        slot: Slot,
        seat: Player,
    ) -> Result<areneon_loop::engine::Channel, areneon_loop::engine::EngineError> {
        self.0.channel(slot, seat)
    }
}

#[test]
fn a_live_game_with_no_decision_stalls_the_attempt() {
    let cfg = config(SamplingMode::Argmax, RecordMode::Null);
    let err = run(
        &pool(1),
        &cfg,
        &plan(2),
        2,
        |n| Silent(FakeEngine::new(n)),
        &mut NullPolicy,
    )
    .unwrap_err();
    assert_eq!(err, AttemptError::Stalled);
}

#[test]
fn engine_errors_surface_as_attempt_errors() {
    let mut engine = FakeEngine::new(1);
    assert!(
        engine
            .start(&[Start {
                slot: 3,
                entry: &plan(1)[0]
            }])
            .is_err()
    );
    assert!(engine.requests(&[(0, Player::P1)]).is_err());
    assert!(engine.choose(&[(0, Player::P1, 0)]).is_err());
    assert!(engine.channel(0, Player::P1).is_err());
    assert_eq!(engine.outcome(7), None);
    let e = plan(1);
    engine
        .start(&[Start {
            slot: 0,
            entry: &e[0],
        }])
        .unwrap();
    assert!(engine.choose(&[(0, Player::P1, 9999)]).is_err());
    engine.choose(&[(0, Player::P1, 0)]).unwrap();
    assert!(
        engine.choose(&[(0, Player::P1, 0)]).is_err(),
        "a seat that has chosen is not choosing"
    );
    assert_eq!(
        AttemptError::from(areneon_loop::engine::EngineError("x".into())).to_string(),
        "engine: x"
    );
}

struct Short(FakeEngine, bool);

impl Engine for Short {
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), areneon_loop::engine::EngineError> {
        self.0.start(starts)
    }
    fn pending(&self) -> Vec<(Slot, Player)> {
        self.0.pending()
    }
    fn requests(
        &mut self,
        which: &[(Slot, Player)],
    ) -> Result<Vec<Request>, areneon_loop::engine::EngineError> {
        let mut r = self.0.requests(which)?;
        if self.1 {
            r.pop();
        }
        Ok(r)
    }
    fn choose(
        &mut self,
        picks: &[(Slot, Player, usize)],
    ) -> Result<Vec<areneon_loop::engine::Picked>, areneon_loop::engine::EngineError> {
        let mut r = self.0.choose(picks)?;
        if !self.1 {
            r.pop();
        }
        Ok(r)
    }
    fn outcome(&self, slot: Slot) -> Option<areneon_loop::engine::Outcome> {
        self.0.outcome(slot)
    }
    fn channel(
        &mut self,
        slot: Slot,
        seat: Player,
    ) -> Result<areneon_loop::engine::Channel, areneon_loop::engine::EngineError> {
        self.0.channel(slot, seat)
    }
}

#[test]
fn a_short_engine_reply_fails_the_attempt() {
    let cfg = config(SamplingMode::Argmax, RecordMode::Null);
    for short_requests in [true, false] {
        let err = run(
            &pool(1),
            &cfg,
            &plan(2),
            2,
            |n| Short(FakeEngine::new(n), short_requests),
            &mut NullPolicy,
        )
        .unwrap_err();
        assert!(matches!(err, AttemptError::ShortReply { .. }), "{err}");
    }
}

struct Panics;

impl Policy for Panics {
    fn infer(&mut self, _replay: &Replay<'_>, _out: &mut [f32]) -> Result<(), PolicyError> {
        panic!("cuda")
    }
}

#[test]
fn a_policy_panic_fails_the_attempt() {
    let cfg = config(SamplingMode::Argmax, RecordMode::Null);
    let err = run(&pool(1), &cfg, &plan(2), 2, FakeEngine::new, &mut Panics).unwrap_err();
    assert!(matches!(err, AttemptError::Policy(_)));
}

#[test]
fn a_random_legal_seat_equals_the_sequential_reference() {
    let plan = random_plan(40);
    for mode in [
        SamplingMode::Argmax,
        SamplingMode::Sample {
            truncation_min_ppm: None,
        },
    ] {
        let result = play(&plan, 8, 3, &config(mode, RecordMode::Full));
        let want: Vec<NativeGameRecord> = plan.iter().map(|e| reference_game(e, mode)).collect();
        assert_eq!(bytes(&result.records), bytes(&want));
    }
}

#[test]
fn random_legal_records_are_byte_identical_for_any_slot_and_thread_count() {
    let plan = random_plan(37);
    let cfg = config(
        SamplingMode::Sample {
            truncation_min_ppm: None,
        },
        RecordMode::Full,
    );
    let first = bytes(&play(&plan, 64, 1, &cfg).records);
    for slots in [1, 3, 16, 37] {
        for threads in [1, 2, 5] {
            assert_eq!(
                bytes(&play(&plan, slots, threads, &cfg).records),
                first,
                "G {slots}, {threads} threads"
            );
        }
    }
}

#[test]
fn a_random_legal_seat_plays_different_choices_than_the_actor_rule() {
    // Not a degenerate stream: over the plan the seats differ from the first-candidate rule somewhere.
    let random = bytes(
        &play(
            &random_plan(20),
            4,
            2,
            &config(SamplingMode::Argmax, RecordMode::Full),
        )
        .records,
    );
    let rule: Vec<_> = random_plan(20)
        .iter()
        .map(|e| {
            let mut e = (**e).clone();
            e.seats = e.seats.map(|s| match s {
                SeatKind::Scripted(_) => SeatKind::Scripted(Scripted::ActorRule),
                SeatKind::Policy => SeatKind::Policy,
                SeatKind::DamageAware => SeatKind::DamageAware,
            });
            Arc::new(e)
        })
        .collect();
    let ruled = bytes(&play(&rule, 4, 2, &config(SamplingMode::Argmax, RecordMode::Full)).records);
    assert_ne!(random, ruled);
}

/// A refusal only follows a pick from an all-pending pool (a non-pending candidate is never refused), and the
/// engine's next request lists the candidates without the refused one. The second pick must draw from the
/// state the first one left (`wave.rs` keeps it in the game), never from the seed again.
#[test]
fn a_refused_pick_draws_again_from_the_carried_state() {
    let candidate = |id: usize| areneon_loop::engine::Candidate {
        choice: format!("move {id}"),
        pending: true,
    };
    let mut distinct = 0;
    for seed in 0..64_u32 {
        let actor = Scripted::RandomLegal { seed };
        let mut state = actor.initial_state();
        let first_list: Vec<_> = (0..5).map(candidate).collect();
        let first = actor.choose(&first_list, &mut state).unwrap();
        let (value, after_first) = areneon_loop::plan::random_below(5, seed);
        assert_eq!((first, state), (value as usize, after_first));
        // The refused candidate is gone from the re-request; the draw continues from the carried state.
        let second_list: Vec<_> = (0..5).filter(|id| *id != first).map(candidate).collect();
        let second = actor.choose(&second_list, &mut state).unwrap();
        let (value, after_second) = areneon_loop::plan::random_below(4, after_first);
        assert_eq!((second, state), (value as usize, after_second));
        // A restart from the seed would give another index for some seeds.
        let (again, _) = areneon_loop::plan::random_below(4, seed);
        distinct += usize::from(again as usize != second);
    }
    assert!(
        distinct > 0,
        "the carried state differs from a reseeded draw"
    );
}

#[test]
fn phase_timers_are_positive_after_a_run_on_the_fake_engine() {
    let cfg = config(SamplingMode::Argmax, RecordMode::Full);
    let stats = play(&plan(20), 8, 2, &cfg).stats;
    assert!(stats.engine_ns > 0, "engine");
    assert!(stats.reducer_encoder_ns > 0, "reducer_encoder");
    assert!(stats.sampler_ns > 0, "sampler");
    assert_eq!(stats.sheet_build_ns, 0, "no row reads a sheet");
}

#[test]
fn phase_timers_merge_across_both_halves() {
    use areneon_loop::wave::Stats;
    let mut a = Stats {
        engine_ns: 5,
        reducer_encoder_ns: 7,
        sampler_ns: 11,
        sheet_build_ns: 13,
        ..Stats::default()
    };
    let b = Stats {
        engine_ns: 1,
        reducer_encoder_ns: 2,
        sampler_ns: 3,
        sheet_build_ns: 4,
        ..Stats::default()
    };
    a.merge(&b);
    assert_eq!(
        (
            a.engine_ns,
            a.reducer_encoder_ns,
            a.sampler_ns,
            a.sheet_build_ns
        ),
        (6, 9, 14, 17)
    );
    let max = Stats {
        engine_ns: u64::MAX,
        ..Stats::default()
    };
    a.merge(&max);
    assert_eq!(a.engine_ns, u64::MAX);
    // A run reports the merged totals of its halves.
    let cfg = config(SamplingMode::Argmax, RecordMode::Full);
    let both = play(&plan(12), 4, 2, &cfg).stats;
    assert!(both.engine_ns > 0 && both.sampler_ns > 0 && both.reducer_encoder_ns > 0);
}

#[test]
fn timing_never_changes_the_record_bytes() {
    let mode = SamplingMode::Sample {
        truncation_min_ppm: None,
    };
    let cfg = config(mode, RecordMode::Full);
    let plan = plan(25);
    let want: Vec<NativeGameRecord> = plan.iter().map(|e| reference_game(e, mode)).collect();
    let want = bytes(&want);
    for threads in [1, 2, 5] {
        assert_eq!(
            bytes(&play(&plan, 6, threads, &cfg).records),
            want,
            "{threads} threads"
        );
    }
}

/// A writer whose bytes the test reads back, failing once `good` writes were made when it has a limit.
#[derive(Clone, Default)]
struct Sidecar {
    bytes: Arc<std::sync::Mutex<Vec<u8>>>,
    good: Option<Arc<std::sync::atomic::AtomicUsize>>,
}

impl std::io::Write for Sidecar {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if let Some(good) = &self.good {
            let left = good.load(std::sync::atomic::Ordering::SeqCst);
            if left == 0 {
                return Err(std::io::Error::other("full"));
            }
            good.store(left - 1, std::sync::atomic::Ordering::SeqCst);
        }
        self.bytes.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn config_leaving(sampling: SamplingMode, out: &Sidecar) -> Arc<Config> {
    let sink = areneon_loop::priors::PriorsSink::new(Box::new(out.clone())).unwrap();
    Arc::new(Config {
        policy_id: POLICY_ID.to_owned(),
        sampling,
        buckets: DEFAULT_BUCKETS.to_vec(),
        record: RecordMode::Full,
        observer: Arc::new(areneon_loop::priors::Priored::new(
            Arc::new(NullObserver),
            sink,
        )),
    })
}

#[test]
fn the_played_priors_are_left_for_each_policy_decision_and_change_nothing_else() {
    let sampling = SamplingMode::Sample {
        truncation_min_ppm: None,
    };
    let games = plan(3);
    let out = Sidecar::default();
    let leaving = play(&games, 3, 2, &config_leaving(sampling, &out));
    // The records and the draws are what they are with no sidecar at all.
    let plain = play(&games, 3, 2, &config(sampling, RecordMode::Full));
    assert_eq!(bytes(&leaving.records), bytes(&plain.records));
    // Fewer decisions than the keeper's floor: one line for each, in the closed format.
    assert!(leaving.stats.policy_decisions <= 512);
    let text = String::from_utf8(out.bytes.lock().unwrap().clone()).unwrap();
    let mut lines = text.lines();
    assert_eq!(lines.next(), Some(r#"{"format":"native-priors/1"}"#));
    let written: Vec<serde_json::Value> = lines
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(written.len() as u64, leaving.stats.policy_decisions);
    for record in &leaving.records {
        for decision in &record.decisions {
            let line = written
                .iter()
                .find(|l| {
                    l["game"] == record.plan_index
                        && l["player"] == decision.player.wire()
                        && l["request_seq"] == decision.request_seq
                })
                .expect("a line for the decision");
            let ppm: Vec<u64> = line["prior_ppm"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| p.as_u64().unwrap())
                .collect();
            assert!(!ppm.is_empty());
            // The policy's probabilities for its candidates, in whole ppm.
            let sum: u64 = ppm.iter().sum();
            assert!(sum.abs_diff(1_000_000) <= ppm.len() as u64, "{sum}");
        }
    }
}

#[test]
fn a_sidecar_that_cannot_be_written_fails_the_attempt() {
    let out = Sidecar {
        good: Some(Arc::new(std::sync::atomic::AtomicUsize::new(1))),
        ..Sidecar::default()
    };
    let cfg = config_leaving(SamplingMode::Argmax, &out);
    let err = run(
        &pool(1),
        &cfg,
        &plan(4),
        4,
        FakeEngine::new,
        &mut FakePolicy,
    )
    .unwrap_err();
    assert!(matches!(err, AttemptError::Priors(_)), "{err}");
    assert_eq!(err.to_string(), "played priors: the file cannot be written");
}
