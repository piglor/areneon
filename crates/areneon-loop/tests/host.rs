//! The play host (ADR-032 step L3): the exported calls drive the same loop as `wave::run_split`, in the order
//! the Python host uses, with a pinned answer buffer per half-wave and typed state errors.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::sync::Arc;

use areneon_loop::engine::{Channel, Engine, EngineError, Outcome, Picked, Request, Slot, Start};
use areneon_loop::fake::{FakeEngine, FakePolicy};
use areneon_loop::host::{EXPORTS, Host, HostError, run_with_policy};
use areneon_loop::plan::{PlanEntry, Scripted, SeatKind};
use areneon_loop::policy::{
    DEFAULT_BUCKETS, NullObserver, NullPolicy, Policy, PolicyError, Replay,
};
use areneon_loop::record::{NativeGameRecord, OfferedList};
use areneon_loop::sampler::Player;
use areneon_loop::wave::{
    AttemptError, Config, RecordMode, SamplingMode, Skip, SkipCause, run_split,
};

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

fn plan(n: u32) -> Vec<Arc<PlanEntry>> {
    let scripted = SeatKind::Scripted(Scripted::ActorRule);
    (0..n)
        .map(|i| {
            entry(
                i,
                match i % 4 {
                    1 => [SeatKind::Policy, scripted],
                    3 => [scripted, SeatKind::Policy],
                    _ => [SeatKind::Policy, SeatKind::Policy],
                },
            )
        })
        .collect()
}

fn config(sampling: SamplingMode) -> Arc<Config> {
    Arc::new(Config {
        policy_id: "policy:test".to_owned(),
        sampling,
        buckets: DEFAULT_BUCKETS.to_vec(),
        record: RecordMode::Null,
        observer: Arc::new(NullObserver),
    })
}

fn pool(threads: usize) -> Arc<rayon::ThreadPool> {
    Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(16 << 20)
            .build()
            .unwrap(),
    )
}

fn bytes(records: &[NativeGameRecord]) -> Vec<String> {
    records.iter().map(|r| r.to_json().jcs()).collect()
}

fn host(plan: &[Arc<PlanEntry>], slots: usize, cfg: &Arc<Config>) -> Host<FakeEngine> {
    Host::new(pool(3), cfg, plan.to_vec(), slots, FakeEngine::new).unwrap()
}

struct Failing;

impl Policy for Failing {
    fn infer(&mut self, _: &Replay<'_>, _: &mut [f32]) -> Result<(), PolicyError> {
        Err(PolicyError("boom".into()))
    }
}

#[test]
fn the_host_plays_the_same_records_as_the_wave_loop() {
    for mode in [
        SamplingMode::Argmax,
        SamplingMode::Sample {
            truncation_min_ppm: None,
        },
    ] {
        let cfg = config(mode);
        let plan = plan(23);
        let (a, b) = (pool(2), pool(2));
        let reference =
            run_split([&*a, &*b], &cfg, &plan, 9, FakeEngine::new, &mut FakePolicy).unwrap();
        for slots in [1, 2, 5, 9, 64] {
            let mut h = host(&plan, slots, &cfg);
            let records = run_with_policy(&mut h, &mut FakePolicy).unwrap();
            assert_eq!(
                bytes(&records),
                bytes(&reference.records),
                "slots {slots} {mode:?}"
            );
            assert_eq!(h.stats().games_finished, plan.len() as u64, "slots {slots}");
            assert!(
                h.seat_reports().is_empty(),
                "no damage-aware seat is seated"
            );
            assert!(h.stats().policy_decisions > 0);
            assert!(!h.stats().replays.is_empty());
        }
    }
}

#[test]
fn an_empty_plan_retires_at_once_and_a_single_game_leaves_one_half_empty() {
    let cfg = config(SamplingMode::Argmax);
    let mut h = host(&[], 4, &cfg);
    assert!(run_with_policy(&mut h, &mut NullPolicy).unwrap().is_empty());
    let one = plan(1);
    let mut h = host(&one, 4, &cfg);
    assert_eq!(run_with_policy(&mut h, &mut NullPolicy).unwrap().len(), 1);
}

#[test]
fn the_exported_calls_drive_a_game_by_hand_with_a_pinned_buffer() {
    let cfg = config(SamplingMode::Argmax);
    let plan = plan(6);
    let mut h = host(&plan, 4, &cfg);
    let pinned = [h.buffer(0).unwrap(), h.buffer(1).unwrap()];
    assert!(pinned[0].capacity >= 2 * 384 * 2);
    assert_ne!(pinned[0].address, pinned[1].address);
    let mut records = Vec::new();
    let mut parked_rounds = 0;
    let mut retired = [!h.advance(0).unwrap(), !h.advance(1).unwrap()];
    let mut turn = 0;
    // A uniform answer per row is what `NullPolicy` writes: the loop must end with every game recorded.
    while retired != [true, true] {
        let half = turn % 2;
        turn += 1;
        if retired[half] {
            continue;
        }
        let waited = h.wait(half).unwrap();
        records.extend(h.take_records());
        if waited.rows == 0 {
            retired[half] = !h.advance(half).unwrap();
            continue;
        }
        let rows = h.rows(half).unwrap();
        assert_eq!(rows.len(), waited.rows);
        assert_eq!(
            rows.iter().map(|r| r.candidates).sum::<usize>(),
            waited.answer_len
        );
        let buffer = h.answers(half).unwrap();
        assert_eq!(buffer.len(), waited.answer_len);
        for row in &rows {
            #[allow(clippy::cast_precision_loss)]
            let each = 1.0 / row.candidates as f32;
            buffer[row.offset..row.offset + row.candidates].fill(each);
        }
        h.apply(half).unwrap();
        parked_rounds += 1;
        assert_eq!(
            h.buffer(half).unwrap(),
            pinned[half],
            "the buffer never moves"
        );
        assert!(turn <= 10_000, "the host stopped making progress");
    }
    assert!(parked_rounds > 0);
    records.sort_by_key(|r| r.plan_index);
    let mut again = host(&plan, 4, &cfg);
    let reference = run_with_policy(&mut again, &mut NullPolicy).unwrap();
    assert_eq!(bytes(&records), bytes(&reference));
}

#[test]
fn the_answer_buffers_are_whole_pages_that_never_share_a_page_and_never_move() {
    const PAGE: usize = 4096;
    let cfg = config(SamplingMode::Argmax);
    let plan = plan(12);
    let (a, b) = (pool(2), pool(2));
    let reference =
        run_split([&*a, &*b], &cfg, &plan, 6, FakeEngine::new, &mut FakePolicy).unwrap();
    let mut h = host(&plan, 6, &cfg);
    let handles = [h.buffer(0).unwrap(), h.buffer(1).unwrap()];
    for handle in handles {
        assert_eq!(handle.address % PAGE, 0);
        assert_eq!(handle.capacity * 4 % PAGE, 0);
        assert!(handle.capacity > 0);
    }
    let span = |x: areneon_loop::host::BufferHandle| (x.address, x.address + x.capacity * 4);
    let (first, second) = (span(handles[0]), span(handles[1]));
    assert!(
        first.1 <= second.0 || second.1 <= first.0,
        "the halves share a page"
    );
    let records = run_with_policy(&mut h, &mut FakePolicy).unwrap();
    assert_eq!([h.buffer(0).unwrap(), h.buffer(1).unwrap()], handles);
    assert_eq!(bytes(&records), bytes(&reference.records));
}

#[test]
fn calls_out_of_order_are_typed_errors_that_leave_the_half_wave_as_it_was() {
    let cfg = config(SamplingMode::Argmax);
    let plan = plan(4);
    let mut h = host(&plan, 4, &cfg);
    let state = |half, call, state| HostError::State { half, call, state };
    assert_eq!(h.wait(0).unwrap_err(), state(0, "wait", "idle"));
    assert_eq!(h.rows(0).unwrap_err(), state(0, "rows", "idle"));
    assert_eq!(h.answers(0).unwrap_err(), state(0, "answers", "idle"));
    assert_eq!(h.apply(0).unwrap_err(), state(0, "apply", "idle"));
    assert!(h.advance(0).unwrap());
    assert_eq!(h.advance(0).unwrap_err(), state(0, "advance", "advancing"));
    assert_eq!(h.apply(0).unwrap_err(), state(0, "apply", "advancing"));
    // the failed calls did not disturb the submitted job
    let waited = h.wait(0).unwrap();
    assert!(waited.rows > 0);
    assert_eq!(h.advance(0).unwrap_err(), state(0, "advance", "parked"));
    assert_eq!(h.wait(0).unwrap_err(), state(0, "wait", "parked"));
    assert_eq!(h.rows(2).unwrap_err(), HostError::NoHalf(2));
    assert_eq!(h.wait(7).unwrap_err(), HostError::NoHalf(7));
    assert_eq!(h.advance(2).unwrap_err(), HostError::NoHalf(2));
    assert_eq!(h.apply(2).unwrap_err(), HostError::NoHalf(2));
    assert_eq!(h.buffer(2).unwrap_err(), HostError::NoHalf(2));
    assert_eq!(h.answers(2).unwrap_err(), HostError::NoHalf(2));
    assert!(HostError::NoHalf(2).to_string().contains("no half-wave 2"));
    assert!(HostError::Unbranded.to_string().contains("validated"));
    assert!(
        HostError::Buffer {
            want: 5,
            capacity: 2
        }
        .to_string()
        .contains("2 values")
    );
    assert!(
        state(1, "wait", "idle")
            .to_string()
            .contains("wait while idle")
    );
    assert!(
        HostError::Attempt(AttemptError::Stalled)
            .to_string()
            .contains("no decision")
    );
}

#[test]
fn a_retired_half_wave_refuses_calls_and_a_failed_job_ends_the_attempt() {
    let cfg = config(SamplingMode::Argmax);
    // one game: half 1 has no slots and is retired from the start
    let mut h = host(&plan(1), 4, &cfg);
    assert_eq!(
        h.advance(1).unwrap_err(),
        HostError::State {
            half: 1,
            call: "advance",
            state: "retired"
        }
    );
    // a policy that fails: the error is the attempt's, and the parked half-wave stays as it was
    let mut failed = host(&plan(4), 4, &cfg);
    let error = run_with_policy(&mut failed, &mut Failing).unwrap_err();
    assert!(matches!(error, HostError::Attempt(AttemptError::Policy(_))));
    assert_eq!(
        failed.wait(0).unwrap_err(),
        HostError::State {
            half: 0,
            call: "wait",
            state: "parked"
        }
    );
}

#[test]
fn the_export_list_is_the_documented_one() {
    assert_eq!(
        EXPORTS,
        [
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
            "seat_reports"
        ]
    );
}

#[test]
fn a_host_cannot_be_built_to_record_unvalidated_channels() {
    let full = Arc::new(Config {
        policy_id: "policy:test".to_owned(),
        sampling: SamplingMode::Argmax,
        buckets: DEFAULT_BUCKETS.to_vec(),
        record: RecordMode::Full,
        observer: Arc::new(NullObserver),
    });
    let refused = Host::new(pool(1), &full, plan(2), 2, FakeEngine::new).err();
    assert_eq!(refused, Some(HostError::Unbranded));
    // the other two modes are accepted: validated channels, or none at all
    let null = config(SamplingMode::Argmax);
    assert!(Host::new(pool(1), &null, plan(2), 2, FakeEngine::new).is_ok());
}

// ---- a game whose engine refuses a candidate it listed as legal ----

/// The fake engine, which calls the picks of the plan games `targets` invalid from their second request on.
struct Refusing {
    inner: FakeEngine,
    targets: Vec<u32>,
    in_slot: Vec<Option<u32>>,
    asked: Vec<u32>,
}

impl Refusing {
    fn new(slots: usize, targets: &[u32]) -> Self {
        Self {
            inner: FakeEngine::new(slots),
            targets: targets.to_vec(),
            in_slot: vec![None; slots],
            asked: vec![0; slots],
        }
    }
}

impl Engine for Refusing {
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), EngineError> {
        for start in starts {
            self.in_slot[start.slot] = Some(start.entry.index);
            self.asked[start.slot] = 0;
        }
        self.inner.start(starts)
    }
    fn pending(&self) -> Vec<(Slot, Player)> {
        self.inner.pending()
    }
    fn requests(&mut self, which: &[(Slot, Player)]) -> Result<Vec<Request>, EngineError> {
        let requests = self.inner.requests(which)?;
        for ((slot, _), request) in which.iter().zip(&requests) {
            self.asked[*slot] = request.request_seq;
        }
        Ok(requests)
    }
    fn choose(&mut self, picks: &[(Slot, Player, usize)]) -> Result<Vec<Picked>, EngineError> {
        let mut out = Vec::new();
        for pick in picks {
            let target = self.in_slot[pick.0].is_some_and(|game| self.targets.contains(&game));
            if target && self.asked[pick.0] > 1 {
                out.push(Picked {
                    refused: None,
                    invalid: true,
                });
            } else {
                out.extend(self.inner.choose(&[*pick])?);
            }
        }
        Ok(out)
    }
    fn outcome(&self, slot: Slot) -> Option<Outcome> {
        self.inner.outcome(slot)
    }
    fn channel(&mut self, slot: Slot, seat: Player) -> Result<Channel, EngineError> {
        self.inner.channel(slot, seat)
    }
}

fn refusing_host(plan: &[Arc<PlanEntry>], slots: usize, targets: &[u32]) -> Host<Refusing> {
    let cfg = config(SamplingMode::Argmax);
    let targets = targets.to_vec();
    Host::new(pool(3), &cfg, plan.to_vec(), slots, move |n| {
        Refusing::new(n, &targets)
    })
    .unwrap()
}

#[test]
fn a_refused_choice_ends_its_game_alone_and_the_others_play_as_without_it() {
    let plan = plan(9);
    // a game of two policy seats, one with a scripted seat on either side: each way a choice is submitted
    for target in [0, 1, 3, 8] {
        for slots in [1, 2, 5, 9] {
            let mut h = refusing_host(&plan, slots, &[target]).skipping();
            let records = run_with_policy(&mut h, &mut FakePolicy).unwrap();
            assert_eq!(
                h.skipped(),
                vec![Skip {
                    plan_index: target,
                    cause: SkipCause::RefusedChoice
                }],
                "game {target} slots {slots}"
            );
            let others: Vec<_> = plan.iter().filter(|e| e.index != target).cloned().collect();
            let mut without = host(&others, slots, &config(SamplingMode::Argmax));
            let wanted = run_with_policy(&mut without, &mut FakePolicy).unwrap();
            assert_eq!(
                bytes(&records),
                bytes(&wanted),
                "game {target} slots {slots}"
            );
        }
    }
}

#[test]
fn a_refused_choice_leaves_the_way_to_it_and_the_list_it_was_on() {
    let plan = plan(9);
    // a scripted seat answers while the policy's row waits, so it alone is refused; two policy seats answer together
    let seats = [
        (0, vec![Player::P1, Player::P2]),
        (1, vec![Player::P2]),
        (3, vec![Player::P1]),
    ];
    for (target, refused) in seats {
        for slots in [1, 9] {
            let mut h = refusing_host(&plan, slots, &[target]).skipping();
            run_with_policy(&mut h, &mut FakePolicy).unwrap();
            let games = h.refused_games();
            assert_eq!(games.len(), 1);
            let game = &games[0];
            assert_eq!((game.plan_index, game.turn), (target, 1));
            // both seats' answers to Team Preview, and not the refused choice
            assert_eq!(game.choices.len(), 2);
            assert!(game.choices.iter().all(|c| c.request_seq == 1));
            let found: Vec<Player> = game.refusals.iter().map(|r| r.list.player).collect();
            assert_eq!(found, refused, "game {target} slots {slots}");
            for refusal in &game.refusals {
                assert_eq!(refusal.list.request_seq, 2);
                assert!(refusal.list.offered.contains(&refusal.choice));
            }
            assert!(game.forced_lists.is_empty());
        }
    }
    assert!(
        host(&plan, 9, &config(SamplingMode::Argmax))
            .refused_games()
            .is_empty()
    );
}

/// The fake engine, whose second battle request of a seat reads as a forced switch.
struct Switching(FakeEngine);

impl Engine for Switching {
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), EngineError> {
        self.0.start(starts)
    }
    fn pending(&self) -> Vec<(Slot, Player)> {
        self.0.pending()
    }
    fn requests(&mut self, which: &[(Slot, Player)]) -> Result<Vec<Request>, EngineError> {
        let mut requests = self.0.requests(which)?;
        for request in requests.iter_mut().filter(|r| r.request_seq == 3) {
            for candidate in &mut request.candidates {
                candidate.choice = candidate.choice.replace("move", "pass, switch");
            }
        }
        Ok(requests)
    }
    fn choose(&mut self, picks: &[(Slot, Player, usize)]) -> Result<Vec<Picked>, EngineError> {
        self.0.choose(picks)
    }
    fn outcome(&self, slot: Slot) -> Option<Outcome> {
        self.0.outcome(slot)
    }
    fn channel(&mut self, slot: Slot, seat: Player) -> Result<Channel, EngineError> {
        self.0.channel(slot, seat)
    }
}

#[test]
fn a_finished_game_hands_over_the_list_of_each_forced_switch_and_nothing_else_changes() {
    // a policy that does not look at the words of a choice, which the two waves differ in
    let plan = plan(9);
    let cfg = config(SamplingMode::Argmax);
    let mut h = Host::new(pool(3), &cfg, plan.clone(), 5, |n| {
        Switching(FakeEngine::new(n))
    })
    .unwrap();
    let mut records = run_with_policy(&mut h, &mut NullPolicy).unwrap();
    assert!(records.iter().any(|r| !r.forced_lists.is_empty()));
    for record in &mut records {
        let asked: Vec<_> = record
            .choices
            .iter()
            .filter(|c| c.request_seq == 3)
            .collect();
        assert_eq!(record.forced_lists.len(), asked.len());
        for choice in asked {
            let of = |l: &&OfferedList| l.player == choice.player;
            let list = record.forced_lists.iter().find(of).unwrap();
            assert_eq!(list.request_seq, 3);
            assert!(list.offered.contains(&choice.choice));
        }
        record.forced_lists.clear();
        for choice in &mut record.choices {
            choice.choice = choice.choice.replace("pass, switch", "move");
        }
    }
    let mut ordinary = host(&plan, 5, &cfg);
    let wanted = run_with_policy(&mut ordinary, &mut NullPolicy).unwrap();
    assert_eq!(bytes(&records), bytes(&wanted));
}

#[test]
fn a_host_that_may_skip_names_every_refused_choice_and_one_without_the_opt_in_voids_the_attempt() {
    let plan = plan(9);
    let mut h = refusing_host(&plan, 9, &[0, 1]).skipping();
    let records = run_with_policy(&mut h, &mut FakePolicy).unwrap();
    assert_eq!((records.len(), h.skipped().len()), (7, 2));
    let mut h = refusing_host(&plan, 9, &[0]);
    let error = run_with_policy(&mut h, &mut FakePolicy).unwrap_err();
    assert!(
        matches!(&error, HostError::Attempt(AttemptError::Engine(e)) if e.to_string().contains("refused a candidate as invalid")),
        "{error:?}"
    );
    assert!(h.skipped().is_empty());
}

#[test]
fn each_skip_cause_has_its_own_word_and_counter() {
    assert_eq!(
        [
            SkipCause::ReaderCapacity,
            SkipCause::RefusedChoice,
            SkipCause::FeatureRows("a rule".to_owned()),
        ]
        .map(|cause| (cause.word(), cause.counter())),
        [
            ("reader_capacity", Some("reader_capacity_skips")),
            ("refused_choice", Some("refused_choice_skips")),
            ("feature_rows", None),
        ]
    );
}

// ---- half-waves that go on by themselves ----

/// The records of a play, as bytes, and the host after it.
fn played(mut h: Host<FakeEngine>, policy: &mut dyn Policy) -> (Vec<String>, Host<FakeEngine>) {
    let records = run_with_policy(&mut h, policy).unwrap();
    (bytes(&records), h)
}

#[test]
fn any_number_of_games_in_flight_and_of_threads_plays_the_same_records_going_on_or_not() {
    let plan = plan(23);
    for mode in [
        SamplingMode::Argmax,
        SamplingMode::Sample {
            truncation_min_ppm: Some(20_000),
        },
    ] {
        let cfg = config(mode);
        let (reference, _) = played(host(&plan, 1, &cfg), &mut FakePolicy);
        assert_eq!(reference.len(), plan.len());
        // the control: another policy's games are not these, so the comparison can fail
        assert_ne!(
            played(host(&plan, 23, &cfg).going_on(), &mut NullPolicy).0,
            reference
        );
        for threads in [1, 2, 4] {
            for slots in [1, 2, 7, 12, 23, 64] {
                let new = || {
                    Host::new(pool(threads), &cfg, plan.clone(), slots, FakeEngine::new).unwrap()
                };
                let (turns, by_turns) = played(new(), &mut FakePolicy);
                let (on, went_on) = played(new().going_on(), &mut FakePolicy);
                let what = format!("threads {threads} slots {slots} {mode:?}");
                assert_eq!(turns, reference, "{what}");
                assert_eq!(on, reference, "{what}");
                let counted = |h: &Host<FakeEngine>| {
                    let s = h.stats();
                    (s.advances, s.live_slots, s.total_slots, s.policy_decisions)
                };
                assert_eq!(counted(&went_on), counted(&by_turns), "{what}");
            }
        }
    }
}

/// Play `h` until half-wave 0 has been answered once; what the next `wait` on it finds.
fn rows_after_the_first_answer(mut h: Host<FakeEngine>) -> usize {
    assert!(h.advance(0).unwrap());
    assert!(h.wait(0).unwrap().rows > 0);
    for row in h.rows(0).unwrap() {
        #[allow(clippy::cast_precision_loss)]
        let each = 1.0 / row.candidates as f32;
        h.answers(0).unwrap()[row.offset..row.offset + row.candidates].fill(each);
    }
    h.apply(0).unwrap();
    h.wait(0).unwrap().rows
}

#[test]
fn a_half_wave_goes_on_only_when_asked_and_when_no_game_is_left_to_start() {
    let cfg = config(SamplingMode::Argmax);
    let plan = plan(4);
    let alone = || Host::new(pool(1), &cfg, plan[..1].to_vec(), 2, FakeEngine::new).unwrap();
    assert_eq!(rows_after_the_first_answer(alone()), 0);
    assert!(rows_after_the_first_answer(alone().going_on()) > 0);
    // three games still wait for a slot, and the caller's turn decides who has the next one
    let waiting = Host::new(pool(1), &cfg, plan, 1, FakeEngine::new).unwrap();
    assert_eq!(rows_after_the_first_answer(waiting.going_on()), 0);
}

#[test]
fn a_refused_choice_in_a_half_wave_that_goes_on_ends_its_game_alone_or_voids_the_attempt() {
    let plan = plan(9);
    for target in [0, 1, 3, 8] {
        let mut turns = refusing_host(&plan, 9, &[target]).skipping();
        let wanted = run_with_policy(&mut turns, &mut FakePolicy).unwrap();
        let mut on = refusing_host(&plan, 9, &[target]).skipping().going_on();
        let records = run_with_policy(&mut on, &mut FakePolicy).unwrap();
        assert_eq!(bytes(&records), bytes(&wanted), "game {target}");
        assert_eq!(on.skipped(), turns.skipped(), "game {target}");
        // without the opt-in the error of the job comes out of the next wait, and nothing goes on after it
        let mut void = refusing_host(&plan, 9, &[target]).going_on();
        let error = run_with_policy(&mut void, &mut FakePolicy).unwrap_err();
        assert!(
            matches!(error, HostError::Attempt(AttemptError::Engine(_))),
            "{error:?}"
        );
    }
}
