//! The play host over the real Ninjask engine through the extension's own setup (`core::Setup`): the whole plan is
//! played in the order the Python loop uses, the records are branded (validated channels, request hashes), the
//! run is deterministic, and the answer buffer of a half-wave keeps one address from `buffer` to `answers`.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use areneon_loop::engine::{Channel, Engine, EngineError, Outcome, Picked, Request, Slot, Start};
use areneon_loop::host::run_with_policy;
use areneon_loop::plan::{PlanEntry, SeatKind};
use areneon_loop::policy::NullPolicy;
use areneon_loop::sampler::Player;
use areneon_loop_ninjask::NinjaskEngine;
use areneon_loop_py::core::{PlanRow, Setup, stats_pairs};
use ninjask::Dex;

fn plan(games: u32, pool: usize) -> Vec<PlanRow> {
    (0..games)
        .map(|i| {
            let (a, b) = (i as usize % pool, (i as usize + 1) % pool);
            let seats = if i % 3 == 2 { [0, 1] } else { [0, 0] };
            entry(i, [a, b], seats, None)
        })
        .collect()
}

fn entry(i: u32, teams: [usize; 2], seats: [u8; 2], baseline_seed: Option<u32>) -> PlanRow {
    let [a, b] = teams;
    (
        i,
        common::seed(i),
        0,
        format!("ledger-{i}"),
        [a, b],
        [format!("team-{a}"), format!("team-{b}")],
        seats,
        baseline_seed,
    )
}

/// Every game is random-legal against random-legal, the stream of each from `seed_base + game`.
fn random_plan(games: u32, pool: usize, seed_base: u32) -> Vec<PlanRow> {
    (0..games)
        .map(|i| {
            let (a, b) = (i as usize % pool, (i as usize + 1) % pool);
            entry(i, [a, b], [2, 2], Some(seed_base + i))
        })
        .collect()
}

fn setup(inputs: &common::Inputs, games: u32, record: &str) -> Setup {
    Setup {
        priors_dir: None,
        dex_path: inputs.dex_path.clone(),
        teams: inputs.teams.clone(),
        plan: plan(games, inputs.teams.len()),
        slots: 4,
        threads: 2,
        max_turns: 100,
        policy_id: "policy:test".to_owned(),
        record: record.to_owned(),
        argmax: true,
        truncation_min_ppm: None,
        buckets: None,
        encoder: None,
    }
}

fn play_random(
    inputs: &common::Inputs,
    games: u32,
    seed_base: u32,
) -> (Vec<String>, Vec<(&'static str, u64)>) {
    let mut host = Setup {
        plan: random_plan(games, inputs.teams.len(), seed_base),
        ..setup(inputs, games, "closed")
    }
    .build()
    .unwrap();
    let records = run_with_policy(&mut host, &mut NullPolicy).unwrap();
    let records = records.iter().map(|r| r.to_json().jcs()).collect();
    (records, stats_pairs(host.stats()))
}

fn play(inputs: &common::Inputs, games: u32, record: &str) -> Vec<String> {
    let mut host = setup(inputs, games, record).build().unwrap();
    let records = run_with_policy(&mut host, &mut NullPolicy).unwrap();
    records.iter().map(|r| r.to_json().jcs()).collect()
}

#[test]
fn a_branded_plan_is_played_to_validated_records_deterministically() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    let first = play(&inputs, 6, "closed");
    assert_eq!(first.len(), 6);
    for (i, record) in first.iter().enumerate() {
        let json: serde_like::Probe = serde_like::probe(record);
        assert_eq!(json.plan_index, i, "records come back in plan order");
        assert!(json.has_channel_lines, "a branded record carries channels");
        assert!(
            json.has_request_hashes,
            "and the validator's request hashes"
        );
    }
    assert_eq!(first, play(&inputs, 6, "closed"), "same plan, same bytes");
}

#[test]
fn a_host_with_a_priors_directory_leaves_its_played_priors_and_changes_no_record() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("areneon-host-priors-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut host = Setup {
        priors_dir: Some(dir.to_string_lossy().into_owned()),
        ..setup(&inputs, 3, "closed")
    }
    .build()
    .unwrap();
    let records = run_with_policy(&mut host, &mut NullPolicy).unwrap();
    let with: Vec<String> = records.iter().map(|r| r.to_json().jcs()).collect();
    assert_eq!(
        with,
        play(&inputs, 3, "closed"),
        "the sidecar changes no byte"
    );
    let mut files = std::fs::read_dir(&dir).unwrap();
    let file = files.next().expect("the host's file").unwrap().path();
    assert!(files.next().is_none(), "one file for the one host");
    let text = std::fs::read_to_string(file).unwrap();
    let mut lines = text.lines();
    assert_eq!(lines.next(), Some(r#"{"format":"native-priors/1"}"#));
    let decisions = stats_pairs(host.stats())
        .iter()
        .find(|(n, _)| *n == "policy_decisions")
        .map(|(_, v)| *v)
        .unwrap();
    let written: Vec<serde_json::Value> = lines.map(|l| serde_json::from_str(l).unwrap()).collect();
    assert!(decisions > 0);
    // Under the keeper's floor every decision is written, with one probability per candidate summing to one.
    assert!(if decisions <= 512 {
        written.len() as u64 == decisions
    } else {
        written.len() >= 512
    });
    for line in &written {
        let ppm: u64 = line["prior_ppm"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_u64().unwrap())
            .sum();
        assert!(ppm.abs_diff(1_000_000) <= line["prior_ppm"].as_array().unwrap().len() as u64);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn seat_code_two_plays_legal_choices_deterministically_from_its_seed() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    let (first, stats) = play_random(&inputs, 6, 1000);
    assert_eq!(first.len(), 6, "every game of random-legal seats ends");
    assert_eq!(
        first,
        play_random(&inputs, 6, 1000).0,
        "same seeds, same bytes"
    );
    assert_ne!(
        first,
        play_random(&inputs, 6, 2000).0,
        "another seed plays another game"
    );
    let get = |name: &str| stats.iter().find(|(n, _)| *n == name).map(|(_, v)| *v);
    assert_eq!(get("policy_decisions"), Some(0), "no seat asks the policy");
    assert!(get("scripted_decisions").unwrap() > 0);
    assert_eq!(get("games_finished"), Some(6));
}

#[test]
fn the_setups_max_turns_stops_a_game() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    let turns = |max_turns: u32| -> Vec<u32> {
        let mut host = Setup {
            plan: random_plan(6, inputs.teams.len(), 1000),
            max_turns,
            ..setup(&inputs, 6, "closed")
        }
        .build()
        .unwrap();
        let records = run_with_policy(&mut host, &mut NullPolicy).unwrap();
        records.iter().map(|r| r.turns).collect()
    };
    let short = turns(3);
    assert_eq!(short.len(), 6, "every game ends");
    assert!(short.iter().all(|t| *t <= 3), "{short:?}");
    assert!(
        turns(100).iter().any(|t| *t > 3),
        "the same plan plays past turn 3 under the default limit"
    );
}

/// The requests of a seat's channel, in order, each as `true` when it is a wait request.
fn waits_of(record: &serde_json::Value, player: &str) -> Vec<bool> {
    record["channels"][player]
        .as_array()
        .expect("a branded record carries channels")
        .iter()
        .filter_map(|line| line.as_str()?.strip_prefix("|request|"))
        .map(|body| {
            let request: serde_json::Value = serde_json::from_str(body).expect("a request is JSON");
            request["wait"] == true
        })
        .collect()
}

#[test]
fn a_recorded_request_seq_is_the_channels_numbering_after_a_wait_request() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    let (records, _) = play_random(&inputs, 12, 31);
    let mut waited = 0;
    for text in &records {
        let record: serde_json::Value = serde_json::from_str(text).unwrap();
        for player in ["p1", "p2"] {
            let waits = waits_of(&record, player);
            waited += waits.iter().filter(|w| **w).count();
            for choice in record["choices"].as_array().unwrap() {
                if choice["player"] != player {
                    continue;
                }
                let seq = usize::try_from(choice["request_seq"].as_u64().unwrap()).unwrap();
                // The request a choice answers is the seat's seq-th request line, and a wait request is answered by nothing.
                assert!(
                    (1..=waits.len()).contains(&seq) && !waits[seq - 1],
                    "a choice of {player} names request {seq} of {}: a wait or none",
                    waits.len()
                );
            }
        }
    }
    assert!(
        waited > 0,
        "the games hold a seat that waited, or the check proves nothing"
    );
}

#[test]
fn stats_carry_the_phase_timers_in_nanoseconds() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    let (_, stats) = play_random(&inputs, 4, 7);
    let names: Vec<&str> = stats.iter().map(|(n, _)| *n).collect();
    for timer in ["engine_ns", "reducer_encoder_ns", "sampler_ns"] {
        assert!(names.contains(&timer), "{timer} is a stats field");
    }
    let engine = stats.iter().find(|(n, _)| *n == "engine_ns").unwrap().1;
    assert!(engine > 0, "the engine's work is timed");
}

#[test]
fn a_seat_two_without_a_seed_or_a_seed_without_a_seat_two_is_refused() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    for plan in [
        vec![entry(0, [0, 1], [0, 2], None)],
        vec![entry(0, [0, 1], [0, 1], Some(3))],
    ] {
        let setup = Setup {
            plan,
            ..setup(&inputs, 1, "closed")
        };
        let refusal = setup.build().err().expect("a setup error").to_string();
        assert!(refusal.contains("exactly when a seat is 2"), "{refusal}");
    }
}

#[test]
fn a_null_record_carries_no_channels() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    let records = play(&inputs, 3, "null");
    assert_eq!(records.len(), 3);
    for record in &records {
        assert!(!serde_like::probe(record).has_channel_lines);
    }
}

#[test]
fn the_answer_buffer_keeps_one_address() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    let mut host = setup(&inputs, 4, "closed").build().unwrap();
    let before = host.buffer(0).unwrap();
    assert!(before.address != 0 && before.capacity > 0);
    assert!(host.advance(0).unwrap());
    let waited = host.wait(0).unwrap();
    assert!(waited.rows > 0, "the first step parks rows");
    let rows = host.rows(0).unwrap();
    assert_eq!(rows.len(), waited.rows);
    assert_eq!(
        rows.iter().map(|r| r.candidates).sum::<usize>(),
        waited.answer_len
    );
    let answers = host.answers(0).unwrap();
    assert_eq!(answers.len(), waited.answer_len);
    assert_eq!(answers.as_ptr() as usize, before.address);
    assert_eq!(host.buffer(0).unwrap(), before);
    // a call that does not fit the state is a typed error, and the half-wave stays parked
    assert!(host.advance(0).is_err());
    assert!(host.rows(0).is_ok());
}

/// A reader of the few keys the tests need from a record's JSON text, without a JSON dependency: the records are
/// JCS (sorted keys, no spaces), so a key is found by its quoted name.
mod serde_like {
    pub struct Probe {
        pub plan_index: usize,
        pub has_channel_lines: bool,
        pub has_request_hashes: bool,
    }

    fn after<'a>(text: &'a str, key: &str) -> &'a str {
        let at = text
            .find(&format!("\"{key}\":"))
            .expect("a key of the record");
        &text[at + key.len() + 3..]
    }

    pub fn probe(text: &str) -> Probe {
        let digits: String = after(text, "plan_index")
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        let non_empty = |key: &str| {
            let rest = after(text, key);
            // `{"p1":[...],"p2":[...]}`: a seat holds a line when its list is not `[]`
            !rest.starts_with("{\"p1\":[],\"p2\":[]}")
        };
        Probe {
            plan_index: digits.parse().expect("a plan index"),
            has_channel_lines: non_empty("channels"),
            has_request_hashes: non_empty("request_hashes"),
        }
    }
}

/// An engine that counts the calls it forwards, to the engine it wraps and nothing else.
struct Counting<E> {
    inner: E,
    calls: Arc<AtomicU64>,
}

impl<E: Engine> Engine for Counting<E> {
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), EngineError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.inner.start(starts)
    }
    fn pending(&self) -> Vec<(Slot, Player)> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.inner.pending()
    }
    fn requests(&mut self, which: &[(Slot, Player)]) -> Result<Vec<Request>, EngineError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.inner.requests(which)
    }
    fn choose(&mut self, picks: &[(Slot, Player, usize)]) -> Result<Vec<Picked>, EngineError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.inner.choose(picks)
    }
    fn outcome(&self, slot: Slot) -> Option<Outcome> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.inner.outcome(slot)
    }
    fn channel(&mut self, slot: Slot, seat: Player) -> Result<Channel, EngineError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.inner.channel(slot, seat)
    }
}

#[test]
fn a_wrapped_engine_plays_the_same_bytes_as_the_plain_one() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    let calls = Arc::new(AtomicU64::new(0));
    let counter = calls.clone();
    let mut host = setup(&inputs, 6, "closed")
        .build_wrapped(None, move |inner| Counting {
            inner,
            calls: counter.clone(),
        })
        .unwrap();
    let records = run_with_policy(&mut host, &mut NullPolicy).unwrap();
    let wrapped: Vec<String> = records.iter().map(|r| r.to_json().jcs()).collect();
    assert_eq!(
        wrapped,
        play(&inputs, 6, "closed"),
        "a wrapper changes no byte"
    );
    assert!(
        calls.load(Ordering::Relaxed) > 0,
        "every engine call went through the wrapper"
    );
}

fn channel_engine(inputs: &common::Inputs, slots: usize) -> NinjaskEngine {
    let dex = Dex::from_json(&std::fs::read_to_string(&inputs.dex_path).unwrap()).unwrap();
    NinjaskEngine::new(
        Arc::new(dex),
        Arc::new(inputs.teams.clone()),
        slots,
        true,
        100,
    )
    .unwrap()
}

fn plan_entry(index: u32, pool: usize) -> PlanEntry {
    let (a, b) = (index as usize % pool, (index as usize + 1) % pool);
    PlanEntry {
        index,
        seed: common::seed(index),
        attempt: 0,
        ledger_hash: format!("ledger-{index}"),
        team_indices: [a, b],
        team_hashes: [format!("team-{a}"), format!("team-{b}")],
        seats: [SeatKind::Policy, SeatKind::Policy],
    }
}

fn request_lines(lines: &[String]) -> u32 {
    u32::try_from(lines.iter().filter(|l| l.starts_with("|request|")).count()).unwrap()
}

/// What a step's check sees: the engine, the pending decisions and the requests answering them.
type Check<'a> = dyn FnMut(&mut NinjaskEngine, &[(Slot, Player)], &[Request]) + 'a;

/// Plays the slot's game to its end on the first candidate of every request, calling `check` with the engine before each
/// step; returns the number of steps.
fn play_out(engine: &mut NinjaskEngine, check: &mut Check<'_>) -> usize {
    let mut steps = 0;
    loop {
        let pending = engine.pending();
        if pending.is_empty() {
            return steps;
        }
        let requests = engine.requests(&pending).unwrap();
        check(engine, &pending, &requests);
        let picks: Vec<(Slot, Player, usize)> = pending
            .iter()
            .map(|(slot, seat)| (*slot, *seat, 0))
            .collect();
        engine.choose(&picks).unwrap();
        steps += 1;
    }
}

#[test]
fn a_channel_tail_is_the_whole_channel_without_its_prefix_and_never_reads_past_the_end() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    let mut engine = channel_engine(&inputs, 1);
    let entry = plan_entry(0, inputs.teams.len());
    engine
        .start(&[Start {
            slot: 0,
            entry: &entry,
        }])
        .unwrap();
    let mut checked = 0;
    play_out(&mut engine, &mut |engine, _, _| {
        for seat in Player::BOTH {
            let whole = engine.channel(0, seat).unwrap().lines;
            for start in [0, 1, whole.len() / 2, whole.len()] {
                let tail = engine.channel_from(0, seat, start).unwrap();
                assert_eq!(tail.lines, whole[start..], "start {start}");
                assert_eq!(tail.total, whole.len());
            }
            assert!(
                engine.channel_from(0, seat, whole.len() + 1).is_err(),
                "a start past the end is an error, not an empty tail"
            );
            checked += 1;
        }
    });
    assert!(checked > 0, "the game had steps");
}

#[test]
fn request_numbering_is_the_channels_own_across_a_slot_reset() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    let mut engine = channel_engine(&inputs, 1);
    for game in 0..3 {
        let entry = plan_entry(game, inputs.teams.len());
        engine
            .start(&[Start {
                slot: 0,
                entry: &entry,
            }])
            .unwrap();
        let steps = play_out(&mut engine, &mut |engine, pending, requests| {
            for ((slot, seat), request) in pending.iter().zip(requests) {
                // Every request is numbered by the request lines its seat's whole channel holds; a reset game starts from 1.
                let lines = engine.channel(*slot, *seat).unwrap().lines;
                assert_eq!(request.request_seq, request_lines(&lines), "game {game}");
            }
        });
        assert!(steps > 0, "game {game} was played");
    }
}
