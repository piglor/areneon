//! The per-seat native channel (ADR-032 section 5 item 1): a seat's stream is recorded only through the
//! `PlayerView` validator. Every committed channel is admitted; a channel with a split marker, an opponent's
//! exact hit points, the other seat's request or a line outside the player stream fails the attempt; the
//! unbranded recording mode is the negative control that does not.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::fmt::Write;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use areneon_loop::engine::{Channel, Engine, EngineError, Outcome, Picked, Request, Slot, Start};
use areneon_loop::fake::{FakeEngine, FakePolicy};
use areneon_loop::host::{Host, HostError, run_with_policy};
use areneon_loop::plan::{PlanEntry, SeatKind};
use areneon_loop::policy::{DEFAULT_BUCKETS, NullObserver};
use areneon_loop::sampler::Player;
use areneon_loop::seat_log::{SeatChannel, SeatLogError, admit, seat_of};
use areneon_loop::wave::{AttemptError, Config, RecordMode, SamplingMode, run};
use areneon_observe::corpus::{self, Kind};
use areneon_observe::player_view::{Regime, Rule, ValidatedChannel};
use serde_json::Value;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Both seats' committed channels of every battle file of the channel corpora.
fn corpus_channels() -> Vec<(String, [Value; 2])> {
    let mut out = Vec::new();
    for file in corpus::list(&root()).unwrap() {
        if file.kind != Kind::Channels {
            continue;
        }
        let doc: Value =
            serde_json::from_str(&fs::read_to_string(root().join(&file.path)).unwrap()).unwrap();
        out.push((
            file.path,
            [doc["channels"]["p1"].clone(), doc["channels"]["p2"].clone()],
        ));
    }
    out
}

fn lines_of(log: &Value) -> Vec<String> {
    log["lines"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l.as_str().unwrap().to_owned())
        .collect()
}

fn hex(bytes: &[u8; 32]) -> String {
    bytes.iter().fold(String::new(), |mut out, b| {
        let _ = write!(out, "{b:02x}");
        out
    })
}

#[test]
fn every_committed_channel_is_admitted_with_the_validators_hashes() {
    let mut seen = 0;
    for (path, logs) in corpus_channels() {
        for (player, log) in Player::BOTH.into_iter().zip(&logs) {
            let channel = Channel {
                lines: lines_of(log),
                request_hashes: Vec::new(),
            };
            let seat = admit(player, Regime::Closed, &channel).unwrap_or_else(|e| {
                panic!("{path} {}: {e}", player.wire());
            });
            let batch = ValidatedChannel::validate(log, Regime::Closed).unwrap();
            assert_eq!(seat.lines(), channel.lines, "{path}");
            assert_eq!(seat.seat(), seat_of(player));
            assert_eq!(seat.requests(), batch.requests(), "{path}");
            let want: Vec<String> = batch
                .requests()
                .iter()
                .map(|r| hex(r.request_hash()))
                .collect();
            assert_eq!(seat.request_hashes(), want, "{path}");
            assert_eq!(seat.view().lines(), batch.view().lines());
            seen += 1;
        }
    }
    assert!(seen >= 100, "the corpora shrank: {seen} channels");
}

#[test]
fn a_secret_the_validator_knows_is_refused_at_its_line() {
    let (_, logs) = corpus_channels().remove(0);
    for (player, opponent) in [(Player::P1, "p2a: X"), (Player::P2, "p1a: X")] {
        let base = lines_of(&logs[player.index()]);
        for (planted, rule) in [
            (format!("|-damage|{opponent}|1/200"), Rule::V3),
            ("|split|p1".to_owned(), Rule::V3),
        ] {
            let mut seat = SeatChannel::open(seat_of(player), Regime::Closed);
            for line in &base {
                seat.push(line).unwrap();
            }
            let error = seat.push(&planted).unwrap_err();
            let refusal = match error {
                SeatLogError::Refused(refusal) => refusal,
                other @ SeatLogError::NotAProtocolLine { .. } => panic!("{planted}: {other:?}"),
            };
            assert_eq!((refusal.rule, refusal.line), (rule, Some(base.len())));
        }
    }
}

/// An engine that answers the loop with the fake's games and reports the given channels.
struct Reporting {
    inner: FakeEngine,
    lines: [Vec<String>; 2],
}

impl Engine for Reporting {
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), EngineError> {
        self.inner.start(starts)
    }

    fn pending(&self) -> Vec<(Slot, Player)> {
        self.inner.pending()
    }

    fn requests(&mut self, which: &[(Slot, Player)]) -> Result<Vec<Request>, EngineError> {
        self.inner.requests(which)
    }

    fn choose(&mut self, picks: &[(Slot, Player, usize)]) -> Result<Vec<Picked>, EngineError> {
        self.inner.choose(picks)
    }

    fn outcome(&self, slot: Slot) -> Option<Outcome> {
        self.inner.outcome(slot)
    }

    fn channel(&mut self, _: Slot, seat: Player) -> Result<Channel, EngineError> {
        Ok(Channel {
            lines: self.lines[seat.index()].clone(),
            request_hashes: Vec::new(),
        })
    }
}

type Plant = Box<dyn Fn(&mut [Vec<String>; 2])>;

fn entries(n: u32) -> Vec<Arc<PlanEntry>> {
    (0..n)
        .map(|index| {
            Arc::new(PlanEntry {
                index,
                seed: format!("sodium,{:032x}", u128::from(index) + 1),
                attempt: 0,
                ledger_hash: format!("ledger-{index}"),
                team_indices: [0, 1],
                team_hashes: ["t0".to_owned(), "t1".to_owned()],
                seats: [SeatKind::Policy, SeatKind::Policy],
            })
        })
        .collect()
}

fn play(record: RecordMode, lines: &[Vec<String>; 2]) -> Result<Vec<Vec<String>>, AttemptError> {
    let cfg = Arc::new(Config {
        policy_id: "policy:test".to_owned(),
        sampling: SamplingMode::Argmax,
        buckets: DEFAULT_BUCKETS.to_vec(),
        record,
        observer: Arc::new(NullObserver),
    });
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .stack_size(16 << 20)
        .build()
        .unwrap();
    let lines = lines.clone();
    let result = run(
        &pool,
        &cfg,
        &entries(3),
        3,
        move |n| Reporting {
            inner: FakeEngine::new(n),
            lines: lines.clone(),
        },
        &mut FakePolicy,
    )?;
    Ok(result
        .records
        .iter()
        .flat_map(|r| r.request_hashes.iter().cloned())
        .map(|h| h.join(","))
        .collect::<Vec<_>>()
        .chunks(2)
        .map(<[String]>::to_vec)
        .collect())
}

fn committed() -> [Vec<String>; 2] {
    let (_, logs) = corpus_channels().remove(0);
    [lines_of(&logs[0]), lines_of(&logs[1])]
}

#[test]
fn the_loop_records_validated_channels_and_the_validators_request_hashes() {
    let lines = committed();
    let hashes = play(RecordMode::Branded(Regime::Closed), &lines).unwrap();
    let requests = |l: &[String]| l.iter().filter(|x| x.starts_with("|request|")).count();
    assert_eq!(hashes.len(), 3);
    for pair in hashes {
        assert_eq!(pair[0].split(',').count(), requests(&lines[0]));
        assert_eq!(pair[1].split(',').count(), requests(&lines[1]));
        assert!(pair[0].split(',').all(|h| h.len() == 64));
    }
}

#[test]
fn a_leaking_channel_fails_the_attempt_and_the_unbranded_mode_does_not_notice() {
    let clean = committed();
    let leaks: [(&str, Player, Plant); 4] = [
        (
            "opponent hit points",
            Player::P1,
            Box::new(|l: &mut [Vec<String>; 2]| l[0].push("|-damage|p2a: Leak|13/200".to_owned())),
        ),
        (
            "split marker",
            Player::P2,
            Box::new(|l: &mut [Vec<String>; 2]| l[1].insert(2, "|split|p2".to_owned())),
        ),
        (
            "the other seat's request",
            Player::P1,
            Box::new(|l: &mut [Vec<String>; 2]| l.swap(0, 1)),
        ),
        (
            "not protocol text",
            Player::P1,
            Box::new(|l: &mut [Vec<String>; 2]| l[0].push("plain text".to_owned())),
        ),
    ];
    for (name, who, plant) in leaks {
        let mut lines = clean.clone();
        plant(&mut lines);
        let error = play(RecordMode::Branded(Regime::Closed), &lines).unwrap_err();
        let AttemptError::Channel { player, .. } = &error else {
            panic!("{name}: {error:?}");
        };
        assert_eq!(*player, who, "{name}");
        assert!(error.to_string().contains("channel"), "{name}");
        // the negative control: recording without the brand takes the same lines
        assert!(play(RecordMode::Full, &lines).is_ok(), "{name}");
    }
}

#[test]
fn a_wall_clock_line_is_not_part_of_a_channel() {
    let mut lines = committed();
    lines[0].insert(1, "|t:|1700000000".to_owned());
    let AttemptError::Channel { error, .. } =
        play(RecordMode::Branded(Regime::Closed), &lines).unwrap_err()
    else {
        panic!("not a channel refusal");
    };
    assert_eq!(error, SeatLogError::NotAProtocolLine { line: 1 });
}

fn play_host(lines: &[Vec<String>; 2]) -> Result<Vec<Vec<String>>, HostError> {
    let cfg = Arc::new(Config {
        policy_id: "policy:test".to_owned(),
        sampling: SamplingMode::Argmax,
        buckets: DEFAULT_BUCKETS.to_vec(),
        record: RecordMode::Branded(Regime::Closed),
        observer: Arc::new(NullObserver),
    });
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .stack_size(16 << 20)
            .build()
            .unwrap(),
    );
    let lines = lines.clone();
    let mut host = Host::new(pool, &cfg, entries(3), 3, move |n| Reporting {
        inner: FakeEngine::new(n),
        lines: lines.clone(),
    })?;
    let records = run_with_policy(&mut host, &mut FakePolicy)?;
    Ok(records
        .iter()
        .flat_map(|r| r.channels.iter().cloned())
        .collect())
}

#[test]
fn the_host_records_validated_channels_and_a_leak_through_it_fails_the_attempt() {
    let clean = committed();
    let channels = play_host(&clean).unwrap();
    assert_eq!(channels.len(), 6);
    assert!(
        channels
            .chunks(2)
            .all(|pair| pair[0] == clean[0] && pair[1] == clean[1])
    );
    let mut leaky = clean.clone();
    leaky[0].push("|-damage|p2a: Leak|13/200".to_owned());
    let error = play_host(&leaky).unwrap_err();
    assert!(matches!(
        error,
        HostError::Attempt(AttemptError::Channel {
            player: Player::P1,
            ..
        })
    ));
    let mut other_seat = clean;
    other_seat.swap(0, 1);
    assert!(matches!(
        play_host(&other_seat).unwrap_err(),
        HostError::Attempt(AttemptError::Channel { .. })
    ));
}
