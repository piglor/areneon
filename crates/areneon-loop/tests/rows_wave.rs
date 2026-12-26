//! The encoder rows in the wave and the host (ADR-032 step L3c): a game played over recorded player channels records,
//! for each decision, the whole-query digest the observation crates give the same channel and candidates; the host
//! hands out the arena's buffers and each parked row's place in them; a configuration the encoder refuses, a seat
//! with no channel and an engine whose lines are not a player's own fail the attempt.
#![allow(
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use areneon_loop::belief::prior::{BeliefConfig, UsagePrior};
use areneon_loop::belief::sheet::{BeliefSetup, SHEET_K};
use areneon_loop::belief::trapping::{TrapCandidate, TrapInput, TrapLevel, TrapProbe};
use areneon_loop::belief::vocab::BeliefVocabulary;
use areneon_loop::encode::{EncodeError, RowEncoder, SheetServing};
use areneon_loop::engine::{
    Candidate, Channel, Engine, EngineError, Outcome, Picked, Request, Role, Slot, Start, Tail,
};
use areneon_loop::fake::FakeEngine;
use areneon_loop::host::{Host, HostError, RowInfo, run_with_policy};
use areneon_loop::plan::{PlanEntry, SeatKind};
use areneon_loop::policy::{DEFAULT_BUCKETS, NullObserver, NullPolicy};
use areneon_loop::record::NativeGameRecord;
use areneon_loop::routing::{BATTLE_LEDGER_SUFFIX, RoutingLedger, ledger_path};
use areneon_loop::sampler::Player;
use areneon_loop::wave::{
    AttemptError, Config, RecordMode, SamplingMode, Skip, SkipCause, skip_cap,
};
use areneon_observe::corpus::{self, Kind};
use areneon_observe::encoder_driver::{
    EncoderData, Mode, OwnedQuery, decision_kind, queries_records,
};
use areneon_observe::player_view::Regime;
use areneon_observe_core::encoder::Config as EncoderConfig;
use areneon_observe_core::public::PP;
use serde_json::Value;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn encoder_config() -> EncoderConfig {
    EncoderConfig::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap()
}

/// One recorded game: both seats' own channels and own teams.
#[derive(Clone)]
struct Recorded {
    lines: [Vec<String>; 2],
    teams: [Vec<Value>; 2],
}

/// The first `count` committed battles whose seats play as themselves.
fn recorded(count: usize) -> Vec<Recorded> {
    let mut out = Vec::new();
    for file in corpus::list(&root()).unwrap() {
        if file.kind != Kind::Channels || out.len() == count {
            continue;
        }
        let doc: Value =
            serde_json::from_str(&std::fs::read_to_string(root().join(&file.path)).unwrap())
                .unwrap();
        let own = |seat: &str| doc["as_player"][seat].as_str().is_none_or(|p| p == seat);
        if !own("p1") || !own("p2") {
            continue;
        }
        let seat = |s: &str| -> Vec<String> {
            doc["channels"][s]["lines"]
                .as_array()
                .unwrap()
                .iter()
                .map(|l| l.as_str().unwrap().to_owned())
                .collect()
        };
        let team = |s: &str| doc["teams"][s].as_array().unwrap().clone();
        out.push(Recorded {
            lines: [seat("p1"), seat("p2")],
            teams: [team("p1"), team("p2")],
        });
    }
    assert_eq!(out.len(), count, "the corpora hold {count} battles");
    out
}

/// The choice every decision of the script offers: the encoder reads its shape, the engine's answer is ignored.
fn offered(kind: &str) -> &'static str {
    if kind == "preview" {
        "team 1234"
    } else {
        "pass, pass"
    }
}

/// An engine that replays recorded channels: a seat's request is its next decision request, whatever is chosen, and
/// the game ends when both seats have answered every one.
struct Script {
    games: Arc<Vec<Recorded>>,
    slots: Vec<Option<usize>>,
    answered: Vec<[usize; 2]>,
}

impl Script {
    fn new(games: &Arc<Vec<Recorded>>, slots: usize) -> Self {
        Self {
            games: games.clone(),
            slots: vec![None; slots],
            answered: vec![[0, 0]; slots],
        }
    }

    fn game(&self, slot: Slot) -> Result<&Recorded, EngineError> {
        self.slots
            .get(slot)
            .copied()
            .flatten()
            .and_then(|at| self.games.get(at))
            .ok_or_else(|| EngineError(format!("no game in slot {slot}")))
    }

    /// The line index of the seat's next decision request.
    fn next(&self, slot: Slot, seat: Player) -> Option<usize> {
        let game = self.game(slot).ok()?;
        game.lines[seat.index()]
            .iter()
            .enumerate()
            .filter(|(_, line)| decision_kind(line).is_some())
            .map(|(at, _)| at)
            .nth(self.answered[slot][seat.index()])
    }
}

impl Engine for Script {
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), EngineError> {
        for start in starts {
            self.slots[start.slot] = Some(start.entry.index as usize % self.games.len());
            self.answered[start.slot] = [0, 0];
        }
        Ok(())
    }

    fn pending(&self) -> Vec<(Slot, Player)> {
        let mut out = Vec::new();
        for (slot, game) in self.slots.iter().enumerate() {
            for seat in Player::BOTH {
                if game.is_some() && self.next(slot, seat).is_some() {
                    out.push((slot, seat));
                }
            }
        }
        out
    }

    fn requests(&mut self, which: &[(Slot, Player)]) -> Result<Vec<Request>, EngineError> {
        which
            .iter()
            .map(|(slot, seat)| {
                let at = self
                    .next(*slot, *seat)
                    .ok_or_else(|| EngineError("not pending".into()))?;
                let kind = decision_kind(&self.game(*slot)?.lines[seat.index()][at]).unwrap();
                Ok(Request {
                    role: if kind == "preview" {
                        Role::Preview
                    } else {
                        Role::Battle
                    },
                    request_seq: u32::try_from(self.answered[*slot][seat.index()] + 1).unwrap(),
                    candidates: vec![Candidate {
                        choice: offered(kind).to_owned(),
                        pending: false,
                    }],
                })
            })
            .collect()
    }

    fn choose(&mut self, picks: &[(Slot, Player, usize)]) -> Result<Vec<Picked>, EngineError> {
        for (slot, seat, _) in picks {
            self.answered[*slot][seat.index()] += 1;
        }
        Ok(picks.iter().map(|_| Picked::default()).collect())
    }

    fn outcome(&self, slot: Slot) -> Option<Outcome> {
        self.slots[slot]?;
        Player::BOTH
            .iter()
            .all(|seat| self.next(slot, *seat).is_none())
            .then_some(Outcome {
                winner: None,
                turns: 1,
            })
    }

    /// The lines up to the seat's current request, or all of them once it has answered every one.
    fn channel(&mut self, slot: Slot, seat: Player) -> Result<Channel, EngineError> {
        let lines = &self.game(slot)?.lines[seat.index()];
        let upto = self.next(slot, seat).map_or(lines.len(), |at| at + 1);
        Ok(Channel {
            lines: lines[..upto].to_vec(),
            request_hashes: Vec::new(),
        })
    }
}

fn entry(index: u32) -> Arc<PlanEntry> {
    Arc::new(PlanEntry {
        index,
        seed: format!("sodium,{:032x}", u128::from(index) + 1),
        attempt: 0,
        ledger_hash: format!("ledger-{index}"),
        team_indices: [2 * index as usize, 2 * index as usize + 1],
        team_hashes: [format!("a{index}"), format!("b{index}")],
        seats: [SeatKind::Policy, SeatKind::Policy],
    })
}

fn pool() -> Arc<rayon::ThreadPool> {
    Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .stack_size(16 << 20)
            .build()
            .unwrap(),
    )
}

fn row_encoder(games: &[Recorded]) -> RowEncoder {
    let teams = games
        .iter()
        .flat_map(|g| [g.teams[0].clone(), g.teams[1].clone()])
        .collect();
    RowEncoder::load(&root(), encoder_config(), teams, Regime::Closed, 40_000).unwrap()
}

fn config(observer: Arc<dyn areneon_loop::policy::Observer>) -> Arc<Config> {
    Arc::new(Config {
        policy_id: "policy:test".to_owned(),
        sampling: SamplingMode::Argmax,
        buckets: DEFAULT_BUCKETS.to_vec(),
        record: RecordMode::Branded(Regime::Closed),
        observer,
    })
}

fn host(cfg: &Arc<Config>, games: &Arc<Vec<Recorded>>, plan: u32, slots: usize) -> Host<Script> {
    let games = games.clone();
    Host::new(
        pool(),
        cfg,
        (0..plan).map(entry).collect(),
        slots,
        move |n| Script::new(&games, n),
    )
    .unwrap()
}

/// The digests the observation crates give each decision of `seat` (one session, the queries in order).
fn expected(game: &Recorded, seat: Player) -> Vec<String> {
    let data = EncoderData::load(&root(), encoder_config()).unwrap();
    let lines = &game.lines[seat.index()];
    let queries: Vec<OwnedQuery> = lines
        .iter()
        .enumerate()
        .filter_map(|(at, line)| decision_kind(line).map(|kind| (at, kind)))
        .map(|(at, kind)| OwnedQuery {
            player: seat.wire().to_owned(),
            team: game.teams[seat.index()].clone(),
            kind: kind.to_owned(),
            log: lines[..=at].to_vec(),
            candidates: vec![(offered(kind).to_owned(), false)],
            features_sent: false,
            features: None,
            sheet_sent: false,
            sheet: None,
        })
        .collect();
    let mode = Mode {
        value_only: false,
        query_digest: true,
    };
    queries_records(&data, &queries, mode)
        .unwrap()
        .iter()
        .map(|record| {
            let parsed: Value = serde_json::from_str(&record.jcs).unwrap();
            parsed["value"]["query_sha256"]
                .as_str()
                .unwrap_or_else(|| panic!("a refusal: {}", record.jcs))
                .to_owned()
        })
        .collect()
}

fn recorded_digests(record: &NativeGameRecord, seat: Player) -> Vec<String> {
    let mut mine: Vec<_> = record
        .decisions
        .iter()
        .filter(|d| d.player == seat)
        .collect();
    mine.sort_by_key(|d| d.request_seq);
    mine.iter().map(|d| d.tensor_sha256.clone()).collect()
}

#[test]
fn every_decision_records_the_digest_of_its_own_channels_query() {
    let games = Arc::new(recorded(3));
    let cfg = config(Arc::new(row_encoder(&games)));
    let wants: Vec<[Vec<String>; 2]> = games
        .iter()
        .map(|game| [expected(game, Player::P1), expected(game, Player::P2)])
        .collect();
    for slots in [1, 3, 8] {
        let mut h = host(&cfg, &games, 3, slots);
        let records = run_with_policy(&mut h, &mut NullPolicy).unwrap();
        assert_eq!(records.len(), 3, "slots {slots}");
        for (record, wanted) in records.iter().zip(&wants) {
            for seat in Player::BOTH {
                let want = &wanted[seat.index()];
                assert!(want.len() >= 2, "a game has decisions");
                assert_eq!(
                    &recorded_digests(record, seat),
                    want,
                    "slots {slots} game {} {}",
                    record.plan_index,
                    seat.wire()
                );
            }
            // the channels are the recorded ones, validated
            assert_eq!(
                record.channels[0],
                games[record.plan_index as usize].lines[0]
            );
        }
    }
}

#[test]
fn the_host_hands_out_the_arena_and_each_parked_rows_place_in_it() {
    let games = Arc::new(recorded(2));
    let cfg = config(Arc::new(row_encoder(&games)));
    let mut h = host(&cfg, &games, 2, 2);
    let (a, b) = (h.row_tensors(0).unwrap(), h.row_tensors(1).unwrap());
    assert_eq!(a.len(), 8);
    assert_ne!(a[0].address, b[0].address);
    h.advance(0).unwrap();
    h.advance(1).unwrap();
    let waited = h.wait(0).unwrap();
    assert!(waited.rows > 0);
    // the buffers did not move, and each row's place is inside them
    assert_eq!(h.row_tensors(0).unwrap(), a);
    let rows = h.rows(0).unwrap();
    assert_eq!(rows.len(), waited.rows);
    for (n, info) in rows.iter().enumerate() {
        let row = info.row.expect("a row of the arena");
        assert_eq!((row.candidates, row.offset), (info.candidates, info.offset));
        assert!(row.mon_rows > 0 && row.n_own > 0 && row.ordinal == n);
        assert!(row.preview, "the first decision is Team Preview");
    }
    let pending = h.wait(1).unwrap();
    assert!(pending.rows > 0);
    // a half-wave that is applying has no buffers to hand out
    h.answers(0).unwrap().fill(1.0);
    h.apply(0).unwrap();
    assert!(matches!(
        h.row_tensors(0),
        Err(HostError::State {
            call: "row_tensors",
            ..
        })
    ));
    assert_eq!(h.row_tensors(9).err(), Some(HostError::NoHalf(9)));
}

#[test]
fn a_host_without_rows_has_no_buffers_and_its_rows_have_no_place() {
    let games = Arc::new(recorded(1));
    let cfg = config(Arc::new(NullObserver));
    let mut h = host(&cfg, &games, 1, 2);
    assert_eq!(h.row_tensors(0).err(), Some(HostError::NoRows));
    h.advance(0).unwrap();
    h.wait(0).unwrap();
    assert!(h.rows(0).unwrap().iter().all(|r| r.row.is_none()));
}

#[test]
fn the_row_encoder_is_the_observer_with_a_placeholder_digest() {
    use areneon_loop::policy::{NULL_DIGEST, Observer};
    let games = recorded(1);
    let encoder = row_encoder(&games);
    let request = Request {
        role: Role::Battle,
        request_seq: 1,
        candidates: Vec::new(),
    };
    assert_eq!(encoder.digest(&request, Player::P1), NULL_DIGEST);
    assert!(encoder.rows().is_some());
    assert!(NullObserver.rows().is_none());
    assert_eq!(encoder.candidate_budget(), 40_000);
}

#[test]
fn a_seat_with_no_channel_fails_the_attempt() {
    struct Silent(Script);
    impl Engine for Silent {
        fn start(&mut self, starts: &[Start<'_>]) -> Result<(), EngineError> {
            self.0.start(starts)
        }
        fn pending(&self) -> Vec<(Slot, Player)> {
            self.0.pending()
        }
        fn requests(&mut self, which: &[(Slot, Player)]) -> Result<Vec<Request>, EngineError> {
            self.0.requests(which)
        }
        fn choose(&mut self, picks: &[(Slot, Player, usize)]) -> Result<Vec<Picked>, EngineError> {
            self.0.choose(picks)
        }
        fn outcome(&self, slot: Slot) -> Option<Outcome> {
            self.0.outcome(slot)
        }
        fn channel(&mut self, _: Slot, _: Player) -> Result<Channel, EngineError> {
            Ok(Channel::default())
        }
    }
    let games = Arc::new(recorded(1));
    let cfg = config(Arc::new(row_encoder(&games)));
    let made = games.clone();
    let mut h = Host::new(pool(), &cfg, vec![entry(0)], 1, move |n| {
        Silent(Script::new(&made, n))
    })
    .unwrap();
    let error = run_with_policy(&mut h, &mut NullPolicy).unwrap_err();
    assert!(
        matches!(
            error,
            HostError::Attempt(AttemptError::Rows(EncodeError::Reader(_)))
        ),
        "{error:?}"
    );
    assert!(error.to_string().starts_with("rows: reader"));
}

/// A script whose channel runs a line past the request, or whose requests name the other kind.
enum Fault {
    Trailing,
    WrongKind,
}

struct Faulty(Script, Fault);

impl Engine for Faulty {
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), EngineError> {
        self.0.start(starts)
    }
    fn pending(&self) -> Vec<(Slot, Player)> {
        self.0.pending()
    }
    fn requests(&mut self, which: &[(Slot, Player)]) -> Result<Vec<Request>, EngineError> {
        let mut out = self.0.requests(which)?;
        if matches!(self.1, Fault::WrongKind) {
            for request in &mut out {
                request.role = if request.role == Role::Preview {
                    Role::Battle
                } else {
                    Role::Preview
                };
            }
        }
        Ok(out)
    }
    fn choose(&mut self, picks: &[(Slot, Player, usize)]) -> Result<Vec<Picked>, EngineError> {
        self.0.choose(picks)
    }
    fn outcome(&self, slot: Slot) -> Option<Outcome> {
        self.0.outcome(slot)
    }
    fn channel(&mut self, slot: Slot, seat: Player) -> Result<Channel, EngineError> {
        let mut channel = self.0.channel(slot, seat)?;
        if matches!(self.1, Fault::Trailing) {
            channel.lines.push("|upkeep".into());
        }
        Ok(channel)
    }
}

fn faulty_error(fault: fn() -> Fault) -> HostError {
    let games = Arc::new(recorded(1));
    let cfg = config(Arc::new(row_encoder(&games)));
    let made = games.clone();
    let mut h = Host::new(pool(), &cfg, vec![entry(0)], 1, move |n| {
        Faulty(Script::new(&made, n), fault())
    })
    .unwrap();
    run_with_policy(&mut h, &mut NullPolicy).unwrap_err()
}

#[test]
fn a_channel_running_past_its_request_fails_the_attempt() {
    let error = faulty_error(|| Fault::Trailing);
    assert!(
        matches!(
            error,
            HostError::Attempt(AttemptError::Rows(EncodeError::Reader(_)))
        ),
        "{error:?}"
    );
}

#[test]
fn a_request_of_another_kind_than_the_channels_fails_the_attempt() {
    let error = faulty_error(|| Fault::WrongKind);
    assert!(
        matches!(
            error,
            HostError::Attempt(AttemptError::Rows(EncodeError::Request(_)))
        ),
        "{error:?}"
    );
}

#[test]
fn lines_that_are_not_a_players_own_fail_the_attempt() {
    let games = recorded(1);
    let cfg = config(Arc::new(row_encoder(&games)));
    // the fake engine's lines are not protocol a player's channel could hold
    let mut h = Host::new(pool(), &cfg, vec![entry(0)], 1, FakeEngine::new).unwrap();
    let error = run_with_policy(&mut h, &mut NullPolicy).unwrap_err();
    assert!(
        matches!(error, HostError::Attempt(AttemptError::Rows(_))),
        "{error:?}"
    );
}

#[test]
fn a_plan_that_names_a_team_the_pool_lacks_fails_the_attempt() {
    let games = recorded(1);
    let cfg = config(Arc::new(row_encoder(&games)));
    let mut plan = entry(0);
    Arc::get_mut(&mut plan).unwrap().team_indices = [0, 9];
    let mut h = Host::new(pool(), &cfg, vec![plan], 1, FakeEngine::new).unwrap();
    let error = run_with_policy(&mut h, &mut NullPolicy).unwrap_err();
    assert!(
        matches!(
            error,
            HostError::Attempt(AttemptError::Rows(EncodeError::Team(9)))
        ),
        "{error:?}"
    );
}

#[test]
fn an_arena_too_small_for_the_parked_rows_fails_the_attempt() {
    let games = Arc::new(recorded(1));
    let teams = games
        .iter()
        .flat_map(|g| [g.teams[0].clone(), g.teams[1].clone()])
        .collect();
    let small = RowEncoder::load(&root(), encoder_config(), teams, Regime::Closed, 0).unwrap();
    let cfg = config(Arc::new(small));
    let mut h = host(&cfg, &games, 1, 1);
    let error = run_with_policy(&mut h, &mut NullPolicy).unwrap_err();
    assert!(
        matches!(
            error,
            HostError::Attempt(AttemptError::Rows(EncodeError::Capacity { .. }))
        ),
        "{error:?}"
    );
}

/// One plan entry of another seed: the seed text moves, the game the script replays does not.
fn salted(index: u32, salt: u64) -> Arc<PlanEntry> {
    let mut plan = entry(index);
    Arc::get_mut(&mut plan).unwrap().seed =
        format!("sodium,{:032x}", u128::from(index) + u128::from(salt));
    plan
}

/// Everything one run on `threads` workers shows: each parked wave's rows (half, place in the arena, candidates), the
/// records, and the counts.
fn driven(
    threads: usize,
    cfg: &Arc<Config>,
    games: &Arc<Vec<Recorded>>,
    plan: &[u32],
    slots: usize,
    salt: u64,
) -> (Vec<(usize, Vec<RowInfo>)>, Vec<NativeGameRecord>) {
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(16 << 20)
            .build()
            .unwrap(),
    );
    let made = games.clone();
    let mut h = Host::new(
        pool,
        cfg,
        plan.iter().map(|i| salted(*i, salt)).collect(),
        slots,
        move |n| Script::new(&made, n),
    )
    .unwrap();
    let mut live = [false; 2];
    for (half, flag) in live.iter_mut().enumerate() {
        // a half-wave of no games is retired and refuses
        *flag = h.advance(half).unwrap_or(false);
    }
    let (mut waves, mut records, mut turn) = (Vec::new(), Vec::new(), 0);
    while live.iter().any(|l| *l) {
        let half = turn % 2;
        turn += 1;
        if !live[half] {
            continue;
        }
        let waited = h.wait(half).unwrap();
        records.extend(h.take_records());
        if waited.rows == 0 {
            live[half] = h.advance(half).unwrap();
        } else {
            waves.push((half, h.rows(half).unwrap()));
            h.answers(half).unwrap().fill(1.0);
            h.apply(half).unwrap();
        }
    }
    records.sort_by_key(|r| r.plan_index);
    (waves, records)
}

#[test]
fn the_rows_and_records_are_the_same_on_one_worker_and_on_many() {
    let games = Arc::new(recorded(3));
    let cfg = config(Arc::new(row_encoder(&games)));
    // plans of no game, one, uneven halves (3 games on 3 slots is 2 and 1) and other seeds and orders
    let plans: [(&[u32], usize, u64); 6] = [
        (&[], 4, 1),
        (&[1], 2, 7),
        (&[0, 1, 2], 3, 11),
        (&[2, 0, 1], 8, 5),
        (&[1, 2], 1, 3),
        (&[2, 1, 0], 2, 1_000_003),
    ];
    for (plan, slots, salt) in plans {
        let (one_waves, one_records) = driven(1, &cfg, &games, plan, slots, salt);
        assert_eq!(one_records.len(), plan.len(), "plan {plan:?}");
        assert!(plan.is_empty() || one_waves.iter().any(|(_, rows)| !rows.is_empty()));
        for row in one_waves.iter().flat_map(|(_, rows)| rows) {
            assert!(row.row.is_some(), "every row has its place in the arena");
        }
        for threads in [2, 3, 8] {
            let (waves, records) = driven(threads, &cfg, &games, plan, slots, salt);
            assert_eq!(
                waves, one_waves,
                "plan {plan:?} slots {slots} threads {threads}"
            );
            assert_eq!(
                records, one_records,
                "plan {plan:?} slots {slots} threads {threads}"
            );
        }
    }
}

/// Counts the lines the loop reads for the decisions' rows: the lines `channel_from` returns, and the calls that
/// read a whole channel (`channel`, which a game's end uses once per seat).
struct Reading {
    inner: Script,
    tail_lines: Arc<AtomicUsize>,
    whole_reads: Arc<AtomicUsize>,
}

impl Engine for Reading {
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
    fn channel(&mut self, slot: Slot, seat: Player) -> Result<Channel, EngineError> {
        self.whole_reads.fetch_add(1, Ordering::Relaxed);
        self.inner.channel(slot, seat)
    }
    fn channel_from(
        &mut self,
        slot: Slot,
        seat: Player,
        start: usize,
    ) -> Result<Tail, EngineError> {
        let tail = self.inner.channel_from(slot, seat, start)?;
        self.tail_lines
            .fetch_add(tail.lines.len(), Ordering::Relaxed);
        Ok(tail)
    }
}

/// Plays `games` over `slots` slots on the counting engine: the digests are those of each game's own channel, every
/// line of a seat's channel up to its last decision request is read once for the rows, and a game's end reads each
/// seat's channel whole.
fn reads_once(games: &Arc<Vec<Recorded>>, slots: usize) {
    let cfg = config(Arc::new(row_encoder(games)));
    let wants: Vec<[Vec<String>; 2]> = games
        .iter()
        .map(|game| [expected(game, Player::P1), expected(game, Player::P2)])
        .collect();
    let tail_lines = Arc::new(AtomicUsize::new(0));
    let whole_reads = Arc::new(AtomicUsize::new(0));
    let (made, tail, whole) = (games.clone(), tail_lines.clone(), whole_reads.clone());
    let plan = u32::try_from(games.len()).unwrap();
    let mut h = Host::new(
        pool(),
        &cfg,
        (0..plan).map(entry).collect(),
        slots,
        move |n| Reading {
            inner: Script::new(&made, n),
            tail_lines: tail.clone(),
            whole_reads: whole.clone(),
        },
    )
    .unwrap();
    let records = run_with_policy(&mut h, &mut NullPolicy).unwrap();
    assert_eq!(records.len(), games.len());
    for (record, wanted) in records.iter().zip(&wants) {
        for seat in Player::BOTH {
            assert_eq!(&recorded_digests(record, seat), &wanted[seat.index()]);
        }
    }
    let up_to_last_request: usize = games
        .iter()
        .flat_map(|g| g.lines.iter())
        .map(|lines| {
            lines
                .iter()
                .rposition(|l| decision_kind(l).is_some())
                .unwrap()
                + 1
        })
        .sum();
    assert_eq!(tail_lines.load(Ordering::Relaxed), up_to_last_request);
    assert_eq!(whole_reads.load(Ordering::Relaxed), 2 * games.len());
}

#[test]
fn each_line_of_a_channel_is_read_once_for_the_rows_and_the_digests_do_not_move() {
    reads_once(&Arc::new(recorded(3)), 3);
}

/// A request line that asks nothing: the seat waits for the other's forced switch.
fn has_wait(game: &Recorded) -> bool {
    game.lines
        .iter()
        .flatten()
        .any(|l| l.starts_with("|request|") && decision_kind(l).is_none())
}

#[test]
fn slots_are_reused_and_a_forced_switch_wait_is_read_once_too() {
    let all = recorded(8);
    assert!(
        all.iter().any(has_wait),
        "the corpora hold a seat that waited, or the check proves nothing"
    );
    // Waiting games first, more games than slots: each slot plays several games, its readers start over each time.
    let mut games: Vec<Recorded> = all.iter().filter(|g| has_wait(g)).cloned().collect();
    games.extend(all.iter().filter(|g| !has_wait(g)).cloned());
    let games = Arc::new(games);
    for slots in [1, 2] {
        reads_once(&games, slots);
    }
}

/// An engine whose channel is shorter than what the reader has taken: it returns nothing new and a shorter total.
struct Shrinking(Script);

impl Engine for Shrinking {
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), EngineError> {
        self.0.start(starts)
    }
    fn pending(&self) -> Vec<(Slot, Player)> {
        self.0.pending()
    }
    fn requests(&mut self, which: &[(Slot, Player)]) -> Result<Vec<Request>, EngineError> {
        self.0.requests(which)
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
    fn channel_from(
        &mut self,
        slot: Slot,
        seat: Player,
        start: usize,
    ) -> Result<Tail, EngineError> {
        let tail = self.0.channel_from(slot, seat, start)?;
        Ok(if start > 0 {
            Tail {
                lines: Vec::new(),
                total: start - 1,
            }
        } else {
            tail
        })
    }
}

#[test]
fn a_channel_that_shrank_fails_the_attempt_instead_of_reading_as_nothing_new() {
    let games = Arc::new(recorded(1));
    let cfg = config(Arc::new(row_encoder(&games)));
    let made = games.clone();
    let mut h = Host::new(pool(), &cfg, vec![entry(0)], 1, move |n| {
        Shrinking(Script::new(&made, n))
    })
    .unwrap();
    let error = run_with_policy(&mut h, &mut NullPolicy).unwrap_err();
    assert!(
        matches!(
            error,
            HostError::Attempt(AttemptError::Rows(EncodeError::Reader(_)))
        ),
        "{error:?}"
    );
}

// ---- a reader capacity refusal skips one game (and any other refusal still voids the attempt) ----

/// What a game's own channel is made to hold.
#[derive(Clone, Copy)]
enum Crowd {
    /// More distinct known moves for one Pokemon than the reader keeps for it: the reader refuses with `CapacityOverflow`.
    Moves(usize),
    /// More moves for one own Pokemon than the encoder has places for (its `max_moves`), and no more than the reader keeps.
    Listed(usize),
    /// A move id the reader does not know: a refusal of another class.
    Unknown,
}

/// The move ids of the engine data, in its order: the vocabulary the reader knows.
fn known_moves() -> Vec<String> {
    let path = root()
        .join("fixtures/showdown")
        .join(areneon_loop::active::format_id().unwrap())
        .join("engine-data-2.json");
    let table: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    table["moves"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_owned())
        .collect()
}

/// A script whose player-one channel of the games in `targets` is crowded in every battle request.
struct Crowded {
    inner: Script,
    targets: Vec<u32>,
    crowd: Crowd,
    ids: Arc<Vec<String>>,
    in_slot: Vec<Option<u32>>,
}

impl Crowded {
    fn new(
        games: &Arc<Vec<Recorded>>,
        slots: usize,
        targets: &[u32],
        crowd: Crowd,
        ids: &Arc<Vec<String>>,
    ) -> Self {
        Self {
            inner: Script::new(games, slots),
            targets: targets.to_vec(),
            crowd,
            ids: ids.clone(),
            in_slot: vec![None; slots],
        }
    }

    /// The request line with its first active Pokemon's moves replaced, or the line itself when it lists none.
    fn crowded(&self, line: &str) -> String {
        let Some(body) = line.strip_prefix("|request|") else {
            return line.to_owned();
        };
        let Ok(mut value) = serde_json::from_str::<Value>(body) else {
            return line.to_owned();
        };
        if let Crowd::Listed(count) = self.crowd {
            if value.get("active").is_some() {
                value["side"]["pokemon"][0]["moves"] =
                    self.ids.iter().take(count).cloned().collect();
            }
            return format!("|request|{value}");
        }
        let Some(moves) = value
            .get_mut("active")
            .and_then(|a| a.get_mut(0))
            .and_then(|a| a.get_mut("moves"))
            .and_then(Value::as_array_mut)
        else {
            return line.to_owned();
        };
        let Some(template) = moves.first().cloned() else {
            return line.to_owned();
        };
        let named = |id: &str| {
            let mut one = template.clone();
            one["id"] = Value::String(id.to_owned());
            one["move"] = Value::String(id.to_owned());
            one
        };
        *moves = match self.crowd {
            Crowd::Moves(count) => self.ids.iter().take(count).map(|id| named(id)).collect(),
            Crowd::Listed(_) => unreachable!("returned above"),
            Crowd::Unknown => vec![named("not-a-known-move")],
        };
        format!("|request|{value}")
    }
}

impl Engine for Crowded {
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), EngineError> {
        for start in starts {
            self.in_slot[start.slot] = Some(start.entry.index);
        }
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
    fn channel(&mut self, slot: Slot, seat: Player) -> Result<Channel, EngineError> {
        let mut channel = self.inner.channel(slot, seat)?;
        let crowded = seat == Player::P1
            && self.in_slot[slot].is_some_and(|game| self.targets.contains(&game));
        if crowded {
            channel.lines = channel.lines.iter().map(|l| self.crowded(l)).collect();
        }
        Ok(channel)
    }
}

/// A host over the plan games `plan` whose games in `targets` are crowded; `skipping` is the opt-in.
fn crowded_host(
    cfg: &Arc<Config>,
    games: &Arc<Vec<Recorded>>,
    plan: &[u32],
    slots: usize,
    (targets, crowd): (&[u32], Crowd),
    skipping: bool,
) -> Host<Crowded> {
    let (made, targets, ids) = (games.clone(), targets.to_vec(), Arc::new(known_moves()));
    let host = Host::new(
        pool(),
        cfg,
        plan.iter().copied().map(entry).collect(),
        slots,
        move |n| Crowded::new(&made, n, &targets, crowd, &ids),
    )
    .unwrap();
    if skipping { host.skipping() } else { host }
}

fn lines_of(records: &[NativeGameRecord]) -> Vec<String> {
    records.iter().map(|r| r.to_json().jcs()).collect()
}

#[test]
fn a_capacity_refusal_skips_its_game_and_the_others_commit_as_without_it() {
    let games = Arc::new(recorded(3));
    let cfg = config(Arc::new(row_encoder(&games)));
    for slots in [1, 2, 3, 8] {
        // the Pokemon lists one more distinct move than the reader holds for it
        let mut h = crowded_host(
            &cfg,
            &games,
            &[0, 1, 2],
            slots,
            (&[1], Crowd::Moves(PP + 1)),
            true,
        );
        let records = run_with_policy(&mut h, &mut NullPolicy).unwrap();
        assert_eq!(
            h.skipped(),
            vec![Skip {
                plan_index: 1,
                cause: SkipCause::ReaderCapacity
            }],
            "slots {slots}"
        );
        assert_eq!(
            records.iter().map(|r| r.plan_index).collect::<Vec<_>>(),
            vec![0, 2],
            "slots {slots}"
        );
        // the games that were played are those of a plan that never held the skipped game
        let mut without = host_of(&cfg, &games, &[0, 2], slots);
        let wanted = run_with_policy(&mut without, &mut NullPolicy).unwrap();
        assert_eq!(lines_of(&records), lines_of(&wanted), "slots {slots}");
        assert!(without.skipped().is_empty());
    }
}

#[test]
fn a_game_the_encoder_has_no_place_for_is_skipped_like_one_the_reader_has_none_for() {
    let games = Arc::new(recorded(3));
    let cfg = config(Arc::new(row_encoder(&games)));
    let over = Crowd::Listed(encoder_config().max_moves + 1);
    let mut h = crowded_host(&cfg, &games, &[0, 1, 2], 3, (&[1], over), true);
    let records = run_with_policy(&mut h, &mut NullPolicy).unwrap();
    assert_eq!(
        h.skipped(),
        vec![Skip {
            plan_index: 1,
            cause: SkipCause::ReaderCapacity
        }]
    );
    assert_eq!(records.len(), 2);
    // without the opt-in the attempt ends, and its message is text
    let mut h = crowded_host(&cfg, &games, &[0, 1, 2], 3, (&[1], over), false);
    let error = run_with_policy(&mut h, &mut NullPolicy).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("shows 5 moves, more than max_moves"),
        "{error}"
    );
}

/// A host over the plan games `plan` on the recorded channels, as they are.
fn host_of(
    cfg: &Arc<Config>,
    games: &Arc<Vec<Recorded>>,
    plan: &[u32],
    slots: usize,
) -> Host<Script> {
    let made = games.clone();
    Host::new(
        pool(),
        cfg,
        plan.iter().copied().map(entry).collect(),
        slots,
        move |n| Script::new(&made, n),
    )
    .unwrap()
}

#[test]
fn without_the_opt_in_a_capacity_refusal_still_voids_the_attempt() {
    let games = Arc::new(recorded(3));
    let cfg = config(Arc::new(row_encoder(&games)));
    let mut h = crowded_host(
        &cfg,
        &games,
        &[0, 1, 2],
        3,
        (&[1], Crowd::Moves(PP + 1)),
        false,
    );
    let error = run_with_policy(&mut h, &mut NullPolicy).unwrap_err();
    assert!(
        matches!(
            error,
            HostError::Attempt(AttemptError::Rows(EncodeError::ReaderCapacity(_)))
        ),
        "{error:?}"
    );
    assert!(h.skipped().is_empty());
}

#[test]
fn a_refusal_of_another_class_voids_the_attempt_even_when_games_may_be_skipped() {
    let games = Arc::new(recorded(3));
    let cfg = config(Arc::new(row_encoder(&games)));
    let mut h = crowded_host(&cfg, &games, &[0, 1, 2], 3, (&[1], Crowd::Unknown), true);
    let error = run_with_policy(&mut h, &mut NullPolicy).unwrap_err();
    assert!(
        matches!(
            error,
            HostError::Attempt(AttemptError::Rows(EncodeError::Reader(_)))
        ),
        "{error:?}"
    );
}

#[test]
fn more_skips_than_the_cap_void_the_attempt() {
    let games = Arc::new(recorded(3));
    let cfg = config(Arc::new(row_encoder(&games)));
    // three games hold one skip (one in a hundred, at least one): two skipped games are one too many
    assert_eq!(skip_cap(3), 1);
    let mut h = crowded_host(
        &cfg,
        &games,
        &[0, 1, 2],
        3,
        (&[1, 2], Crowd::Moves(PP + 1)),
        true,
    );
    let error = run_with_policy(&mut h, &mut NullPolicy).unwrap_err();
    assert_eq!(
        error,
        HostError::Attempt(AttemptError::SkipCap { skipped: 2, cap: 1 })
    );
    assert!(error.to_string().contains("over the cap of 1"), "{error}");
}

#[test]
fn the_cap_is_one_game_in_a_hundred_and_at_least_one() {
    for (planned, cap) in [(0, 1), (1, 1), (100, 1), (101, 2), (512, 6), (1000, 10)] {
        assert_eq!(skip_cap(planned), cap, "{planned} games");
    }
}

// ---- per-game routing of the opponent sheet ----

/// A probe that shows what the own request observed: it constrains nothing, and never declines.
struct Echo;

impl TrapProbe for Echo {
    fn shows(&self, input: &TrapInput, _: &TrapCandidate) -> Option<Vec<TrapLevel>> {
        Some(input.observed.clone())
    }
}

fn read_json(path: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(root().join(path)).unwrap()).unwrap()
}

/// The first battles of the belief corpus as recorded games (closed regime, both seats own).
fn belief_games(count: usize) -> Vec<Recorded> {
    let format = read_json("config/regulation/active.json")["format_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let reference = read_json("fixtures/native-loop/belief-blocks.json");
    reference["battles"]
        .as_array()
        .unwrap()
        .iter()
        .take(count)
        .map(|battle| {
            let file = read_json(&format!(
                "fixtures/showdown/{format}/random/{}.json",
                battle["id"].as_str().unwrap()
            ));
            let seat = |s: &str| -> Vec<String> {
                file["channels"][s]["lines"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|l| l.as_str().unwrap().to_owned())
                    .collect()
            };
            let team = |s: &str| file["teams"][s].as_array().unwrap().clone();
            Recorded {
                lines: [seat("p1"), seat("p2")],
                teams: [team("p1"), team("p2")],
            }
        })
        .collect()
}

/// The live native battle routing ledger of the active format.
fn ledger_file() -> PathBuf {
    let active: Value = serde_json::from_str(
        &std::fs::read_to_string(root().join("config/regulation/active.json")).unwrap(),
    )
    .unwrap();
    ledger_path(
        &root(),
        active["format_id"].as_str().unwrap(),
        BATTLE_LEDGER_SUFFIX,
    )
}

/// The real routing ledger with every entity admitted but `withheld`, which is unlisted.
fn ledger_without(withheld: &str) -> RoutingLedger {
    let text = std::fs::read_to_string(ledger_file()).unwrap();
    let mut out = Vec::new();
    for line in text.lines() {
        let row: Value = serde_json::from_str(line).unwrap();
        if let Some(entity) = row.get("entity") {
            if entity["id"] == withheld {
                continue;
            }
            out.push(
                serde_json::json!({"entity": {"admitted": true, "exercised": 1, "id": entity["id"]}})
                    .to_string(),
            );
        } else if row.get("header").is_some() {
            out.push(line.to_owned());
        }
    }
    RoutingLedger::read(&out.join("\n")).unwrap()
}

/// A closed-regime encoder over the games' teams with the sheet belief and `ledger`.
fn sheet_encoder(games: &[Recorded], ledger: RoutingLedger) -> RowEncoder {
    let reference = read_json("fixtures/native-loop/belief-blocks.json");
    let format = read_json("config/regulation/active.json")["format_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let setup = BeliefSetup {
        prior: UsagePrior::read(&read_json(&format!(
            "config/opponent-model/{format}/{}",
            reference["prior"].as_str().unwrap()
        )))
        .unwrap(),
        vocabulary: BeliefVocabulary::read(
            &read_json(&format!("fixtures/showdown/{format}/team-vocabulary.json")),
            &read_json(&format!("fixtures/showdown/{format}/shown-species.json")),
        )
        .unwrap(),
        config: BeliefConfig::read(&read_json(&format!(
            "config/opponent-model/{format}/{}",
            reference["config"].as_str().unwrap()
        )))
        .unwrap(),
        features_hash: reference["block_hash"].as_str().unwrap().to_owned(),
        k: SHEET_K,
    };
    let serving = SheetServing::new(setup, Box::new(Echo), ledger);
    let mut config = encoder_config();
    config.options.opponent_sheet =
        areneon_observe_core::encoder::options::hash_of(reference["block_hash"].as_str().unwrap());
    let teams = games
        .iter()
        .flat_map(|g| [g.teams[0].clone(), g.teams[1].clone()])
        .collect();
    RowEncoder::load(&root(), config, teams, Regime::Closed, 40_000)
        .unwrap()
        .with_sheets(serving)
        .unwrap()
}

#[test]
fn a_game_the_ledger_does_not_guarantee_fails_the_attempt_and_the_others_are_served() {
    let mut games = belief_games(3);
    // Game 1's own first Pokemon holds an item no other team of the pool holds, and the ledger does not list it.
    let held: Vec<String> = games
        .iter()
        .flat_map(|g| g.teams.iter().flatten())
        .filter_map(|set| set["item"].as_str().map(str::to_owned))
        .collect();
    let ledger_text = std::fs::read_to_string(ledger_file()).unwrap();
    let id_of = |name: &str| {
        name.chars()
            .filter(char::is_ascii_alphanumeric)
            .collect::<String>()
            .to_lowercase()
    };
    let spare = ledger_text
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter_map(|row| row["entity"]["id"].as_str().map(str::to_owned))
        .find(|id| {
            id.strip_prefix("item:")
                .is_some_and(|item| !held.iter().any(|h| id_of(h) == item))
        })
        .expect("an item no recorded team holds");
    let item = spare.strip_prefix("item:").unwrap().to_owned();
    games[1].teams[0][0]["item"] = Value::String(item);
    let encoder = Arc::new(sheet_encoder(&games, ledger_without(&spare)));
    let expected: Vec<u32> = (0..3)
        .filter(|g| {
            let (a, b) = (2 * *g as usize, 2 * *g as usize + 1);
            !matches!(encoder.unadmitted(a, b), Ok(None))
                || !matches!(encoder.unadmitted(b, a), Ok(None))
        })
        .collect();
    assert!(
        expected.contains(&1),
        "{expected:?}: the withheld item gaps game 1"
    );
    assert!(expected.len() < 3, "{expected:?}: some game is guaranteed");
    let cfg = config(encoder);
    let games = Arc::new(games);
    let guaranteed: Vec<u32> = (0..3).filter(|g| !expected.contains(g)).collect();
    for slots in [1, 2, 3] {
        // The games the ledger guarantees play as they do on a plan without the others.
        let mut h = host_of(&cfg, &games, &guaranteed, slots).skipping();
        let records = run_with_policy(&mut h, &mut NullPolicy).unwrap();
        assert_eq!(
            records.iter().map(|r| r.plan_index).collect::<Vec<_>>(),
            guaranteed,
            "slots {slots}"
        );
        assert!(h.skipped().is_empty(), "slots {slots}");
        // The run says what the blocks of its rows cost; no part of a record does.
        assert!(h.stats().sheet_build_ns > 0, "slots {slots}");
        // A plan with a game the ledger does not guarantee fails the attempt loudly, with or without the skip opt-in: the
        // game is never started natively and never dropped (a biased sample).
        for skipping in [false, true] {
            let mut h = host_of(&cfg, &games, &[0, 1, 2], slots);
            if skipping {
                h = h.skipping();
            }
            let error = run_with_policy(&mut h, &mut NullPolicy).unwrap_err();
            assert!(
                matches!(
                    error,
                    HostError::Attempt(AttemptError::Rows(EncodeError::Unrouted(_)))
                ),
                "{error:?}"
            );
            assert!(h.skipped().is_empty());
        }
    }
}
