//! The native `damage-aware@v3` seat as a scripted seat of the wave (ADR-032 L4b, #1588, slice MC-DA).
//!
//! The wave plays recorded games: `fixtures/loop/<format>/damage-aware-v3/games.json` holds seeded battles played by the TypeScript actor
//! (each seat's channel, own team, every request's legal set, the actor's choice and counts, every verdict and probe answer). The
//! engine here serves one recorded seat's requests and own channel to the wave, which answers them with the native seat
//! (`ShadowedSeat` over the routed probe, the shadow check on every decision). Held:
//!
//! * the seat's choices in the wave equal the TypeScript actor's, and so do the nine counts;
//! * the routing is counted: with a ledger that refuses the pin every probe query goes to the pinned probe;
//! * the records and reports are equal for any slot count and thread count;
//! * a plan that seats the damage-aware without an admitted seat fails closed at its start, with a typed error;
//! * the seat reads its own channel only: opponents that differ in everything the plan and the other seat know change nothing, a
//!   channel that carries the other seat's request fails the attempt (negative control).
//!
//! The admission record the maker needs is built here, self-consistent and synthetic: the real one comes from the Actions run
//! (`native-seat-admission`). With the built native probe (`ARENEON_NINJASK_PROBE`, `ARENEON_NINJASK_DATA`, and the two commits
//! the `ninjask` CI job exports) the same games are also played with the real probe process under the committed ledger.

#![allow(clippy::pedantic)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use areneon_loop::damage_seat::{
    AdmissionExpect, DamageAwareError, Factory, NativeSeatMaker, SHARED_MEMO_BUDGET, SeatAdmission,
    SeatMaker, SeatParts, Seated, SharedSource, SharedTransport, check_plan, pinned_probe,
};
use areneon_loop::engine::{
    Candidate, Channel, Engine, EngineError, Outcome, Picked, Request, Role, Slot, Start,
};
use areneon_loop::host::{Host, HostError};
use areneon_loop::native_port::{
    Admission, NativeFailure, NativeProbe, ProbeFailure, ProbeQuery, ProbeResult,
};
use areneon_loop::native_probe::{
    LEDGER_SUFFIX, LedgerAdmission, NativeProbeProcess, ProcessSpec, START_TIMEOUT,
    read_ko_blockers,
};
use areneon_loop::observed::SeatTables;
use areneon_loop::plan::{PlanEntry, SeatKind};
use areneon_loop::policy::{DEFAULT_BUCKETS, NullObserver, NullPolicy};
use areneon_loop::record::NativeGameRecord;
use areneon_loop::replay::{RecordedTransport, Verdicts, counts_json, read_games};
use areneon_loop::sampler::Player;
use areneon_loop::shadow::ShadowPolicy;
use areneon_loop::wave::{AttemptError, Config, RecordMode, RunResult, SamplingMode, run};
use areneon_observe::cache::Source;
use areneon_observe::jcs::canonicalize;
use areneon_observe::player_view::Regime;
use serde_json::Value;
use sha2::{Digest, Sha256};

const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A file of the active format's `damage-aware-v3` golden record, under `fixtures/loop/<format>/`.
fn loop_fixture(name: &str) -> PathBuf {
    root().join(format!(
        "fixtures/loop/{}/damage-aware-v3/{name}",
        areneon_loop::active::format_id().unwrap()
    ))
}

/// Runs a test body on a thread with a stack of its own: the observation tables are large fixed-capacity values.
fn on_a_worker(body: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(body)
        .expect("a worker thread")
        .join()
        .expect("the test body passed");
}

// ---------------------------------------------------------------------------------------------------------------------------
// The recorded games and an engine that serves them
// ---------------------------------------------------------------------------------------------------------------------------

struct Req {
    seq: u32,
    upto: usize,
    preview: bool,
    choices: Vec<String>,
    pending: Vec<String>,
}

/// One recorded seat's game.
struct Rec {
    seat: Player,
    team: Vec<Value>,
    channel: Vec<String>,
    requests: Vec<Req>,
    chosen: Vec<String>,
    counts: Value,
    pair: Value,
}

fn texts(value: &Value) -> Vec<String> {
    value
        .as_array()
        .expect("a list")
        .iter()
        .map(|v| v.as_str().expect("a string").to_owned())
        .collect()
}

fn recorded(record: &Value) -> Vec<Rec> {
    record["games"]
        .as_array()
        .expect("games")
        .iter()
        .map(|game| {
            let decisions = game["decisions"].as_array().expect("decisions");
            Rec {
                seat: if game["seat"] == "p1" {
                    Player::P1
                } else {
                    Player::P2
                },
                team: game["team"].as_array().expect("a team").clone(),
                channel: texts(&game["channel"]),
                requests: decisions
                    .iter()
                    .map(|d| Req {
                        seq: d["request_seq"].as_u64().unwrap() as u32,
                        upto: d["channel_len"].as_u64().unwrap() as usize,
                        preview: d["phase"] == "preview",
                        choices: texts(&d["choices"]),
                        pending: texts(&d["pending"]),
                    })
                    .collect(),
                chosen: decisions
                    .iter()
                    .map(|d| d["choice"].as_str().unwrap().to_owned())
                    .collect(),
                counts: game["counts"].clone(),
                pair: game["pair"].clone(),
            }
        })
        .collect()
}

struct Live {
    game: usize,
    next: usize,
}

/// An engine that serves each started game from its record: the recorded seat is the only one that ever has to choose, its
/// requests and its own channel (cut where each request was made) are the recorded ones, and whatever the wave chooses the next
/// request is the next recorded one. The wave's choices are compared with the recorded ones by the tests.
struct ReplayEngine {
    games: Arc<Vec<Rec>>,
    live: Vec<Option<Live>>,
    /// Hand the seat the other seat's request in its channel (the negative control).
    forge: bool,
}

impl ReplayEngine {
    fn new(games: Arc<Vec<Rec>>, slots: usize, forge: bool) -> Self {
        Self {
            games,
            live: (0..slots).map(|_| None).collect(),
            forge,
        }
    }

    fn here(&self, slot: Slot) -> Result<(&Live, &Rec), EngineError> {
        let live = self.live[slot]
            .as_ref()
            .ok_or_else(|| EngineError("no game in the slot".to_owned()))?;
        Ok((live, &self.games[live.game]))
    }
}

impl Engine for ReplayEngine {
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), EngineError> {
        for start in starts {
            // the plan names the recorded game in its `ledger_hash`
            let game: usize = start
                .entry
                .ledger_hash
                .parse()
                .map_err(|_| EngineError("the plan names no recorded game".to_owned()))?;
            self.live[start.slot] = Some(Live { game, next: 0 });
        }
        Ok(())
    }

    fn pending(&self) -> Vec<(Slot, Player)> {
        self.live
            .iter()
            .enumerate()
            .filter_map(|(slot, live)| {
                let live = live.as_ref()?;
                let rec = &self.games[live.game];
                (live.next < rec.requests.len()).then_some((slot, rec.seat))
            })
            .collect()
    }

    fn requests(&mut self, which: &[(Slot, Player)]) -> Result<Vec<Request>, EngineError> {
        which
            .iter()
            .map(|(slot, _)| {
                let (live, rec) = self.here(*slot)?;
                let request = &rec.requests[live.next];
                let mut candidates: Vec<Candidate> = request
                    .choices
                    .iter()
                    .map(|choice| Candidate {
                        choice: choice.clone(),
                        pending: false,
                    })
                    .collect();
                candidates.extend(request.pending.iter().map(|choice| Candidate {
                    choice: choice.clone(),
                    pending: true,
                }));
                Ok(Request {
                    role: if request.preview {
                        Role::Preview
                    } else {
                        Role::Battle
                    },
                    request_seq: request.seq,
                    candidates,
                })
            })
            .collect()
    }

    fn choose(&mut self, picks: &[(Slot, Player, usize)]) -> Result<Vec<Picked>, EngineError> {
        for (slot, _, _) in picks {
            self.here(*slot)?;
            if let Some(live) = self.live[*slot].as_mut() {
                live.next += 1;
            }
        }
        Ok(picks.iter().map(|_| Picked::default()).collect())
    }

    fn outcome(&self, slot: Slot) -> Option<Outcome> {
        let (live, rec) = self.here(slot).ok()?;
        (live.next >= rec.requests.len()).then_some(Outcome {
            winner: None,
            turns: 0,
        })
    }

    fn channel(&mut self, slot: Slot, seat: Player) -> Result<Channel, EngineError> {
        let forge = self.forge;
        let (live, rec) = self.here(slot)?;
        if seat != rec.seat {
            return Ok(Channel::default());
        }
        let at = live.next.min(rec.requests.len() - 1);
        let other = if seat == Player::P1 { "p2" } else { "p1" };
        let own = format!("\"id\":\"{}\"", seat.wire());
        let lines = rec.channel[..rec.requests[at].upto]
            .iter()
            .map(|line| {
                if forge && line.starts_with("|request|") {
                    line.replacen(&own, &format!("\"id\":\"{other}\""), 1)
                } else {
                    line.clone()
                }
            })
            .collect();
        Ok(Channel {
            lines,
            request_hashes: Vec::new(),
        })
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// The maker
// ---------------------------------------------------------------------------------------------------------------------------

/// A native probe that answers nothing: every query goes to the pinned probe (`native:process`, as a probe that never started).
struct Abstaining;

impl NativeProbe for Abstaining {
    fn ask(&mut self, _query: &ProbeQuery) -> Result<ProbeResult, NativeFailure> {
        Err(NativeFailure::Abstain("native:process".to_owned()))
    }
}

/// A native probe that must never be asked.
struct Forbidden;

impl NativeProbe for Forbidden {
    fn ask(&mut self, _query: &ProbeQuery) -> Result<ProbeResult, NativeFailure> {
        Err(NativeFailure::Failure(ProbeFailure::Defect(
            "the native probe was asked under a ledger that refuses the pin".to_owned(),
        )))
    }
}

/// A ledger that admits nothing: the pin is refused.
struct RefusesThePin;

impl Admission for RefusesThePin {
    fn admitted(&self, _query: &ProbeQuery) -> bool {
        false
    }
}

/// A self-consistent admission record made for the test (the real one comes from the admission run): hashed, admitting, bound to
/// `ledger_sha256`.
fn admission(ledger_sha256: &str) -> SeatAdmission {
    let record = serde_json::json!({
        "rule": "admission/1",
        "policy_id": "damage-aware@v3",
        "backend": {"kind": "native-damage-aware", "backend_commit": COMMIT, "probe_commit": COMMIT},
        "ledger_sha256": ledger_sha256,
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
    let hash = Sha256::digest(canonicalize(&record).unwrap().as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    let line = serde_json::json!({"record": record, "record_hash": hash}).to_string();
    SeatAdmission::parse(&line, &expect(ledger_sha256)).expect("a self-consistent record")
}

fn expect(ledger_sha256: &str) -> AdmissionExpect<'_> {
    AdmissionExpect {
        backend_commit: COMMIT,
        probe_commit: COMMIT,
        showdown_commit: COMMIT,
        ledger_sha256,
        forms_sha256: "",
        tables_sha256: "",
    }
}

fn parts(
    record: &'static Value,
    native: Factory<Box<dyn NativeProbe + Send>>,
    ledger: Arc<dyn Admission + Send + Sync>,
) -> SeatParts {
    // one pinned probe and one legality source for the whole run, as the host gives them
    let pinned = SharedTransport::new(Box::new(RecordedTransport::new(record).unwrap()));
    parts_over(record, native, ledger, pinned)
}

fn parts_over(
    record: &'static Value,
    native: Factory<Box<dyn NativeProbe + Send>>,
    ledger: Arc<dyn Admission + Send + Sync>,
    pinned: SharedTransport,
) -> SeatParts {
    let source = SharedSource::new(Box::new(Verdicts::new(record).unwrap()));
    SeatParts {
        tables: SeatTables::shared(&root()).expect("the seat tables"),
        teams: recorded(record).into_iter().map(|r| r.team).collect(),
        regime: Regime::Closed,
        admission: ledger,
        native,
        pinned: Box::new(move || pinned_probe(pinned.clone())),
        source: Box::new(move || -> Box<dyn Source + Send> { Box::new(source.clone()) }),
        // every decision is shadowed
        shadow: ShadowPolicy::new("fedc210b07b5ce31", 1_000_000).unwrap(),
    }
}

fn config(maker: Arc<dyn SeatMaker>) -> Arc<Config> {
    Arc::new(Config {
        policy_id: "policy:test".to_owned(),
        sampling: SamplingMode::Argmax,
        buckets: DEFAULT_BUCKETS.to_vec(),
        record: RecordMode::Null,
        observer: Arc::new(Seated::new(Arc::new(NullObserver), maker)),
    })
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .stack_size(16 << 20)
        .build()
        .unwrap()
}

/// One entry per pick: the recorded seat is the damage-aware one, the other seat the policy (it never has to choose). The game
/// is named in `ledger_hash`; `opponent` is the opponent's team index, which the seat must not be able to see.
fn entry(k: usize, game: usize, seat: Player, opponent: usize) -> Arc<PlanEntry> {
    let mut seats = [SeatKind::Policy, SeatKind::Policy];
    seats[seat.index()] = SeatKind::DamageAware;
    let mut team_indices = [game, game];
    team_indices[1 - seat.index()] = opponent;
    Arc::new(PlanEntry {
        index: k as u32,
        seed: format!("sodium,{:032x}", (k as u128 + 1) * 0x9E37_79B9_7F4A_7C15),
        attempt: 0,
        ledger_hash: game.to_string(),
        team_indices,
        team_hashes: [
            format!("t{}", team_indices[0]),
            format!("t{}", team_indices[1]),
        ],
        seats,
    })
}

fn plan(games: &[Rec], picks: &[usize]) -> Vec<Arc<PlanEntry>> {
    picks
        .iter()
        .enumerate()
        .map(|(k, &g)| entry(k, g, games[g].seat, g))
        .collect()
}

fn play(
    games: &Arc<Vec<Rec>>,
    cfg: &Arc<Config>,
    plan: &[Arc<PlanEntry>],
    slots: usize,
    threads: usize,
    forge: bool,
) -> Result<RunResult, AttemptError> {
    let games = games.clone();
    run(
        &pool(threads),
        cfg,
        plan,
        slots,
        move |n| ReplayEngine::new(games.clone(), n, forge),
        &mut NullPolicy,
    )
}

fn seat_choices(record: &NativeGameRecord, seat: Player) -> Vec<String> {
    record
        .choices
        .iter()
        .filter(|c| c.player == seat)
        .map(|c| c.choice.clone())
        .collect()
}

fn leak(record: Value) -> &'static Value {
    Box::leak(Box::new(record))
}

fn fixture() -> &'static Value {
    leak(read_games(&loop_fixture("games.json")).expect("games"))
}

/// Every recorded game once, the wave's choices and counts against the TypeScript actor's. Returns the routing totals
/// `(native, unadmitted, abstained, probe_runs)`.
fn check_every_game(games: &Arc<Vec<Rec>>, cfg: &Arc<Config>) -> (u64, u64, u64, u64) {
    let picks: Vec<usize> = (0..games.len()).collect();
    let plan = plan(games, &picks);
    let result = play(games, cfg, &plan, 6, 2, false).expect("the wave plays the games");
    assert_eq!(result.records.len(), games.len());
    assert_eq!(result.stats.damage_aware.len(), games.len());
    let (mut native, mut unadmitted, mut abstained, mut runs) = (0, 0, 0, 0);
    for (k, rec) in games.iter().enumerate() {
        let at = format!("game {k}");
        assert_eq!(
            seat_choices(&result.records[k], rec.seat),
            rec.chosen,
            "{at}"
        );
        let report = &result.stats.damage_aware[k];
        assert_eq!((report.plan_index, report.seat), (k as u32, rec.seat));
        assert_eq!(counts_json(&report.report.counts), rec.counts, "{at}");
        // the shadow check ran on every decision and found nothing
        let shadow = &report.report.shadow;
        assert_eq!(shadow.decisions as usize, rec.requests.len(), "{at}");
        assert_eq!(shadow.sampled, shadow.decisions, "{at}");
        assert_eq!(shadow.equal, shadow.sampled, "{at}");
        assert_eq!(shadow.reference_errors, 0, "{at}");
        assert!(shadow.differences.is_empty(), "{at}");
        let routing = &report.report.routing;
        // every unadmitted query has exactly one reason
        assert_eq!(
            routing.unadmitted_by.values().sum::<u64>(),
            routing.unadmitted,
            "{at}"
        );
        native += routing.native;
        unadmitted += routing.unadmitted;
        abstained += routing.abstained.values().sum::<u64>();
        runs += report.report.counts.probe_runs;
    }
    // the policy seat of each game never had a decision, so nothing but the damage-aware seats counted
    assert_eq!(
        result.stats.scripted_decisions,
        games.iter().map(|g| g.requests.len() as u64).sum::<u64>()
    );
    assert_eq!(result.stats.policy_decisions, 0);
    (native, unadmitted, abstained, runs)
}

#[test]
fn in_a_wave_the_seat_gives_every_choice_and_count_of_the_typescript_actor() {
    on_a_worker(|| {
        let record = fixture();
        let games = Arc::new(recorded(record));
        let maker = NativeSeatMaker::new(
            parts(
                record,
                Box::new(|| -> Box<dyn NativeProbe + Send> { Box::new(Abstaining) }),
                Arc::new(areneon_loop::native_port::AllAdmitted),
            ),
            Some(&admission("test-ledger")),
        )
        .unwrap();
        let (native, unadmitted, abstained, runs) =
            check_every_game(&games, &config(Arc::new(maker)));
        // every probe the seats ran went to the pinned probe, and the routing counted each of them
        assert_eq!((native, unadmitted), (0, 0));
        assert!(runs > 0, "no probe query was run");
        assert_eq!(abstained, runs);
    });
}

#[test]
fn a_ledger_that_refuses_the_pin_routes_every_probe_query_to_the_pinned_probe() {
    on_a_worker(|| {
        let record = fixture();
        let games = Arc::new(recorded(record));
        let maker = NativeSeatMaker::new(
            parts(
                record,
                Box::new(|| -> Box<dyn NativeProbe + Send> { Box::new(Forbidden) }),
                Arc::new(RefusesThePin),
            ),
            Some(&admission("test-ledger")),
        )
        .unwrap();
        let (native, unadmitted, abstained, runs) =
            check_every_game(&games, &config(Arc::new(maker)));
        assert_eq!((native, abstained), (0, 0));
        assert!(runs > 0, "no probe query was run");
        assert_eq!(unadmitted, runs);
    });
}

#[test]
fn records_and_reports_are_equal_for_any_slot_and_thread_count() {
    on_a_worker(|| {
        let record = fixture();
        let games = Arc::new(recorded(record));
        // two rounds over the recorded games: 40 entries
        let picks: Vec<usize> = (0..40).map(|k| k % games.len()).collect();
        let plan = plan(&games, &picks);
        let mut seen: Vec<(Vec<String>, Vec<String>)> = Vec::new();
        for (slots, threads) in [(4, 1), (6, 2), (11, 4), (40, 3)] {
            let maker = NativeSeatMaker::new(
                parts(
                    record,
                    Box::new(|| -> Box<dyn NativeProbe + Send> { Box::new(Abstaining) }),
                    Arc::new(areneon_loop::native_port::AllAdmitted),
                ),
                Some(&admission("test-ledger")),
            )
            .unwrap();
            let cfg = config(Arc::new(maker));
            let result = play(&games, &cfg, &plan, slots, threads, false).unwrap();
            let bytes: Vec<String> = result.records.iter().map(|r| r.to_json().jcs()).collect();
            let reports: Vec<String> = result
                .stats
                .damage_aware
                .iter()
                .map(|r| format!("{r:?}"))
                .collect();
            assert_eq!(reports.len(), 40);
            // the second round of a game is the first one's twin
            for k in 0..20 {
                assert_eq!(
                    result.stats.damage_aware[k].report.counts,
                    result.stats.damage_aware[k + 20].report.counts
                );
            }
            seen.push((bytes, reports));
        }
        assert!(seen.windows(2).all(|w| w[0] == w[1]));
    });
}

/// The cross-game memo of the pinned service changes nothing a run writes: the records and the reports of a run with the memo and of
/// one whose budget is zero (it remembers nothing) are byte-equal, and the memo did answer queries by itself.
#[test]
fn the_pinned_memo_changes_no_record_and_no_report() {
    on_a_worker(|| {
        let record = fixture();
        let games = Arc::new(recorded(record));
        // two rounds over the recorded games: the second round's queries repeat the first's
        let picks: Vec<usize> = (0..40).map(|k| k % games.len()).collect();
        let plan = plan(&games, &picks);
        let run_with = |budget: usize| {
            let pinned = SharedTransport::with_budget(
                Box::new(RecordedTransport::new(record).unwrap()),
                budget,
            );
            let maker = NativeSeatMaker::new(
                parts_over(
                    record,
                    Box::new(|| -> Box<dyn NativeProbe + Send> { Box::new(Abstaining) }),
                    Arc::new(areneon_loop::native_port::AllAdmitted),
                    pinned.clone(),
                ),
                Some(&admission("test-ledger")),
            )
            .unwrap();
            let result = play(&games, &config(Arc::new(maker)), &plan, 6, 2, false).unwrap();
            let bytes: Vec<String> = result.records.iter().map(|r| r.to_json().jcs()).collect();
            let reports: Vec<String> = result
                .stats
                .damage_aware
                .iter()
                .map(|r| format!("{r:?}"))
                .collect();
            (bytes, reports, pinned.stats())
        };
        let (bytes_on, reports_on, on) = run_with(SHARED_MEMO_BUDGET);
        let (bytes_off, reports_off, off) = run_with(0);
        assert_eq!(bytes_on, bytes_off);
        assert_eq!(reports_on, reports_off);
        assert!(on.hits > 0, "the memo answered nothing");
        assert_eq!((off.hits, off.entries, off.bytes), (0, 0, 0));
        assert_eq!(on.hits + on.misses, off.misses);
    });
}

#[test]
fn a_plan_that_seats_the_damage_aware_without_an_admitted_seat_fails_closed_at_its_start() {
    on_a_worker(|| {
        let record = fixture();
        let games = Arc::new(recorded(record));
        let plan = plan(&games, &[0, 1, 2]);
        // no maker in the run: a typed error naming the missing admission, before any engine is built
        let cfg = Arc::new(Config {
            policy_id: "policy:test".to_owned(),
            sampling: SamplingMode::Argmax,
            buckets: DEFAULT_BUCKETS.to_vec(),
            record: RecordMode::Null,
            observer: Arc::new(NullObserver),
        });
        assert_eq!(
            check_plan(false, &plan),
            Err(DamageAwareError::NotConfigured)
        );
        let built = AtomicUsize::new(0);
        let error = run(
            &pool(1),
            &cfg,
            &plan,
            4,
            |n| {
                built.fetch_add(1, Ordering::SeqCst);
                ReplayEngine::new(games.clone(), n, false)
            },
            &mut NullPolicy,
        )
        .unwrap_err();
        assert_eq!(
            error,
            AttemptError::DamageAware(DamageAwareError::NotConfigured)
        );
        assert!(error.to_string().contains("admission"));
        assert_eq!(built.load(Ordering::SeqCst), 0);
        let host = Host::new(Arc::new(pool(1)), &cfg, plan, 4, |n| {
            ReplayEngine::new(games.clone(), n, false)
        })
        .err()
        .expect("the host refuses the plan");
        assert_eq!(
            host,
            HostError::Attempt(AttemptError::DamageAware(DamageAwareError::NotConfigured))
        );
        // and no maker can be built without the record: a run config that seats it natively stops here
        let missing = std::env::temp_dir().join("areneon-no-such-seat-admission.json");
        assert_eq!(
            SeatAdmission::read(&missing, &expect("test-ledger")),
            Err(DamageAwareError::MissingAdmission)
        );
        let refused = NativeSeatMaker::new(
            parts(
                record,
                Box::new(|| -> Box<dyn NativeProbe + Send> { Box::new(Abstaining) }),
                Arc::new(areneon_loop::native_port::AllAdmitted),
            ),
            None,
        );
        assert!(matches!(refused, Err(DamageAwareError::MissingAdmission)));
        // a plan that seats no damage-aware needs nothing
        let plain = [Arc::new(PlanEntry {
            seats: [SeatKind::Policy, SeatKind::Policy],
            ..(*entry(0, 0, Player::P1, 0)).clone()
        })];
        assert_eq!(check_plan(false, &plain), Ok(()));
    });
}

/// The invariance and its controls: the seat reads its own channel, its own team and the legal set, and nothing the plan or the
/// opponent knows.
#[test]
fn opponents_that_differ_in_everything_unrevealed_change_nothing_and_a_forged_channel_stops_the_attempt()
 {
    on_a_worker(|| {
        let record = fixture();
        let games = Arc::new(recorded(record));
        let maker = |ledger: &str| -> Arc<dyn SeatMaker> {
            Arc::new(
                NativeSeatMaker::new(
                    parts(
                        record,
                        Box::new(|| -> Box<dyn NativeProbe + Send> { Box::new(Abstaining) }),
                        Arc::new(areneon_loop::native_port::AllAdmitted),
                    ),
                    Some(&admission(ledger)),
                )
                .unwrap(),
            )
        };
        // (1) the same recorded seat against two different opponents: another team, another seed, another team hash
        let cfg = config(maker("test-ledger"));
        let own = 14;
        let rival = [
            entry(0, own, games[own].seat, own),
            entry(1, own, games[own].seat, 3),
        ];
        assert_ne!(rival[0].team_indices, rival[1].team_indices);
        assert_ne!(rival[0].seed, rival[1].seed);
        let result = play(&games, &cfg, &rival, 2, 2, false).unwrap();
        assert_eq!(
            seat_choices(&result.records[0], games[own].seat),
            seat_choices(&result.records[1], games[own].seat)
        );
        assert_eq!(
            result.stats.damage_aware[0].report,
            result.stats.damage_aware[1].report
        );
        // (2) two battles of a pair differ only in the opponent's unrevealed fields: at every request whose channel prefix is
        // equal the choice is equal
        let mut compared = 0;
        for a in 0..games.len() {
            if games[a].pair.is_null() {
                continue;
            }
            for b in a + 1..games.len() {
                if games[a].pair != games[b].pair || games[a].seat != games[b].seat {
                    continue;
                }
                let both = plan(&games, &[a, b]);
                let result = play(&games, &cfg, &both, 2, 2, false).unwrap();
                let one = seat_choices(&result.records[0], games[a].seat);
                let two = seat_choices(&result.records[1], games[b].seat);
                for (at, first) in games[a].requests.iter().enumerate() {
                    for (to, second) in games[b].requests.iter().enumerate() {
                        if first.upto == second.upto
                            && games[a].channel[..first.upto] == games[b].channel[..second.upto]
                        {
                            compared += 1;
                            assert_eq!(one[at], two[to]);
                        }
                    }
                }
            }
        }
        // measured on the committed record (the eleven equal-channel requests of its pairs)
        assert_eq!(compared, 11);
        // negative control: a channel that carries the other seat's request is not a player's own view; the attempt fails
        let forged = play(&games, &cfg, &plan(&games, &[0]), 1, 1, true).unwrap_err();
        assert!(
            matches!(
                forged,
                AttemptError::DamageAware(DamageAwareError::Channel(_))
            ),
            "{forged:?}"
        );
    });
}

// ---------------------------------------------------------------------------------------------------------------------------
// With the built native probe
// ---------------------------------------------------------------------------------------------------------------------------

/// The probe process and the committed ledger under the pinned engine, or `None` where there is none (a skip) and none is required.
#[allow(clippy::type_complexity)]
fn built_probe() -> Option<(ProcessSpec, (Vec<String>, Vec<String>), LedgerAdmission)> {
    let var = |name: &str| std::env::var(name).ok();
    let (Some(bin), Some(data), Some(commit), Some(engine)) = (
        var("ARENEON_NINJASK_PROBE"),
        var("ARENEON_NINJASK_DATA"),
        var("ARENEON_NINJASK_COMMIT"),
        var("ARENEON_SHOWDOWN_COMMIT"),
    ) else {
        assert!(
            var("ARENEON_REQUIRE_NINJASK").as_deref() != Some("1"),
            "the native probe process and the two commits are required here"
        );
        eprintln!("skipped: no native probe process");
        return None;
    };
    let format_id = areneon_loop::active::format_id().unwrap();
    let spec = ProcessSpec {
        bin: PathBuf::from(bin),
        prefix: Vec::new(),
        dex: PathBuf::from(data).join(format!("format/{format_id}.json")),
        timeout: Duration::from_secs(120),
        start: START_TIMEOUT,
    };
    let blockers = read_ko_blockers(&root().join(format!("config/mechanics/{format_id}.json")))
        .expect("the mechanics config's ko blockers");
    let ledger = LedgerAdmission::read(
        &root().join(format!(
            "config/backends/{format_id}.native-probe.admission.{LEDGER_SUFFIX}.jsonl"
        )),
        &commit,
        &engine,
    )
    .expect("the committed ledger for the vendored fork")
    .with_form_table(
        &root().join(format!("fixtures/showdown/{format_id}/form-table.json")),
        &engine,
    )
    .expect("the engine's form table");
    Some((spec, blockers, ledger))
}

#[test]
fn with_the_real_native_probe_the_wave_seat_still_equals_the_typescript_actor() {
    let Some((spec, blockers, ledger)) = built_probe() else {
        return;
    };
    on_a_worker(move || {
        let record = fixture();
        let games = Arc::new(recorded(record));
        let sha = ledger.sha256().to_owned();
        let native: Factory<Box<dyn NativeProbe + Send>> =
            Box::new(move || -> Box<dyn NativeProbe + Send> {
                Box::new(NativeProbeProcess::new(spec.clone(), blockers.clone()))
            });
        let maker = NativeSeatMaker::new(
            parts(record, native, Arc::new(ledger)),
            Some(&admission(&sha)),
        )
        .unwrap();
        let (native, unadmitted, abstained, runs) =
            check_every_game(&games, &config(Arc::new(maker)));
        eprintln!(
            "wave seat, committed ledger: {native} native, {unadmitted} not admitted, {abstained} abstained of {runs} probe runs"
        );
        // every probe run is routed somewhere and counted; how many the ledger leaves to the pin depends on its size
        assert_eq!(native + unadmitted + abstained, runs);
        assert!(native > 0, "the committed ledger admitted nothing");
    });
}
