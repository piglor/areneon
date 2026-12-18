//! Replay of recorded `damage-aware@v3` games through the native seat (ADR-032 step L4b-2b-ii, #1588).
//!
//! A games record (`fixtures/loop/<format>/damage-aware-v3/games.json`, written by `packages/showdown-bridge/test/support/damage-aware-games.ts`,
//! or a fresh one from `packages/team-dataset/scripts/differential-native-seat.ts`) holds seeded battles played by the TypeScript
//! actor: each seat's channel, own team, every request's legal set, the actor's choice and counts and the probe queries each decision
//! ran, plus the validator's verdict of every set the actor asked about and every probe answer it met. [`play_game`] feeds the
//! channel to the native seat, answers the validator from the record and the probe from whatever the caller gives, and
//! [`mismatches`] says where the choices, the counts or the queries asked differ from the TypeScript actor's. The comparison used by
//! the tests, by the shadow tests and by the admission example is this one.
//!
//! [`Cross`] is the per-query comparison: it asks the native probe and the recorded (pinned) probe the same query, counts the
//! queries both answered and lists the ones whose answers differ, and hands the recorded answer on, so a difference shows in the
//! list and never in a choice.

#![allow(clippy::pedantic)]

use std::cell::RefCell;
use std::fs;
use std::path::Path;
use std::rc::Rc;

use areneon_observe::cache::{Key, LegalityCache, LegalityError, Limits, Outcome, Source, Verdict};
use areneon_observe::player_view::Regime;
use areneon_observe_core::player_view::Seat;
use serde_json::{Map, Value, json};

use crate::damage_aware::Counts;
use crate::native_port::{
    NativeFailure, NativeProbe, Probe, ProbeFailure, ProbeQuery, ProbeResult,
};
use crate::observed::{DamageAwareSeat, SeatTables};
use crate::seat_log::SeatChannel;
use crate::shadow::{ShadowPolicy, ShadowReport, ShadowedSeat};
use crate::wire::{Transport, TransportError, query_key};

/// Read a games record.
///
/// # Errors
/// The file is unreadable or not JSON.
pub fn read_games(path: &Path) -> Result<Value, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn text(value: &Value) -> Result<String, String> {
    value
        .as_str()
        .map(ToString::to_string)
        .ok_or_else(|| "a record field is not a string".to_string())
}

fn list(value: &Value) -> Result<&Vec<Value>, String> {
    value
        .as_array()
        .ok_or_else(|| "a record field is not a list".to_string())
}

fn texts(value: &Value) -> Result<Vec<String>, String> {
    list(value)?.iter().map(text).collect()
}

fn uint(value: &Value) -> Result<u64, String> {
    value
        .as_u64()
        .ok_or_else(|| "a record field is not an unsigned integer".to_string())
}

fn object(value: &Value) -> Result<&Map<String, Value>, String> {
    value
        .as_object()
        .ok_or_else(|| "a record field is not an object".to_string())
}

/// The nine counts and `probe_refusals` as the record writes them.
#[must_use]
pub fn counts_json(counts: &Counts) -> Value {
    json!({
        "decisions": counts.decisions,
        "preview_decisions": counts.preview_decisions,
        "scored_decisions": counts.scored_decisions,
        "queries": counts.queries,
        "probe_runs": counts.probe_runs,
        "unsupported_queries": counts.unsupported_queries,
        "reader_fallbacks": counts.reader_fallbacks,
        "assumed_set_fallbacks": counts.assumed_set_fallbacks,
        "epsilon_plays": counts.epsilon_plays,
        "probe_refusals": counts.probe_refusals,
    })
}

/// The recorded pinned-probe answers as a [`Transport`]: the query's canonical JSON finds its answer; a query the TypeScript actor
/// never asked has none and stops the replay.
#[derive(Debug)]
pub struct RecordedTransport<'f> {
    answers: &'f Map<String, Value>,
}

impl<'f> RecordedTransport<'f> {
    /// # Errors
    /// The record has no `probe` table.
    pub fn new(record: &'f Value) -> Result<Self, String> {
        Ok(Self {
            answers: object(&record["probe"])?,
        })
    }
}

impl Transport for RecordedTransport<'_> {
    fn call(&mut self, query: &Value) -> Result<Value, TransportError> {
        let key = areneon_observe::jcs::canonicalize(query)
            .map_err(|e| TransportError(format!("a query that cannot be canonicalised: {e:?}")))?;
        self.answers
            .get(&key)
            .cloned()
            .ok_or_else(|| TransportError("the recorded actor never asked this query".to_string()))
    }
}

/// A probe that remembers the canonical key of every query asked of it, in order.
pub struct Logged<P> {
    inner: P,
    asked: Rc<RefCell<Vec<String>>>,
}

impl<P> Logged<P> {
    #[must_use]
    pub fn new(inner: P) -> (Self, Rc<RefCell<Vec<String>>>) {
        let asked = Rc::new(RefCell::new(Vec::new()));
        (
            Self {
                inner,
                asked: Rc::clone(&asked),
            },
            asked,
        )
    }
}

impl<P: Probe> Probe for Logged<P> {
    fn ask(&mut self, query: &ProbeQuery) -> Result<ProbeResult, ProbeFailure> {
        match query_key(query) {
            Ok(key) => self.asked.borrow_mut().push(key),
            Err(e) => return Err(ProbeFailure::Defect(format!("{e:?}"))),
        }
        self.inner.ask(query)
    }
}

/// A probe shared by handle: the seat owns one handle and the caller keeps another to read the probe's own counts afterwards.
pub struct Shared<P>(Rc<RefCell<P>>);

impl<P> Shared<P> {
    #[must_use]
    pub fn new(probe: P) -> Self {
        Self(Rc::new(RefCell::new(probe)))
    }

    /// The probe, for its counts.
    #[must_use]
    pub fn get(&self) -> std::cell::Ref<'_, P> {
        self.0.borrow()
    }
}

impl<P> Clone for Shared<P> {
    fn clone(&self) -> Self {
        Self(Rc::clone(&self.0))
    }
}

impl<P: Probe> Probe for Shared<P> {
    fn ask(&mut self, query: &ProbeQuery) -> Result<ProbeResult, ProbeFailure> {
        self.0.borrow_mut().ask(query)
    }
}

/// The per-query comparison of a native probe with the pinned probe.
pub struct Cross<N, F> {
    native: N,
    reference: F,
    /// Queries the native probe answered (an answer, `unsupported` or a failure) and the reference answered the same.
    pub checked: u64,
    /// Queries the native probe left to the pinned probe.
    pub abstained: u64,
    /// Canonical keys of the queries the two answered differently.
    pub differences: Vec<String>,
}

impl<N, F> Cross<N, F> {
    #[must_use]
    pub const fn new(native: N, reference: F) -> Self {
        Self {
            native,
            reference,
            checked: 0,
            abstained: 0,
            differences: Vec::new(),
        }
    }

    #[must_use]
    pub const fn native(&self) -> &N {
        &self.native
    }
}

impl<N: NativeProbe, F: Probe> Probe for Cross<N, F> {
    fn ask(&mut self, query: &ProbeQuery) -> Result<ProbeResult, ProbeFailure> {
        let reference = self.reference.ask(query);
        let native = match self.native.ask(query) {
            Ok(result) => Some(Ok(result)),
            Err(NativeFailure::Failure(failure)) => Some(Err(failure)),
            Err(NativeFailure::Abstain(_)) => None,
        };
        match native {
            None => self.abstained += 1,
            Some(native) => {
                self.checked += 1;
                if native != reference {
                    self.differences
                        .push(query_key(query).unwrap_or_else(|e| format!("{e:?}")));
                }
            }
        }
        reference
    }
}

/// The validator's verdicts, from the record.
pub struct Verdicts<'f> {
    outcomes: &'f Map<String, Value>,
}

impl<'f> Verdicts<'f> {
    /// # Errors
    /// The record has no `legality` table.
    pub fn new(record: &'f Value) -> Result<Self, String> {
        Ok(Self {
            outcomes: object(&record["legality"])?,
        })
    }
}

impl Source for Verdicts<'_> {
    fn resolve(
        &mut self,
        format_id: &str,
        commit: &str,
        sets: &[Value],
    ) -> Result<Vec<Outcome>, LegalityError> {
        sets.iter()
            .map(|set| {
                let key = Key::of(format_id, commit, set)?.hex();
                let recorded = self.outcomes.get(&key).ok_or_else(|| {
                    LegalityError::Service(format!("no recorded verdict for set {key}"))
                })?;
                let problems = recorded["problems"]
                    .as_array()
                    .ok_or_else(|| LegalityError::Service("a verdict has no problems".to_string()))?
                    .iter()
                    .filter_map(|p| p.as_str().map(ToString::to_string))
                    .collect();
                Ok(Outcome {
                    verdict: if recorded["verdict"] == "legal" {
                        Verdict::Legal
                    } else {
                        Verdict::Refused
                    },
                    problems,
                    paste: recorded["paste"].as_str().map(ToString::to_string),
                    round_trip_ok: recorded["round_trip_ok"].as_bool().unwrap_or(false),
                })
            })
            .collect()
    }
}

/// What the native seat did at one decision.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionResult {
    pub request_seq: u64,
    pub chosen: String,
    /// The seat's counts after the decision.
    pub counts: Value,
    /// The canonical keys of the probe queries the decision ran, in order.
    pub asked: Vec<String>,
    /// The channel length the decision was made at.
    pub channel_len: usize,
}

struct Setup {
    seat: Seat,
    team: Vec<Value>,
    channel: Box<SeatChannel>,
    cache: LegalityCache,
}

fn setup(record: &Value, game: &Value) -> Result<Setup, String> {
    let seat = if game["seat"] == "p1" {
        Seat::P1
    } else {
        Seat::P2
    };
    let mut channel = Box::new(SeatChannel::open(seat, Regime::Closed));
    for line in list(&game["channel"])? {
        channel
            .push(line.as_str().ok_or("a channel line is not a string")?)
            .map_err(|e| e.to_string())?;
    }
    let cache = LegalityCache::in_memory(
        &text(&record["format_id"])?,
        &text(&record["engine_commit"])?,
        Limits::default(),
    )
    .map_err(|e| e.to_string())?;
    Ok(Setup {
        seat,
        team: list(&game["team"])?.clone(),
        channel,
        cache,
    })
}

struct Request {
    seq: u64,
    upto: usize,
    choices: Vec<String>,
    pending: Vec<String>,
}

fn requests(game: &Value) -> Result<Vec<Request>, String> {
    list(&game["decisions"])?
        .iter()
        .map(|record| {
            Ok(Request {
                seq: uint(&record["request_seq"])?,
                upto: usize::try_from(uint(&record["channel_len"])?)
                    .map_err(|_| "a channel length".to_string())?,
                choices: texts(&record["choices"])?,
                pending: texts(&record["pending"])?,
            })
        })
        .collect()
}

/// Play one recorded game with the native seat; `probe` answers the probe queries. The decisions come back in order.
///
/// # Errors
/// The record is not of the shape it should be, or the seat met a defect (a line the reader cannot take, a query nobody answers).
pub fn play_game<P: Probe>(
    record: &Value,
    tables: &SeatTables,
    game: &Value,
    probe: P,
) -> Result<Vec<DecisionResult>, String> {
    let Setup {
        seat,
        team,
        channel,
        mut cache,
    } = setup(record, game)?;
    let mut source = Verdicts::new(record)?;
    let (probe, asked) = Logged::new(probe);
    let mut native = DamageAwareSeat::new(tables, seat, team, probe).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for request in requests(game)? {
        let before = asked.borrow().len();
        let chosen = native
            .decide(
                &channel,
                request.upto,
                &request.choices,
                &request.pending,
                &mut cache,
                &mut source,
            )
            .map_err(|e| e.to_string())?;
        out.push(DecisionResult {
            request_seq: request.seq,
            chosen,
            counts: counts_json(native.counts()),
            asked: asked.borrow()[before..].to_vec(),
            channel_len: request.upto,
        });
    }
    Ok(out)
}

/// Play one recorded game with a shadowed seat (`primary` is the probe the loop uses, `reference` the pinned probe). The choices
/// are the primary seat's; the shadow's report says where the reference seat chose otherwise.
///
/// # Errors
/// As [`play_game`].
pub fn play_game_shadowed<P: Probe, R: Probe>(
    record: &Value,
    tables: &SeatTables,
    game: &Value,
    probes: (P, R),
    policy: ShadowPolicy,
    game_number: u64,
) -> Result<(Vec<DecisionResult>, ShadowReport), String> {
    let Setup {
        seat,
        team,
        channel,
        mut cache,
    } = setup(record, game)?;
    let mut source = Verdicts::new(record)?;
    let (primary, asked) = Logged::new(probes.0);
    let primary =
        DamageAwareSeat::new(tables, seat, team.clone(), primary).map_err(|e| e.to_string())?;
    let reference =
        DamageAwareSeat::new(tables, seat, team, probes.1).map_err(|e| e.to_string())?;
    let backing = (
        LegalityCache::in_memory(
            &text(&record["format_id"])?,
            &text(&record["engine_commit"])?,
            Limits::default(),
        )
        .map_err(|e| e.to_string())?,
        Box::new(Verdicts::new(record)?) as Box<dyn Source + Send + '_>,
    );
    let mut shadowed = ShadowedSeat::new(primary, reference, backing, policy, game_number);
    let mut out = Vec::new();
    for request in requests(game)? {
        let before = asked.borrow().len();
        let chosen = shadowed
            .decide(
                request.seq,
                &channel,
                request.upto,
                &request.choices,
                &request.pending,
                &mut cache,
                &mut source,
            )
            .map_err(|e| e.to_string())?;
        out.push(DecisionResult {
            request_seq: request.seq,
            chosen,
            counts: counts_json(shadowed.primary().counts()),
            asked: asked.borrow()[before..].to_vec(),
            channel_len: request.upto,
        });
    }
    Ok((out, shadowed.report().clone()))
}

/// Where a played game differs from the TypeScript actor's record: the choice, the nine counts and the queries asked at each
/// decision. Empty when they are equal.
#[must_use]
pub fn mismatches(game: &Value, played: &[DecisionResult]) -> Vec<String> {
    let at = format!(
        "{}/{}",
        game["corpus"].as_str().unwrap_or("?"),
        game["battle"].as_str().unwrap_or("?")
    );
    let Some(records) = game["decisions"].as_array() else {
        return vec![format!("{at}: no decisions")];
    };
    let mut out = Vec::new();
    if records.len() != played.len() {
        out.push(format!(
            "{at}: {} decisions recorded, {} played",
            records.len(),
            played.len()
        ));
    }
    for (record, played) in records.iter().zip(played) {
        let seq = played.request_seq;
        if record["choice"].as_str() != Some(played.chosen.as_str()) {
            out.push(format!("{at} request {seq}: the choice differs"));
        }
        if record["counts"] != played.counts {
            out.push(format!("{at} request {seq}: the counts differ"));
        }
        let keys: Vec<&str> = record["probe_keys"]
            .as_array()
            .map(|keys| keys.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        if keys != played.asked {
            out.push(format!("{at} request {seq}: the queries asked differ"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_port::AllAdmitted;
    use crate::native_port::Routed;
    use crate::wire::WireProbe;
    use std::path::PathBuf;

    fn root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    /// A file of the active format's `damage-aware-v3` golden record, under `fixtures/loop/<format>/`.
    fn loop_fixture(name: &str) -> PathBuf {
        root().join(format!(
            "fixtures/loop/{}/damage-aware-v3/{name}",
            crate::active::format_id().unwrap()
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

    /// A native probe with one fixed answer.
    struct Fixed(Result<ProbeResult, NativeFailure>);
    impl NativeProbe for Fixed {
        fn ask(&mut self, _query: &ProbeQuery) -> Result<ProbeResult, NativeFailure> {
            self.0.clone()
        }
    }

    /// A native probe that scores nothing: `unsupported` for every damage and speed query, the stats left to the pinned probe
    /// (without them the seat cannot build its foes). Its choices differ from the TypeScript actor's.
    struct Mute;
    impl NativeProbe for Mute {
        fn ask(&mut self, query: &ProbeQuery) -> Result<ProbeResult, NativeFailure> {
            match query {
                ProbeQuery::Stats { .. } => Err(NativeFailure::Abstain("kind:stats".to_string())),
                _ => Ok(ProbeResult::Unsupported),
            }
        }
    }

    fn abstains() -> Fixed {
        Fixed(Err(NativeFailure::Abstain("move:counter".to_string())))
    }

    #[test]
    fn replay_reproduces_the_record_and_names_every_difference() {
        on_a_worker(|| {
            let record = read_games(&loop_fixture("games.json")).expect("the games record");
            let tables = SeatTables::shared(&root()).expect("the seat tables");
            let game = &record["games"][0];
            // the recorded probe answers: nothing differs
            let recorded = || WireProbe::new(RecordedTransport::new(&record).unwrap());
            let played = play_game(&record, tables, game, recorded()).expect("a game");
            assert_eq!(mismatches(game, &played), Vec::<String>::new());
            // the same through Routed, native abstaining on everything: the recorded probe answers all
            let routed = Routed::new(abstains(), recorded(), AllAdmitted);
            let again = play_game(&record, tables, game, routed).expect("a routed game");
            assert_eq!(again, played);
            // a probe that answers nothing changes what is asked of the answers, and every difference is named
            let silent = Routed::new(Mute, recorded(), AllAdmitted);
            let muted = play_game(&record, tables, game, silent).expect("a muted game");
            let named = mismatches(game, &muted);
            assert!(
                named.iter().any(|m| m.contains("the choice differs"))
                    || named.iter().any(|m| m.contains("the counts differ")),
                "{named:?}"
            );
            assert!(
                mismatches(game, &played[..1])
                    .iter()
                    .any(|m| m.contains("decisions recorded"))
            );
            assert_eq!(
                mismatches(&json!({}), &[]),
                vec!["?/?: no decisions".to_string()]
            );
        });
    }

    #[test]
    fn cross_counts_agreement_abstention_and_difference() {
        let record = json!({"probe": {}});
        let query = ProbeQuery::Stats {
            set: "A".to_string(),
        };
        let key = query_key(&query).unwrap();
        let mut answers = Map::new();
        answers.insert(key.clone(), json!({"kind": "unsupported"}));
        let recorded = json!({ "probe": answers });
        let reference = || WireProbe::new(RecordedTransport::new(&recorded).unwrap());
        let mut same = Cross::new(Fixed(Ok(ProbeResult::Unsupported)), reference());
        assert_eq!(same.ask(&query), Ok(ProbeResult::Unsupported));
        assert_eq!(
            (same.checked, same.abstained, same.differences.len()),
            (1, 0, 0)
        );
        let mut away = Cross::new(abstains(), reference());
        assert_eq!(away.ask(&query), Ok(ProbeResult::Unsupported));
        assert_eq!((away.checked, away.abstained), (0, 1));
        let refuses = Fixed(Err(NativeFailure::Failure(ProbeFailure::Unqueueable)));
        let mut other = Cross::new(refuses, reference());
        assert_eq!(other.ask(&query), Ok(ProbeResult::Unsupported));
        assert_eq!(other.differences, vec![key]);
        let _native: &Fixed = other.native();
        let shared = Shared::new(Cross::new(abstains(), reference()));
        let mut handle = shared.clone();
        assert_eq!(handle.ask(&query), Ok(ProbeResult::Unsupported));
        assert_eq!(shared.get().abstained, 1);
        // a query the record never met stops the replay
        let mut empty = WireProbe::new(RecordedTransport::new(&record).unwrap());
        assert!(matches!(empty.ask(&query), Err(ProbeFailure::Defect(_))));
        assert!(RecordedTransport::new(&json!({})).is_err());
        assert!(Verdicts::new(&json!({})).is_err());
    }

    #[test]
    fn a_shadow_counts_equal_and_differing_choices_and_never_changes_a_choice() {
        on_a_worker(|| {
            let record = read_games(&loop_fixture("games.json")).expect("the games record");
            let tables = SeatTables::shared(&root()).expect("the seat tables");
            let recorded = || WireProbe::new(RecordedTransport::new(&record).unwrap());
            let always = ShadowPolicy::new("fedc210b07b5ce31", 1_000_000).unwrap();
            let never = ShadowPolicy::new("fedc210b07b5ce31", 0).unwrap();
            let mut differing = 0;
            for (number, game) in record["games"].as_array().unwrap().iter().enumerate() {
                let total = game["decisions"].as_array().unwrap().len() as u64;
                // two equal probes: every decision shadowed and equal, and the game is the TypeScript actor's
                let (played, report) = play_game_shadowed(
                    &record,
                    tables,
                    game,
                    (recorded(), recorded()),
                    always.clone(),
                    number as u64,
                )
                .expect("a shadowed game");
                assert_eq!(mismatches(game, &played), Vec::<String>::new());
                assert_eq!(
                    (report.decisions, report.sampled, report.equal),
                    (total, total, total)
                );
                assert!(report.differences.is_empty() && report.reference_errors == 0);
                // shadowing changes nothing about the game: the played choices, counts and asked queries equal an unshadowed run's
                let (quiet, _) = play_game_shadowed(
                    &record,
                    tables,
                    game,
                    (recorded(), recorded()),
                    never.clone(),
                    number as u64,
                )
                .expect("a quiet game");
                assert_eq!(quiet, played);
                // a primary that answers nothing: its choices are what an unshadowed seat with that probe plays
                let mute = || Routed::new(Mute, recorded(), AllAdmitted);
                let (muted, report) = play_game_shadowed(
                    &record,
                    tables,
                    game,
                    (mute(), recorded()),
                    always.clone(),
                    number as u64,
                )
                .expect("a muted shadowed game");
                assert_eq!(muted, play_game(&record, tables, game, mute()).unwrap());
                assert_eq!(report.sampled, total);
                assert_eq!(
                    report.equal + report.differences.len() as u64 + report.reference_errors,
                    total
                );
                for difference in &report.differences {
                    assert_ne!(difference.played, difference.reference);
                    assert_eq!(difference.game, number as u64);
                }
                differing += report.differences.len();
                // never sampled: nothing compared
                let (_, report) = play_game_shadowed(
                    &record,
                    tables,
                    game,
                    (recorded(), recorded()),
                    never.clone(),
                    number as u64,
                )
                .expect("an unshadowed game");
                assert_eq!((report.decisions, report.sampled), (total, 0));
            }
            assert!(differing > 0, "a muted primary never chose differently");
            // a reference that cannot answer is counted and the played choices stay
            let game = &record["games"][0];
            let empty = json!({"probe": {}});
            let blind = WireProbe::new(RecordedTransport::new(&empty).unwrap());
            let (played, report) =
                play_game_shadowed(&record, tables, game, (recorded(), blind), always, 0)
                    .expect("a game with a failing reference");
            assert_eq!(mismatches(game, &played), Vec::<String>::new());
            assert!(report.reference_errors > 0);
        });
    }

    #[test]
    fn a_record_of_the_wrong_shape_is_refused() {
        on_a_worker(|| {
            let record = read_games(&loop_fixture("games.json")).expect("the games record");
            let tables = SeatTables::shared(&root()).expect("the seat tables");
            let mut game = record["games"][0].clone();
            game["channel"] = json!([1]);
            let probe = WireProbe::new(RecordedTransport::new(&record).unwrap());
            assert!(play_game(&record, tables, &game, probe).is_err());
            let mut game = record["games"][0].clone();
            game["decisions"] = json!([{"request_seq": "x"}]);
            let probe = WireProbe::new(RecordedTransport::new(&record).unwrap());
            assert!(play_game(&record, tables, &game, probe).is_err());
            assert!(read_games(&loop_fixture("nothing.json")).is_err());
            let not_json =
                std::env::temp_dir().join(format!("areneon-replay-{}", std::process::id()));
            fs::write(&not_json, "nope").unwrap();
            assert!(read_games(&not_json).is_err());
            let _ = fs::remove_file(&not_json);
        });
    }
}
