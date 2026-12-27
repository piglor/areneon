//! The feature rows of a seat in play against the TypeScript builder's, on the committed battles: read decision by decision, with the
//! probe's queries answered by two sides mixed within a decision. The row of a decision must not depend on who answered.
//!
//! The reference is `native-rows-ref.ts`'s, made in CI and never committed (`ARENEON_ROWS_REF`, see `areneon-observe`'s
//! `damage_rows.rs`). Both sides answer from its recorded answers; the native side counts what it was asked.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::pedantic
)]

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use areneon_loop::damage_seat::{SharedSource, SharedTransport};
use areneon_loop::encode::RowEncoder;
use areneon_loop::engine::{
    Candidate, Channel, Engine, EngineError, Outcome as GameOutcome, Picked, Request, Role, Slot,
    Start,
};
use areneon_loop::features::{FeatureError, FeatureServing, RowServices, SeatFeatures};
use areneon_loop::host::{Host, run_with_policy};
use areneon_loop::native_port::{Admission, NativeFailure, ProbeFailure, ProbeQuery};
use areneon_loop::plan::{PlanEntry, SeatKind};
use areneon_loop::policy::{DEFAULT_BUCKETS, NullPolicy};
use areneon_loop::row_probe::{NativeOutcome, NativePool, PooledNative};
use areneon_loop::sampler::Player;
use areneon_loop::wave::{Config, RecordMode, SamplingMode, SkipCause, skip_cap};
use areneon_loop::wire::{Transport, TransportError, query_value};
use areneon_observe::cache::{Key, LegalityError, Limits, Outcome, Source};
use areneon_observe::encoder_driver::decision_kind;
use areneon_observe::encoder_options::config_with;
use areneon_observe::jcs::canonicalize;
use areneon_observe::player_view::Regime;
use areneon_observe_core::encoder::Config as EncoderConfig;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn reference() -> Option<Vec<(String, Value)>> {
    reference_in("ARENEON_ROWS_REF")
}

fn reference_in(name: &str) -> Option<Vec<(String, Value)>> {
    let Some(dir) = std::env::var_os(name) else {
        assert!(
            std::env::var("ARENEON_REQUIRE_ROWS_REF").as_deref() != Ok("1"),
            "the rows reference is required"
        );
        return None;
    };
    let mut names: Vec<_> = std::fs::read_dir(Path::new(&dir))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|path| path.is_file())
        .collect();
    names.sort();
    // every fourth file: the builder itself is held to all of them in its own crate
    Some(
        names
            .into_iter()
            .step_by(4)
            .map(|path| {
                let text = std::fs::read_to_string(&path).unwrap();
                (
                    path.display().to_string(),
                    serde_json::from_str(&text).unwrap(),
                )
            })
            .collect(),
    )
}

/// The recorded answers by the query's hash, as either side gives them.
type Answers = Arc<HashMap<String, Value>>;

fn answers(file: &Value) -> Answers {
    Arc::new(
        file["answers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| {
                let answer = match a.get("refused") {
                    Some(refused) => {
                        let words = refused["message"].as_str().unwrap();
                        json!({"kind": "refused", "status": words.starts_with("the engine does not take that status")})
                    }
                    None => a["ok"].clone(),
                };
                (a["hash"].as_str().unwrap().to_owned(), answer)
            })
            .collect(),
    )
}

fn hash(body: &Value) -> String {
    let format = areneon_loop::active::format_id().unwrap();
    let query =
        json!({"schema_version": 1, "data_class": "synthetic", "format_id": format, "query": body});
    Sha256::digest(canonicalize(&query).unwrap().as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

struct Pinned(Answers);

impl Transport for Pinned {
    fn call(&mut self, query: &Value) -> Result<Value, TransportError> {
        self.0
            .get(&hash(query))
            .cloned()
            .ok_or_else(|| TransportError("no recorded answer".to_owned()))
    }
}

struct Native(Answers);

impl NativeOutcome for Native {
    fn outcome(&mut self, query: &ProbeQuery) -> Result<Value, NativeFailure> {
        let answer = self.0.get(&hash(&query_value(query))).cloned();
        match answer {
            // what the pinned probe refuses the native layer abstains on
            Some(answer) if answer["kind"] == "refused" => {
                Err(NativeFailure::Abstain("state:status".to_owned()))
            }
            Some(answer) => Ok(answer),
            None => Err(NativeFailure::Failure(ProbeFailure::Defect(
                "no recorded answer".to_owned(),
            ))),
        }
    }
}

/// Which queries the ledger admits: none, those whose hash is even, or all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ledger {
    Empty,
    Half,
    Full,
}

impl Admission for Ledger {
    fn admitted(&self, query: &ProbeQuery) -> bool {
        match self {
            Self::Empty => false,
            Self::Half => hash(&query_value(query)).as_bytes()[63].is_multiple_of(2),
            Self::Full => true,
        }
    }
}

struct Legality(BTreeMap<String, Value>);

impl Source for Legality {
    fn resolve(
        &mut self,
        format_id: &str,
        commit: &str,
        sets: &[Value],
    ) -> Result<Vec<Outcome>, LegalityError> {
        sets.iter()
            .map(|set| {
                let key = Key::of(format_id, commit, set)?.hex();
                let outcome = self.0.get(&key).ok_or_else(|| {
                    LegalityError::Service("a set the reference never saw".to_owned())
                })?;
                Outcome::from_value(outcome, &Limits::default())
            })
            .collect()
    }
}

/// The recorded verdicts, and the own sets' exports as the validator's outcomes.
fn legality(file: &Value) -> Legality {
    let format = areneon_loop::active::format_id().unwrap();
    let data: Value = serde_json::from_str(
        &std::fs::read_to_string(
            root().join(format!("fixtures/showdown/{format}/engine-data-2.json")),
        )
        .unwrap(),
    )
    .unwrap();
    let commit = data["showdown_commit"].as_str().unwrap();
    let mut table: BTreeMap<String, Value> = file["legality"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(key, outcome)| (key.clone(), outcome.clone()))
        .collect();
    for own in file["pastes"].as_array().unwrap() {
        let key = Key::of(format, commit, &own["set"]).unwrap().hex();
        table.entry(key).or_insert_with(|| {
            json!({"verdict": "legal", "problems": [], "paste": own["paste"], "round_trip_ok": true})
        });
    }
    Legality(table)
}

fn serving(file: &Value, ledger: Ledger, answers: &Answers) -> FeatureServing {
    serving_of("probe-damage/1", file, ledger, answers)
}

fn serving_of(set: &str, file: &Value, ledger: Ledger, answers: &Answers) -> FeatureServing {
    let native = Arc::clone(answers);
    FeatureServing::new(
        &root(),
        set,
        file["hashes"][set].as_str().unwrap().to_owned(),
        RowServices {
            native: Arc::new(NativePool::new(Box::new(move || -> PooledNative {
                Box::new(Native(Arc::clone(&native)))
            }))),
            admission: Arc::new(ledger),
            pinned: SharedTransport::new(Box::new(Pinned(Arc::clone(answers)))),
            legality: SharedSource::new(Box::new(legality(file))),
        },
    )
    .unwrap()
}

/// The seat's rows at every request the reference has candidates for, the channel growing as in play.
fn play(file: &Value, serving: &FeatureServing) -> Vec<(u64, Result<Value, FeatureError>)> {
    play_team(file, serving, |_| {})
}

/// [`play`] with the own team changed by `change`.
fn play_team(
    file: &Value,
    serving: &FeatureServing,
    change: impl Fn(&mut Vec<Value>),
) -> Vec<(u64, Result<Value, FeatureError>)> {
    let battle: Value = serde_json::from_str(
        &std::fs::read_to_string(root().join(file["file"].as_str().unwrap())).unwrap(),
    )
    .unwrap();
    let seat = file["seat"].as_str().unwrap();
    let lines: Vec<String> = battle["channels"][seat]["lines"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l.as_str().unwrap().to_owned())
        .collect();
    let mut team = battle["teams"][seat].as_array().unwrap().clone();
    change(&mut team);
    let mut features = SeatFeatures::open(serving, seat).unwrap();
    let mut out = Vec::new();
    for request in file["requests"].as_array().unwrap() {
        let index = request["index"].as_u64().unwrap();
        let candidates = request["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c.as_str().unwrap().to_owned())
            .collect();
        let seen = &lines[..=usize::try_from(index).unwrap()];
        let got = features.next(serving, seen, &team, candidates);
        if let Ok(value) = &got {
            // a wave may encode a row twice: the second time it is the same object, and nothing is asked again
            let asked = serving.counts();
            assert_eq!(
                features.next(serving, seen, &team, Vec::new()).as_ref(),
                Ok(value)
            );
            assert_eq!(serving.counts(), asked);
        }
        let failed = got.is_err();
        out.push((index, got));
        if failed {
            assert!(
                features.next(serving, seen, &team, Vec::new()).is_err(),
                "a seat without rows stays without them"
            );
            break;
        }
    }
    // a set of the state on the field counts its rows, and those without a number by cause; another set counts nothing
    let made: usize = out
        .iter()
        .filter_map(|(_, got)| Some(got.as_ref().ok()?["rows"].as_array()?.len()))
        .sum();
    let (rows, unpriced) = features.state_rows();
    let counted = serving.names().0 != "probe-damage/1";
    assert_eq!(rows, if counted { made } else { 0 });
    assert!(unpriced.values().sum::<usize>() <= rows);
    out
}

/// The rows of a seat's requests on `serving`, whoever else uses it at the same time.
fn rows_beside_others(file: &Value, serving: &FeatureServing) -> Vec<Option<String>> {
    let battle = std::fs::read_to_string(root().join(file["file"].as_str().unwrap())).unwrap();
    let battle: Value = serde_json::from_str(&battle).unwrap();
    let texts = |list: &Value| -> Vec<String> {
        let list = list.as_array().unwrap().iter();
        list.map(|v| v.as_str().unwrap().to_owned()).collect()
    };
    let seat = file["seat"].as_str().unwrap();
    let lines = texts(&battle["channels"][seat]["lines"]);
    let team = battle["teams"][seat].as_array().unwrap();
    let mut features = SeatFeatures::open(serving, seat).unwrap();
    let mut out = Vec::new();
    for request in file["requests"].as_array().unwrap() {
        let upto = usize::try_from(request["index"].as_u64().unwrap()).unwrap();
        let candidates = texts(&request["candidates"]);
        let got = features.next(serving, &lines[..=upto], team, candidates);
        let ended = got.is_err();
        out.push(got.ok().map(|value| canonicalize(&value).unwrap()));
        if ended {
            break;
        }
    }
    out
}

#[test]
fn seats_on_two_threads_share_a_serving_and_get_the_rows_of_the_reference() {
    let Some(files) = reference() else { return };
    let files: Vec<&Value> = files.iter().take(8).map(|(_, file)| file).collect();
    // one memo, one validator and one pinned probe for all of them, and a ledger that sends queries to both probes
    let all = merged(&files);
    let shared = serving(&all, Ledger::Half, &answers(&all));
    let start = std::sync::Barrier::new(2);
    let halves: Vec<Vec<Vec<Option<String>>>> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..2)
            .map(|half| {
                let (files, shared, start) = (&files, &shared, &start);
                let play = move || {
                    start.wait();
                    let mine = files.iter().skip(half).step_by(2);
                    mine.map(|file| rows_beside_others(file, shared)).collect()
                };
                std::thread::Builder::new()
                    .stack_size(16 << 20)
                    .spawn_scoped(scope, play)
                    .unwrap()
            })
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let mut compared = 0;
    for (at, file) in files.iter().enumerate() {
        let want = file["records"].as_array().unwrap().iter().map(|record| {
            let value = record.get("value")?;
            Some(canonicalize(&value["probe-damage/1"]).unwrap())
        });
        let want: Vec<Option<String>> = want.collect();
        assert_eq!(halves[at % 2][at / 2], want, "file {at}");
        compared += want.len();
    }
    assert!(compared > 100, "{compared}");
    let counts = shared.counts();
    assert!(counts.native > 0 && counts.unadmitted > 0);
}

#[test]
fn a_row_never_depends_on_who_answered() {
    let Some(files) = reference() else { return };
    let mut compared = 0;
    let (mut native, mut pinned, mut mixed) = (0, 0, 0);
    for (name, file) in &files {
        let answers = answers(file);
        for ledger in [Ledger::Empty, Ledger::Half, Ledger::Full] {
            let serving = serving(file, ledger, &answers);
            let got = play(file, &serving);
            let want = file["records"].as_array().unwrap();
            assert_eq!(got.len(), want.len(), "{name} {ledger:?}");
            for ((index, features), record) in got.iter().zip(want) {
                assert_eq!(Some(*index), record["index"].as_u64(), "{name} {ledger:?}");
                match (features, record.get("refusal")) {
                    (Ok(value), None) => assert_eq!(
                        canonicalize(value).unwrap(),
                        canonicalize(&record["value"]["probe-damage/1"]).unwrap(),
                        "{name} {ledger:?}: line {index}"
                    ),
                    (Err(FeatureError::Refused(words)), Some(refusal)) => {
                        // both refusals of the corpora are of the reader's state
                        assert_eq!(*words, "reader_flagged");
                        assert_eq!(
                            refusal["message"],
                            "the state reader flagged a line since the previous request"
                        );
                    }
                    other => panic!("{name} {ledger:?}: line {index}: {other:?}"),
                }
                compared += 1;
            }
            let counts = serving.counts();
            match ledger {
                Ledger::Empty => {
                    assert_eq!(counts.native, 0);
                    pinned += counts.unadmitted;
                }
                Ledger::Full => {
                    assert_eq!(counts.unadmitted, 0, "{:?}", counts.unadmitted_by);
                    native += counts.native;
                }
                Ledger::Half => mixed += u64::from(counts.native > 0 && counts.unadmitted > 0),
            }
        }
    }
    println!("feature rows in play: {compared} requests; {pinned} queries pinned, {native} native");
    assert!(compared > 0 && native > 0 && pinned > 0 && mixed > 0);
}

/// The sets of the state on the field, in closed and open games: the reference's rows, whoever answers. A ledger that admits
/// everything leaves nothing to the pinned probe, a query that declares an ability included.
#[test]
fn the_sets_of_the_state_on_the_field_never_depend_on_who_answered() {
    let Some(files) = reference_in("ARENEON_FIELD_STATE_REF") else {
        return;
    };
    for set in ["probe-damage/4", "probe-damage-sheet/1"] {
        for regime in ["closed", "open"] {
            let (mut compared, mut native, mut left, mut pinned, mut mixed) = (0, 0, 0, 0, 0);
            for (name, file) in files.iter().filter(|(_, f)| f["team_sheets"] == regime) {
                let answers = answers(file);
                for ledger in [Ledger::Empty, Ledger::Half, Ledger::Full] {
                    let serving = serving_of(set, file, ledger, &answers);
                    assert_eq!(serving.names().0, set);
                    let got = play(file, &serving);
                    let want = file["records"].as_array().unwrap();
                    assert_eq!(got.len(), want.len(), "{name} {set} {ledger:?}");
                    for ((index, features), record) in got.iter().zip(want) {
                        if record.get("refusal").is_some() {
                            assert!(features.is_err(), "{name} {set} {ledger:?}: line {index}");
                            continue;
                        }
                        assert_eq!(
                            canonicalize(features.as_ref().unwrap()).unwrap(),
                            canonicalize(&record["value"][set]).unwrap(),
                            "{name} {set} {ledger:?}: line {index}"
                        );
                        compared += 1;
                    }
                    let counts = serving.counts();
                    match ledger {
                        Ledger::Empty => {
                            assert_eq!(counts.native, 0);
                            pinned += counts.unadmitted;
                        }
                        Ledger::Half => {
                            mixed += u64::from(counts.native > 0 && counts.unadmitted > 0);
                        }
                        Ledger::Full => {
                            native += counts.native;
                            left += counts.unadmitted;
                        }
                    }
                }
            }
            println!(
                "{set}, {regime} games, in play: {compared} requests; {pinned} queries all pinned; {mixed} seats mixed; {native} native, {left} left to the pinned one"
            );
            assert!(compared > 0 && pinned > 0 && mixed > 0 && native > 0);
            assert_eq!(left, 0);
        }
    }
}

#[test]
fn a_changed_native_answer_changes_the_rows() {
    let Some(files) = reference() else { return };
    let (_, file) = files
        .iter()
        .find(|(_, f)| f["answers"].as_array().unwrap().len() > 20)
        .unwrap();
    let mut changed: HashMap<String, Value> = (*answers(file)).clone();
    for answer in changed.values_mut() {
        if answer["answer"]["kind"] == "damage" && answer["answer"]["no_crit"][0] != 0 {
            answer["answer"]["no_crit"][0] = json!(0);
        }
    }
    let serving = serving(file, Ledger::Full, &Arc::new(changed));
    let want = file["records"].as_array().unwrap();
    let differs = play(file, &serving)
        .iter()
        .zip(want)
        .any(|((_, got), record)| {
            matches!(got, Ok(value) if *value != record["value"]["probe-damage/1"])
        });
    assert!(differs, "a wrong answer would pass unseen");
}

#[test]
fn a_game_that_cannot_have_its_rows_says_so_and_ends_nothing_else() {
    let Some(files) = reference() else { return };
    let (_, file) = files
        .iter()
        .find(|(_, f)| !f["answers"].as_array().unwrap().is_empty())
        .unwrap();
    // a probe that cannot answer
    let silent = serving(file, Ledger::Empty, &Arc::new(HashMap::new()));
    let got = play(file, &silent);
    let error = got.last().unwrap().1.as_ref().unwrap_err();
    assert!(matches!(error, FeatureError::Failed(_)), "{error}");
    assert!(error.to_string().contains("no recorded answer"));
    // an own species the exported table lacks
    let whole = serving(file, Ledger::Full, &answers(file));
    let got = play_team(file, &whole, |team| {
        team[0]["species"] = json!("Nosuchmon");
    });
    let error = got.last().unwrap().1.as_ref().unwrap_err().to_string();
    assert!(error.contains("not in the exported table"), "{error}");
    let mut seat = SeatFeatures::open(&whole, file["seat"].as_str().unwrap()).unwrap();
    assert!(seat.next(&whole, &[], &[], Vec::new()).is_err());
    assert!(SeatFeatures::open(&whole, "p3").is_err());
    // the same serving still serves the next game
    assert!(play(file, &whole).iter().any(|(_, got)| got.is_ok()));
    let refused = FeatureError::Refused("assumed_set");
    assert!(refused.to_string().contains("refused"));
    // a set without a builder is refused when the run starts, never at a decision
    let other = FeatureServing::new(
        &root(),
        "probe-damage/9",
        "0".repeat(64),
        RowServices {
            native: Arc::new(NativePool::new(Box::new(|| -> PooledNative {
                Box::new(Native(Arc::new(HashMap::new())))
            }))),
            admission: Arc::new(Ledger::Empty),
            pinned: SharedTransport::new(Box::new(Pinned(Arc::new(HashMap::new())))),
            legality: SharedSource::new(Box::new(legality(file))),
        },
    );
    assert!(other.is_err_and(|e| e.to_string().contains("no native builder")));
}

// ---- in a wave ----

/// One recorded battle with both seats' references: the seats' requests with the candidates of the reference.
struct Battle {
    lines: [Vec<String>; 2],
    teams: [Vec<Value>; 2],
    /// By the request's line: the kind the encoder reads and the choices.
    requests: [Vec<(usize, &'static str, Vec<String>)>; 2],
    /// By the request's line: the reference's rows of the move requests.
    rows: [BTreeMap<usize, Value>; 2],
}

/// The two references of a battle as one. A seat's requests end where its reference ends in a refusal, that request included.
fn battle(files: [&Value; 2]) -> Battle {
    let doc: Value = serde_json::from_str(
        &std::fs::read_to_string(root().join(files[0]["file"].as_str().unwrap())).unwrap(),
    )
    .unwrap();
    let mut out = Battle {
        lines: [Vec::new(), Vec::new()],
        teams: [Vec::new(), Vec::new()],
        requests: [Vec::new(), Vec::new()],
        rows: [BTreeMap::new(), BTreeMap::new()],
    };
    for (at, file) in files.into_iter().enumerate() {
        let seat = file["seat"].as_str().unwrap();
        out.lines[at] = doc["channels"][seat]["lines"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| l.as_str().unwrap().to_owned())
            .collect();
        out.teams[at] = doc["teams"][seat].as_array().unwrap().clone();
        let line = |r: &Value| usize::try_from(r["index"].as_u64().unwrap()).unwrap();
        let offered: BTreeMap<usize, Vec<String>> = file["requests"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let choices = r["candidates"].as_array().unwrap();
                let choices = choices.iter().map(|c| c.as_str().unwrap().to_owned());
                (line(r), choices.collect())
            })
            .collect();
        let records = file["records"].as_array().unwrap();
        out.rows[at] = records
            .iter()
            .filter_map(|r| Some((line(r), r.get("value")?["probe-damage/1"].clone())))
            .collect();
        let end = records
            .iter()
            .find(|r| r.get("refusal").is_some())
            .map_or(usize::MAX, line);
        for (index, raw) in out.lines[at].iter().enumerate().filter(|(i, _)| *i <= end) {
            let Some(kind) = decision_kind(raw) else {
                continue;
            };
            let choices = offered.get(&index).cloned().unwrap_or_else(|| {
                vec![
                    if kind == "preview" {
                        "team 1234"
                    } else {
                        "pass, pass"
                    }
                    .to_owned(),
                ]
            });
            out.requests[at].push((index, kind, choices));
        }
    }
    out
}

/// An engine that replays the battles: a seat's request is its next one, whatever is chosen.
struct Script {
    battles: Arc<Vec<Battle>>,
    slots: Vec<Option<(usize, [usize; 2])>>,
}

impl Script {
    fn next(&self, slot: Slot, seat: Player) -> Option<&(usize, &'static str, Vec<String>)> {
        let (game, answered) = self.slots[slot]?;
        self.battles[game].requests[seat.index()].get(answered[seat.index()])
    }
}

impl Engine for Script {
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), EngineError> {
        for start in starts {
            self.slots[start.slot] = Some((start.entry.index as usize, [0, 0]));
        }
        Ok(())
    }

    fn pending(&self) -> Vec<(Slot, Player)> {
        (0..self.slots.len())
            .flat_map(|slot| Player::BOTH.map(|seat| (slot, seat)))
            .filter(|(slot, seat)| self.next(*slot, *seat).is_some())
            .collect()
    }

    fn requests(&mut self, which: &[(Slot, Player)]) -> Result<Vec<Request>, EngineError> {
        Ok(which
            .iter()
            .map(|(slot, seat)| {
                let (_, kind, choices) = self.next(*slot, *seat).unwrap();
                let answered = self.slots[*slot].unwrap().1[seat.index()];
                Request {
                    role: if *kind == "preview" {
                        Role::Preview
                    } else {
                        Role::Battle
                    },
                    request_seq: u32::try_from(answered + 1).unwrap(),
                    candidates: choices
                        .iter()
                        .map(|choice| Candidate {
                            choice: choice.clone(),
                            pending: false,
                        })
                        .collect(),
                }
            })
            .collect())
    }

    fn choose(&mut self, picks: &[(Slot, Player, usize)]) -> Result<Vec<Picked>, EngineError> {
        for (slot, seat, _) in picks {
            self.slots[*slot].as_mut().unwrap().1[seat.index()] += 1;
        }
        Ok(picks.iter().map(|_| Picked::default()).collect())
    }

    fn outcome(&self, slot: Slot) -> Option<GameOutcome> {
        self.slots[slot]?;
        Player::BOTH
            .iter()
            .all(|seat| self.next(slot, *seat).is_none())
            .then_some(GameOutcome {
                winner: None,
                turns: 1,
            })
    }

    fn channel(&mut self, slot: Slot, seat: Player) -> Result<Channel, EngineError> {
        let (game, _) = self.slots[slot].unwrap();
        let lines = &self.battles[game].lines[seat.index()];
        let upto = self.next(slot, seat).map_or(lines.len(), |(at, ..)| at + 1);
        Ok(Channel {
            lines: lines[..upto].to_vec(),
            request_hashes: Vec::new(),
        })
    }
}

/// The references of whole battles, both seats: some that end well and the one whose reader is flagged.
fn battles() -> Option<Vec<[Value; 2]>> {
    let dir = PathBuf::from(std::env::var_os("ARENEON_ROWS_REF")?);
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n.starts_with("random__") && n.ends_with(".p1.json"))
        .collect();
    names.sort();
    let read = |name: &str| -> Value {
        serde_json::from_str(&std::fs::read_to_string(dir.join(name)).unwrap()).unwrap()
    };
    let pairs: Vec<[Value; 2]> = names
        .iter()
        .map(|name| [read(name), read(&name.replace(".p1.json", ".p2.json"))])
        .collect();
    let ends = |pair: &[Value; 2]| {
        let last = pair[0]["records"].as_array().unwrap().last();
        last.is_some_and(|r| r.get("refusal").is_some())
    };
    let flagged = pairs.iter().position(ends).unwrap();
    let mut chosen: Vec<[Value; 2]> = Vec::new();
    for (at, pair) in pairs.into_iter().enumerate() {
        if at == flagged || (chosen.len() < 3 && !ends(&pair)) {
            chosen.push(pair);
        }
    }
    Some(chosen)
}

/// The recorded answers and verdicts of several files as one.
fn merged(files: &[&Value]) -> Value {
    let list = |key: &str| -> Vec<Value> {
        files
            .iter()
            .flat_map(|f| f[key].as_array().unwrap().clone())
            .collect()
    };
    let legality: serde_json::Map<String, Value> = files
        .iter()
        .flat_map(|f| f["legality"].as_object().unwrap().clone())
        .collect();
    json!({"answers": list("answers"), "pastes": list("pastes"), "legality": legality, "hashes": files[0]["hashes"]})
}

#[test]
fn a_wave_records_the_rows_its_tensors_were_made_of_and_a_refused_seat_forfeits_its_game_alone() {
    let Some(pairs) = battles() else { return };
    let all: Vec<&Value> = pairs.iter().flatten().collect();
    let file = merged(&all);
    let hash = file["hashes"]["probe-damage/1"]
        .as_str()
        .unwrap()
        .to_owned();
    let options = json!({"candidate_features": {
        "feature_set": "probe-damage/1", "feature_set_hash": hash,
    }});
    let config = config_with(
        EncoderConfig::new(4, 4, 8, 6, 4, 500.0, 100.0).unwrap(),
        &options,
    )
    .unwrap();
    let found: Vec<Battle> = pairs.iter().map(|[a, b]| battle([a, b])).collect();
    let flagged = found
        .iter()
        .position(|b| b.rows[0].len() + 1 == offered_moves(b, 0))
        .unwrap();
    let teams: Vec<Vec<Value>> = found.iter().flat_map(|b| b.teams.clone()).collect();
    let load = || RowEncoder::load(&root(), config, teams.clone(), Regime::Closed, 40_000).unwrap();
    let serve = |ledger| Arc::new(serving(&file, ledger, &answers(&file)));
    // the option must name the served set, and a wave with the option and no serving fails its attempt
    let plain = EncoderConfig::new(4, 4, 8, 6, 4, 500.0, 100.0).unwrap();
    let bare = RowEncoder::load(&root(), plain, Vec::new(), Regime::Closed, 1).unwrap();
    assert!(bare.with_features(serve(Ledger::Empty)).is_err());
    let count = found.len();
    let found = Arc::new(found);
    let play = |encoder: RowEncoder, skips: bool| {
        let cfg = Arc::new(Config {
            policy_id: "policy:test".to_owned(),
            sampling: SamplingMode::Argmax,
            buckets: DEFAULT_BUCKETS.to_vec(),
            record: RecordMode::Branded(Regime::Closed),
            observer: Arc::new(encoder),
        });
        let plan = (0..u32::try_from(count).unwrap())
            .map(|index| {
                Arc::new(PlanEntry {
                    index,
                    seed: format!("sodium,{:032x}", u128::from(index) + 1),
                    attempt: 0,
                    ledger_hash: String::new(),
                    team_indices: [2 * index as usize, 2 * index as usize + 1],
                    team_hashes: [String::new(), String::new()],
                    seats: [SeatKind::Policy, SeatKind::Policy],
                })
            })
            .collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .stack_size(16 << 20)
            .build()
            .unwrap();
        let battles = Arc::clone(&found);
        let mut host = Host::new(Arc::new(pool), &cfg, plan, 4, move |n| Script {
            battles: Arc::clone(&battles),
            slots: vec![None; n],
        })
        .unwrap();
        if skips {
            host = host.skipping();
        }
        let records = run_with_policy(&mut host, &mut NullPolicy);
        (records, host.forfeits(), host.skipped())
    };
    let (failed, ..) = play(load(), false);
    assert!(failed.is_err_and(|e| e.to_string().contains("no serving")));

    let mut waves = Vec::new();
    for ledger in [Ledger::Half, Ledger::Empty] {
        let (records, forfeits, skipped) = play(load().with_features(serve(ledger)).unwrap(), true);
        let records = records.unwrap();
        assert!(skipped.is_empty());
        assert_eq!(records.len() + 1, count, "every other game is played");
        assert_eq!(forfeits.len(), 1);
        assert_eq!(forfeits[0].plan_index as usize, flagged);
        assert_eq!(forfeits[0].code, "reader_flagged");
        let mut compared = 0;
        for record in &records {
            let game = &found[record.plan_index as usize];
            for decision in &record.decisions {
                let at = decision.player.index();
                let (line, ..) = game.requests[at][decision.request_seq as usize - 1];
                let want = game.rows[at].get(&line).cloned().unwrap_or_else(
                    || json!({"feature_set": "probe-damage/1", "feature_set_hash": hash, "rows": []}),
                );
                let rows = decision.rows.as_ref().unwrap().jcs();
                assert_eq!(rows, canonicalize(&want).unwrap(), "line {line}");
                compared += 1;
            }
        }
        assert!(compared > 50, "{compared}");
        waves.push(records);
    }
    // who answered changes neither a row nor a tensor
    assert_eq!(waves[0], waves[1]);

    // a game the services cannot answer for is the only one that stops, and the caller is told which it is and why; without the
    // opt-in the attempt fails
    let broken = (0..count).find(|at| *at != flagged).unwrap();
    let kept: Vec<&Value> = pairs
        .iter()
        .enumerate()
        .filter(|(at, _)| *at != broken)
        .flat_map(|(_, pair)| pair)
        .collect();
    let part = merged(&kept);
    let unserved = || {
        let serving = Arc::new(serving(&part, Ledger::Empty, &answers(&part)));
        load().with_features(serving).unwrap()
    };
    let (records, forfeits, skipped) = play(unserved(), true);
    assert_eq!(forfeits.len(), 1);
    assert_eq!(skipped.len(), 1);
    assert_eq!(skipped[0].plan_index as usize, broken);
    assert!(matches!(&skipped[0].cause, SkipCause::FeatureRows(why) if !why.is_empty()));
    let others: Vec<_> = waves[0]
        .iter()
        .filter(|r| r.plan_index as usize != broken)
        .cloned()
        .collect();
    assert_eq!(records.unwrap(), others);
    assert!(play(unserved(), false).0.is_err());

    // services that answer for no game: every game is named with its cause, however many they are, and the caller holds them to its own cap
    let only: Vec<&Value> = pairs[flagged].iter().copied().collect();
    let none = merged(&only);
    let serving = Arc::new(serving(&none, Ledger::Empty, &answers(&none)));
    let (records, forfeits, skipped) = play(load().with_features(serving).unwrap(), true);
    assert!(records.unwrap().is_empty());
    assert_eq!(forfeits.len(), 1);
    assert_eq!(skipped.len(), count - 1);
    assert!(skipped.len() > skip_cap(count));
    assert!(
        skipped
            .iter()
            .all(|skip| matches!(&skip.cause, SkipCause::FeatureRows(why) if !why.is_empty()))
    );
}

/// How many of a seat's requests ask for a move.
fn offered_moves(battle: &Battle, at: usize) -> usize {
    let asks = |line: &usize| battle.lines[at][*line].contains("\"active\":[");
    battle.requests[at]
        .iter()
        .filter(|(line, ..)| asks(line))
        .count()
}
