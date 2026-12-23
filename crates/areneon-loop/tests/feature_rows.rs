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
use areneon_loop::features::{FeatureError, FeatureServing, RowServices, SeatFeatures};
use areneon_loop::native_port::{Admission, NativeFailure, ProbeFailure, ProbeQuery};
use areneon_loop::row_probe::{NativeOutcome, NativePool, PooledNative};
use areneon_loop::wire::{Transport, TransportError, query_value};
use areneon_observe::cache::{Key, LegalityError, Limits, Outcome, Source};
use areneon_observe::jcs::canonicalize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn reference() -> Option<Vec<(String, Value)>> {
    let Some(dir) = std::env::var_os("ARENEON_ROWS_REF") else {
        assert!(
            std::env::var("ARENEON_REQUIRE_ROWS_REF").as_deref() != Ok("1"),
            "the rows reference is required"
        );
        return None;
    };
    let mut names: Vec<_> = std::fs::read_dir(Path::new(&dir))
        .unwrap()
        .map(|e| e.unwrap().path())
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
    let native = Arc::clone(answers);
    FeatureServing::new(
        &root(),
        "probe-damage/1",
        file["hashes"]["probe-damage/1"]
            .as_str()
            .unwrap()
            .to_owned(),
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
fn play(file: &Value, serving: &FeatureServing) -> Vec<(u64, Result<Option<Value>, FeatureError>)> {
    play_team(file, serving, |_| {})
}

/// [`play`] with the own team changed by `change`.
fn play_team(
    file: &Value,
    serving: &FeatureServing,
    change: impl Fn(&mut Vec<Value>),
) -> Vec<(u64, Result<Option<Value>, FeatureError>)> {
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
    out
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
                    (Ok(Some(value)), None) => assert_eq!(
                        canonicalize(value).unwrap(),
                        canonicalize(&record["value"]["probe-damage/1"]).unwrap(),
                        "{name} {ledger:?}: line {index}"
                    ),
                    (Err(FeatureError::Refused(words)), Some(refusal)) => {
                        assert_eq!(Some(words.as_str()), refusal["message"].as_str());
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
            matches!(got, Ok(Some(value)) if *value != record["value"]["probe-damage/1"])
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
    // an own cosmetic forme the exported table lacks
    let whole = serving(file, Ledger::Full, &answers(file));
    let got = play_team(file, &whole, |team| {
        team[0]["species"] = json!("Florges-Blue");
    });
    let error = got.last().unwrap().1.as_ref().unwrap_err().to_string();
    assert!(error.contains("not in the exported table"), "{error}");
    let mut seat = SeatFeatures::open(&whole, file["seat"].as_str().unwrap()).unwrap();
    assert!(seat.next(&whole, &[], &[], Vec::new()).is_err());
    assert!(SeatFeatures::open(&whole, "p3").is_err());
    // the same serving still serves the next game
    assert!(play(file, &whole).iter().any(|(_, got)| got.is_ok()));
    let refused = FeatureError::Refused("x".to_owned());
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
