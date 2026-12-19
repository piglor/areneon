//! The assumed-set gate row of ADR-033 section 8 (step A4, core half): the Rust round machine against the TypeScript reference
//! (`buildAssumedSet` and `assumedForG`) on every channel of every channel corpus, both seats, and on the hand-written cases,
//! without Node. `fixtures/native-observation/assumed-sets/` holds the SHA-256 of the JCS bytes of each record the reference
//! gives (`native-assumed-gate.ts`, held fresh by a vitest test) and `answers.json`, what the oracles answer: the legality
//! outcome of each distinct pre-validation set (the legality service's own function) and the declared-status verdict of each
//! declared round. The machine asks the real `LegalityCache` and the oracle; it decides nothing itself.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use areneon_observe::assumed_driver::{self, AssumedError, AssumedTables, Declared};
use areneon_observe::cache::{Key, LegalityCache, LegalityError, Limits, Outcome, Source};
use areneon_observe::corpus::{self, Kind};
use areneon_observe::history_driver::{Record, channel_lines};
use areneon_observe::jcs::canonicalize;
use areneon_observe::public_driver::{self, OwnedPublicData};
use areneon_observe_core::View;
use serde_json::Value;
use sha2::{Digest, Sha256};

const GATE: &str = "fixtures/native-observation/assumed-sets";
/// The hand-written channel files of the gate: a new case is an edit to this count and to the fixtures.
const HAND_WRITTEN_CASES: usize = 22;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn json(path: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(root().join(path)).unwrap()).unwrap()
}

fn expected() -> BTreeMap<String, Vec<(i64, String)>> {
    json(&format!("{GATE}/expected.json"))["records"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(key, list)| {
            let pairs = list
                .as_array()
                .unwrap()
                .iter()
                .map(|p| (p[0].as_i64().unwrap(), p[1].as_str().unwrap().to_owned()))
                .collect();
            (key.clone(), pairs)
        })
        .collect()
}

/// The oracles' recorded answers.
struct Answers {
    legality: BTreeMap<String, Value>,
    declared: BTreeMap<String, bool>,
}

fn answers() -> Answers {
    let value = json(&format!("{GATE}/answers.json"));
    assert_eq!(value["data_class"], "synthetic");
    Answers {
        legality: value["legality"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
        declared: value["declared"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.as_bool().unwrap()))
            .collect(),
    }
}

/// The legality service's stand-in: what the reference recorded for a set's key; counts its calls and the sets it was asked.
struct Recorded<'a> {
    answers: &'a Answers,
    calls: usize,
    sets: usize,
}

impl Source for Recorded<'_> {
    fn resolve(
        &mut self,
        format_id: &str,
        commit: &str,
        sets: &[Value],
    ) -> Result<Vec<Outcome>, LegalityError> {
        self.calls += 1;
        self.sets += sets.len();
        sets.iter()
            .map(|set| {
                let key = Key::of(format_id, commit, set)?.hex();
                let outcome = self.answers.legality.get(&key).ok_or_else(|| {
                    LegalityError::Service("a set the reference never saw".to_owned())
                })?;
                Outcome::from_value(outcome, &Limits::default())
            })
            .collect()
    }
}

/// The digest of a record's JCS bytes as the machine's writers wrote them; the bytes must already be canonical.
fn digest(record: &Record) -> String {
    let parsed: Value = serde_json::from_str(&record.jcs).unwrap();
    assert_eq!(
        canonicalize(&parsed).unwrap(),
        record.jcs,
        "the writer's bytes are not canonical"
    );
    corpus::hex(&Sha256::digest(record.jcs.as_bytes()))
}

struct Env {
    tables: AssumedTables,
    public: OwnedPublicData,
    answers: Answers,
}

fn env() -> Env {
    Env {
        tables: AssumedTables::load(&root()).unwrap(),
        public: OwnedPublicData::new(&json(public_driver::DATA_FILE)).unwrap(),
        answers: answers(),
    }
}

thread_local! {
    /// The distinct declared-answer keys the oracle has been asked for (the gate checks none is left unused).
    static USED: std::cell::RefCell<std::collections::BTreeSet<String>> = const { std::cell::RefCell::new(std::collections::BTreeSet::new()) };
}

fn run(
    env: &Env,
    file: &str,
    seat: &str,
    cache: &mut LegalityCache,
    source: &mut Recorded<'_>,
) -> Result<Vec<Record>, AssumedError> {
    let lines = channel_lines(&root().join(file), seat).unwrap();
    let mut oracle = |q: &Declared<'_>| -> Result<bool, String> {
        let key = format!("{file}|{seat}|{}|{}|{}", q.index, q.slot, q.round);
        USED.with(|used| used.borrow_mut().insert(key.clone()));
        env.answers
            .declared
            .get(&key)
            .copied()
            .ok_or_else(|| format!("no recorded verdict for {key}"))
    };
    assumed_driver::records(
        seat,
        &lines,
        &env.public,
        &[],
        &env.tables,
        cache,
        source,
        &mut oracle,
    )
}

fn cache(env: &Env) -> LegalityCache {
    LegalityCache::in_memory(&env.tables.format_id, &env.tables.commit, Limits::default()).unwrap()
}

fn cases() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(root().join(GATE).join("cases"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| {
            std::path::Path::new(n)
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        })
        .collect();
    names.sort();
    names
}

fn targets() -> (Vec<(String, String)>, usize) {
    let files = corpus::list(&root()).unwrap();
    let jobs = corpus::jobs(&files, &[View::Public], None);
    assert!(jobs.iter().all(|j| {
        files
            .iter()
            .any(|f| f.path == j.file && f.kind == Kind::Channels)
    }));
    let mut out: Vec<(String, String)> = jobs
        .iter()
        .map(|j| (j.file.clone(), j.seat.clone()))
        .collect();
    let corpus_jobs = out.len();
    for name in cases() {
        for seat in ["p1", "p2"] {
            out.push((format!("{GATE}/cases/{name}"), seat.to_owned()));
        }
    }
    (out, corpus_jobs)
}

#[test]
fn the_gate_is_the_committed_size_and_its_keys_are_the_jobs_in_both_directions() {
    let want = expected();
    let (targets, corpus_jobs) = targets();
    assert_eq!(targets.len() - corpus_jobs, 2 * HAND_WRITTEN_CASES);
    let mut keys: Vec<String> = targets.iter().map(|(f, s)| format!("{f}|{s}")).collect();
    keys.sort();
    let wanted: Vec<String> = want.keys().cloned().collect();
    assert_eq!(
        keys, wanted,
        "the jobs are the entries of the gate fixtures"
    );
    // Every answer is used: the recorded answers hold nothing the records do not ask for (checked in the next test).
    assert!(!answers().legality.is_empty());
}

#[test]
fn the_rust_machine_equals_the_reference_on_every_channel_and_asks_exactly_what_was_recorded() {
    let want = expected();
    let env = env();
    let mut cache = cache(&env);
    let mut source = Recorded {
        answers: &env.answers,
        calls: 0,
        sets: 0,
    };
    let (targets, _) = targets();
    let (mut records, mut rounds) = (0, 0);
    let mut mismatches = Vec::new();
    for (file, seat) in &targets {
        let got = run(&env, file, seat, &mut cache, &mut source).unwrap();
        let key = format!("{file}|{seat}");
        let reference = &want[&key];
        if got.len() != reference.len() {
            mismatches.push(format!(
                "{key}: {} records, the reference has {}",
                got.len(),
                reference.len()
            ));
        }
        for (rust, (index, hash)) in got.iter().zip(reference) {
            records += 1;
            rounds += rust.jcs.matches("\"kind\":\"declared\"").count();
            if i64::try_from(rust.index).ok() != Some(*index) || digest(rust) != *hash {
                let shown: String = rust.jcs.chars().take(3000).collect();
                mismatches.push(format!("{key} record at line {index}: {shown}"));
                break;
            }
        }
    }
    assert!(records > 3000, "{records} records compared");
    assert!(rounds >= 20, "{rounds} declared rounds compared");
    let shown: Vec<&String> = mismatches.iter().take(3).collect();
    assert!(
        mismatches.is_empty(),
        "{} mismatches, first: {shown:#?}",
        mismatches.len()
    );
    // The distinct sets asked are exactly the recorded legality answers: no more, no fewer (both directions).
    assert_eq!(cache.len(), env.answers.legality.len());
    assert_eq!(source.sets, env.answers.legality.len());
    // The same for the declared answers: every recorded verdict was asked for, and nothing else was.
    let used: Vec<String> = USED.with(|used| used.borrow().iter().cloned().collect());
    let recorded: Vec<String> = env.answers.declared.keys().cloned().collect();
    assert_eq!(
        used, recorded,
        "the declared questions are the recorded verdicts"
    );
}

#[test]
fn a_cold_a_warm_and_a_per_channel_cache_give_the_same_records_and_a_warm_one_asks_nothing() {
    let env = env();
    let (targets, corpus_jobs) = targets();
    // A stride over the corpus plays, then every hand case: the blocked and declared rounds live there.
    let (corpus, hand) = targets.split_at(corpus_jobs);
    let picked: Vec<&(String, String)> = corpus.iter().step_by(17).chain(hand.iter()).collect();
    assert!(picked.len() >= 20 + 2 * HAND_WRITTEN_CASES);
    let mut shared = cache(&env);
    let mut source = Recorded {
        answers: &env.answers,
        calls: 0,
        sets: 0,
    };
    let mut cold = Vec::new();
    for (file, seat) in &picked {
        cold.push(run(&env, file, seat, &mut shared, &mut source).unwrap());
    }
    let calls = source.calls;
    // Warm: the same cache again answers every set from memory.
    for ((file, seat), first) in picked.iter().zip(&cold) {
        let again = run(&env, file, seat, &mut shared, &mut source).unwrap();
        assert_eq!(&again, first);
    }
    assert_eq!(source.calls, calls, "a warm cache asks the service nothing");
    // A fresh cache for each channel gives the same records whatever the batching.
    for ((file, seat), first) in picked.iter().zip(&cold) {
        let mut fresh = cache(&env);
        let mut own = Recorded {
            answers: &env.answers,
            calls: 0,
            sets: 0,
        };
        assert_eq!(&run(&env, file, seat, &mut fresh, &mut own).unwrap(), first);
    }
}

#[test]
fn a_missing_answer_and_a_failing_oracle_are_errors_never_guesses() {
    let env = env();
    let file = format!("{GATE}/cases/blocked-par-persian.json");
    let lines = channel_lines(&root().join(&file), "p1").unwrap();
    // A source that knows nothing.
    let empty = Answers {
        legality: BTreeMap::new(),
        declared: BTreeMap::new(),
    };
    let mut none = Recorded {
        answers: &empty,
        calls: 0,
        sets: 0,
    };
    let mut fresh = cache(&env);
    let refused = run(&env, &file, "p1", &mut fresh, &mut none);
    assert!(matches!(refused, Err(AssumedError::Legality(_))));
    // An oracle that cannot answer.
    let mut source = Recorded {
        answers: &env.answers,
        calls: 0,
        sets: 0,
    };
    let mut fresh = cache(&env);
    let mut oracle = |_: &Declared<'_>| -> Result<bool, String> { Err("down".to_owned()) };
    let failed = assumed_driver::records(
        "p1",
        &lines,
        &env.public,
        &[],
        &env.tables,
        &mut fresh,
        &mut source,
        &mut oracle,
    );
    assert!(matches!(failed, Err(AssumedError::Oracle(_))));
    // An unknown seat.
    let mut fresh = cache(&env);
    let unknown = assumed_driver::records(
        "p3",
        &lines,
        &env.public,
        &[],
        &env.tables,
        &mut fresh,
        &mut source,
        &mut oracle,
    );
    assert!(matches!(unknown, Err(AssumedError::Reader(_))));
    // A line that names a member of Object.prototype is the reader's refusal, not a record.
    let proto = vec!["|switch|p2a: Beta|Persian, L50, M|100/100".to_owned()];
    let mut fresh = cache(&env);
    let refused = assumed_driver::records(
        "p1",
        &proto,
        &env.public,
        &["persian".to_owned()],
        &env.tables,
        &mut fresh,
        &mut source,
        &mut oracle,
    );
    assert!(matches!(refused, Err(AssumedError::Reader(_))));
}

#[test]
fn the_tables_are_the_vocabularys_and_refuse_a_file_of_another_pin() {
    let env = env();
    assert_eq!(env.tables.format_id, "gen9championsvgc2026regmc");
    assert_eq!(env.tables.commit.len(), 40);
    assert_eq!(env.tables.vocabulary_hash.len(), 64);
    let names = json("fixtures/showdown/gen9championsvgc2026regmc/assumed-set-names.json");
    assert_eq!(names["vocabulary_hash"], env.tables.vocabulary_hash);
    let missing = AssumedTables::load(&root().join("no-such-root"));
    assert!(matches!(missing, Err(AssumedError::Data(_))));
}

#[test]
fn the_tables_of_a_named_format_are_that_formats_and_a_missing_one_is_refused() {
    let regmd = "gen9championsvgc2026regmd";
    let files = assumed_driver::AssumedFiles::for_format(&root(), regmd).unwrap();
    assert_eq!(
        files.vocabulary,
        format!("fixtures/showdown/{regmd}/team-vocabulary.json")
    );
    assert_eq!(
        files.names,
        format!("fixtures/showdown/{regmd}/assumed-set-names.json")
    );
    let vocabulary = json(&files.vocabulary);
    let commit = vocabulary["showdown_commit"].as_str().unwrap();
    assert_eq!(
        files.config,
        format!(
            "config/baselines/damage-aware.v1.{}.json",
            commit.get(..8).unwrap()
        )
    );
    let tables = AssumedTables::load_format(&root(), regmd).unwrap();
    assert_eq!(tables.format_id, regmd);
    assert_eq!(tables.commit, commit);
    assert_eq!(
        assumed_driver::AssumedFiles::first_format().vocabulary,
        assumed_driver::VOCABULARY_FILE
    );
    let unknown = AssumedTables::load_format(&root(), "gen9nosuchformat");
    assert!(matches!(unknown, Err(AssumedError::Data(_))));
}

/// What a doctored-files case does to the names, the config and the vocabulary.
type Mutate = Box<dyn FnOnce(&mut Value, &mut Value, &mut Value)>;

/// A scratch root holding the three data files, each mutated by the caller (names, config, vocabulary).
fn doctored(
    name: &str,
    mutate: impl FnOnce(&mut Value, &mut Value, &mut Value),
) -> Result<AssumedTables, AssumedError> {
    let dir = std::env::temp_dir().join(format!("areneon-assumed-{name}-{}", std::process::id()));
    let mut names = json(assumed_driver::NAMES_FILE);
    let mut config = json(assumed_driver::CONFIG_FILE);
    let mut vocabulary = json(assumed_driver::VOCABULARY_FILE);
    mutate(&mut names, &mut config, &mut vocabulary);
    for (file, value) in [
        (assumed_driver::NAMES_FILE, &names),
        (assumed_driver::CONFIG_FILE, &config),
        (assumed_driver::VOCABULARY_FILE, &vocabulary),
    ] {
        let path = dir.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, value.to_string()).unwrap();
    }
    let loaded = AssumedTables::load(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
    loaded
}

#[test]
fn the_tables_accept_the_other_rules_and_refuse_every_malformed_file() {
    let ok = doctored("rules", |_, config, _| {
        config["assumed_set"]["ability"] = "last_in_vocabulary_order".into();
        config["assumed_set"]["filler_move"] = "last_in_vocabulary_order".into();
        config["assumed_set"]["item"] = serde_json::json!({"kind": "fixed", "item": "leftovers"});
    });
    assert!(ok.is_ok());
    let bad: Vec<(&str, Mutate)> = vec![
        (
            "ability",
            Box::new(|_, c, _| c["assumed_set"]["ability"] = "random".into()),
        ),
        (
            "filler",
            Box::new(|_, c, _| c["assumed_set"]["filler_move"] = 3.into()),
        ),
        (
            "item-kind",
            Box::new(|_, c, _| c["assumed_set"]["item"]["kind"] = "some".into()),
        ),
        (
            "fixed-item",
            Box::new(|_, c, _| c["assumed_set"]["item"] = serde_json::json!({"kind": "fixed"})),
        ),
        (
            "points",
            Box::new(|_, c, _| {
                c["assumed_set"]["stat_points"]
                    .as_object_mut()
                    .unwrap()
                    .remove("spe");
            }),
        ),
        (
            "nature",
            Box::new(|_, c, _| c["assumed_set"]["nature"] = 1.into()),
        ),
        (
            "format",
            Box::new(|_, c, _| c["format_id"] = "other".into()),
        ),
        (
            "pin",
            Box::new(|n, _, _| n["showdown_commit"] = "0".repeat(40).into()),
        ),
        (
            "ivs-short",
            Box::new(|n, _, _| n["ivs"] = serde_json::json!([31])),
        ),
        (
            "ivs-type",
            Box::new(|n, _, _| n["ivs"] = serde_json::json!([1, 2, 3, 4, 5, "x"])),
        ),
        ("species-list", Box::new(|n, _, _| n["species"] = 1.into())),
        (
            "species-entry",
            Box::new(|n, _, _| n["species"] = serde_json::json!([{"id": 1, "name": "x"}])),
        ),
        ("roster", Box::new(|_, _, v| v["roster"] = 1.into())),
        (
            "roster-abilities",
            Box::new(|_, _, v| v["roster"][0]["abilities"] = 1.into()),
        ),
        (
            "roster-ability",
            Box::new(|_, _, v| v["roster"][0]["abilities"] = serde_json::json!([1])),
        ),
        (
            "adjust",
            Box::new(|_, _, v| v["rules"]["adjust_level"] = "x".into()),
        ),
        ("hash", Box::new(|n, _, _| n["vocabulary_hash"] = 1.into())),
    ];
    for (name, mutate) in bad {
        let result = doctored(name, mutate);
        assert!(matches!(result, Err(AssumedError::Data(_))), "{name}");
    }
}

#[test]
fn every_error_has_words_and_converts_from_its_source() {
    use areneon_observe_core::assumed::Fail;
    use areneon_observe_core::json::WriteError;
    let errors = [
        AssumedError::Data("d".to_owned()),
        AssumedError::Reader("r".to_owned()),
        AssumedError::from(Fail::Sequence),
        AssumedError::from(LegalityError::Service("s".to_owned())),
        AssumedError::Oracle("o".to_owned()),
        AssumedError::from(WriteError::Key),
    ];
    let words: Vec<String> = errors.iter().map(ToString::to_string).collect();
    assert!(words.iter().all(|w| w.starts_with("assumed ")), "{words:?}");
    let distinct: std::collections::BTreeSet<&String> = words.iter().collect();
    assert_eq!(distinct.len(), words.len());
    let boxed: Box<dyn std::error::Error> = Box::new(AssumedError::Oracle("o".to_owned()));
    assert!(boxed.to_string().contains('o'));
}

#[test]
fn a_request_body_outside_the_supported_subset_is_the_readers_refusal() {
    let env = env();
    let mut source = Recorded {
        answers: &env.answers,
        calls: 0,
        sets: 0,
    };
    let mut oracle = |_: &Declared<'_>| -> Result<bool, String> { Ok(false) };
    // A request whose body is outside the supported subset (a fraction) is refused before the reader sees it.
    let lines = vec!["|request|{\"x\":1.5}".to_owned()];
    let mut fresh = cache(&env);
    let refused = assumed_driver::records(
        "p1",
        &lines,
        &env.public,
        &[],
        &env.tables,
        &mut fresh,
        &mut source,
        &mut oracle,
    );
    assert!(matches!(refused, Err(AssumedError::Reader(_))));
}
