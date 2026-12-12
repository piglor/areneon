//! The `probe-damage/1` and `/2` row gate of ADR-033 section 8 (step A5a, #1598): the Rust query-round builders
//! (`rows_driver`) against the TypeScript builders (`candidate-features.ts`, `candidate-features-2.ts`) on every battle file of
//! the committed channel corpora, both seats, oracle-answered.
//!
//! The reference is not committed: the CI job runs `packages/showdown-bridge/scripts/native-rows-ref.ts` into a directory of
//! its own (`ARENEON_ROWS_REF`), one JSON file per (battle file, seat), holding the reference's rows, the candidates the engine
//! enumerates, the probe's answer to every query the builders asked (by query hash), the own sets' exports and the validator's
//! outcome of every pre-validation set the assumed-set builder asked about. The driver asks the same questions of a replay of
//! those answers and must make the same bytes: every record equal, every query answered by the table, every answer used.
//! `ARENEON_REQUIRE_ROWS_REF=1` (CI) makes an absent directory a failure instead of a skip.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use areneon_observe::cache::{Key, LegalityCache, LegalityError, Limits, Outcome, Source};
use areneon_observe::feature_rows;
use areneon_observe::jcs::canonicalize;
use areneon_observe::rows_driver::{Exporter, Game, Probe, Query, Reply, RowsEnv, records};
use serde_json::Value;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

/// The reference directory, or `None` when the gate is not asked for here.
fn reference_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("ARENEON_ROWS_REF").map(PathBuf::from);
    assert!(
        dir.is_some() || std::env::var_os("ARENEON_REQUIRE_ROWS_REF").is_none(),
        "ARENEON_REQUIRE_ROWS_REF is set but ARENEON_ROWS_REF is not"
    );
    dir
}

/// The probe's recorded answers; counts what was asked.
struct Replay {
    table: HashMap<String, Reply>,
    used: BTreeSet<String>,
    batches: usize,
}

impl Probe for Replay {
    fn answer(&mut self, queries: &[Query]) -> Result<Vec<Reply>, String> {
        self.batches += 1;
        queries
            .iter()
            .map(|q| {
                self.used.insert(q.hash.clone());
                self.table
                    .get(&q.hash)
                    .cloned()
                    .ok_or_else(|| format!("no recorded answer for query {}", q.hash))
            })
            .collect()
    }
}

struct Pastes(HashMap<String, String>);

impl Exporter for Pastes {
    fn paste(&mut self, set: &Value) -> Result<String, String> {
        let key = canonicalize(set).map_err(|e| format!("{e:?}"))?;
        self.0
            .get(&key)
            .cloned()
            .ok_or_else(|| "a set the reference never exported".to_owned())
    }
}

struct Legality {
    outcomes: BTreeMap<String, Value>,
}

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
                let outcome = self.outcomes.get(&key).ok_or_else(|| {
                    LegalityError::Service("a set the reference never saw".to_owned())
                })?;
                Outcome::from_value(outcome, &Limits::default())
            })
            .collect()
    }
}

struct Fixture {
    name: String,
    file: Value,
}

fn fixtures(dir: &Path) -> Vec<Fixture> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| {
            Path::new(n)
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        })
        .collect();
    names.sort();
    assert!(!names.is_empty(), "the reference directory is empty");
    names
        .into_iter()
        .map(|name| {
            let text = std::fs::read_to_string(dir.join(&name)).unwrap();
            Fixture {
                file: serde_json::from_str(&text).unwrap(),
                name,
            }
        })
        .collect()
}

fn lines_of(file: &Value) -> (Vec<String>, Vec<Value>) {
    let battle: Value = serde_json::from_str(
        &std::fs::read_to_string(root().join(file["file"].as_str().unwrap())).unwrap(),
    )
    .unwrap();
    let seat = file["seat"].as_str().unwrap();
    let lines = battle["channels"][seat]["lines"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l.as_str().unwrap().to_owned())
        .collect();
    (lines, battle["teams"][seat].as_array().unwrap().clone())
}

/// The line of a refusal the builders cannot reproduce: a request with no candidates.
fn unenumerated(file: &Value) -> Option<usize> {
    let last = file["records"].as_array().unwrap().last()?;
    let index = usize::try_from(last["index"].as_u64()?).unwrap();
    let known = file["requests"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["index"].as_u64() == last["index"].as_u64());
    (last.get("refusal").is_some() && !known).then_some(index)
}

/// The records the reference gives that the builders are held to, as canonical bytes.
fn expected(file: &Value) -> Vec<(usize, String)> {
    let skip = usize::from(unenumerated(file).is_some());
    let records = file["records"].as_array().unwrap();
    records[..records.len() - skip]
        .iter()
        .map(|r| {
            let index = usize::try_from(r["index"].as_u64().unwrap()).unwrap();
            let value = if r.get("refusal").is_some() {
                serde_json::json!({"index": index, "refusal": r["refusal"]})
            } else {
                serde_json::json!({"index": index, "value": r["value"]})
            };
            (index, canonicalize(&value).unwrap())
        })
        .collect()
}

#[derive(Debug)]
struct Run {
    records: Vec<(usize, String)>,
    used: BTreeSet<String>,
    asked: usize,
    rounds: usize,
}

fn replies(file: &Value) -> HashMap<String, Reply> {
    file["answers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| {
            let hash = a["hash"].as_str().unwrap().to_owned();
            let reply = match a.get("refused") {
                Some(refused) => Reply::Refused {
                    message: refused["message"].as_str().unwrap().to_owned(),
                },
                None => Reply::Result(a["ok"].clone()),
            };
            (hash, reply)
        })
        .collect()
}

fn run(env: &RowsEnv, file: &Value) -> Result<Run, String> {
    let (mut lines, team) = lines_of(file);
    // A refusal at a request the engine could not enumerate (or whose channel the reference refused) is the reference's alone:
    // the candidates are an input of the builders, so the stream is held to the records before it.
    if let Some(at) = unenumerated(file) {
        lines.truncate(at);
    }
    let hashes: BTreeMap<String, String> = file["hashes"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_owned()))
        .collect();
    let candidates: BTreeMap<usize, Vec<String>> = file["requests"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                usize::try_from(r["index"].as_u64().unwrap()).unwrap(),
                r["candidates"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|c| c.as_str().unwrap().to_owned())
                    .collect(),
            )
        })
        .collect();
    let mut probe = Replay {
        table: replies(file),
        used: BTreeSet::new(),
        batches: 0,
    };
    let mut exporter = Pastes(
        file["pastes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| {
                (
                    canonicalize(&p["set"]).unwrap(),
                    p["paste"].as_str().unwrap().to_owned(),
                )
            })
            .collect(),
    );
    let mut source = Legality {
        outcomes: file["legality"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
    };
    let mut cache =
        LegalityCache::in_memory(&env.tables.format_id, &env.tables.commit, Limits::default())
            .unwrap();
    let seat = file["seat"].as_str().unwrap();
    let (records, asked, rounds) = env
        .tables
        .with(|data| {
            let mut game = Game {
                env,
                data,
                cache: &mut cache,
                source: &mut source,
                probe: &mut probe,
                exporter: &mut exporter,
                hashes: &hashes,
                candidates: &candidates,
                memo: HashMap::new(),
                pastes: HashMap::new(),
                rounds: 0,
                asked: 0,
            };
            let out = records(&mut game, seat, &lines, &team);
            out.map(|r| (r, game.asked, game.rounds))
        })
        .map_err(|e| e.to_string())?;
    Ok(Run {
        records: records.into_iter().map(|r| (r.index, r.jcs)).collect(),
        used: probe.used,
        asked,
        rounds,
    })
}

#[test]
fn the_rows_equal_the_references_on_every_committed_battle() {
    let Some(dir) = reference_dir() else { return };
    let env = RowsEnv::load(&root()).unwrap();
    let mut total_records = 0;
    let mut total_queries = 0;
    let mut total_rounds = 0;
    // The paths the gate must exercise: records that are the reference's refusals, probe refusals the builders turn
    // into `unsupported` rows, and the records of a request the engine could not enumerate (held to nothing, counted).
    let mut refused_records = 0;
    let mut refused_answers = 0;
    let mut skipped = 0;
    let mut read = 0;
    for fixture in fixtures(&dir) {
        let got = run(&env, &fixture.file).unwrap_or_else(|e| panic!("{}: {e}", fixture.name));
        let want = expected(&fixture.file);
        assert_eq!(
            got.records.len(),
            want.len(),
            "{}: another number of records",
            fixture.name
        );
        for (have, need) in got.records.iter().zip(&want) {
            assert_eq!(
                have, need,
                "{}: the record at line {}",
                fixture.name, need.0
            );
        }
        // The encoder consumes these records (step A5b): its reader takes each set's object in the contract's closed
        // shape, and the object names the set it is under.
        for (index, jcs) in &got.records {
            let record: Value = serde_json::from_str(jcs).unwrap();
            let Some(value) = record.get("value") else {
                continue;
            };
            for set in ["probe-damage/1", "probe-damage/2"] {
                let parsed = feature_rows::parse(&value[set]).unwrap_or_else(|e| {
                    panic!(
                        "{}: line {index}, {set}: the encoder's reader refuses: {e}",
                        fixture.name
                    )
                });
                assert_eq!(
                    parsed.features().feature_set,
                    set,
                    "{}: line {index}",
                    fixture.name
                );
                read += 1;
            }
        }
        let table: BTreeSet<String> = replies(&fixture.file).into_keys().collect();
        assert_eq!(
            got.used, table,
            "{}: the queries asked are not the reference's",
            fixture.name
        );
        assert_eq!(
            got.asked,
            table.len(),
            "{}: a query asked twice",
            fixture.name
        );
        total_records += got.records.len();
        total_queries += got.asked;
        total_rounds += got.rounds;
        refused_records += want
            .iter()
            .filter(|(_, jcs)| jcs.contains("\"refusal\""))
            .count();
        refused_answers += fixture.file["answers"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|a| a.get("refused").is_some())
            .count();
        skipped += usize::from(unenumerated(&fixture.file).is_some());
    }
    println!(
        "rows gate: {total_records} records ({refused_records} refusals; {skipped} files end in a request the \
         engine could not enumerate and are held to the records before it), {total_queries} queries in \
         {total_rounds} rounds ({refused_answers} of them refused by the probe); the encoder's reader took {read} \
         feature objects"
    );
    assert!(read > 0, "no feature object reached the encoder's reader");
    assert!(total_records > 0 && total_queries > 0);
    assert!(
        refused_records > 0,
        "no record of the corpora is the reference's refusal: the refusal path is not exercised"
    );
    assert!(
        refused_answers > 0,
        "no probe answer of the corpora is a refusal: the #1246 rule is not exercised"
    );
}

#[test]
fn a_changed_answer_changes_the_rows() {
    let Some(dir) = reference_dir() else { return };
    let env = RowsEnv::load(&root()).unwrap();
    for fixture in fixtures(&dir) {
        let mut file = fixture.file.clone();
        let mut changed = 0;
        for answer in file["answers"].as_array_mut().unwrap() {
            let first = answer["ok"]["answer"]["no_crit"][0].as_i64().unwrap_or(0);
            if answer["ok"]["answer"]["kind"] == "damage" && first > 0 {
                answer["ok"]["answer"]["no_crit"][0] = Value::from(0);
                changed += 1;
            }
        }
        if changed == 0 || expected(&file).is_empty() {
            continue;
        }
        let got = run(&env, &file).unwrap_or_else(|e| panic!("{}: {e}", fixture.name));
        assert_ne!(
            got.records,
            expected(&fixture.file),
            "{}: changed answers left the rows as they were",
            fixture.name
        );
        return;
    }
    panic!("no reference file has a damage answer to change");
}

#[test]
fn a_missing_answer_is_an_error_never_a_row() {
    let Some(dir) = reference_dir() else { return };
    let env = RowsEnv::load(&root()).unwrap();
    for fixture in fixtures(&dir) {
        let mut file = fixture.file.clone();
        if file["answers"].as_array().unwrap().is_empty() {
            continue;
        }
        file["answers"].as_array_mut().unwrap().remove(0);
        let error = run(&env, &file).unwrap_err();
        assert!(error.contains("no recorded answer"), "{error}");
        return;
    }
    panic!("no reference file has an answer");
}
