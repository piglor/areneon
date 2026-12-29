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

use areneon_observe::assumed_driver::{AssumedError, Oracle};
use areneon_observe::cache::{Key, LegalityCache, LegalityError, Limits, Outcome, Source};
use areneon_observe::feature_rows;
use areneon_observe::jcs::canonicalize;
use areneon_observe::rows_driver::{
    AssumedSets, Built, Exporter, FoeRequest, FoeSet, FoeSets, Game, Kept, Probe, Query, Reply,
    RowsEnv, SeatRows, Sets, cosmetic_forms_file, records,
};
use areneon_observe::sheet_sets::SheetSets;
use areneon_observe::shown_state::to_id;
use serde_json::Value;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

/// The reference directory `name` states, or `None` when the gate is not asked for here.
fn directory(name: &str) -> Option<PathBuf> {
    let dir = std::env::var_os(name).map(PathBuf::from);
    assert!(
        dir.is_some() || std::env::var_os("ARENEON_REQUIRE_ROWS_REF").is_none(),
        "ARENEON_REQUIRE_ROWS_REF is set but {name} is not"
    );
    dir
}

fn reference_dir() -> Option<PathBuf> {
    directory("ARENEON_ROWS_REF")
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
    // A changed copy of a committed battle carries its own channel and team.
    if let (Some(lines), Some(team)) = (file["lines"].as_array(), file["team"].as_array()) {
        let lines = lines.iter().map(|l| l.as_str().unwrap().to_owned());
        return (lines.collect(), team.clone());
    }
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
    run_with(
        env,
        file,
        Sets::Both,
        &mut |_, _| {},
        |game, seat, lines, team| records(game, seat, lines, team).map_err(|e| e.to_string()),
    )
    .map(|(records, run)| Run {
        records: records.into_iter().map(|r| (r.index, r.jcs)).collect(),
        ..run
    })
}

/// The change a test makes to a source's answer for the request at a line.
type Change<'s> = &'s mut dyn FnMut(usize, &mut Vec<FoeSet>);

/// The sets of the sheet where a request has one, else the assumed ones, `change` applied to what they answer.
struct Changed<'s> {
    inner: SheetSets<'s>,
    change: Change<'s>,
}

impl FoeSets for Changed<'_> {
    fn sets(
        &mut self,
        request: &FoeRequest<'_>,
        blocked: &mut dyn Oracle,
    ) -> Result<Vec<FoeSet>, AssumedError> {
        let mut sets = self.inner.sets(request, blocked)?;
        (self.change)(request.index, &mut sets);
        Ok(sets)
    }
}

/// Build with the recorded answers behind the game `play` is handed, the opposing sets changed by `change`.
fn run_with<T>(
    env: &RowsEnv,
    file: &Value,
    sets: Sets,
    change: Change<'_>,
    play: impl FnOnce(&mut Game<'_>, &str, &[String], &[Value]) -> Result<T, String>,
) -> Result<(T, Run), String> {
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
    let mut kept = Kept::default();
    let out = env.tables.with(|data| {
        let mut foe_sets = Changed {
            inner: SheetSets {
                assumed: AssumedSets {
                    data,
                    cache: &mut cache,
                    source: &mut source,
                },
                env,
            },
            change,
        };
        let mut game = Game {
            env,
            sets,
            foe_sets: &mut foe_sets,
            probe: &mut probe,
            exporter: &mut exporter,
            hashes: &hashes,
            candidates: &candidates,
            kept: &mut kept,
        };
        play(&mut game, seat, &lines, &team)
    })?;
    Ok((
        out,
        Run {
            records: Vec::new(),
            used: probe.used,
            asked: kept.asked,
            rounds: kept.rounds,
        },
    ))
}

/// Every request of the seat's channel, the lines handed over as they come: one more request each time.
fn step_by_step(
    env: &RowsEnv,
    game: &mut Game<'_>,
    seat: &str,
    lines: &[String],
    team: &[Value],
) -> Result<Vec<Built>, String> {
    env.with_readers(game.sets, |tables| {
        let mut rows = SeatRows::new(seat, tables).map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for (at, line) in lines.iter().enumerate() {
            if !line.starts_with("|request|") {
                continue;
            }
            let seen = &lines[..=at];
            if let Some(built) = rows
                .next_request(game, seen, team)
                .map_err(|e| e.to_string())?
            {
                assert_eq!(built.index, at, "a request is built when its line has come");
                // The reference has candidates up to its first refusal, so its stream is the longest one to hold a set to.
                let last = game.candidates.keys().next_back().copied();
                let done = built.features.is_err() || last == Some(at);
                out.push(built);
                if done {
                    break;
                }
            }
            assert!(
                rows.next_request(game, seen, team)
                    .map_err(|e| e.to_string())?
                    .is_none(),
                "a line is read once"
            );
        }
        Ok(out)
    })
}

/// The reference's records as `(line, features by set)`, to the first refusal.
fn reference_values(file: &Value) -> Vec<(usize, Value)> {
    let skip = usize::from(unenumerated(file).is_some());
    let records = file["records"].as_array().unwrap();
    records[..records.len() - skip]
        .iter()
        .take_while(|r| r.get("refusal").is_none())
        .map(|r| {
            (
                usize::try_from(r["index"].as_u64().unwrap()).unwrap(),
                r["value"].clone(),
            )
        })
        .collect()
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

/// The refusal the reference's stream ends in: its line, class and words.
fn reference_refusal(file: &Value) -> Option<(usize, String, String)> {
    if unenumerated(file).is_some() {
        return None;
    }
    let last = file["records"].as_array().unwrap().last()?;
    let refusal = last.get("refusal")?;
    Some((
        usize::try_from(last["index"].as_u64().unwrap()).unwrap(),
        refusal["class"].as_str().unwrap().to_owned(),
        refusal["message"].as_str().unwrap().to_owned(),
    ))
}

/// One set alone, its channel read forward request by request, gives the reference's object of that set and asks no other query.
#[test]
fn one_set_read_forward_equals_the_reference_and_asks_less() {
    let Some(dir) = reference_dir() else { return };
    let env = RowsEnv::load(&root()).unwrap();
    let (mut compared, mut refusals, mut asked_1, mut asked_both) = (0, 0, 0, 0);
    for fixture in fixtures(&dir) {
        let want = reference_values(&fixture.file);
        let table: BTreeSet<String> = replies(&fixture.file).into_keys().collect();
        for (sets, name) in [(Sets::One, "probe-damage/1"), (Sets::Two, "probe-damage/2")] {
            let (got, run) = run_with(
                &env,
                &fixture.file,
                sets,
                &mut |_, _| {},
                |game, seat, lines, team| step_by_step(&env, game, seat, lines, team),
            )
            .unwrap_or_else(|e| panic!("{} {name}: {e}", fixture.name));
            // A stream that ends in a refusal ends in the same one for a set alone. Every refusal of the corpora is of the state,
            // which both sets read; one of a single set would need the reference's word on the other set and fails here.
            let refusal = reference_refusal(&fixture.file);
            assert_eq!(
                got.len(),
                want.len() + usize::from(refusal.is_some()),
                "{} {name}: another number of requests",
                fixture.name
            );
            if let Some((index, class, message)) = refusal {
                let last = got.last().unwrap();
                let have = last.features.as_ref().unwrap_err();
                assert_eq!(
                    (last.index, have.class.as_str(), have.message.as_str()),
                    (index, class.as_str(), message.as_str()),
                    "{} {name}: another refusal",
                    fixture.name
                );
                refusals += 1;
            }
            for (built, (index, value)) in got.iter().zip(&want) {
                let expected = serde_json::json!({name: value[name]});
                assert_eq!(built.index, *index, "{} {name}", fixture.name);
                assert_eq!(
                    built
                        .features
                        .as_ref()
                        .map(|features| canonicalize(features).unwrap()),
                    Ok(canonicalize(&expected).unwrap()),
                    "{} {name}: line {index}",
                    fixture.name
                );
                compared += 1;
            }
            assert!(
                run.used.is_subset(&table),
                "{} {name}: a query the reference never asked",
                fixture.name
            );
            assert_eq!(run.asked, run.used.len(), "{} {name}", fixture.name);
            if sets == Sets::One {
                asked_1 += run.asked;
                asked_both += table.len();
            }
        }
    }
    println!(
        "rows gate, one set: {compared} objects and {refusals} refusals; /1 asks {asked_1} of {asked_both} queries"
    );
    assert!(compared > 0);
    assert!(refusals > 0, "no refusal was compared for a set alone");
    assert!(asked_1 < asked_both / 2, "/1 alone asks /2's queries");
}

/// The rows are of the sets the source gives: without a set the request is refused in the reference's words, and another set asks
/// other queries.
#[test]
fn the_rows_follow_the_source_of_the_opposing_sets() {
    let Some(dir) = reference_dir() else { return };
    let env = RowsEnv::load(&root()).unwrap();
    for fixture in fixtures(&dir) {
        if reference_values(&fixture.file).is_empty() {
            continue;
        }
        let build = |change: Change<'_>| {
            run_with(
                &env,
                &fixture.file,
                Sets::One,
                change,
                |game, seat, lines, team| step_by_step(&env, game, seat, lines, team),
            )
        };
        let mut seen = 0;
        let (none, _) = build(&mut |_, sets| {
            seen += sets.len();
            for entry in sets.iter_mut() {
                entry.set = None;
            }
        })
        .unwrap();
        if seen == 0 {
            continue; // no request of this seat needs an opposing set
        }
        let refusal = none.last().unwrap().features.as_ref().unwrap_err();
        assert_eq!(refusal.class, "FeatureBuildError");
        assert_eq!(
            refusal.message,
            "no legal assumed opponent set could be built"
        );
        let other = build(&mut |_, sets| {
            for set in sets.iter_mut().filter_map(|s| s.set.as_mut()) {
                set.paste.push_str("- Another\n");
            }
        });
        assert!(
            other.unwrap_err().contains("no recorded answer"),
            "another set is asked about"
        );
        // A source that names no entry for an active is a defect of the source, never a row.
        let missing = build(&mut |_, sets| sets.clear());
        assert!(missing.unwrap_err().contains("has no set entry"));
        return;
    }
    panic!("no reference file needs an opposing set");
}

#[test]
fn a_seat_reads_one_growing_channel_of_a_known_player() {
    let Some(dir) = reference_dir() else { return };
    let env = RowsEnv::load(&root()).unwrap();
    let fixture = fixtures(&dir).swap_remove(0);
    run_with(
        &env,
        &fixture.file,
        Sets::One,
        &mut |_, _| {},
        |game, seat, lines, team| {
            env.with_readers(Sets::Four, |tables| {
                let mut rows = SeatRows::new(seat, tables).unwrap();
                let error = rows.next_request(game, lines, team).unwrap_err();
                assert!(error.to_string().contains("another kind"), "{error}");
            });
            env.with_readers(game.sets, |tables| {
                assert!(SeatRows::new("p3", tables).is_err());
                let mut rows = SeatRows::new(seat, tables).unwrap();
                assert!(rows.next_request(game, lines, team).unwrap().is_some());
                let error = rows.next_request(game, &lines[..1], team).unwrap_err();
                assert!(error.to_string().contains("growing channel"));
            });
            Ok(())
        },
    )
    .unwrap();
}

/// The source is asked for one whole answer per request, whatever the rounds and the sets.
#[test]
fn a_request_takes_its_opposing_sets_once() {
    let Some(dir) = reference_dir() else { return };
    let env = RowsEnv::load(&root()).unwrap();
    let mut answers = 0;
    for fixture in fixtures(&dir).iter().take(20) {
        let mut given: BTreeMap<usize, usize> = BTreeMap::new();
        let (built, _) = run_with(
            &env,
            &fixture.file,
            Sets::Both,
            &mut |index, _| *given.entry(index).or_default() += 1,
            |game, seat, lines, team| step_by_step(&env, game, seat, lines, team),
        )
        .unwrap();
        assert!(
            given.values().all(|answers| *answers == 1),
            "{}: a request asked its source for another answer",
            fixture.name
        );
        assert!(given.keys().all(|at| built.iter().any(|b| b.index == *at)));
        answers += given.len();
    }
    assert!(answers > 0);
}

/// A call that failed may have read its request already: the reader says so instead of going on behind it.
#[test]
fn a_reader_that_failed_reads_no_further() {
    let Some(dir) = reference_dir() else { return };
    let env = RowsEnv::load(&root()).unwrap();
    let mut fixture = fixtures(&dir)
        .into_iter()
        .find(|f| !f.file["answers"].as_array().unwrap().is_empty())
        .unwrap();
    fixture.file["answers"].as_array_mut().unwrap().remove(0);
    run_with(
        &env,
        &fixture.file,
        Sets::Both,
        &mut |_, _| {},
        |game, seat, lines, team| {
            env.with_readers(game.sets, |tables| {
                let mut rows = SeatRows::new(seat, tables).unwrap();
                let error = loop {
                    match rows.next_request(game, lines, team) {
                        Ok(built) => assert!(built.is_some(), "a missing answer is an error"),
                        Err(error) => break error.to_string(),
                    }
                };
                assert!(error.contains("no recorded answer"), "{error}");
                for _ in 0..2 {
                    let again = rows.next_request(game, lines, team).unwrap_err();
                    assert!(again.to_string().contains("failed before"), "{again}");
                }
            });
            Ok(())
        },
    )
    .unwrap();
}

/// An own species the exported table lacks is an error: the reference reads its base species from the engine.
#[test]
fn an_own_species_the_table_lacks_is_an_error() {
    let Some(dir) = reference_dir() else { return };
    let env = RowsEnv::load(&root()).unwrap();
    let fixture = fixtures(&dir)
        .into_iter()
        .find(|f| !reference_values(&f.file).is_empty())
        .unwrap();
    let error = run_with(
        &env,
        &fixture.file,
        Sets::One,
        &mut |_, _| {},
        |game, seat, lines, team| {
            let mut team = team.to_vec();
            team[0]["species"] = Value::from("Nosuchmon");
            step_by_step(&env, game, seat, lines, &team)
        },
    )
    .unwrap_err();
    assert!(error.contains("not in the exported table"), "{error}");
}

/// A refused request ends the seat's rows, as it ends the reference's stream.
#[test]
fn a_refused_request_ends_the_seats_rows() {
    let Some(dir) = reference_dir() else { return };
    let env = RowsEnv::load(&root()).unwrap();
    let fixture = fixtures(&dir)
        .into_iter()
        .find(|f| reference_refusal(&f.file).is_some())
        .unwrap();
    run_with(
        &env,
        &fixture.file,
        Sets::One,
        &mut |_, _| {},
        |game, seat, lines, team| {
            let mut rows = SeatRows::new(seat, env.leaked_readers(game.sets)).unwrap();
            loop {
                let built = rows.next_request(game, lines, team).unwrap().unwrap();
                if built.features.is_err() {
                    break;
                }
            }
            let again = rows.next_request(game, lines, team).unwrap_err();
            assert!(again.to_string().contains("ended at a refused"), "{again}");
            Ok(())
        },
    )
    .unwrap();
}

/// The tables for the life of the process are the tables a call borrows.
#[test]
fn the_leaked_tables_are_the_borrowed_ones() {
    let env = RowsEnv::load(&root()).unwrap();
    for sets in [Sets::One, Sets::Sheet] {
        let leaked = format!("{:?}", env.leaked_readers(sets));
        env.with_readers(sets, |tables| assert_eq!(format!("{tables:?}"), leaked));
        // Only the sets of the state on the field are told the terrains.
        assert_eq!(leaked.contains("mistyterrain"), sets == Sets::Sheet);
    }
    env.tables
        .with(|data| assert_eq!(format!("{data:?}"), format!("{:?}", env.tables.leaked())));
}

/// What a channel shows of the state on the field: the kinds the committed battles must hold for the gate to mean anything.
fn shown_kinds(
    lines: &[String],
    forms: &BTreeSet<String>,
    kinds: &mut BTreeMap<&'static str, usize>,
) {
    let mut terrain = false;
    let mut count = |kind| *kinds.entry(kind).or_default() += 1;
    for line in lines {
        let fields: Vec<&str> = line.split('|').skip(1).collect();
        let what = fields.get(1).copied().unwrap_or("");
        let handed = line.contains("|[from] ");
        match fields.first().copied().unwrap_or("") {
            "-fieldstart" if what.ends_with(" Terrain") => {
                if std::mem::replace(&mut terrain, true) {
                    count("a terrain replaced by another");
                }
            }
            "-fieldend" if what.ends_with(" Terrain") => terrain = false,
            "-enditem" => count("an item lost"),
            "-item" if handed => count("an item from elsewhere"),
            "-ability" if handed => count("an ability from elsewhere"),
            "-mega" => count("a Mega Evolution"),
            "switch" | "drag" => {
                let species = fields.get(2).and_then(|d| d.split(',').next());
                if species.is_some_and(|name| forms.contains(&to_id(name))) {
                    count("a cosmetic form in play");
                }
            }
            _ => {}
        }
    }
}

/// Hold the builder of `sets` to the reference of one file: what differs, and the rows counted. Nothing stops at the first difference.
fn compare_alone(
    env: &RowsEnv,
    fixture: &Fixture,
    (sets, name): (Sets, &str),
    differences: &mut Vec<String>,
) -> Option<Alone> {
    let want = reference_values(&fixture.file);
    let refusal = reference_refusal(&fixture.file);
    let ran = run_with(
        env,
        &fixture.file,
        sets,
        &mut |_, _| {},
        |game, seat, lines, team| {
            let built = step_by_step(env, game, seat, lines, team)?;
            Ok((built, (game.kept.state_rows, game.kept.unpriced.clone())))
        },
    );
    let ((got, counts), run) = match ran {
        Ok(ran) => ran,
        Err(why) => {
            differences.push(format!("{} {name}: {why}", fixture.name));
            return None;
        }
    };
    let before = differences.len();
    if got.len() != want.len() + usize::from(refusal.is_some()) {
        differences.push(format!(
            "{} {name}: another number of requests",
            fixture.name
        ));
    }
    let (mut rows, mut compared) = (0, 0);
    for (built, (index, value)) in got.iter().zip(&want) {
        let expected = serde_json::json!({name: value[name]});
        let have = built
            .features
            .as_ref()
            .map(|features| canonicalize(features).unwrap());
        if built.index != *index || have != Ok(canonicalize(&expected).unwrap()) {
            differences.push(format!("{} {name}: line {index}", fixture.name));
        }
        rows += value[name]["rows"].as_array().map_or(0, Vec::len);
        compared += 1;
    }
    if let Some((index, class, message)) = &refusal {
        let last = got
            .last()
            .map(|last| (last.index, last.features.as_ref().err()));
        let same = matches!(last, Some((at, Some(have))) if at == *index && have.class == *class && have.message == *message);
        if !same {
            differences.push(format!("{} {name}: another refusal", fixture.name));
        }
    }
    if differences.len() == before && matches!(sets, Sets::Four | Sets::Sheet) {
        assert_eq!(counts.0, rows, "{} {name}: the rows counted", fixture.name);
    }
    Some(Alone {
        compared,
        state_rows: counts.0,
        unpriced: counts.1,
        used: run.used,
    })
}

struct Alone {
    compared: usize,
    state_rows: usize,
    unpriced: BTreeMap<&'static str, usize>,
    used: BTreeSet<String>,
}

/// Fail with what differs, the first ones by name.
fn none_differ(what: &str, differences: &[String]) {
    let first: Vec<&str> = differences.iter().take(30).map(String::as_str).collect();
    assert!(
        differences.is_empty(),
        "{what}: {} differences from the reference:\n{}",
        differences.len(),
        first.join("\n")
    );
}

const FIELD_STATE: [(Sets, &str); 2] = [
    (Sets::Four, "probe-damage/4"),
    (Sets::Sheet, "probe-damage-sheet/1"),
];

/// The two sets of the state on the field, each alone and its channel read forward: the reference's objects, its queries and no other. In a
/// closed-sheet game they are the same rows; in an open-sheet game the sheet makes others.
#[test]
fn the_sets_of_the_state_on_the_field_equal_the_references() {
    let Some(dir) = directory("ARENEON_FIELD_STATE_REF") else {
        return;
    };
    let env = RowsEnv::load(&root()).unwrap();
    let (mut compared, mut refusals, mut state_rows, mut seats) = (0, 0, 0, 0);
    let mut unpriced: BTreeMap<&str, usize> = BTreeMap::new();
    let mut held_berry = 0;
    let mut kinds = BTreeMap::new();
    let mut differ = BTreeMap::from([("closed", 0), ("open", 0)]);
    let mut differences = Vec::new();
    let forms = cosmetic_forms();
    // the committed battles, and those written again with cosmetic forms
    for fixture in fixtures(&dir)
        .into_iter()
        .chain(fixtures(&dir.join("forms")))
    {
        seats += 1;
        shown_kinds(&lines_of(&fixture.file).0, &forms, &mut kinds);
        let want = reference_values(&fixture.file);
        let refused = reference_refusal(&fixture.file).is_some();
        let mut used = BTreeSet::new();
        let before = differences.len();
        for set in FIELD_STATE {
            let Some(alone) = compare_alone(&env, &fixture, set, &mut differences) else {
                continue;
            };
            for (_, value) in &want {
                let parsed = feature_rows::parse(&value[set.1]).unwrap();
                assert_eq!(parsed.features().feature_set, set.1);
            }
            compared += alone.compared;
            refusals += usize::from(refused);
            state_rows += alone.state_rows;
            if fixture.name == "held-berry__battle.json.p1.json" {
                assert!(
                    alone.unpriced.contains_key("no_legal_set"),
                    "{}: a burn that a held berry should have cured leaves no legal set: {:?}",
                    set.1,
                    alone.unpriced
                );
                held_berry += 1;
            }
            for (cause, count) in alone.unpriced {
                *unpriced.entry(cause).or_default() += count;
            }
            used.extend(alone.used);
        }
        let table: BTreeSet<String> = replies(&fixture.file).into_keys().collect();
        if !refused && differences.len() == before && used != table {
            differences.push(format!(
                "{}: the queries asked are not the reference's",
                fixture.name
            ));
        }
        let regime = fixture.file["team_sheets"].as_str().unwrap();
        for (_, value) in &want {
            let [four, sheet] = FIELD_STATE.map(|(_, name)| &value[name]["rows"]);
            *differ.get_mut(regime).unwrap() += usize::from(four != sheet);
        }
    }
    println!(
        "rows gate, the state on the field: {seats} channels, {compared} objects and {refusals} refusals; {state_rows} rows, without a number {unpriced:?}; \
         requests whose rows the sheet changes {differ:?}; shown in the channels {kinds:?}; {} differences",
        differences.len()
    );
    none_differ("the state on the field", &differences);
    assert!(compared > 0 && refusals > 0);
    assert!(unpriced.contains_key("changed_types"));
    assert_eq!(
        held_berry,
        FIELD_STATE.len(),
        "the game with the held berry"
    );
    assert_eq!(differ["closed"], 0);
    assert!(differ["open"] > 0);
    assert_eq!(
        kinds.len(),
        6,
        "a kind of change is in no channel: {kinds:?}"
    );
}

/// The ids of the forms the engine data has no row for.
fn cosmetic_forms() -> BTreeSet<String> {
    let file = root().join(cosmetic_forms_file().unwrap());
    let table: Value = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    table["forms"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect()
}

/// The battles again with a cosmetic form in the place of its base species, on both sides (`<reference>/forms`): the engine data has no row for such a
/// form, so the reader takes its base species from the exported table. Here for the two older sets; the test above has the others.
#[test]
fn a_cosmetic_form_is_read_as_its_base_species_by_the_older_sets_too() {
    let Some(dir) = reference_dir() else { return };
    let env = RowsEnv::load(&root()).unwrap();
    let forms = cosmetic_forms();
    let (mut compared, mut kinds) = (0, BTreeMap::new());
    let mut differences = Vec::new();
    for fixture in fixtures(&dir.join("forms")) {
        shown_kinds(&lines_of(&fixture.file).0, &forms, &mut kinds);
        for set in [(Sets::One, "probe-damage/1"), (Sets::Two, "probe-damage/2")] {
            compared += compare_alone(&env, &fixture, set, &mut differences)
                .map_or(0, |alone| alone.compared);
        }
    }
    println!(
        "rows gate, cosmetic forms: {compared} objects, shown in the channels {kinds:?}; {} differences",
        differences.len()
    );
    none_differ("cosmetic forms", &differences);
    assert!(compared > 0 && kinds.contains_key("a cosmetic form in play"));
}

/// A foe shown with a status its sheet's ability blocks (a paralysed Pokemon with Limber on its sheet): its rows have no number and are
/// counted, and the other foe's are the reference's. The probe's word on the status decides, so any other refusal goes on to the damage.
#[test]
fn a_status_the_sheets_ability_blocks_leaves_that_foe_alone_without_a_number() {
    let Some(dir) = directory("ARENEON_FIELD_STATE_REF") else {
        return;
    };
    let env = RowsEnv::load(&root()).unwrap();
    let name = "probe-damage-sheet/1";
    let mut file = fixtures(&dir)
        .into_iter()
        .find(|fixture| fixture.name == "open-regime__o00.json.p1.json")
        .expect("the reference has the open-sheet game")
        .file;
    let mut request = file["requests"][0].clone();
    let at = usize::try_from(request["index"].as_u64().unwrap()).unwrap();
    let (first, value) = reference_values(&file).swap_remove(0);
    assert_eq!(first, at);
    // The status comes in just before the request, so the request is one line later.
    request["index"] = Value::from(at + 1);
    file["requests"] = Value::from(vec![request]);
    let play = |file: &Value| {
        run_with(
            &env,
            file,
            Sets::Sheet,
            &mut |_, _| {},
            |game, seat, lines, team| {
                let mut lines = lines[..=at].to_vec();
                assert!(
                    lines
                        .iter()
                        .any(|line| line.starts_with("|switch|p2a: Liepard|"))
                );
                lines.insert(at, "|-status|p2a: Liepard|par".to_owned());
                let built = step_by_step(&env, game, seat, &lines, team)?;
                Ok((built, game.kept.unpriced.clone()))
            },
        )
        .map(|(out, _)| out)
    };
    let unanswered = |file: &Value| {
        let error = play(file).unwrap_err();
        let (_, hash) = error
            .split_once("no recorded answer for query ")
            .unwrap_or_else(|| panic!("{error}"));
        hash.to_owned()
    };
    // The one question the recorded game never asked is the one about the status.
    let question = unanswered(&file);
    let answered = |message: &str| {
        let mut file = file.clone();
        let answers = file["answers"].as_array_mut().unwrap();
        answers.push(serde_json::json!({"hash": question, "refused": {"message": message}}));
        file
    };
    let other = unanswered(&answered("the engine does not take the declared state"));
    assert_ne!(other, question, "the damage is asked about next");

    let blocked = answered("the engine does not take that status");
    let (built, unpriced) = play(&blocked).unwrap();
    let mut expected = value[name].clone();
    let mut count = 0;
    for row in expected["rows"].as_array_mut().unwrap() {
        if row["target"] == 1 {
            count += 1;
            *row = serde_json::json!({
                "slot": row["slot"], "move": row["move"], "target": 1, "mega": row["mega"],
                "kind": "unsupported", "reason": "query_kind",
            });
        }
    }
    assert!(count > 0);
    assert_ne!(expected, value[name], "the foe had numbers before");
    assert_eq!(built.len(), 1);
    assert_eq!(
        canonicalize(built[0].features.as_ref().unwrap()).unwrap(),
        canonicalize(&serde_json::json!({name: expected})).unwrap()
    );
    assert_eq!(unpriced, BTreeMap::from([("status_blocked", count)]));
}

/// A probe that refuses the question about a shown status for another reason says nothing about the ability: the set stays, and the damage is
/// asked about next. The request is not refused.
#[test]
fn another_refusal_of_the_status_question_rules_out_no_ability() {
    let Some(dir) = directory("ARENEON_FIELD_STATE_REF") else {
        return;
    };
    let env = RowsEnv::load(&root()).unwrap();
    let mut file = fixtures(&dir)
        .into_iter()
        .find(|fixture| fixture.name == "held-berry__battle.json.p1.json")
        .expect("the reference has the game with the held berry")
        .file;
    let mut changed = 0;
    for answer in file["answers"].as_array_mut().unwrap() {
        if answer["refused"]["message"] == "the engine does not take that status" {
            answer["refused"]["message"] = Value::from("the engine does not take that terrain");
            changed += 1;
        }
    }
    assert!(changed > 0, "the game asks about the status");
    let error = run_with(
        &env,
        &file,
        Sets::Four,
        &mut |_, _| {},
        |game, seat, lines, team| step_by_step(&env, game, seat, lines, team),
    )
    .map(|(built, _)| built.len())
    .unwrap_err();
    assert!(
        error.contains("no recorded answer for query"),
        "the damage is asked about next: {error}"
    );
}
