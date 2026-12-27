//! The encoder rows of the loop against the Python `Encoder` (ADR-032 step L3c, gate of #1537 and #1538).
//!
//! `scripts/native_rows_reference.py` encodes the committed corpora of the encoder-view gate with the Python `Encoder`
//! and writes the whole-query digest (ADR-033 section 5.4) of every decision. In CI this test runs it into
//! `$RUNNER_TEMP` (with the Python environment of the `rust` job), feeds the same channels through the loop's own
//! path (`SeatRows`: the validated channel, the incremental reader, the arena) and holds every digest equal, for the
//! option-less encoder and for the main lineage's option set. Nothing is committed: the reference is generated where
//! it is compared. Without `uv` the test skips, unless `ARENEON_REQUIRE_PYTHON=1` (CI), where it fails. A second test
//! holds the option-less digests to the committed `expected-query.json`, with no Python.
#![allow(
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

use areneon_loop::encode::{EncodeError, Per, RowArena, RowEncoder, RowRef, SeatRows};
use areneon_observe::corpus;
use areneon_observe::encoder_driver::{choice_query, decision_kind, pair_queries};
use areneon_observe::encoder_options::config_with;
use areneon_observe::player_view::Regime;
use areneon_observe_core::View;
use areneon_observe_core::encoder::options::{FeatureSet, FeatureSetId, Options};
use areneon_observe_core::encoder::{Candidate, Config, MAX_CANDIDATES, MAX_ROWS};
use serde_json::{Value, json};

/// The active format's golden directory, relative to the repository root.
static FORMAT_DIR: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    format!(
        "fixtures/showdown/{}",
        areneon_loop::active::format_id().unwrap()
    )
});
type Digests = BTreeMap<String, Vec<(i64, Option<String>)>>;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn read(path: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(root().join(path)).unwrap()).unwrap()
}

fn harness() -> Config {
    Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap()
}

fn lineage() -> Config {
    config_with(
        harness(),
        &json!({"candidate_matchup": true, "recent_history": true, "history_facts": true}),
    )
    .unwrap()
}

fn encoder(config: Config) -> RowEncoder {
    RowEncoder::load(&root(), config, Vec::new(), Regime::Closed, 0).unwrap()
}

fn lines_of(value: &Value) -> Vec<String> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l.as_str().unwrap().to_owned())
        .collect()
}

fn candidates(list: &[(String, bool)]) -> Vec<Candidate<'_>> {
    list.iter()
        .map(|(choice, pending)| Candidate {
            choice,
            pending: *pending,
        })
        .collect()
}

/// Every decision request of one channel, as the loop meets it: the lines up to the request are synced, the query has
/// no candidates; a refusal ends the job.
fn channel_job(
    encoder: &RowEncoder,
    arena: &mut RowArena,
    player: &str,
    team: &[Value],
    lines: &[String],
) -> Vec<(i64, Option<String>)> {
    let mut seat = SeatRows::open(encoder, player, team).unwrap();
    let mut out = Vec::new();
    for (index, raw) in lines.iter().enumerate() {
        let Some(kind) = decision_kind(raw) else {
            continue;
        };
        let found = seat
            .sync(&lines[..=index])
            .and_then(|()| seat.encode(encoder, kind, &[], arena, 0, 0));
        let refused = found.is_err();
        out.push((i64::try_from(index).unwrap(), found.ok().map(|e| e.digest)));
        if refused {
            break;
        }
    }
    out
}

/// The queries of one job, each read by a fresh seat (the incremental feed is the channel jobs').
fn query_job(
    encoder: &RowEncoder,
    arena: &mut RowArena,
    queries: &[areneon_observe::encoder_driver::OwnedQuery],
) -> Vec<(i64, Option<String>)> {
    queries
        .iter()
        .enumerate()
        .map(|(position, query)| {
            let list = candidates(&query.candidates);
            let found = SeatRows::open(encoder, &query.player, &query.team)
                .and_then(|mut seat| seat.sync(&query.log).map(|()| seat))
                .and_then(|seat| seat.encode(encoder, &query.kind, &list, arena, 0, 0));
            (
                i64::try_from(position).unwrap(),
                found.ok().map(|e| e.digest),
            )
        })
        .collect()
}

/// The digests of every kept job of the encoder-view gate through the loop's rows.
fn rust_digests(config: Config) -> Digests {
    let encoder = encoder(config);
    let mut arena = RowArena::new(&encoder, 1, MAX_CANDIDATES);
    let mut out = Digests::new();
    let files = corpus::list(&root()).unwrap();
    for job in corpus::jobs(&files, &[View::Reducer], None)
        .iter()
        .filter(|j| j.corpus != "reduced")
    {
        let doc = read(&job.file);
        let seat = job.seat.as_str();
        let lines = lines_of(&doc["channels"][seat]["lines"]);
        let team = doc["teams"][seat].as_array().unwrap().clone();
        let player = doc["as_player"][seat].as_str().unwrap_or(seat);
        out.insert(
            format!("{}|{seat}", job.file),
            channel_job(&encoder, &mut arena, player, &team, &lines),
        );
    }
    let pairs_path = format!("{}/a2-pairs.json", FORMAT_DIR.as_str());
    let pairs = read(&pairs_path);
    for side in ["a1", "a2"] {
        let queries = pair_queries(&pairs, side).unwrap();
        out.insert(
            format!("{pairs_path}|{side}"),
            query_job(&encoder, &mut arena, &queries),
        );
    }
    let channels = read(&format!(
        "{}/choice-channels/channels.json",
        FORMAT_DIR.as_str()
    ));
    let mut names: Vec<String> =
        std::fs::read_dir(root().join(FORMAT_DIR.as_str()).join("choices"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n.ends_with(".json"))
            .collect();
    names.sort();
    assert!(!names.is_empty());
    for name in names {
        let path = format!("{}/choices/{name}", FORMAT_DIR.as_str());
        let case = read(&path);
        let query = choice_query(&case, &channels[&name]["lines"]).unwrap();
        out.insert(
            format!("{path}|{}", case["player"].as_str().unwrap()),
            query_job(&encoder, &mut arena, &[query]),
        );
    }
    out
}

fn digests_of(value: &Value) -> Digests {
    value
        .as_object()
        .unwrap()
        .iter()
        .map(|(key, list)| {
            let pairs = list
                .as_array()
                .unwrap()
                .iter()
                .map(|p| (p[0].as_i64().unwrap(), p[1].as_str().map(str::to_owned)))
                .collect();
            (key.clone(), pairs)
        })
        .collect()
}

/// The jobs and records where `found` is not `want`, both directions of the keys.
fn differences(found: &Digests, want: &Digests) -> Vec<String> {
    let mut out = Vec::new();
    for key in found.keys().chain(want.keys()) {
        if found.contains_key(key) != want.contains_key(key) {
            out.push(format!("{key}: in one side only"));
        }
    }
    for (key, mine) in found {
        let Some(theirs) = want.get(key) else {
            continue;
        };
        if mine.len() != theirs.len() {
            out.push(format!(
                "{key}: {} records, {} wanted",
                mine.len(),
                theirs.len()
            ));
        }
        if let Some(at) = mine.iter().zip(theirs).position(|(a, b)| a != b) {
            out.push(format!(
                "{key}: record {at}: {:?} against {:?}",
                mine[at], theirs[at]
            ));
        }
    }
    out.sort();
    out.dedup();
    out
}

fn count(digests: &Digests) -> usize {
    digests.values().map(Vec::len).sum()
}

/// The Python reference, generated here: `ARENEON_ROWS_REFERENCE` names a file a CI step already wrote, else the
/// test runs the script itself into `$RUNNER_TEMP`.
fn reference() -> Option<Value> {
    let path = if let Some(path) = std::env::var_os("ARENEON_ROWS_REFERENCE") {
        PathBuf::from(path)
    } else {
        let dir = std::env::var_os("RUNNER_TEMP").map_or_else(std::env::temp_dir, PathBuf::from);
        let path = dir.join("rows-reference.json");
        let run = Command::new("uv")
            .current_dir(root())
            .args([
                "run",
                "--locked",
                "python",
                "-m",
                "scripts.native_rows_reference",
            ])
            .arg("--out")
            .arg(&path)
            .output();
        match run {
            Err(error) => {
                assert!(
                    std::env::var_os("ARENEON_REQUIRE_PYTHON").is_none(),
                    "uv is required: {error}"
                );
                eprintln!("skipped: no uv ({error})");
                return None;
            }
            Ok(output) => assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            ),
        }
        path
    };
    Some(serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap())
}

#[test]
fn the_rows_equal_the_python_encoder_on_every_decision() {
    let Some(reference) = reference() else {
        return;
    };
    for (name, config) in [
        ("harness", harness()),
        ("matchup-recent-history", lineage()),
    ] {
        let want = digests_of(&reference["configs"][name]);
        let found = rust_digests(config);
        let diff = differences(&found, &want);
        assert!(
            diff.is_empty(),
            "{name}: {} differences, first: {:#?}",
            diff.len(),
            diff.iter().take(3).collect::<Vec<_>>()
        );
        assert!(count(&found) > 3000, "{name}: {} decisions", count(&found));
        // Not all refusals: a reference of refusals would pass an encoder that refuses everything.
        let values = found
            .values()
            .flatten()
            .filter(|(_, d)| d.is_some())
            .count();
        assert!(values > 3000, "{name}: {values} digests");
        // The negative control: one flipped digest is a difference.
        let mut planted = found.clone();
        let first = planted
            .values_mut()
            .find_map(|list| list.first_mut())
            .unwrap();
        first.1 = Some("0".repeat(64));
        assert!(!differences(&planted, &want).is_empty(), "{name}");
    }
}

/// The decision queries under `probe-damage/1`, each with the rows the reference gives it: the numbers of the candidate slots go
/// through the arena and into the digest as the Python encoder has them.
#[test]
fn the_rows_with_damage_features_equal_the_python_encoder() {
    let Some(reference) = reference() else {
        return;
    };
    let jobs = reference["features"].as_object().unwrap();
    let hash = jobs
        .values()
        .flat_map(|list| list.as_array().unwrap())
        .find_map(|pair| pair[0]["feature_set_hash"].as_str())
        .unwrap();
    let options = json!({"candidate_features": {
        "feature_set": "probe-damage/1", "feature_set_hash": hash,
    }});
    let encoder = encoder(config_with(harness(), &options).unwrap());
    let mut arena = RowArena::new(&encoder, 2, 2 * MAX_CANDIDATES);
    let names: Vec<&str> = arena.tensors().iter().map(|t| t.name).collect();
    assert_eq!(names.last(), Some(&"cand_num"));
    let pairs_path = format!("{}/a2-pairs.json", FORMAT_DIR.as_str());
    let pairs = read(&pairs_path);
    let channels = read(&format!(
        "{}/choice-channels/channels.json",
        FORMAT_DIR.as_str()
    ));
    let (mut equal, mut numbers, mut refused) = (0, 0, 0);
    for (key, list) in jobs {
        let (path, side) = key.rsplit_once('|').unwrap();
        let queries = if path == pairs_path {
            pair_queries(&pairs, side).unwrap()
        } else {
            let name = path.rsplit_once('/').unwrap().1;
            vec![choice_query(&read(path), &channels[name]["lines"]).unwrap()]
        };
        let list = list.as_array().unwrap();
        assert_eq!(queries.len(), list.len(), "{key}");
        for (query, pair) in queries.iter().zip(list) {
            let features = (!pair[0].is_null()).then_some(&pair[0]);
            let chosen = candidates(&query.candidates);
            // the second row of an arena that holds another row's values: a row is written whole
            let at = MAX_CANDIDATES;
            let found = SeatRows::open(&encoder, &query.player, &query.team)
                .and_then(|mut seat| seat.sync(&query.log).map(|()| seat))
                .and_then(|seat| {
                    let out = arena.slices(1, at, chosen.len())?;
                    seat.encode_with(&encoder, &query.kind, &chosen, features, out, 1, at)
                });
            match (found, pair[1].as_str()) {
                (Ok(done), Some(want)) => {
                    assert_eq!(done.digest, want, "{key}");
                    assert_eq!(arena.digest(&done.row).unwrap(), want, "{key}");
                    equal += 1;
                    numbers += usize::from(
                        features.is_some_and(|f| !f["rows"].as_array().unwrap().is_empty()),
                    );
                }
                (Err(_), None) => refused += 1,
                (found, want) => panic!("{key}: {found:?}, the reference has {want:?}"),
            }
        }
    }
    println!("rows with damage features: {equal} equal ({numbers} with rows), {refused} refused");
    assert!(numbers > 50, "{numbers} queries with rows");
}

#[test]
fn the_option_less_rows_equal_the_committed_whole_query_digests() {
    let committed = digests_of(
        &read("fixtures/native-observation/encoder-view/expected-query.json")["digests"],
    );
    let found = rust_digests(harness());
    let kept: Digests = committed
        .into_iter()
        .filter(|(key, _)| found.contains_key(key))
        .collect();
    assert_eq!(
        kept.len(),
        found.len(),
        "every job of the rows has a committed one"
    );
    let diff = differences(&found, &kept);
    assert!(diff.is_empty(), "{diff:#?}");
    assert!(count(&found) > 3000);
}

#[test]
fn the_differences_see_a_missing_job_a_short_job_and_a_changed_record() {
    let one: Digests = BTreeMap::from([("a".to_owned(), vec![(0, Some("x".to_owned()))])]);
    let other: Digests = BTreeMap::from([
        ("a".to_owned(), vec![(0, Some("y".to_owned())), (1, None)]),
        ("b".to_owned(), Vec::new()),
    ]);
    let diff = differences(&one, &other);
    assert_eq!(diff.len(), 3, "{diff:?}");
    assert!(differences(&one, &one).is_empty());
}

#[test]
fn an_option_set_outside_the_native_predicate_is_refused_when_the_encoder_is_built() {
    let features = FeatureSet {
        id: FeatureSetId::Outcome1,
        hash: [b'0'; 64],
    };
    let wired = Config {
        options: Options {
            candidate_features: Some(features),
            ..Options::default()
        },
        ..harness()
    };
    let error = RowEncoder::load(&root(), wired, Vec::new(), Regime::Closed, 0).err();
    assert_eq!(error, Some(EncodeError::Features("probe-outcome/1")));
    let sheet = Config {
        options: Options {
            opponent_sheet: Some([b'0'; 64]),
            ..Options::default()
        },
        ..harness()
    };
    // The option is accepted: the block is the sheet belief's (`tests/sheet_rows.rs`), and a row without one fails by rule.
    let served = RowEncoder::load(&root(), sheet, Vec::new(), Regime::Closed, 0).unwrap();
    assert!(!served.serves_sheets());
    let belief = Config {
        options: Options {
            candidate_features: Some(FeatureSet {
                id: FeatureSetId::DamageBelief1,
                hash: [b'0'; 64],
            }),
            ..Options::default()
        },
        ..harness()
    };
    let error = RowEncoder::load(&root(), belief, Vec::new(), Regime::Closed, 0).err();
    assert_eq!(error, Some(EncodeError::Features("probe-damage-belief/1")));
    assert_eq!(
        RowEncoder::load(
            &root().join("nowhere"),
            harness(),
            Vec::new(),
            Regime::Closed,
            0
        )
        .err()
        .map(|e| matches!(e, EncodeError::Data(_))),
        Some(true)
    );
}

#[test]
fn a_seat_that_is_not_a_seat_or_a_missing_team_is_refused() {
    let encoder = encoder(harness());
    assert!(matches!(
        SeatRows::open(&encoder, "p3", &[]),
        Err(EncodeError::Seat(_))
    ));
    assert_eq!(encoder.team(0).err(), Some(EncodeError::Team(0)));
    assert!(matches!(
        SeatRows::for_game(&encoder, areneon_loop::sampler::Player::P1, 7),
        Err(EncodeError::Team(7))
    ));
    assert_eq!(encoder.candidate_budget(), 0);
    assert_eq!(encoder.config().max_picks, 4);
}

fn first_channel() -> (Vec<String>, Vec<Value>, String) {
    let files = corpus::list(&root()).unwrap();
    let job = corpus::jobs(&files, &[View::Reducer], None)
        .into_iter()
        .find(|j| j.corpus != "reduced" && j.seat == "p1")
        .unwrap();
    let doc = read(&job.file);
    let player = doc["as_player"]["p1"].as_str().unwrap_or("p1").to_owned();
    (
        lines_of(&doc["channels"]["p1"]["lines"]),
        doc["teams"]["p1"].as_array().unwrap().clone(),
        player,
    )
}

#[test]
fn a_seat_reads_forward_only_and_a_wait_or_an_empty_channel_is_not_a_query() {
    let encoder = encoder(harness());
    let (lines, team, player) = first_channel();
    let mut arena = RowArena::new(&encoder, 1, MAX_CANDIDATES);
    let mut seat = SeatRows::open(&encoder, &player, &team).unwrap();
    // before any request
    assert!(matches!(seat.kind(), Err(EncodeError::Request(_))));
    assert!(matches!(
        seat.encode(&encoder, "battle", &[], &mut arena, 0, 0),
        Err(EncodeError::Request(_))
    ));
    let first = lines
        .iter()
        .position(|l| decision_kind(l).is_some())
        .unwrap();
    seat.sync(&lines[..=first]).unwrap();
    assert_eq!(seat.fed(), first + 1);
    assert!(seat.kind().is_ok());
    // fed lines are not fed twice, and a shorter channel is refused
    seat.sync(&lines[..=first]).unwrap();
    assert_eq!(seat.fed(), first + 1);
    assert!(matches!(
        seat.sync(&lines[..first]),
        Err(EncodeError::Reader(_))
    ));
    // a wait request
    let wait = r#"|request|{"wait":true,"side":{"name":"a","id":"p1","pokemon":[]}}"#.to_owned();
    let mut waiting = lines[..=first].to_vec();
    waiting.push(wait);
    if seat.sync(&waiting).is_ok() {
        assert!(matches!(seat.kind(), Err(EncodeError::Request(_))));
    }
    // a line the validator refuses is a channel error, and the seat stays refused
    let mut other = SeatRows::open(&encoder, &player, &team).unwrap();
    let mut secret = lines[..first].to_vec();
    secret.push("|split|p1".to_owned());
    assert!(matches!(other.sync(&secret), Err(EncodeError::Channel(_))));
    assert!(matches!(
        other.sync(&lines[..=first]),
        Err(EncodeError::Channel(_))
    ));
}

#[test]
fn the_arena_is_cleared_per_row_bounded_and_describes_its_buffers() {
    let encoder = encoder(lineage());
    let (lines, team, player) = first_channel();
    let first = lines
        .iter()
        .position(|l| decision_kind(l).is_some())
        .unwrap();
    let mut seat = SeatRows::open(&encoder, &player, &team).unwrap();
    seat.sync(&lines[..=first]).unwrap();
    let kind = seat.kind().unwrap();
    let choice = if kind == "preview" {
        "team 1234"
    } else {
        "pass, pass"
    };
    let list = [(choice.to_owned(), false)];
    let mut arena = RowArena::new(&encoder, 2, 5);
    assert_eq!((arena.rows(), arena.candidates()), (2, 5));
    let tensors = arena.tensors();
    let addresses: Vec<usize> = tensors.iter().map(|t| t.address).collect();
    let a = seat
        .encode(&encoder, kind, &candidates(&list), &mut arena, 1, 3)
        .unwrap();
    // a ragged row: the second ordinal, the candidate at offset 3
    assert_eq!((a.row.ordinal, a.row.offset, a.row.candidates), (1, 3, 1));
    assert!(a.row.mon_rows > 0 && a.row.mon_rows <= MAX_ROWS && a.row.n_own > 0);
    assert_eq!(a.row.preview, kind == "preview");
    assert_eq!(arena.digest(&a.row).unwrap(), a.digest);
    // the same row again is the same digest, the buffers never moved, and each describes its own stride
    let b = seat
        .encode(&encoder, kind, &candidates(&list), &mut arena, 1, 3)
        .unwrap();
    assert_eq!(a, b);
    let after = arena.tensors();
    assert_eq!(
        addresses,
        after.iter().map(|t| t.address).collect::<Vec<_>>()
    );
    let names: Vec<&str> = after.iter().map(|t| t.name).collect();
    assert_eq!(
        names,
        [
            "mon_cat",
            "mon_num",
            "field_cat",
            "field_num",
            "cand_cat",
            "cand_tok",
            "team_tok",
            "pending"
        ]
    );
    for tensor in &after {
        assert!(tensor.address != 0 && tensor.capacity > 0 && tensor.stride > 0);
        assert!(["int64", "float32"].contains(&tensor.dtype));
        let units = match tensor.per {
            Per::Row => arena.rows(),
            Per::Candidate => arena.candidates(),
        };
        assert_eq!(tensor.capacity, units * tensor.stride, "{}", tensor.name);
    }
    // bounds
    let too_far = |arena: &mut RowArena, ordinal, offset, n| arena.slices(ordinal, offset, n).err();
    assert!(matches!(
        too_far(&mut arena, 2, 0, 0),
        Some(EncodeError::Capacity { .. })
    ));
    assert!(matches!(
        too_far(&mut arena, 0, 5, 1),
        Some(EncodeError::Capacity { .. })
    ));
    let outside = RowRef {
        candidates: 9,
        ..a.row
    };
    assert!(matches!(
        arena.digest(&outside),
        Err(EncodeError::Capacity { .. })
    ));
    let two = [(choice.to_owned(), false), (choice.to_owned(), true)];
    let mut small = RowArena::new(&encoder, 1, 1);
    assert!(matches!(
        seat.encode(&encoder, kind, &candidates(&two), &mut small, 0, 0),
        Err(EncodeError::Capacity { .. })
    ));
    // a candidate of the wrong kind is the encoder's refusal
    let wrong = [("team 1234".to_owned(), false)];
    let wrong_kind = if kind == "preview" {
        "battle"
    } else {
        "preview"
    };
    let refused = seat.encode(&encoder, wrong_kind, &candidates(&wrong), &mut arena, 0, 0);
    assert!(
        matches!(refused, Err(EncodeError::Encoder(_))),
        "{refused:?}"
    );
}

#[test]
fn every_error_says_what_it_is() {
    let errors = [
        EncodeError::Data("d".into()),
        EncodeError::Options("o".into()),
        EncodeError::Features("probe-outcome/1"),
        EncodeError::Seat("p3".into()),
        EncodeError::Team(4),
        EncodeError::Reader("r".into()),
        EncodeError::Request("q"),
        EncodeError::Encoder("e".into()),
        EncodeError::Digest("n".into()),
        EncodeError::Capacity {
            what: "pending",
            want: 3,
            have: 2,
        },
    ];
    let texts: Vec<String> = errors.iter().map(ToString::to_string).collect();
    assert!(texts.iter().all(|t| t.starts_with("rows: ")));
    assert!(texts.iter().any(|t| t.contains("3 wanted, 2 held")));
    let channel =
        EncodeError::Channel(areneon_loop::seat_log::SeatLogError::NotAProtocolLine { line: 2 });
    assert!(channel.to_string().contains("line 2"));
}

/// The rows of one channel's first request, each with its own number of candidates, written once one after the other
/// by `encode` and once into slices split out of a second arena: the same rows, digests and arena content.
#[test]
fn rows_written_into_split_slices_equal_rows_written_one_after_the_other() {
    let encoder = encoder(lineage());
    let (lines, team, player) = first_channel();
    let first = lines
        .iter()
        .position(|l| decision_kind(l).is_some())
        .unwrap();
    let mut seat = SeatRows::open(&encoder, &player, &team).unwrap();
    seat.sync(&lines[..=first]).unwrap();
    let kind = seat.kind().unwrap();
    let choice = if kind == "preview" {
        "team 1234"
    } else {
        "pass, pass"
    };
    let counts = [1_usize, 3, 2];
    let lists: Vec<Vec<(String, bool)>> = counts
        .iter()
        .map(|n| (0..*n).map(|i| (choice.to_owned(), i == 1)).collect())
        .collect();
    let total: usize = counts.iter().sum();
    let mut serial = RowArena::new(&encoder, 4, total + 2);
    let mut want = Vec::new();
    let mut offset = 0;
    for (ordinal, list) in lists.iter().enumerate() {
        want.push(
            seat.encode(
                &encoder,
                kind,
                &candidates(list),
                &mut serial,
                ordinal,
                offset,
            )
            .unwrap(),
        );
        offset += list.len();
    }
    let mut split = RowArena::new(&encoder, 4, total + 2);
    let outs = split.split(&counts).unwrap();
    assert_eq!(outs.len(), counts.len());
    let mut found = Vec::new();
    // the slices are disjoint, so the rows may be written in any order
    for (ordinal, out) in outs.into_iter().enumerate().rev() {
        let at = counts[..ordinal].iter().sum::<usize>();
        let list = candidates(&lists[ordinal]);
        let got = seat
            .encode_into(&encoder, kind, &list, out, ordinal, at)
            .unwrap();
        found.push((ordinal, got));
    }
    found.sort_by_key(|(ordinal, _)| *ordinal);
    let mut offset = 0;
    for ((ordinal, got), wanted) in found.iter().zip(&want) {
        assert_eq!(got, wanted, "row {ordinal}");
        offset += got.row.candidates;
        assert_eq!(split.digest(&got.row).unwrap(), got.digest);
    }
    assert_eq!(offset, total);
    // the split is bounded as the slices are, and a row of no candidates is a row
    assert!(matches!(
        split.split(&[1, 1, 1, 1, 1]),
        Err(EncodeError::Capacity { .. })
    ));
    assert!(matches!(
        split.split(&[total + 3]),
        Err(EncodeError::Capacity { .. })
    ));
    assert_eq!(split.split(&[]).unwrap().len(), 0);
    assert_eq!(split.split(&[0, 2, 0]).unwrap().len(), 3);
}
