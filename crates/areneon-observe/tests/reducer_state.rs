//! The reducer-view gate row of ADR-033 section 8 (step A2e-1): the Rust reducer against the Python reducer
//! (`ChannelReducer` through `scripts/native_reducer_subset.py`) on every channel of every channel corpus, both
//! seats, and on the hand-written cases, without Python. `fixtures/native-observation/reducer-view/` holds the
//! reference's data and the SHA-256 of the JCS bytes of each record it gives (`scripts/native_reducer_gate.py`, held
//! fresh by a pytest test). A record is the state after a `|request|` line and at the end of the channel, or the
//! reference's refusal, which ends the stream; a line outside the supported subset or in the machinery A2e-1 does
//! not port is an `Unsupported` refusal on both sides.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use areneon_observe::corpus::{self, Kind};
use areneon_observe::history_driver::Record;
use areneon_observe::jcs::canonicalize;
use areneon_observe::reducer_driver::ReducerData;
use areneon_observe_core::View;
use serde_json::Value;
use sha2::{Digest, Sha256};

const CASES_DIR: &str = "fixtures/native-observation/reducer-view/cases";
/// The hand-written channel files of the gate: a new case is an edit to this count and to the fixtures.
const HAND_WRITTEN_CASES: usize = 110;
/// The channel keys (`file|seat`) of the hand-written cases: a case names the seats it has.
const HAND_WRITTEN_CHANNELS: usize = 110;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn expected() -> BTreeMap<String, Vec<(i64, String)>> {
    let text = std::fs::read_to_string(
        root().join("fixtures/native-observation/reducer-view/expected.json"),
    )
    .unwrap();
    let value: Value = serde_json::from_str(&text).unwrap();
    value["records"]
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

/// The digest of a record's JCS bytes as the core writer wrote them; the bytes must already be canonical.
fn digest(record: &Record) -> String {
    let parsed: Value = serde_json::from_str(&record.jcs).unwrap();
    assert_eq!(
        canonicalize(&parsed).unwrap(),
        record.jcs,
        "the writer's bytes are not canonical"
    );
    corpus::hex(&Sha256::digest(record.jcs.as_bytes()))
}

/// The case files and the seats each one holds.
fn cases() -> Vec<(String, Vec<String>)> {
    let mut names: Vec<String> = std::fs::read_dir(root().join(CASES_DIR))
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
        .into_iter()
        .map(|name| {
            let text = std::fs::read_to_string(root().join(CASES_DIR).join(&name)).unwrap();
            let doc: Value = serde_json::from_str(&text).unwrap();
            let seats: Vec<String> = doc["channels"]
                .as_object()
                .unwrap()
                .keys()
                .cloned()
                .collect();
            (name, seats)
        })
        .collect()
}

#[test]
fn the_rust_reducer_equals_the_reference_on_every_channel() {
    let want = expected();
    let files = corpus::list(&root()).unwrap();
    let jobs = corpus::jobs(&files, &[View::Reducer], None);
    let channel_jobs: Vec<&areneon_observe::harness::Job> =
        jobs.iter().filter(|j| j.corpus != "reduced").collect();
    let mut keys: Vec<String> = channel_jobs
        .iter()
        .map(|j| format!("{}|{}", j.file, j.seat))
        .collect();
    keys.sort();
    let wanted: Vec<String> = want
        .keys()
        .filter(|k| !k.contains("/cases/"))
        .cloned()
        .collect();
    assert_eq!(
        keys, wanted,
        "the jobs of the harness are the jobs of the gate fixtures"
    );
    assert!(channel_jobs.iter().all(|j| {
        files
            .iter()
            .any(|f| f.path == j.file && f.kind == Kind::Channels)
    }));
    let data = ReducerData::load(&root()).unwrap();
    let mut targets: Vec<(String, String)> = channel_jobs
        .iter()
        .map(|j| (j.file.clone(), j.seat.clone()))
        .collect();
    let corpus_count = targets.len();
    let case_files = cases();
    for (name, seats) in &case_files {
        for seat in seats {
            targets.push((format!("{CASES_DIR}/{name}"), seat.clone()));
        }
    }
    // Both directions: every case file's seats are in the fixtures and every case entry has its file.
    let mut case_keys: Vec<String> = targets[corpus_count..]
        .iter()
        .map(|(file, seat)| format!("{file}|{seat}"))
        .collect();
    case_keys.sort();
    let wanted_cases: Vec<String> = want
        .keys()
        .filter(|k| k.contains("/cases/"))
        .cloned()
        .collect();
    assert_eq!(
        case_keys, wanted_cases,
        "the case files are the case entries of the gate fixtures"
    );
    assert_eq!(
        case_files.len(),
        HAND_WRITTEN_CASES,
        "the hand-written cases are in the gate"
    );
    assert_eq!(targets.len() - corpus_count, HAND_WRITTEN_CHANNELS);
    let mut records = 0;
    let mut mismatches = Vec::new();
    for (file, seat) in &targets {
        let got = data.file_records(&root().join(file), seat).unwrap();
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
            if i64::try_from(rust.index).ok() != Some(*index) || digest(rust) != *hash {
                let shown: String = rust.jcs.chars().take(3000).collect();
                mismatches.push(format!("{key} record at line {index}: {shown}"));
                break;
            }
        }
    }
    assert!(records > 3000, "{records} records compared");
    let shown: Vec<&String> = mismatches.iter().take(3).collect();
    assert!(
        mismatches.is_empty(),
        "{} mismatches, first: {shown:#?}",
        mismatches.len()
    );
}

/// The capacities of the reducer state are the sizes of the pinned engine's condition tables (#1592).
#[test]
fn the_capacities_cover_the_engine_condition_tables() {
    let text = std::fs::read_to_string(
        root().join("ml/areneon_ml/reducer/data/field-conditions.gen9championsvgc2026regmc.json"),
    )
    .unwrap();
    let table: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        table["side_conditions"].as_array().unwrap().len(),
        areneon_observe_core::reducer::state::SIDE_CONDITIONS
    );
    assert_eq!(
        table["pseudo_weathers"].as_array().unwrap().len(),
        areneon_observe_core::reducer::state::FIELD_CONDITIONS
    );
}
