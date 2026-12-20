//! The world-facts gate row of ADR-033 section 8 (step A2c): the Rust reader against the TypeScript reference on every
//! channel of every channel corpus, both seats, without Node. `fixtures/native-observation/world-facts/` holds the
//! reference's engine data and the SHA-256 of the JCS bytes of each record it gives (`native-world-gate.ts`, held fresh
//! by a vitest test); this test makes the same records from the committed channels and compares digests record by record.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use areneon_observe::corpus::{self, Kind};
use areneon_observe::history_driver::{Record, channel_lines};
use areneon_observe::jcs::canonicalize;
use areneon_observe::world_driver::{self, OwnedWorldData};
use areneon_observe_core::View;
use serde_json::Value;
use sha2::{Digest, Sha256};

const CASES_DIR: &str = "fixtures/native-observation/world-facts/cases";
/// The hand-written channel files of the gate: a new case is an edit to this count and to the fixtures.
const HAND_WRITTEN_CASES: usize = 38;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn expected() -> BTreeMap<String, Vec<(i64, String)>> {
    let text = std::fs::read_to_string(
        root().join("fixtures/native-observation/world-facts/expected.json"),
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

fn cases() -> Vec<String> {
    let dir = root().join(CASES_DIR);
    let mut names: Vec<String> = std::fs::read_dir(dir)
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

#[test]
fn the_rust_reader_equals_the_reference_on_every_channel() {
    let want = expected();
    let files = corpus::list(&root()).unwrap();
    let jobs = corpus::jobs(&files, &[View::WorldFacts], None);
    let mut keys: Vec<String> = jobs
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
    assert!(jobs.iter().all(|j| {
        files
            .iter()
            .any(|f| f.path == j.file && f.kind == Kind::Channels)
    }));
    let text = std::fs::read_to_string(root().join(world_driver::DATA_FILE)).unwrap();
    let data = OwnedWorldData::new(serde_json::from_str(&text).unwrap()).unwrap();
    let mut records = 0;
    let mut mismatches = Vec::new();
    let mut targets: Vec<(String, String)> = jobs
        .iter()
        .map(|j| (j.file.clone(), j.seat.clone()))
        .collect();
    for name in cases() {
        for seat in ["p1", "p2"] {
            targets.push((format!("{CASES_DIR}/{name}"), seat.to_owned()));
        }
    }
    // Both directions: every case file has its two seats in the fixtures and every case entry of the fixtures has
    // its file, so a stale entry or a case nobody generated fails; the count is exact.
    let mut case_keys: Vec<String> = targets[jobs.len()..]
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
        targets.len() - jobs.len(),
        2 * HAND_WRITTEN_CASES,
        "the hand-written cases are in the gate"
    );
    for (file, seat) in &targets {
        let lines = channel_lines(&root().join(file), seat).unwrap();
        let got = data
            .with(|d| world_driver::records(seat, &lines, d))
            .unwrap();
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
    assert!(records > 8000, "{records} records compared");
    let shown: Vec<&String> = mismatches.iter().take(3).collect();
    assert!(
        mismatches.is_empty(),
        "{} mismatches, first: {shown:#?}",
        mismatches.len()
    );
}

/// The capacities of the core are the sizes of the pinned engine's condition tables (#1592).
#[test]
fn the_capacities_cover_the_engine_condition_tables() {
    let text = std::fs::read_to_string(root().join(format!(
        "ml/areneon_ml/reducer/data/field-conditions.{}.json",
        areneon_observe::active::format_id().unwrap()
    )))
    .unwrap();
    let table: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        table["side_conditions"].as_array().unwrap().len(),
        areneon_observe_core::world::SIDE_CONDITIONS
    );
    assert_eq!(
        table["pseudo_weathers"].as_array().unwrap().len(),
        areneon_observe_core::world::FIELD_CONDITIONS
    );
}
