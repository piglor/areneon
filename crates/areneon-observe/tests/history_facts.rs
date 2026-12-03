//! The history-facts gate row of ADR-033 section 8 (step A2b): the Rust reader against the TypeScript reference on
//! every channel of every channel corpus, both seats, without Node. `fixtures/native-observation/history-facts/` holds
//! the reference's engine data and the SHA-256 of the JCS bytes of each record it gives (`native-history-gate.ts`, held
//! fresh by a vitest test); this test makes the same records from the committed channels and compares digests record by
//! record. A mismatch prints the Rust record, which the TypeScript reference run on the same file and seat
//! (`node packages/showdown-bridge/scripts/native-observation-ref.ts`) explains.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use areneon_observe::corpus::{self, Kind};
use areneon_observe::history_driver::{self, OwnedData, channel_lines};
use areneon_observe::jcs::canonicalize;
use areneon_observe_core::View;
use serde_json::Value;
use sha2::{Digest, Sha256};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn expected() -> BTreeMap<String, Vec<(i64, String)>> {
    let text = std::fs::read_to_string(
        root().join("fixtures/native-observation/history-facts/expected.json"),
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

fn digest(record: &Value) -> String {
    let bytes = canonicalize(record).unwrap();
    corpus::hex(&Sha256::digest(bytes.as_bytes()))
}

fn data() -> OwnedData {
    let text = std::fs::read_to_string(root().join(history_driver::DATA_FILE)).unwrap();
    OwnedData::new(serde_json::from_str(&text).unwrap()).unwrap()
}

#[test]
fn the_rust_reader_equals_the_reference_on_every_channel() {
    let want = expected();
    let files = corpus::list(&root()).unwrap();
    let jobs = corpus::jobs(&files, &[View::HistoryFacts], None);
    let mut keys: Vec<String> = jobs
        .iter()
        .map(|j| format!("{}|{}", j.file, j.seat))
        .collect();
    keys.sort();
    let wanted: Vec<String> = want.keys().cloned().collect();
    assert_eq!(
        keys, wanted,
        "the jobs of the harness are the jobs of the gate fixtures"
    );
    assert!(jobs.iter().all(|j| {
        files
            .iter()
            .any(|f| f.path == j.file && f.kind == Kind::Channels)
    }));
    let data = data();
    let mut records = 0;
    let mut mismatches = Vec::new();
    for job in &jobs {
        let lines = channel_lines(&root().join(&job.file), &job.seat).unwrap();
        let got = data
            .with(|d| history_driver::records(&job.seat, &lines, d))
            .unwrap();
        let key = format!("{}|{}", job.file, job.seat);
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
            if rust["index"].as_i64() != Some(*index) || digest(rust) != *hash {
                let shown: String = rust.to_string().chars().take(3000).collect();
                mismatches.push(format!("{key} record at line {index}: {shown}"));
                break;
            }
        }
    }
    assert!(records > 9000, "{records} records compared");
    let shown: Vec<&String> = mismatches.iter().take(3).collect();
    assert!(
        mismatches.is_empty(),
        "{} mismatches, first: {shown:#?}",
        mismatches.len()
    );
}
