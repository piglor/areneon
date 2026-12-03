//! The encoder-view gate row of ADR-033 section 8 (step A3): the Rust encoder against the Python `Encoder` /
//! `EncoderSession` (through `scripts/native_encoder_subset.py`) on every decision of every channel corpus, the
//! A1 and A2 pairs, the golden choice corpus and the hand-written cases, without Python.
//! `fixtures/native-observation/encoder-view/` holds the reference's data and the SHA-256 of the JCS bytes of each
//! record it gives (`scripts/native_encoder_gate.py`, held fresh by a pytest test); a record carries the SHA-256 of each
//! tensor's exact bytes, so the comparison is bit for bit.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use areneon_observe::corpus::{self, Kind};
use areneon_observe::encoder_driver::{
    EncoderData, case_queries, choice_query, encoder_version, file_records, pair_queries,
    queries_records,
};
use areneon_observe::history_driver::Record;
use areneon_observe::jcs::canonicalize;
use areneon_observe_core::View;
use areneon_observe_core::encoder::Config;
use serde_json::Value;
use sha2::{Digest, Sha256};

const GATE: &str = "fixtures/native-observation/encoder-view";
const FORMAT_DIR: &str = "fixtures/showdown/gen9championsvgc2026regmc";
/// The hand-written case files of the gate: a new case is an edit to this count and to the fixtures.
const HAND_WRITTEN_CASES: usize = 40;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn read(path: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(root().join(path)).unwrap()).unwrap()
}

/// The option-less configuration of the harness (`HARNESS_CONFIG` of `scripts/native_encoder_subset.py`).
fn harness() -> Config {
    Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap()
}

fn expected() -> BTreeMap<String, Vec<(i64, String)>> {
    let value = read(&format!("{GATE}/expected.json"));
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

/// The digest of a record's JCS bytes; the bytes must already be canonical.
fn digest(record: &Record) -> String {
    let parsed: Value = serde_json::from_str(&record.jcs).unwrap();
    assert_eq!(canonicalize(&parsed).unwrap(), record.jcs, "not canonical");
    corpus::hex(&Sha256::digest(record.jcs.as_bytes()))
}

fn json_files(dir: &str) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(root().join(dir))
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
fn the_data_pins_the_reference_identity() {
    let data = read(&format!("{GATE}/data.json"));
    let encoder = EncoderData::load(&root(), harness()).unwrap();
    assert_eq!(data["encoder_version"], encoder.version().unwrap());
    assert_eq!(
        data["attribute_digest"],
        areneon_observe::encoder_driver::attribute_digest(encoder.table()).unwrap()
    );
    let table = std::fs::read(
        root().join("fixtures/showdown/gen9championsvgc2026regmc/engine-data-2.json"),
    )
    .unwrap();
    assert_eq!(
        data["engine_data_sha256"],
        corpus::hex(&Sha256::digest(&table))
    );
    let reducer =
        std::fs::read(root().join("fixtures/native-observation/reducer-view/data.json")).unwrap();
    assert_eq!(
        data["reducer_view_data_sha256"],
        corpus::hex(&Sha256::digest(&reducer))
    );
    assert_eq!(data["encoder_format"], 1);
}

/// The release identity's `encoder_version` of the harness configuration over the version 1 table.
#[test]
fn the_harness_encoder_version_is_the_committed_one() {
    let table = read(&format!("{FORMAT_DIR}/engine-data.json"));
    let want = read("config/native-observation/bit-equality.json");
    assert_eq!(
        want["encoder_versions"]["harness-default"],
        encoder_version(&table, &harness()).unwrap()
    );
}

#[test]
fn the_rust_encoder_equals_the_reference_on_every_job() {
    let want = expected();
    let files = corpus::list(&root()).unwrap();
    let mut keys: Vec<String> = Vec::new();
    let mut jobs: Vec<(String, Vec<Record>)> = Vec::new();
    let data = EncoderData::load(&root(), harness()).unwrap();
    // The channel corpora, both seats.
    for job in corpus::jobs(&files, &[View::Reducer], None)
        .iter()
        .filter(|j| j.corpus != "reduced")
    {
        assert!(
            files
                .iter()
                .any(|f| f.path == job.file && f.kind == Kind::Channels)
        );
        let records = file_records(&data, &root().join(&job.file), &job.seat).unwrap();
        jobs.push((format!("{}|{}", job.file, job.seat), records));
    }
    // The A1 and A2 forms of the pairs file.
    let pairs_path = format!("{FORMAT_DIR}/a2-pairs.json");
    let pairs = read(&pairs_path);
    for side in ["a1", "a2"] {
        let queries = pair_queries(&pairs, side).unwrap();
        jobs.push((
            format!("{pairs_path}|{side}"),
            queries_records(&data, &queries).unwrap(),
        ));
    }
    // The golden choice corpus: the player's channel up to the request and every candidate.
    let channels = read(&format!("{FORMAT_DIR}/choice-channels/channels.json"));
    for name in json_files(&format!("{FORMAT_DIR}/choices")) {
        let path = format!("{FORMAT_DIR}/choices/{name}");
        let case = read(&path);
        let query = choice_query(&case, &channels[&name]["lines"]).unwrap();
        let seat = case["player"].as_str().unwrap();
        jobs.push((
            format!("{path}|{seat}"),
            queries_records(&data, &[query]).unwrap(),
        ));
    }
    // The hand-written cases.
    let case_files = json_files(&format!("{GATE}/cases"));
    assert_eq!(
        case_files.len(),
        HAND_WRITTEN_CASES,
        "the hand-written cases are in the gate"
    );
    for name in &case_files {
        let path = format!("{GATE}/cases/{name}");
        let queries = case_queries(&read(&path)).unwrap();
        jobs.push((
            format!("{path}|q"),
            queries_records(&data, &queries).unwrap(),
        ));
    }
    // Both directions: every job has its entry and every entry its job.
    keys.extend(jobs.iter().map(|(key, _)| key.clone()));
    keys.sort();
    let wanted: Vec<String> = want.keys().cloned().collect();
    assert_eq!(
        keys, wanted,
        "the jobs of the gate are the entries of the gate fixtures"
    );
    let mut records = 0;
    let mut mismatches = Vec::new();
    for (key, got) in &jobs {
        let reference = &want[key];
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
                let shown: String = rust.jcs.chars().take(1500).collect();
                mismatches.push(format!("{key} record {index}: {shown}"));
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
