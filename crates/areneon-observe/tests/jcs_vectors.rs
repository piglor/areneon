//! The Rust JCS writer against the vectors canonical-json.ts and Python reproduce (ADR-033 section 7).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::fs;
use std::path::PathBuf;

use areneon_observe::jcs::canonicalize_str;
use serde_json::Value;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn vectors(path: &str) -> Vec<Value> {
    let text = fs::read_to_string(root().join(path)).unwrap();
    let doc: Value = serde_json::from_str(&text).unwrap();
    doc["vectors"].as_array().unwrap().clone()
}

fn check(path: &str) -> usize {
    let list = vectors(path);
    for vector in &list {
        let name = vector["name"].as_str().unwrap();
        let json = vector["json"].as_str().unwrap();
        match vector["jcs"].as_str() {
            Some(want) => assert_eq!(canonicalize_str(json).unwrap(), want, "{name}"),
            None => assert!(canonicalize_str(json).is_err(), "{name} must be refused"),
        }
    }
    list.len()
}

#[test]
fn it_reproduces_the_shared_contract_vectors() {
    assert!(check("fixtures/contracts/jcs-vectors.json") >= 10);
}

#[test]
fn it_reproduces_the_native_observation_vectors() {
    assert!(check("fixtures/native-observation/jcs-vectors.json") >= 8);
}
