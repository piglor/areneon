//! The native belief's arithmetic and data readers against the TypeScript ones.
//!
//! `fixtures/native-loop/belief-ratio.json` (made by `packages/showdown-bridge/scripts/native-belief-ratio-ref.ts`) holds
//! the results of the bridge's exact `Ratio` operations over seeded operands up to about 1000 bits; the Rust `Ratio` must
//! print every result the same. Every committed usage prior must read in the closed shape of its contract and write back
//! to the same value, and the committed belief configs must read (the evidence ones are refused as not served).
#![allow(
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::path::PathBuf;

use areneon_loop::belief::prior::{BeliefConfig, PriorError, UsagePrior};
use areneon_loop::belief::ratio::{Ratio, integerise, lcm};
use num_bigint::BigInt;
use serde_json::Value;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn read(path: &std::path::Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn r(text: &Value) -> Ratio {
    Ratio::parse(text.as_str().unwrap()).unwrap()
}

#[test]
fn the_operations_print_what_the_bridge_prints() {
    let reference = read(&root().join("fixtures/native-loop/belief-ratio.json"));
    let pairs = reference["pairs"].as_array().unwrap();
    assert!(pairs.len() >= 100);
    for (at, pair) in pairs.iter().enumerate() {
        let (a, b) = (r(&pair["a"]), r(&pair["b"]));
        assert_eq!(a.to_string(), pair["a"].as_str().unwrap(), "pair {at}");
        assert_eq!(
            a.add(&b).to_string(),
            pair["add"].as_str().unwrap(),
            "add {at}"
        );
        assert_eq!(
            a.mul(&b).to_string(),
            pair["mul"].as_str().unwrap(),
            "mul {at}"
        );
        assert_eq!(
            a.div(&b).unwrap().to_string(),
            pair["div"].as_str().unwrap(),
            "div {at}"
        );
        assert_eq!(
            a.greater(&b),
            pair["greater"].as_bool().unwrap(),
            "greater {at}"
        );
        assert_eq!(
            r(&pair["proper"]).round_ppm(),
            pair["round_ppm"].as_i64(),
            "round {at}"
        );
        assert_eq!(
            lcm(a.den(), b.den()).to_string(),
            pair["lcm"].as_str().unwrap(),
            "lcm {at}"
        );
    }
    for (at, list) in reference["lists"].as_array().unwrap().iter().enumerate() {
        let values: Vec<Ratio> = list["values"].as_array().unwrap().iter().map(r).collect();
        let (scale, weights) = integerise(&values);
        assert_eq!(
            scale.to_string(),
            list["scale"].as_str().unwrap(),
            "scale {at}"
        );
        let wanted: Vec<BigInt> = list["weights"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w.as_str().unwrap().parse().unwrap())
            .collect();
        assert_eq!(weights, wanted, "weights {at}");
    }
    let signed = reference["signed"].as_array().unwrap();
    assert!(
        signed
            .iter()
            .any(|p| p["a"].as_str().unwrap().starts_with('-'))
    );
    assert!(
        signed
            .iter()
            .any(|p| p["b"].as_str().unwrap().starts_with('-'))
    );
    for (at, pair) in signed.iter().enumerate() {
        let (a, b) = (r(&pair["a"]), r(&pair["b"]));
        assert_eq!(a.to_string(), pair["a"].as_str().unwrap(), "signed {at}");
        assert_eq!(
            a.add(&b).to_string(),
            pair["add"].as_str().unwrap(),
            "signed add {at}"
        );
        assert_eq!(
            a.mul(&b).to_string(),
            pair["mul"].as_str().unwrap(),
            "signed mul {at}"
        );
        assert_eq!(
            a.div(&b).unwrap().to_string(),
            pair["div"].as_str().unwrap(),
            "signed div {at}"
        );
        assert_eq!(
            a.greater(&b),
            pair["greater"].as_bool().unwrap(),
            "signed greater {at}"
        );
    }
    for edge in reference["edges"].as_array().unwrap() {
        assert_eq!(r(&edge["ratio"]).round_ppm(), edge["round_ppm"].as_i64());
    }
}

fn opponent_model_dir() -> PathBuf {
    let active = read(&root().join("config/regulation/active.json"));
    root()
        .join("config/opponent-model")
        .join(active["format_id"].as_str().unwrap())
}

#[test]
fn every_committed_prior_reads_and_writes_back_to_itself() {
    let mut count = 0;
    for entry in std::fs::read_dir(opponent_model_dir()).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap().to_owned();
        let is_prior = (name.starts_with("usage-prior") || name.starts_with("generator-matched"))
            && name.ends_with(".json");
        if !is_prior {
            continue;
        }
        let value = read(&path);
        let prior = UsagePrior::read(&value).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_eq!(prior.to_json(), value, "{name}");
        count += 1;
    }
    // Reg M-D ships the two generator-matched priors; no Smogon usage prior exists for it yet.
    assert!(count >= 2, "{count} priors");
}

#[test]
fn the_committed_belief_configs_are_read_or_refused_as_not_served() {
    let dir = opponent_model_dir();
    for name in ["belief.v1.json", "belief.v2.json"] {
        let config = BeliefConfig::read(&read(&dir.join(name))).unwrap();
        assert!(config.max_disguise_assignments >= 1);
    }
    for name in ["belief.damage-v1.json", "belief.speed-v1.json"] {
        let found = BeliefConfig::read(&read(&dir.join(name)));
        assert!(matches!(found, Err(PriorError::Unserved(_))), "{name}");
    }
}
