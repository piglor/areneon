//! The pinned Python vectors (`fixtures/native-loop/sampler-vectors.json`, written by
//! `tests/ml/native/make_sampler_vectors.py` from `sampler.py` and Python `hashlib`).

#![allow(clippy::cast_possible_truncation)]

use areneon_loop::policy::DEFAULT_BUCKETS;
use areneon_loop::policy_id::{Bucket, Mode, NativeWave, PolicyId};
use areneon_loop::sampler::{Player, Sampling, sample_u, select, truncate};
use serde_json::Value;

const ADR_VECTOR: &str = "policy:ad6d6706fe4b94540e8d5c24fb4b53b9e5ca5b97d71983e3b6f25bdae98a660f";

fn fixture(path: &str) -> Value {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/");
    let text = std::fs::read_to_string(format!("{root}{path}")).expect("fixture");
    serde_json::from_str(&text).expect("fixture json")
}

fn text(v: &Value, key: &str) -> String {
    v[key].as_str().expect(key).to_owned()
}

fn small(v: &Value, key: &str) -> u32 {
    u32::try_from(v[key].as_u64().expect(key)).expect(key)
}

fn f32s(v: &Value) -> Vec<f32> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|b| f32::from_bits(u32::try_from(b.as_u64().expect("bits")).expect("u32")))
        .collect()
}

#[test]
fn draws_equal_python_hashlib() {
    let vectors = fixture("native-loop/sampler-vectors.json");
    let cases = vectors["u"].as_array().expect("u");
    assert!(cases.len() >= 4);
    for case in cases {
        let player = if case["player"] == "p1" {
            Player::P1
        } else {
            Player::P2
        };
        let u = sample_u(
            &text(case, "seed"),
            small(case, "game"),
            player,
            &text(case, "policy_id"),
            small(case, "request_seq"),
        );
        assert_eq!(u, case["u"].as_u64().expect("u"));
    }
}

#[test]
fn choices_and_truncations_equal_the_workers_sampler() {
    let vectors = fixture("native-loop/sampler-vectors.json");
    let cases = vectors["select"].as_array().expect("select");
    assert!(cases.len() >= 200);
    for case in cases {
        let p = f32s(&case["probabilities_f32_bits"]);
        let min = case["min_ppm"]
            .as_u64()
            .map(|m| u32::try_from(m).expect("ppm"));
        let sampling = Sampling::Sample {
            u: case["u"].as_u64().expect("u"),
            truncation_min_ppm: min,
        };
        assert_eq!(
            select(&p, sampling).expect("select"),
            case["chosen"].as_u64().expect("chosen") as usize
        );
        assert_eq!(
            select(&p, Sampling::Argmax).expect("argmax"),
            case["argmax"].as_u64().expect("argmax") as usize
        );
        if let Some(min) = min {
            let want = f32s(&case["truncated_f32_bits"]);
            let got = truncate(&p, min).expect("truncate");
            assert_eq!(
                got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
    }
}

fn wave(vector: &Value) -> NativeWave {
    let inference = &vector["inference"];
    NativeWave {
        buckets: inference["buckets"]
            .as_array()
            .expect("buckets")
            .iter()
            .map(|b| Bucket {
                max_candidates: small(b, "max_candidates"),
                rows: small(b, "rows"),
            })
            .collect(),
        commit: text(&inference["native_observation"], "commit"),
        corpus_sha256: text(&inference["native_observation"], "corpus_sha256"),
    }
}

#[test]
fn policy_ids_equal_python() {
    let vectors = fixture("native-loop/sampler-vectors.json");
    let cases = vectors["policy_ids"].as_array().expect("ids");
    assert_eq!(cases[0]["id"], ADR_VECTOR);
    // The ADR vector carries the default buckets (erratum A1, #1602): the two stay in step.
    assert_eq!(wave(&cases[0]).buckets, DEFAULT_BUCKETS.to_vec());
    for case in cases {
        let id = PolicyId {
            preview: text(case, "preview"),
            battle: text(case, "battle"),
            mode: Mode::Sample,
            temperature_ppm: case["temperature_ppm"]
                .as_u64()
                .map(|v| u32::try_from(v).expect("ppm")),
            truncation_min_ppm: case["truncation"]["min_ppm"]
                .as_u64()
                .map(|v| u32::try_from(v).expect("ppm")),
            features: case["features"].as_str().map(str::to_owned),
            search: None,
            preview_solve: None,
            inference: Some(wave(case)),
        };
        assert_eq!(id.id().expect("id"), case["id"].as_str().expect("id"));
    }
}

#[test]
fn every_existing_policy_id_is_unchanged() {
    let cases = fixture("policy-ids/existing.json");
    let mut checked = 0;
    for case in cases.as_array().expect("cases") {
        // The Rust crate builds the preimage of the kinds it may need: a case with an inference
        // setting of the older `batched` kind is Python's and TypeScript's.
        if case.get("inference").is_some() {
            continue;
        }
        let id = PolicyId {
            preview: text(case, "preview"),
            battle: text(case, "battle"),
            mode: if case["mode"] == "argmax" {
                Mode::Argmax
            } else {
                Mode::Sample
            },
            temperature_ppm: case["temperature_ppm"]
                .as_u64()
                .map(|v| u32::try_from(v).expect("ppm")),
            truncation_min_ppm: case["truncation"]["min_ppm"]
                .as_u64()
                .map(|v| u32::try_from(v).expect("ppm")),
            features: case["features"].as_str().map(str::to_owned),
            search: case["search"].as_str().map(str::to_owned),
            preview_solve: case["preview_solve"].as_str().map(str::to_owned),
            inference: None,
        };
        assert_eq!(id.id().expect("id"), case["id"].as_str().expect("id"));
        checked += 1;
    }
    assert!(checked >= 5, "only {checked} existing ids checked");
}
