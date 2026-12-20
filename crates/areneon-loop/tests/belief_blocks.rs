//! The closed-regime opponent sheet block of the loop against the TypeScript belief, at every request of a channel.
//!
//! `fixtures/native-loop/belief-blocks.json` (made by `packages/showdown-bridge/scripts/native-belief-block-ref.ts`) holds,
//! per seat of the first closed-regime battles, the outcome of the bridge's belief and `opponentSheet` at each request: the
//! SHA-256 of the block's JCS, or `unserved` for a move request (left to Showdown). This test feeds the same channels through
//! the loop's own reader (`SeatRows`) and holds each outcome equal. The block is a function of the seat's own channel and
//! the setup only: the seat's own team never enters it.
#![allow(
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::path::PathBuf;

use areneon_loop::belief::prior::{BeliefConfig, UsagePrior};
use areneon_loop::belief::sheet::{BeliefSetup, SHEET_K};
use areneon_loop::belief::vocab::BeliefVocabulary;
use areneon_loop::encode::{BlockError, RowEncoder, SeatRows};
use areneon_observe::jcs::canonicalize;
use areneon_observe::player_view::Regime;
use areneon_observe_core::encoder::Config;
use serde_json::Value;
use sha2::{Digest, Sha256};

const REQUEST: &str = "|request|";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn read(path: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(root().join(path)).unwrap()).unwrap()
}

fn setup(reference: &Value) -> BeliefSetup {
    let format = read("config/regulation/active.json")["format_id"]
        .as_str()
        .unwrap()
        .to_owned();
    BeliefSetup {
        prior: UsagePrior::read(&read(&format!(
            "config/opponent-model/{format}/{}",
            reference["prior"].as_str().unwrap()
        )))
        .unwrap(),
        vocabulary: BeliefVocabulary::read(
            &read(&format!("fixtures/showdown/{format}/team-vocabulary.json")),
            &read(&format!("fixtures/showdown/{format}/shown-species.json")),
        )
        .unwrap(),
        config: BeliefConfig::read(&read(&format!(
            "config/opponent-model/{format}/{}",
            reference["config"].as_str().unwrap()
        )))
        .unwrap(),
        features_hash: reference["block_hash"].as_str().unwrap().to_owned(),
        k: SHEET_K,
    }
}

fn sha(block: &Value) -> String {
    let bytes = canonicalize(block).unwrap();
    Sha256::digest(bytes.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[test]
fn every_block_equals_the_typescript_belief_and_move_requests_are_unserved() {
    let reference = read("fixtures/native-loop/belief-blocks.json");
    let setup = setup(&reference);
    let active = read("config/regulation/active.json");
    let format = active["format_id"].as_str().unwrap();
    let config = Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap();
    let encoder = RowEncoder::load(&root(), config, Vec::new(), Regime::Closed, 0).unwrap();
    let (mut served, mut unserved, mut refused) = (0, 0, 0);
    for battle in reference["battles"].as_array().unwrap() {
        let file = read(&format!(
            "fixtures/showdown/{format}/random/{}.json",
            battle["id"].as_str().unwrap()
        ));
        for seat in battle["seats"].as_array().unwrap() {
            let player = seat["player"].as_str().unwrap();
            let team: Vec<Value> = file["teams"][player].as_array().unwrap().clone();
            let lines: Vec<String> = file["channels"][player]["lines"]
                .as_array()
                .unwrap()
                .iter()
                .map(|l| l.as_str().unwrap().to_owned())
                .collect();
            let mut rows = SeatRows::open(&encoder, player, &team).unwrap();
            for want in seat["outcomes"].as_array().unwrap() {
                let line = want["line"].as_u64().unwrap() as usize;
                assert!(lines[line].starts_with(REQUEST));
                rows.sync(&lines[..=line]).unwrap();
                let found = rows.belief_sheet(&setup);
                if want.get("unserved").is_some() {
                    assert!(
                        matches!(found, Err(BlockError::Unserved(_))),
                        "{} {player} line {line}",
                        battle["id"]
                    );
                    unserved += 1;
                    continue;
                }
                let block = found.unwrap();
                assert_eq!(
                    sha(&block),
                    want["sha256"].as_str().unwrap(),
                    "{} {player} line {line}: Rust block {block}",
                    battle["id"]
                );
                if want["refusal"].is_string() {
                    assert_eq!(block["source"]["refusal"], want["refusal"]);
                    refused += 1;
                }
                served += 1;
            }
        }
    }
    assert!(
        served >= 20 && unserved >= 20,
        "{served} {unserved} {refused}"
    );
}
