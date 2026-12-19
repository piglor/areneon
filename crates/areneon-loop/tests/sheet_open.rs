//! The open-sheet builder of the loop against the TypeScript one (`sheetFromChannel`, the `engine-sheet/1` block).
//!
//! `fixtures/native-loop/open-sheet.json` (made by `packages/showdown-bridge/scripts/native-sheet-ref.ts`) holds, per seat
//! of the open-regime corpus and of two closed-regime channels, the outcome of the TypeScript builder at every move
//! request: the SHA-256 of the block's JCS, or the words of its refusal. This test feeds the same channels through the
//! loop's own reader (`SeatRows`) and holds each outcome equal, so a block is the same value on both sides. A closed
//! channel has no sheet and so no block, and the seat's own team never enters a block.
#![allow(
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::path::PathBuf;

use areneon_loop::encode::{RowEncoder, SeatRows};
use areneon_loop::sheet_open::{ENGINE_SHEET_HASH, EngineSheet};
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

fn encoder(regime: Regime) -> RowEncoder {
    let config = Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap();
    RowEncoder::load(&root(), config, Vec::new(), regime, 0).unwrap()
}

fn digest(block: &EngineSheet) -> String {
    let bytes = canonicalize(&block.to_json()).unwrap();
    Sha256::digest(bytes.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The battle file of `id` in the corpus directory of `format`.
fn battle(group: &str, id: &str) -> Value {
    let active = read("config/regulation/active.json");
    if group == "open" {
        let format = active["open_format_id"].as_str().unwrap();
        read(&format!("fixtures/showdown/{format}/open-regime/{id}.json"))
    } else {
        let format = active["format_id"].as_str().unwrap();
        read(&format!("fixtures/showdown/{format}/random/{id}.json"))
    }
}

/// Every move request of a channel with the builder's outcome there, as the reference lists them.
fn replay(group: &str, file: &Value, player: &str) -> Vec<(i64, Result<EngineSheet, String>)> {
    let regime = if group == "open" {
        Regime::Open
    } else {
        Regime::Closed
    };
    let encoder = encoder(regime);
    let team: Vec<Value> = file["teams"][player].as_array().unwrap().clone();
    let lines: Vec<String> = file["channels"][player]["lines"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l.as_str().unwrap().to_owned())
        .collect();
    let mut seat = SeatRows::open(&encoder, player, &team).unwrap();
    let mut out = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        if !line.starts_with(REQUEST) || line.starts_with("|request|null") {
            continue;
        }
        seat.sync(&lines[..=index]).unwrap();
        out.push((
            i64::try_from(index).unwrap(),
            seat.engine_sheet().map_err(|e| e.message().to_owned()),
        ));
    }
    out
}

#[test]
fn every_block_and_refusal_equals_the_typescript_builders_on_both_seats() {
    let reference = read("fixtures/native-loop/open-sheet.json");
    let mut checked = 0;
    let mut blocks = 0;
    for group in ["open", "closed"] {
        for entry in reference[group].as_array().unwrap() {
            let file = battle(group, entry["id"].as_str().unwrap());
            for seat in entry["seats"].as_array().unwrap() {
                let player = seat["player"].as_str().unwrap();
                let found = replay(group, &file, player);
                let wanted = seat["outcomes"].as_array().unwrap();
                assert_eq!(found.len(), wanted.len(), "{group} {entry} {player}");
                for ((line, outcome), want) in found.iter().zip(wanted) {
                    assert_eq!(*line, want["line"].as_i64().unwrap());
                    match outcome {
                        Ok(block) => {
                            assert_eq!(
                                digest(block),
                                want["sha256"].as_str().unwrap(),
                                "{group} {} {player} line {line}: Rust block {}",
                                entry["id"],
                                block.to_json()
                            );
                            blocks += 1;
                        }
                        Err(message) => assert_eq!(message, want["refusal"].as_str().unwrap()),
                    }
                    checked += 1;
                }
                if let Some((_, Ok(block))) = found.last() {
                    assert_eq!(block.to_json(), seat["last"]);
                }
            }
        }
    }
    assert!(checked > 200, "{checked} outcomes");
    assert!(blocks > 100, "{blocks} blocks");
}

#[test]
fn a_closed_channel_has_no_block_and_the_open_regime_names_its_source() {
    let closed = replay("closed", &battle("closed", "b00"), "p1");
    assert!(!closed.is_empty());
    for (_, outcome) in &closed {
        assert_eq!(
            outcome.as_ref().err().map(String::as_str),
            Some("the channel holds no opponent team sheet")
        );
    }
    let open = replay("open", &battle("open", "o00"), "p2");
    let (_, Ok(block)) = open.last().unwrap() else {
        panic!("the last request has a block");
    };
    assert_eq!(block.to_json()["source"]["hash"], ENGINE_SHEET_HASH);
    assert_eq!(block.to_json()["source"]["kind"], "engine-sheet");
}

#[test]
fn a_seat_that_is_not_at_a_request_has_no_block() {
    let file = battle("open", "o00");
    let encoder = encoder(Regime::Open);
    let team: Vec<Value> = file["teams"]["p1"].as_array().unwrap().clone();
    let seat = SeatRows::open(&encoder, "p1", &team).unwrap();
    assert_eq!(
        seat.engine_sheet().err().map(|e| e.message().to_owned()),
        Some("the channel does not end in a request".to_owned())
    );
}
