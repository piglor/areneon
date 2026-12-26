//! The open-regime opponent sheet block of the loop against the TypeScript builder, at every request of a channel.
//!
//! `fixtures/native-loop/open-blocks.json` (made by `packages/showdown-bridge/scripts/native-open-block-ref.ts`) holds, per seat
//! of the open-regime corpus, the outcome of the bridge's production builder (`createSheetBuilder` in the open regime) at each
//! request: the SHA-256 of the block's JCS, or the words of its refusal; for a move request the trapping check's record (what
//! it observed and every answer it gave per candidate). This test feeds the same channels through the loop's own reader
//! (`SeatRows`) with a probe that answers from the recorded table, and holds each block, each observation and the set of
//! candidates asked equal. The block is a function of the seat's own channel, the own team (for the trapping scenario) and the
//! setup.
#![allow(
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::PathBuf;

use areneon_loop::belief::prior::{BeliefConfig, UsagePrior};
use areneon_loop::belief::sheet::{BeliefSetup, SHEET_K, SheetBelief};
use areneon_loop::belief::trapping::{TrapCandidate, TrapInput, TrapLevel, TrapProbe};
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

fn level(n: &Value) -> TrapLevel {
    match n.as_u64().unwrap() {
        0 => TrapLevel::No,
        1 => TrapLevel::Maybe,
        2 => TrapLevel::Trapped,
        other => panic!("a trapping level {other}"),
    }
}

fn levels(list: &Value) -> Vec<TrapLevel> {
    list.as_array().unwrap().iter().map(level).collect()
}

/// A probe over the recorded answers of one request: a candidate the reference did not ask about is a failure. The block is first
/// asked for with every own active the request leaves open, and the reference judged `judged` of them: a question about more has no
/// recorded answer, and is told that all may be trapped, which has the block ask again about those the shared reader's state leaves.
struct Table<'a> {
    judged: usize,
    shows: &'a Value,
    asked: RefCell<BTreeSet<String>>,
}

impl TrapProbe for Table<'_> {
    fn shows(&self, input: &TrapInput, c: &TrapCandidate) -> Option<Vec<TrapLevel>> {
        if input.indices.len() != self.judged {
            return Some(vec![TrapLevel::Maybe; input.indices.len()]);
        }
        let key = format!(
            "{}|{}|{}",
            c.species,
            c.ability,
            c.item.clone().unwrap_or_default()
        );
        self.asked.borrow_mut().insert(key.clone());
        let found = self.shows.get(&key);
        Some(levels(found.unwrap_or_else(|| {
            panic!("the reference never asked about {key}")
        })))
    }
}

#[test]
fn every_open_block_equals_the_typescript_builder_with_the_recorded_trapping_check() {
    let reference = read("fixtures/native-loop/open-blocks.json");
    let setup = setup(&reference);
    // One for all games, as a run has: what it holds of one game changes no block of another.
    let belief = SheetBelief::new(setup);
    let active = read("config/regulation/active.json");
    let format = active["open_format_id"].as_str().unwrap();
    let config = Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap();
    let encoder = RowEncoder::load(&root(), config, Vec::new(), Regime::Open, 0).unwrap();
    let (mut served, mut probed, mut refused, mut errors, mut brought) = (0, 0, 0, 0, 0);
    for battle in reference["battles"].as_array().unwrap() {
        let id = battle["id"].as_str().unwrap();
        let file = read(&format!("fixtures/showdown/{format}/open-regime/{id}.json"));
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
                let at = format!("{id} {player} line {line}");
                if let Some(words) = want.get("error") {
                    let Err(BlockError::Sheet(e)) = rows.open_sheet(&belief, None) else {
                        panic!("{at}: the builder refuses");
                    };
                    assert_eq!(e.message(), words.as_str().unwrap(), "{at}");
                    errors += 1;
                    continue;
                }
                let input = rows.trap_input().unwrap();
                let found = if want["trap"].is_null() {
                    assert!(input.is_none(), "{at}");
                    // With an engine at hand too, whatever it says: nothing is judged at this request.
                    let table = Table {
                        judged: 0,
                        shows: &Value::Null,
                        asked: RefCell::new(BTreeSet::new()),
                    };
                    let served = rows.open_sheet(&belief, Some(&table));
                    assert_eq!(served, rows.open_sheet(&belief, None), "{at}");
                    served
                } else {
                    let input = input.expect("the check informs where the reference's does");
                    assert_eq!(input.seat, usize::from(player == "p2"));
                    assert_eq!(input.observed, levels(&want["trap"]["observed"]), "{at}");
                    assert!(
                        matches!(rows.open_sheet(&belief, None), Err(BlockError::Unserved(_))),
                        "{at}: an engine is needed here"
                    );
                    let table = Table {
                        judged: input.indices.len(),
                        shows: &want["trap"]["shows"],
                        asked: RefCell::new(BTreeSet::new()),
                    };
                    let found = rows.open_sheet(&belief, Some(&table));
                    let recorded: BTreeSet<String> = want["trap"]["shows"]
                        .as_object()
                        .unwrap()
                        .keys()
                        .cloned()
                        .collect();
                    assert_eq!(
                        table.asked.into_inner(),
                        recorded,
                        "{at}: the candidates asked"
                    );
                    probed += 1;
                    found
                };
                let block = found.unwrap();
                assert_eq!(
                    sha(&block),
                    want["sha256"].as_str().unwrap(),
                    "{at}: Rust block {block}"
                );
                match want["refusal"].as_str() {
                    // A refused belief leaves every share unknown.
                    Some(_) => {
                        assert!(
                            block["slots"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .all(|s| s["brought_source"] == "unknown" && s["brought_ppm"] == 0)
                        );
                        refused += 1;
                    }
                    None => {
                        assert!(
                            block["slots"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .all(|s| s["brought_source"] == "predicted")
                        );
                        brought += 1;
                    }
                }
                served += 1;
            }
        }
    }
    assert!(
        served >= 200 && probed >= 100 && refused >= 10 && brought >= 100,
        "{served} {probed} {refused} {errors} {brought}"
    );
}
