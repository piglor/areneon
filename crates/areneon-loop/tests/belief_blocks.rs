//! The closed-regime opponent sheet block of the loop against the TypeScript belief, at every request of a channel.
//!
//! `fixtures/native-loop/belief-blocks.json` (made by `packages/showdown-bridge/scripts/native-belief-block-ref.ts`) holds,
//! per seat of the first closed-regime battles, the outcome of the bridge's belief and `opponentSheet` at each request: the
//! SHA-256 of the block's JCS, and for a move request the trapping check's record (what it observed and every answer it gave
//! per candidate, or null where it declines). This test feeds the same channels through the loop's own reader (`SeatRows`)
//! with a probe that answers from the recorded table, and holds each block, each observation and the set of candidates asked
//! equal. The block is a function of the seat's own channel, the own team (for the trapping scenario) and the setup.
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

/// A probe that cannot model the own side at all, where the TypeScript check can.
struct Declining;

impl TrapProbe for Declining {
    fn shows(&self, _: &TrapInput, _: &TrapCandidate) -> Option<Vec<TrapLevel>> {
        None
    }

    fn unmodelled(&self, _: &TrapInput) -> bool {
        true
    }
}

/// The reference: the corpus battles, then the scenes played for states the corpus does not reach (they hold their channels).
fn reference() -> Value {
    let mut all = read("fixtures/native-loop/belief-blocks.json");
    let scenes = read("fixtures/native-loop/trap-scenes.json");
    for key in ["prior", "config", "block_hash"] {
        assert_eq!(all[key], scenes[key], "{key}");
    }
    let more = scenes["battles"].as_array().unwrap().clone();
    assert!(more.len() >= 6);
    all["battles"].as_array_mut().unwrap().extend(more);
    all
}

/// The teams and channels of a battle of the reference.
fn played(battle: &Value, format: &str) -> Value {
    if battle.get("channels").is_some() {
        return battle.clone();
    }
    if let Some(path) = battle["path"].as_str() {
        return read(path);
    }
    let id = battle["id"].as_str().unwrap();
    read(&format!("fixtures/showdown/{format}/random/{id}.json"))
}

#[test]
fn every_block_equals_the_typescript_belief_with_the_recorded_trapping_check() {
    holds_every_block(&reference());
}

/// Games in which a foe copies or is called another's move, is disguised, throws its item or is handed an ability: what the belief is
/// told of the set comes from the held facts.
#[test]
fn every_block_is_equal_where_items_abilities_and_moves_are_not_the_sets_own() {
    holds_every_block(&read("fixtures/native-loop/belief-blocks-states.json"));
}

fn holds_every_block(reference: &Value) {
    let setup = setup(reference);
    // One for all games, as a run has: what it holds of one game changes no block of another.
    let belief = SheetBelief::new(setup);
    let active = read("config/regulation/active.json");
    let format = active["format_id"].as_str().unwrap();
    let config = Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap();
    let encoder = RowEncoder::load(&root(), config, Vec::new(), Regime::Closed, 0).unwrap();
    let (mut served, mut probed, mut declined, mut refused) = (0, 0, 0, 0);
    let mut declined_probe = 0;
    for battle in reference["battles"].as_array().unwrap() {
        let file = played(battle, format);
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
                let input = rows.trap_input().unwrap();
                let found = if want["trap"].is_null() {
                    assert!(input.is_none(), "{} {player} line {line}", battle["id"]);
                    declined += 1;
                    // With an engine at hand too, whatever it says: nothing is judged at this request.
                    let table = Table {
                        judged: 0,
                        shows: &Value::Null,
                        asked: RefCell::new(BTreeSet::new()),
                    };
                    let served = rows.belief_sheet(&belief, Some(&table));
                    assert_eq!(
                        served,
                        rows.belief_sheet(&belief, None),
                        "{} {player} line {line}",
                        battle["id"]
                    );
                    served
                } else {
                    let input = input.expect("the check informs where the reference's does");
                    assert_eq!(input.seat, usize::from(player == "p2"));
                    assert_eq!(
                        input.observed,
                        levels(&want["trap"]["observed"]),
                        "{} {player} line {line}",
                        battle["id"]
                    );
                    assert!(
                        matches!(
                            rows.belief_sheet(&belief, None),
                            Err(BlockError::Unserved(_))
                        ),
                        "an engine is needed here"
                    );
                    if !want["trap"]["shows"].as_object().unwrap().is_empty() {
                        // Fail closed: an own side the engine cannot model is never served as "what was observed".
                        assert!(
                            matches!(
                                rows.belief_sheet(&belief, Some(&Declining)),
                                Err(BlockError::Unserved(_))
                            ),
                            "{} {player} line {line}: an unmodelled own side is not served",
                            battle["id"]
                        );
                        declined_probe += 1;
                    }
                    let table = Table {
                        judged: input.indices.len(),
                        shows: &want["trap"]["shows"],
                        asked: RefCell::new(BTreeSet::new()),
                    };
                    let found = rows.belief_sheet(&belief, Some(&table));
                    let recorded: BTreeSet<String> = want["trap"]["shows"]
                        .as_object()
                        .unwrap()
                        .keys()
                        .cloned()
                        .collect();
                    assert_eq!(
                        table.asked.into_inner(),
                        recorded,
                        "{} {player} line {line}: the candidates asked",
                        battle["id"]
                    );
                    probed += 1;
                    found
                };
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
    let total: usize = reference["battles"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|b| b["seats"].as_array().unwrap())
        .map(|seat| seat["outcomes"].as_array().unwrap().len())
        .sum();
    assert_eq!(served, total, "{probed} {declined} {refused}");
    assert!(probed >= 50 && declined >= 5, "{probed} {declined}");
    assert!(declined_probe >= 1, "no request asked the probe anything");
}
