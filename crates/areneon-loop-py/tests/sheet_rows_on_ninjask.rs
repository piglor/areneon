//! The rows of the loop with the `opponent_sheet` option on the real engine: the host's encoder is built from an encoder
//! configuration with a `sheet` member (`areneon_loop_py::core::row_encoder_on`), each request of the closed-regime corpus is
//! encoded over its belief block with the engine's own trapping check, and a game is routed by the committed native routing
//! ledger before it starts. The blocks are held bit-equal to the TypeScript blocks by `trap_on_ninjask`; this holds that every
//! request the corpus makes is served (the engine declines none), and the routing.
//!
//! Absent inputs skip the test unless `ARENEON_REQUIRE_NINJASK=1`.

mod common;

use std::fmt::Write;
use std::path::{Path, PathBuf};

use areneon_loop::encode::{EncodeError, RowArena, RowEncoder, SeatRows, serving_counts};
use areneon_loop::routing::{BATTLE_LEDGER_SUFFIX, ledger_path};
use areneon_loop_py::core::{EncoderSetup, SetupError, row_encoder_on};
use areneon_observe::encoder_driver::decision_kind;
use areneon_observe::player_view::Regime;
use areneon_observe_core::encoder::MAX_CANDIDATES;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn read(path: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(root().join(path)).unwrap()).unwrap()
}

/// The SHA-256 of a committed file's bytes, as an encoder configuration names it.
fn sha256(path: &str) -> String {
    Sha256::digest(std::fs::read(root().join(path)).unwrap())
        .iter()
        .fold(String::new(), |mut hex, b| {
            write!(hex, "{b:02x}").unwrap();
            hex
        })
}

fn on_a_worker(body: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(body)
        .expect("a worker thread")
        .join()
        .expect("the test body passed");
}

fn setup(reference: &Value, format: &str, teams: &[Vec<Value>], with_sheet: bool) -> EncoderSetup {
    let mut config = json!({
        "volatile_buckets": 4, "condition_buckets": 4, "max_moves": 4, "max_team": 6, "max_picks": 4,
        "stat_scale": 500.0, "turn_scale": 100.0,
        "options": {"opponent_sheet": {
            "feature_set": "opponent-sheet/1",
            "feature_set_hash": reference["block_hash"],
        }},
    });
    if with_sheet {
        // The live ledger's path under the root, as an encoder configuration names it.
        let ledger = ledger_path(Path::new(""), format, BATTLE_LEDGER_SUFFIX);
        let vocabulary = format!("fixtures/showdown/{format}/team-vocabulary.json");
        let prior = format!(
            "config/opponent-model/{format}/{}",
            reference["prior"].as_str().unwrap()
        );
        let belief = format!(
            "config/opponent-model/{format}/{}",
            reference["config"].as_str().unwrap()
        );
        config["sheet"] = json!({
            "prior": prior,
            "vocabulary": vocabulary,
            "belief_config": belief,
            "features_hash": reference["block_hash"],
            "routing_ledger": ledger.to_str().unwrap(),
            "sha256": {
                "prior": sha256(&prior),
                "vocabulary": sha256(&vocabulary),
                "shown_species": sha256(&format!("fixtures/showdown/{format}/shown-species.json")),
                "belief_config": sha256(&belief),
                "routing_ledger": sha256(ledger.to_str().unwrap()),
            },
        });
    }
    EncoderSetup {
        root: root().to_string_lossy().into_owned(),
        config: config.to_string(),
        team_sets: serde_json::to_string(teams).unwrap(),
        candidate_budget: 4096,
    }
}

/// `encoder` has asked its serving's solver: the next request's encoder of the same configuration has the same serving, with what
/// the solver has worked out; another content under the same path, or another configuration, is another serving.
fn one_serving_per_content(
    encoder: &RowEncoder,
    reference: &Value,
    format: &str,
    teams: &[Vec<Value>],
    dex: &str,
) {
    let full = setup(reference, format, teams, true);
    let on = |setup: &EncoderSetup, dex: &str| {
        row_encoder_on(setup, Regime::Closed, teams.len(), Some(dex)).unwrap()
    };
    let asked = encoder.sheet_memo().unwrap();
    assert!(asked.asked > asked.made && asked.held > 0, "{asked:?}");
    assert_eq!(on(&full, dex).sheet_memo(), Some(asked));
    assert_eq!(serving_counts(), (1, 1));
    let copy = std::env::temp_dir().join(format!("areneon-serving-{}", std::process::id()));
    let export = std::fs::read_to_string(dex).unwrap();
    for (text, builds) in [(&export, 1), (&format!("{export}\n"), 2)] {
        std::fs::write(&copy, text).unwrap();
        on(&full, copy.to_str().unwrap());
        assert_eq!(serving_counts(), (builds, builds));
    }
    std::fs::remove_file(&copy).unwrap();
    let hash = reference["block_hash"].as_str().unwrap().replace('d', "e");
    let other =
        json!({"prior": reference["prior"], "config": reference["config"], "block_hash": hash});
    let other = on(&setup(&other, format, teams, true), dex);
    assert_eq!(other.sheet_memo().unwrap().asked, 0);
    assert_eq!(serving_counts(), (3, 3));
}

#[test]
fn the_closed_corpus_is_served_by_the_engines_own_check_and_games_are_routed_by_the_ledger() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    on_a_worker(move || {
        let reference = read("fixtures/native-loop/belief-blocks.json");
        let format = read("config/regulation/active.json")["format_id"]
            .as_str()
            .unwrap()
            .to_owned();
        // The pool: both seats' teams of each battle, in order.
        let battles: Vec<(String, Value)> = reference["battles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| {
                let id = b["id"].as_str().unwrap().to_owned();
                let file = read(&format!("fixtures/showdown/{format}/random/{id}.json"));
                (id, file)
            })
            .collect();
        let teams: Vec<Vec<Value>> = battles
            .iter()
            .flat_map(|(_, f)| ["p1", "p2"].map(|p| f["teams"][p].as_array().unwrap().clone()))
            .collect();

        // An option with no sheet belief, or a belief with no format export, is refused when the encoder is built.
        let bare = setup(&reference, &format, &teams, false);
        let refused =
            row_encoder_on(&bare, Regime::Closed, teams.len(), Some(&inputs.dex_path)).err();
        assert!(
            matches!(refused, Some(SetupError::Encoder(_))),
            "{refused:?}"
        );
        let full = setup(&reference, &format, &teams, true);
        let refused = row_encoder_on(&full, Regime::Closed, teams.len(), None).err();
        assert!(
            matches!(refused, Some(SetupError::Encoder(_))),
            "{refused:?}"
        );

        let encoder =
            row_encoder_on(&full, Regime::Closed, teams.len(), Some(&inputs.dex_path)).unwrap();
        assert!(encoder.serves_sheets());
        let mut arena = RowArena::new(&encoder, 1, MAX_CANDIDATES);
        let (mut served, mut fainted_active, mut failed) = (0, 0, Vec::new());
        for (index, (id, file)) in battles.iter().enumerate() {
            for (seat, player) in ["p1", "p2"].into_iter().enumerate() {
                let lines: Vec<String> = file["channels"][player]["lines"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|l| l.as_str().unwrap().to_owned())
                    .collect();
                let mut rows = SeatRows::open(&encoder, player, &teams[2 * index + seat]).unwrap();
                for (at, raw) in lines.iter().enumerate() {
                    let Some(kind) = decision_kind(raw) else {
                        continue;
                    };
                    rows.sync(&lines[..=at]).unwrap();
                    if rows
                        .trap_input()
                        .unwrap()
                        .is_some_and(|input| input.own.iter().take(2).any(|mon| mon.fainted))
                    {
                        fainted_active += 1;
                    }
                    match rows.encode(&encoder, kind, &[], &mut arena, 0, 0) {
                        Ok(_) => served += 1,
                        Err(EncodeError::Sheet(why)) => {
                            failed.push(format!("{id} {player} line {at}: {why}"));
                        }
                        Err(other) => panic!("{id} {player} line {at}: {other}"),
                    }
                }
            }
        }
        // Every request is served, those with an own active at "0 fnt" among them: one that is not fails a whole native attempt.
        assert!(
            failed.is_empty(),
            "{} requests not served (of {}):\n{}",
            failed.len(),
            failed.len() + served,
            failed.join("\n")
        );
        assert!(
            served >= 100 && fainted_active >= 1,
            "{served} served, {fainted_active} with a fainted own active"
        );

        // Routing: every pair of the pool is either guaranteed or names an entity the committed ledger does not admit.
        let (mut guaranteed, mut gaps) = (0, 0);
        for own in 0..teams.len() {
            for foe in 0..teams.len() {
                match encoder.unadmitted(own, foe) {
                    Ok(None) => guaranteed += 1,
                    Ok(Some(entity)) => {
                        assert!(entity.contains(':'));
                        gaps += 1;
                    }
                    Err(EncodeError::Unrouted(_)) => gaps += 1,
                    Err(other) => panic!("{other}"),
                }
            }
        }
        assert!(guaranteed >= 1, "{guaranteed} guaranteed, {gaps} gaps");

        one_serving_per_content(&encoder, &reference, &format, &teams, &inputs.dex_path);
    });
}
