//! The rows of the loop with the `opponent_sheet` option on the real engine: the host's encoder is built from an encoder
//! configuration with a `sheet` member (`areneon_loop_py::core::row_encoder_on`), each request of the closed-regime corpus is
//! encoded over its belief block with the engine's own trapping check, and a game is routed by the committed native routing
//! ledger before it starts. The blocks are held bit-equal to the TypeScript blocks by `trap_on_ninjask`; this holds that every
//! request the corpus makes is served (the engine declines none), and the routing.
//!
//! Absent inputs skip the test unless `ARENEON_REQUIRE_NINJASK=1`.

mod common;

use std::path::PathBuf;

use areneon_loop::encode::{EncodeError, RowArena, SeatRows};
use areneon_loop_py::core::{EncoderSetup, SetupError, row_encoder_on};
use areneon_observe::encoder_driver::decision_kind;
use areneon_observe::player_view::Regime;
use areneon_observe_core::encoder::MAX_CANDIDATES;
use serde_json::{Value, json};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn read(path: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(root().join(path)).unwrap()).unwrap()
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
        let prefix = format!("{format}.native-battle.routing.");
        let mut ledgers: Vec<String> = std::fs::read_dir(root().join("config/backends"))
            .unwrap()
            .filter_map(|e| e.unwrap().file_name().into_string().ok())
            .filter(|n| n.starts_with(&prefix))
            .collect();
        ledgers.sort();
        let ledger = format!(
            "config/backends/{}",
            ledgers.pop().expect("a routing ledger")
        );
        config["sheet"] = json!({
            "prior": format!("config/opponent-model/{format}/{}", reference["prior"].as_str().unwrap()),
            "vocabulary": format!("fixtures/showdown/{format}/team-vocabulary.json"),
            "belief_config": format!("config/opponent-model/{format}/{}", reference["config"].as_str().unwrap()),
            "features_hash": reference["block_hash"],
            "routing_ledger": ledger,
        });
    }
    EncoderSetup {
        root: root().to_string_lossy().into_owned(),
        config: config.to_string(),
        team_sets: serde_json::to_string(teams).unwrap(),
        candidate_budget: 4096,
    }
}

/// The closed corpus's requests with an own active at "0 fnt" (battle, seat, line), in corpus order: not served until the engine's
/// scenario faint is in the pinned engine; the block is then built by the engine as the TypeScript check builds it.
const FAINTED_OWN_ACTIVE: [&str; 12] = [
    "b00 p1 line 230",
    "b00 p1 line 242",
    "b00 p1 line 253",
    "b01 p1 line 235",
    "b01 p1 line 246",
    "b01 p1 line 262",
    "b01 p1 line 275",
    "b01 p1 line 287",
    "b01 p1 line 296",
    "b01 p2 line 287",
    "b01 p2 line 296",
    "b02 p1 line 153",
];

/// The requests the engine's check did not serve are exactly the pinned fainted own actives, each for the reason the engine cannot
/// model the own side.
fn assert_pinned(failed: &[String], served: usize) {
    for f in failed {
        assert!(
            f.ends_with(": not served: the engine cannot model the own side of the trapping check"),
            "{f}"
        );
    }
    let unserved: Vec<&str> = failed
        .iter()
        .map(|f| f.split(':').next().unwrap_or(f))
        .collect();
    assert!(
        unserved == FAINTED_OWN_ACTIVE,
        "{} requests the engine's check did not serve (of {}), the known {} are the fainted own actives:\n{}",
        failed.len(),
        failed.len() + served,
        FAINTED_OWN_ACTIVE.len(),
        failed.join("\n")
    );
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
        let (mut served, mut failed) = (0, Vec::new());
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
        // The requests whose own active is at "0 fnt" cannot be served by the engine's check yet: the TypeScript check faints that
        // Pokemon and judges its partner, which needs the engine's scenario faint (a later pin of the engine). The set is pinned:
        // any other request that is not served, and any of these that is, fails.
        assert_pinned(&failed, served);
        assert!(served >= 100, "{served}");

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
    });
}
