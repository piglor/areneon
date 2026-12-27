//! Games of the real engine whose policy seats read the damage feature rows, set up as a worker sets them up: the encoder
//! configuration's `features` member, the native layer in this process where the committed ledger admits a query, and the pinned
//! probe's and the validator's services for the rest.
//!
//! Absent inputs skip the test unless `ARENEON_REQUIRE_NINJASK=1`.

mod common;
#[path = "common/features.rs"]
mod member;

use areneon_loop::host::run_with_policy;
use areneon_loop::policy::NullPolicy;
use areneon_loop::record::NativeGameRecord;
use areneon_loop::wave::SkipCause;
use areneon_loop_py::core::{EncoderSetup, Setup, SetupError};
use serde_json::{Value, json};

use member::{member as member_of, root};

const HASH: &str = "c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0";

fn setup(inputs: &common::Inputs, set: &str, features: Option<Value>) -> Setup {
    let mut config = json!({
        "volatile_buckets": 4, "condition_buckets": 4, "max_moves": 4, "max_team": 6, "max_picks": 4,
        "stat_scale": 500.0, "turn_scale": 100.0,
        "options": {"candidate_features": {"feature_set": set, "feature_set_hash": HASH}},
    });
    if let Some(features) = features {
        config["features"] = features;
    }
    let pool = inputs.teams.len();
    Setup {
        priors_dir: None,
        dex_path: inputs.dex_path.clone(),
        teams: inputs.teams.clone(),
        plan: (0..GAMES)
            .map(|i| {
                let (a, b) = (i as usize % pool, (i as usize + 1) % pool);
                let names = [format!("team-{a}"), format!("team-{b}")];
                let ledger = "ledger".to_owned();
                (i, common::seed(i), 0, ledger, [a, b], names, [0, 0], None)
            })
            .collect(),
        slots: 2,
        threads: 2,
        max_turns: 12,
        policy_id: "policy:test".to_owned(),
        record: "closed".to_owned(),
        argmax: false,
        truncation_min_ppm: None,
        buckets: None,
        encoder: Some(EncoderSetup {
            root: root().to_string_lossy().into_owned(),
            config: config.to_string(),
            team_sets: inputs.team_sets.clone(),
            candidate_budget: 40_000,
        }),
    }
}

const GAMES: u32 = 3;

fn play(inputs: &common::Inputs, set: &str, processes: u64) -> Vec<NativeGameRecord> {
    let mut host = setup(
        inputs,
        set,
        Some(member_of(&inputs.dex_path, None, processes)),
    )
    .build()
    .unwrap()
    .skipping();
    let records = run_with_policy(&mut host, &mut NullPolicy).unwrap();
    assert!(host.skipped().is_empty(), "{:?}", host.skipped());
    assert!(host.forfeits().is_empty());
    records
}

#[test]
fn a_worker_plays_with_the_rows_of_its_configuration() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    for set in ["probe-damage/1", "probe-damage/4"] {
        let records = play(&inputs, set, 1);
        assert_eq!(records.len(), GAMES as usize);
        let mut moves = 0;
        for record in &records {
            let rows = |d: &areneon_loop::record::DecisionRecord| {
                let rows: Value = serde_json::from_str(&d.rows.as_ref()?.jcs()).ok()?;
                Some(rows["rows"].as_array()?.len())
            };
            let made: usize = record.decisions.iter().filter_map(rows).sum();
            let state = record.feature_state.as_ref();
            // the set of the state on the field counts its rows, the other one nothing
            let counted = (set == "probe-damage/4").then_some(made);
            assert_eq!(state.map(|s| s.rows), counted, "{set}");
        }
        for decision in records.iter().flat_map(|r| &r.decisions) {
            let rows = decision.rows.as_ref().expect("every decision has its rows");
            let rows: Value = serde_json::from_str(&rows.jcs()).unwrap();
            assert_eq!(rows["feature_set"], set);
            assert_eq!(rows["feature_set_hash"], HASH);
            moves += usize::from(!rows["rows"].as_array().unwrap().is_empty());
        }
        assert!(moves > 10, "{set}: {moves} decisions with rows");
        // how many pinned processes answer is no part of what is played
        assert_eq!(records, play(&inputs, set, 2), "{set}");
    }
}

#[test]
fn services_that_do_not_answer_name_every_game_and_fail_an_attempt_that_may_not_skip() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    let mut broken = member_of(&inputs.dex_path, None, 1);
    broken["legality"] = json!({"program": "false", "args": []});
    let host = || {
        setup(&inputs, "probe-damage/4", Some(broken.clone()))
            .build()
            .unwrap()
    };
    // every game asks the validator: each is named with its cause, and none has a record. The caller stops when they are too many
    let mut skipping = host().skipping();
    let records = run_with_policy(&mut skipping, &mut NullPolicy).unwrap();
    assert!(records.is_empty());
    let skipped = skipping.skipped();
    assert_eq!(skipped.len(), 3);
    assert!(
        skipped
            .iter()
            .all(|s| matches!(&s.cause, SkipCause::FeatureRows(why) if !why.is_empty()))
    );
    let failed = run_with_policy(&mut host(), &mut NullPolicy).unwrap_err();
    assert!(failed.to_string().contains("features"), "{failed}");
}

#[test]
fn the_option_and_the_member_come_together() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    let refused = |setup: Setup| match setup.build() {
        Err(SetupError::Encoder(why)) => why,
        Err(other) => panic!("{other}"),
        Ok(_) => panic!("the host was built"),
    };
    assert_eq!(
        refused(setup(&inputs, "probe-damage/4", None)),
        "the candidate_features option needs the config's features"
    );
    let mut alone = setup(
        &inputs,
        "probe-damage/4",
        Some(member_of(&inputs.dex_path, None, 1)),
    );
    let encoder = alone.encoder.as_mut().unwrap();
    let mut config: Value = serde_json::from_str(&encoder.config).unwrap();
    config.as_object_mut().unwrap().remove("options");
    encoder.config = config.to_string();
    assert_eq!(
        refused(alone),
        "config features needs the candidate_features option"
    );
}
