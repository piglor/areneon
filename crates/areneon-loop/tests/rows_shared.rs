//! The encoder's leaked tables are built once per process for each engine-data root and configuration: a process
//! that serves many requests (the worker's session mode builds an encoder for each) must not grow with them.
//! This test is alone in its binary, so the process-wide build counter is its own.
#![allow(clippy::pedantic, clippy::unwrap_used)]

use std::path::PathBuf;

use areneon_loop::encode::{RowEncoder, static_loads};
use areneon_observe::player_view::Regime;
use areneon_observe_core::encoder::Config;
use serde_json::{Value, json};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn team(species: &str) -> Vec<Value> {
    vec![json!({"species": species})]
}

#[test]
fn many_loads_of_one_root_and_configuration_build_the_tables_once() {
    let config = Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap();
    assert_eq!(static_loads(), 0);
    let first = RowEncoder::load(&root(), config, vec![team("a")], Regime::Closed, 10).unwrap();
    assert_eq!(static_loads(), 1);
    for n in 0..20 {
        let teams = vec![team("b"), team(&format!("c{n}"))];
        let again = RowEncoder::load(&root(), config, teams, Regime::Open, n + 1).unwrap();
        assert_eq!(again.layout(), first.layout());
        assert_eq!(again.candidate_budget(), n + 1);
        // the teams, the regime and the budget are each load's own
        assert_eq!(again.team(1).unwrap(), team(&format!("c{n}")).as_slice());
    }
    assert_eq!(static_loads(), 1);
    assert_eq!(first.team(0).unwrap(), team("a").as_slice());
    assert!(first.team(1).is_err());

    // another configuration is its own build, once
    let wider = Config::new(4, 4, 4, 6, 4, 400.0, 100.0).unwrap();
    for _ in 0..3 {
        RowEncoder::load(&root(), wider, Vec::new(), Regime::Closed, 0).unwrap();
    }
    assert_eq!(static_loads(), 2);

    // a load that fails builds nothing
    let missing = root().join("no-such-root");
    assert!(RowEncoder::load(&missing, config, Vec::new(), Regime::Closed, 0).is_err());
    assert_eq!(static_loads(), 2);
}
