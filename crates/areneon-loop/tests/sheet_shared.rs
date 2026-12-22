//! The sheet serving is built once per process for each configuration and content: a process that serves many requests (the
//! worker's session mode builds an encoder for each) must neither grow with them nor forget what its solver has worked out. This
//! test is alone in its binary, so the process-wide table and its counts are its own.
#![allow(clippy::pedantic, clippy::unwrap_used)]

use std::path::PathBuf;
use std::sync::{Arc, LazyLock};

use areneon_loop::belief::prior::{BeliefConfig, UsagePrior};
use areneon_loop::belief::sheet::{BeliefSetup, SHEET_K};
use areneon_loop::belief::trapping::{TrapCandidate, TrapInput, TrapLevel, TrapProbe};
use areneon_loop::belief::vocab::BeliefVocabulary;
use areneon_loop::encode::{RowEncoder, SERVINGS_LIMIT, SheetServing, serving_counts};
use areneon_loop::routing::RoutingLedger;
use areneon_observe::player_view::Regime;
use areneon_observe_core::encoder::Config;
use serde_json::Value;

const HASH: &str = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn read(path: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(root().join(path)).unwrap()).unwrap()
}

/// A probe that lives as long as the serving that owns it.
struct Watched(#[allow(dead_code)] Arc<()>);

impl TrapProbe for Watched {
    fn shows(&self, _: &TrapInput, _: &TrapCandidate) -> Option<Vec<TrapLevel>> {
        None
    }
}

/// The records of a serving, read once: each build takes a copy.
static SETUP: LazyLock<BeliefSetup> = LazyLock::new(|| {
    let format = read("config/regulation/active.json")["format_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let prior = read("fixtures/native-loop/belief-blocks.json")["prior"]
        .as_str()
        .unwrap()
        .to_owned();
    BeliefSetup {
        prior: UsagePrior::read(&read(&format!("config/opponent-model/{format}/{prior}"))).unwrap(),
        vocabulary: BeliefVocabulary::read(
            &read(&format!("fixtures/showdown/{format}/team-vocabulary.json")),
            &read(&format!("fixtures/showdown/{format}/shown-species.json")),
        )
        .unwrap(),
        config: BeliefConfig::read(&read(&format!(
            "config/opponent-model/{format}/belief.v2.json"
        )))
        .unwrap(),
        features_hash: HASH.to_owned(),
        k: SHEET_K,
    }
});

fn serving(alive: &Arc<()>) -> SheetServing {
    let probe = Box::new(Watched(Arc::clone(alive)));
    SheetServing::new(SETUP.clone(), probe, RoutingLedger::default())
}

/// An encoder that serves blocks from the process's serving under `key`, as a host of one request does.
fn encoder(key: &str, alive: &Arc<()>) -> RowEncoder {
    let mut config = Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap();
    config.options.opponent_sheet = Some(HASH.as_bytes().try_into().unwrap());
    let serving = SheetServing::shared(key, || Ok::<_, ()>(serving(alive))).unwrap();
    RowEncoder::load(&root(), config, Vec::new(), Regime::Closed, 0)
        .unwrap()
        .with_sheets(serving)
        .unwrap()
}

#[test]
fn a_process_holds_one_serving_per_configuration_and_never_more_than_the_limit() {
    let alive = Arc::new(());
    let living = || Arc::strong_count(&alive) - 1;
    assert_eq!(serving_counts(), (0, 0));
    // A serving that cannot be built is an error and is not held.
    assert_eq!(SheetServing::shared("a", || Err("no")).err(), Some("no"));
    assert_eq!(serving_counts(), (0, 0));

    // Many requests of one configuration: one build, whose solver they all ask.
    let first = encoder("a", &alive);
    for _ in 0..20 {
        assert!(encoder("a", &alive).serves_sheets());
    }
    assert_eq!((serving_counts(), living()), ((1, 1), 1));

    // Another content is another key and another build, up to the limit; then the one unused for longest goes.
    for n in 1..SERVINGS_LIMIT {
        encoder(&format!("b{n}"), &alive);
    }
    assert_eq!(serving_counts(), (SERVINGS_LIMIT, SERVINGS_LIMIT));
    encoder("a", &alive);
    encoder("c", &alive);
    assert_eq!(serving_counts(), (SERVINGS_LIMIT + 1, SERVINGS_LIMIT));
    encoder("a", &alive);
    assert_eq!(serving_counts().0, SERVINGS_LIMIT + 1, "`a` was used since");
    encoder("b1", &alive);
    assert_eq!(serving_counts().0, SERVINGS_LIMIT + 2, "`b1` was dropped");

    // Twice as many configurations again: the table keeps its size, and what it dropped is freed.
    for n in 0..2 * SERVINGS_LIMIT {
        encoder(&format!("d{n}"), &alive);
        assert_eq!(serving_counts().1, SERVINGS_LIMIT);
    }
    // `a` was dropped too, but the encoder that uses it still has it.
    assert_eq!(living(), SERVINGS_LIMIT + 1);
    assert_eq!(first.sheet_memo().unwrap().asked, 0);
    drop(first);
    assert_eq!(living(), SERVINGS_LIMIT);
}
