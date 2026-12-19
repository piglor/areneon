//! The legality-outcome gate row of ADR-033 section 8 (step A4), without Node: the Rust cache against the TypeScript reference.
//!
//! `fixtures/native-observation/legality/gate.json` (`native-legality-gate.ts`, held fresh by a vitest test) holds complete
//! pre-validation sets with the reference's key and outcome: every distinct refused set the corpora give, every 25th legal one
//! and hand-written sets for the outcome shapes the corpora lack. The key of each set must be computed the same (JCS and
//! SHA-256 over `{format_id, showdown_commit, set}`), the outcome must read and write the same canonical bytes, and a cache
//! must give the reference's answers cold, warm, persisted and reloaded, whatever the batching: purity.
//! The ignored test asks the real service, which needs Node and the built engine (`make native-observation-harness`).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::fs;
use std::path::PathBuf;

use areneon_observe::cache::{Key, LegalityCache, LegalityError, Limits, Outcome, Source, Verdict};
use areneon_observe::jcs::canonicalize;
use areneon_observe::service::ProcessClient;
use serde_json::Value;

/// The entries of the committed gate: a new entry is an edit to this count and to the fixture.
const ENTRIES: usize = 194;
/// The hand-written sets of `native-legality-gate.ts`: a new one is an edit to this list and to the script.
const HAND_WRITTEN: [&str; 8] = [
    "legal-plain",
    "legal-item-and-nickname",
    "refused-unknown-ability",
    "refused-unknown-move",
    "refused-level-and-move",
    "refused-species",
    "legal-gendered",
    "stand-in-legal-round-trip-fails",
];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

struct Entry {
    name: String,
    id: String,
    set: Value,
    outcome_json: Value,
}

struct Gate {
    format_id: String,
    commit: String,
    entries: Vec<Entry>,
}

fn gate() -> Gate {
    let text =
        fs::read_to_string(root().join("fixtures/native-observation/legality/gate.json")).unwrap();
    let value: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(value["data_class"], "synthetic");
    let entries = value["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| Entry {
            name: e["name"].as_str().unwrap().to_owned(),
            id: e["id"].as_str().unwrap().to_owned(),
            set: e["set"].clone(),
            outcome_json: e["outcome"].clone(),
        })
        .collect();
    Gate {
        format_id: value["format_id"].as_str().unwrap().to_owned(),
        commit: value["showdown_commit"].as_str().unwrap().to_owned(),
        entries,
    }
}

/// Answers from the reference's recorded outcomes, as the service would; counts its calls.
struct Recorded<'a> {
    gate: &'a Gate,
    calls: usize,
}

impl Source for Recorded<'_> {
    fn resolve(&mut self, _: &str, _: &str, sets: &[Value]) -> Result<Vec<Outcome>, LegalityError> {
        self.calls += 1;
        sets.iter()
            .map(|set| {
                let entry = self
                    .gate
                    .entries
                    .iter()
                    .find(|e| &e.set == set)
                    .ok_or_else(|| {
                        LegalityError::Service("a set the reference never saw".to_owned())
                    })?;
                Outcome::from_value(&entry.outcome_json, &Limits::default())
            })
            .collect()
    }
}

fn limits() -> Limits {
    Limits::default()
}

#[test]
fn the_gate_is_the_committed_size_and_covers_the_hand_written_cases() {
    let g = gate();
    assert_eq!(g.entries.len(), ENTRIES);
    let hand: Vec<&str> = g
        .entries
        .iter()
        .filter(|e| e.name != "corpus")
        .map(|e| e.name.as_str())
        .collect();
    assert_eq!(hand, HAND_WRITTEN);
    let refused = g
        .entries
        .iter()
        .filter(|e| e.outcome_json["verdict"] == "refused")
        .count();
    // the four hand-written refusals (the regmd corpus sets are all legal), and not every entry
    assert!((4..g.entries.len()).contains(&refused));
    assert!(
        g.entries
            .iter()
            .any(|e| e.outcome_json["problems"].as_array().unwrap().len() > 1)
    );
}

#[test]
fn usable_is_legal_with_a_passing_round_trip_and_the_cache_answers_it() {
    let g = gate();
    let mut usable = 0;
    let mut legal_unusable = Vec::new();
    for e in &g.entries {
        let outcome = Outcome::from_value(&e.outcome_json, &limits()).unwrap();
        assert_eq!(
            outcome.usable(),
            outcome.verdict == Verdict::Legal && e.outcome_json["round_trip_ok"] == true,
            "{}",
            e.name
        );
        if outcome.usable() {
            usable += 1;
        } else if outcome.verdict == Verdict::Legal {
            legal_unusable.push(e.name.clone());
        }
    }
    // The one legal outcome that is not usable is the stand-in's: the branch no real set reaches.
    assert_eq!(legal_unusable, ["stand-in-legal-round-trip-fails"]);
    assert!(usable > 100);
    let sets: Vec<Value> = g.entries.iter().map(|e| e.set.clone()).collect();
    let mut source = Recorded { gate: &g, calls: 0 };
    let mut cache = LegalityCache::in_memory(&g.format_id, &g.commit, limits()).unwrap();
    cache.resolve_batch(&sets, &mut source).unwrap();
    let answers = g
        .entries
        .iter()
        .filter(|e| cache.is_usable(&Key::from_hex(&e.id).unwrap()))
        .count();
    assert_eq!(answers, usable);
    assert!(!cache.is_usable(&Key::from_hex(&"00".repeat(32)).unwrap()));
}

#[test]
fn every_key_and_every_outcome_is_the_references() {
    let g = gate();
    for e in &g.entries {
        let key = Key::of(&g.format_id, &g.commit, &e.set).unwrap();
        assert_eq!(key.hex(), e.id, "{}", e.name);
        // The outcome reads strictly and writes the reference's canonical bytes back.
        let outcome = Outcome::from_value(&e.outcome_json, &limits()).unwrap();
        assert_eq!(
            canonicalize(&outcome.to_value()).unwrap(),
            canonicalize(&e.outcome_json).unwrap(),
            "{}",
            e.name
        );
        assert_eq!(
            outcome.verdict == Verdict::Legal,
            e.outcome_json["verdict"] == "legal"
        );
    }
}

#[test]
fn a_cold_a_warm_a_batched_and_a_reloaded_cache_all_give_the_references_answers() {
    let g = gate();
    let sets: Vec<Value> = g.entries.iter().map(|e| e.set.clone()).collect();
    let want: Vec<Outcome> = g
        .entries
        .iter()
        .map(|e| Outcome::from_value(&e.outcome_json, &limits()).unwrap())
        .collect();

    let mut source = Recorded { gate: &g, calls: 0 };
    let mut cold = LegalityCache::in_memory(&g.format_id, &g.commit, limits()).unwrap();
    assert_eq!(cold.resolve_batch(&sets, &mut source).unwrap(), want);
    assert_eq!(source.calls, 1);
    assert_eq!(cold.resolve_batch(&sets, &mut source).unwrap(), want);
    assert_eq!(source.calls, 1, "a warm cache asks nothing");

    // Batched in 7s, in reverse order: the same answers (the order of the lookups changes nothing).
    let mut other = LegalityCache::in_memory(&g.format_id, &g.commit, limits()).unwrap();
    let mut reversed: Vec<Outcome> = Vec::new();
    for chunk in sets.chunks(7).rev() {
        let mut got = other.resolve_batch(chunk, &mut source).unwrap();
        got.reverse();
        reversed.extend(got);
    }
    reversed.reverse();
    assert_eq!(reversed, want);

    // Persisted and reloaded: the file's own checks pass and the answers are the same with no service call.
    let dir = std::env::temp_dir().join(format!("legality-gate-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let vocabulary_hash = "ab".repeat(32);
    let mut disk =
        LegalityCache::open(&dir, &g.format_id, &g.commit, &vocabulary_hash, limits()).unwrap();
    assert_eq!(disk.resolve_batch(&sets, &mut source).unwrap(), want);
    drop(disk);
    let calls = source.calls;
    let mut reloaded =
        LegalityCache::open(&dir, &g.format_id, &g.commit, &vocabulary_hash, limits()).unwrap();
    assert_eq!(reloaded.len(), g.entries.len());
    assert_eq!(reloaded.resolve_batch(&sets, &mut source).unwrap(), want);
    assert_eq!(source.calls, calls);
}

#[test]
#[ignore = "needs node and the built engine: make native-observation-harness"]
fn the_real_service_answers_what_the_reference_recorded() {
    // The `stand-in-*` entries come from a stand-in engine (no real set is legal with a failing round trip): the real service
    // is not expected to agree with them.
    let mut g = gate();
    g.entries.retain(|e| !e.name.starts_with("stand-in-"));
    let sets: Vec<Value> = g.entries.iter().map(|e| e.set.clone()).collect();
    let script = "packages/showdown-bridge/scripts/legality-service.ts".to_owned();
    let mut service = ProcessClient::spawn(
        "node",
        &[script],
        &root(),
        limits(),
        std::time::Duration::from_mins(2),
    )
    .unwrap();
    let mut cache = LegalityCache::in_memory(&g.format_id, &g.commit, limits()).unwrap();
    let got = cache.resolve_batch(&sets, &mut service).unwrap();
    for (e, outcome) in g.entries.iter().zip(&got) {
        assert_eq!(
            canonicalize(&outcome.to_value()).unwrap(),
            canonicalize(&e.outcome_json).unwrap(),
            "{}",
            e.name
        );
    }
    // A pin the service is not on is refused as a whole, with the service's fixed words.
    let wrong = "0".repeat(40);
    let refused = service.resolve(&g.format_id, &wrong, &sets[..1]);
    assert_eq!(
        refused,
        Err(LegalityError::Service(
            "the service refused the batch: the pin is not the service's pin".to_owned()
        ))
    );
}
