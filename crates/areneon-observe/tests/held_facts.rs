//! The held facts on the shared cases (`fixtures/held-facts/cases.json`): every implementation of the tracker reads this
//! file and gives exactly these facts.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::BTreeSet;
use std::path::PathBuf;

use areneon_observe_core::held_facts::{FORMAT, HeldFact, HeldFacts};
use serde_json::{Map, Value, json};

/// The facts of the file this tracker does not give: the moves of the set are the reducer's.
const NOT_IN_THE_TRACKER: [&str; 1] = ["own_moves"];

fn file() -> Value {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/held-facts/cases.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn mega(file: &Value) -> Vec<(&str, &str)> {
    let mut rows: Vec<(&str, &str)> = file["mega_abilities"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(form, ability)| (form.as_str(), ability.as_str().unwrap()))
        .collect();
    rows.sort_unstable();
    rows
}

fn shown(fact: &HeldFact<'_>) -> Value {
    json!({
        "name": fact.name,
        "position": fact.position.map(|at| ["a", "b", "c"][at]),
        "phantom": fact.phantom,
        "item": fact.item,
        "item_known": fact.item_known,
        "item_lost": fact.item_lost,
        "ability": fact.ability,
        "ability_borrowed": fact.ability_borrowed,
        "own_item": fact.own_item,
        "own_ability": fact.own_ability,
    })
}

fn expected(absent: &Map<String, Value>, foe: &Value) -> Value {
    let mut all = absent.clone();
    all.extend(foe.as_object().unwrap().clone());
    for key in NOT_IN_THE_TRACKER {
        assert!(all.remove(key).is_some(), "{key} is a fact of the file");
    }
    Value::Object(all)
}

#[test]
fn the_tracker_gives_the_facts_of_every_shared_case() {
    let file = file();
    assert_eq!(file["format"], FORMAT);
    let (mega, absent) = (mega(&file), file["absent"].as_object().unwrap());
    let cases = file["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    let mut wrong = Vec::new();
    for case in cases {
        let mut tracker = HeldFacts::new(case["player"].as_str().unwrap(), &mega).unwrap();
        for (step, one) in case["steps"].as_array().unwrap().iter().enumerate() {
            for line in one["lines"].as_array().unwrap() {
                tracker.feed(line.as_str().unwrap()).unwrap();
            }
            let given: Vec<Value> = tracker.snapshot().map(|fact| shown(&fact)).collect();
            let foes = one["foes"].as_array().unwrap();
            let want: Vec<Value> = foes.iter().map(|foe| expected(absent, foe)).collect();
            if given != want {
                wrong.push(format!(
                    "{} (step {step}): {}\n given {given:?}\n want  {want:?}",
                    case["id"], case["says"]
                ));
            }
            // The two other ways to ask give the same facts.
            for fact in tracker.snapshot() {
                if fact.phantom {
                    assert_eq!(tracker.at(fact.position.unwrap()), Some(fact));
                } else {
                    assert_eq!(tracker.named(fact.name), Some(fact));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn every_fact_of_the_file_is_given_or_named_here() {
    let file = file();
    let mut tracker = HeldFacts::new("p1", &[]).unwrap();
    tracker.feed("|switch|p2a: A|Snorlax, L50|100/100").unwrap();
    let one = shown(&tracker.at(0).unwrap());
    let mut given: BTreeSet<String> = one.as_object().unwrap().keys().cloned().collect();
    given.extend(NOT_IN_THE_TRACKER.map(str::to_owned));
    let mut named: BTreeSet<String> = file["absent"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    for case in file["cases"].as_array().unwrap() {
        for step in case["steps"].as_array().unwrap() {
            for foe in step["foes"].as_array().unwrap() {
                named.extend(foe.as_object().unwrap().keys().cloned());
            }
        }
    }
    assert_eq!(given, named);
}
