//! The native tracker of the held facts against the shared cases (`fixtures/held-facts/cases.json`), which every twin reads.
#![allow(
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::BTreeMap;
use std::path::Path;

use areneon_loop::held_facts::{FORMAT, HeldFacts, HeldFactsError, HeldFactsTracker};
use serde_json::{Map, Value, json};

fn cases() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/held-facts/cases.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn mega_abilities(file: &Value) -> BTreeMap<String, String> {
    serde_json::from_value(file["mega_abilities"].clone()).unwrap()
}

fn shown(one: &HeldFacts) -> Value {
    json!({
        "name": one.name,
        "position": one.position.map(String::from),
        "phantom": one.phantom,
        "item": one.item,
        "item_known": one.item_known,
        "item_lost": one.item_lost,
        "ability": one.ability,
        "ability_borrowed": one.ability_borrowed,
        "own_item": one.own_item,
        "own_ability": one.own_ability,
        "own_moves": one.own_moves,
    })
}

fn wanted(absent: &Map<String, Value>, foe: &Value) -> Value {
    let mut whole = absent.clone();
    whole.extend(foe.as_object().unwrap().clone());
    Value::Object(whole)
}

#[test]
fn every_shared_case_gives_exactly_its_facts() {
    let file = cases();
    assert_eq!(file["format"], FORMAT);
    let absent = file["absent"].as_object().unwrap();
    let mut wrong = Vec::new();
    for case in file["cases"].as_array().unwrap() {
        let player = case["player"].as_str().unwrap();
        let mut tracker = HeldFactsTracker::new(player, mega_abilities(&file)).unwrap();
        for (step, want) in case["steps"].as_array().unwrap().iter().enumerate() {
            for line in want["lines"].as_array().unwrap() {
                tracker.feed(line.as_str().unwrap()).unwrap();
            }
            let found: Vec<Value> = tracker.snapshot().iter().map(shown).collect();
            let foes = want["foes"].as_array().unwrap();
            let want: Vec<Value> = foes.iter().map(|foe| wanted(absent, foe)).collect();
            if found != want {
                wrong.push(format!(
                    "{} step {}: {found:?}\nnot {want:?}",
                    case["id"],
                    step + 1
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn another_player_and_the_other_players_half_are_refused() {
    assert!(matches!(
        HeldFactsTracker::new("p3", BTreeMap::new()),
        Err(HeldFactsError::Player)
    ));
    let mut tracker = HeldFactsTracker::new("p2", BTreeMap::new()).unwrap();
    let refused = tracker.feed("|split|p1").unwrap_err();
    assert_eq!(refused, HeldFactsError::Split);
    assert!(refused.to_string().contains("other player's half"));
    assert!(
        HeldFactsError::Player
            .to_string()
            .contains("no such player")
    );
}

#[test]
fn lines_that_place_no_opposing_pokemon_say_nothing() {
    let mut tracker = HeldFactsTracker::new("p1", BTreeMap::new()).unwrap();
    for line in [
        "",
        "|",
        "|-ability",
        "|swap|p1a: Persian|1",
        "|swap|p2: Snorlax|1",
        "|switch|p2: Snorlax|Snorlax|100/100",
        "|switch|p2d: Snorlax|Snorlax|100/100",
        "|replace|p2: Zoroark|Zoroark",
        "|replace|p2a: Zoroark|Zoroark",
        "|request|{}",
        "|-message|item: x",
    ] {
        tracker.feed(line).unwrap();
    }
    assert!(tracker.snapshot().is_empty());
    for (line, position) in [
        ("|switch|p2a: Snorlax|Snorlax, L50|100/100", 'a'),
        ("|swap|p2a: Snorlax|7", 'a'),
        ("|swap|p2a: Snorlax|1", 'b'),
        ("|swap|p2b: Snorlax|2", 'c'),
        ("|swap|p2c: Snorlax|0", 'a'),
    ] {
        tracker.feed(line).unwrap();
        assert_eq!(tracker.snapshot()[0].position, Some(position), "{line}");
    }
}
