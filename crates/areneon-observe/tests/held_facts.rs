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

use areneon_observe::reducer_driver::{ReducerData, make_reducer};
use areneon_observe_core::fixed::FixedStr;
use areneon_observe_core::held_facts::{CORRECTED_FORMAT, FORMAT, HeldFact, HeldFacts};
use areneon_observe_core::reducer::state::Mon;
use serde_json::{Map, Value, json};

/// The facts of the file this tracker does not give: the moves of the set are the reducer's.
const NOT_IN_THE_TRACKER: [&str; 1] = ["own_moves"];

/// The cases whose lines the reducer refuses: it checks every name against the vocabulary of the format, and the lines of a
/// stalling move, which the tracker does not.
const REFUSED_BY_THE_REDUCER: [&str; 4] = [
    "clear-amulet",
    "moves-used",
    "called-then-chosen",
    "mega-of-an-unlisted-form",
];

/// The cases the reducer does not follow under `held-facts/2`, by the tracker's facts of that format: the Illusion user misses
/// a move that the Pokemon it was shown as had used before, or the tracker keeps the real one as an added entry, which the
/// reducer has settled already.
const WRONG_BEFORE_THE_CORRECTION: [&str; 7] = [
    "illusion-uses-a-move-of-the-one-shown",
    "illusion-beside-the-one-shown",
    "illusion-beside-one-that-came-back",
    "illusion-beside-one-that-trades-a-received-item",
    "illusion-beside-one-that-trades-its-own-item",
    WRONG_AFTER_A_REVIVAL[0],
    WRONG_AFTER_A_REVIVAL[1],
];

/// The reducer gives a revival to the disguise that is out under the name, in both formats: the real one starts over when it
/// returns, without the moves it had used.
const WRONG_AFTER_A_REVIVAL: [&str; 2] = [
    "illusion-beside-one-that-is-revived",
    "illusion-beside-one-that-is-revived-at-once",
];

/// The facts of a step: those of the corrected format where the step has its own.
fn foes(step: &Value, corrected: bool) -> &Vec<Value> {
    let own = step.get("foes_3").filter(|_| corrected);
    own.unwrap_or(&step["foes"]).as_array().unwrap()
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn file() -> Value {
    let path = root().join("fixtures/held-facts/cases.json");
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
    assert_eq!(file["corrected_format"], CORRECTED_FORMAT);
    for corrected in [false, true] {
        the_tracker_gives_the_facts_of(&file, corrected);
    }
}

fn the_tracker_gives_the_facts_of(file: &Value, corrected: bool) {
    let (mega, absent) = (mega(file), file["absent"].as_object().unwrap());
    let cases = file["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    let mut wrong = Vec::new();
    for case in cases {
        let mut tracker = HeldFacts::new(case["player"].as_str().unwrap(), &mega).unwrap();
        if corrected {
            tracker.correct_illusion();
        }
        assert_eq!(tracker.corrected(), corrected);
        for (step, one) in case["steps"].as_array().unwrap().iter().enumerate() {
            for line in one["lines"].as_array().unwrap() {
                tracker.feed(line.as_str().unwrap()).unwrap();
            }
            let given: Vec<Value> = tracker.snapshot().map(|fact| shown(&fact)).collect();
            let want = foes(one, corrected).iter();
            let want: Vec<Value> = want.map(|foe| expected(absent, foe)).collect();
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

/// `(name, species)` of the Pokemon each side shows in the lines of a case, in the order they are first shown.
fn shown_in(case: &Value, player: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for step in case["steps"].as_array().unwrap() {
        for line in step["lines"].as_array().unwrap() {
            let parts: Vec<&str> = line.as_str().unwrap().split('|').collect();
            let [_, kind, who, details, ..] = parts.as_slice() else {
                continue;
            };
            if matches!(*kind, "switch" | "drag" | "replace")
                && who.starts_with(player)
                && let Some((_, name)) = who.split_once(": ")
                && out.iter().all(|(known, _)| known != name)
            {
                let species = details.split(',').next().unwrap();
                out.push((name.to_owned(), species.to_owned()));
            }
        }
    }
    out
}

/// The own sets of a case: only the names and species matter.
fn own_team(case: &Value, player: &str) -> Vec<Value> {
    let path = root().join(format!(
        "fixtures/showdown/{}/synthetic-team.json",
        case_format()
    ));
    let team: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    shown_in(case, player)
        .into_iter()
        .map(|(name, species)| {
            let mut set = team[0].clone();
            set["name"] = name.into();
            set["species"] = species.into();
            set
        })
        .collect()
}

/// The active format, from the path of its engine data.
fn case_format() -> String {
    let engine = areneon_observe::reducer_driver::engine_file().unwrap();
    engine.split('/').nth(2).unwrap().to_owned()
}

#[test]
fn the_reducer_shows_a_foe_with_the_facts_of_every_shared_case() {
    let file = file();
    for corrected in [false, true] {
        the_reducer_shows_the_facts_of(&file, corrected);
    }
}

fn the_reducer_shows_the_facts_of(file: &Value, corrected: bool) {
    let absent = file["absent"].as_object().unwrap();
    let data = ReducerData::load(&root()).unwrap();
    let mut refused = Vec::new();
    let mut wrong = BTreeSet::new();
    let mut compared = 0;
    data.with_vocab(|vocab| {
        for case in file["cases"].as_array().unwrap() {
            let (id, player) = (
                case["id"].as_str().unwrap(),
                case["player"].as_str().unwrap(),
            );
            let foe = if player == "p1" { "p2" } else { "p1" };
            let mut reducer = make_reducer(player, &own_team(case, player), vocab).unwrap();
            if corrected {
                reducer.correct_illusion();
            }
            reducer.feed("|gametype|doubles").unwrap();
            for (_, species) in shown_in(case, foe) {
                reducer
                    .feed(&format!("|poke|{foe}|{species}, L50|"))
                    .unwrap();
            }
            'steps: for step in case["steps"].as_array().unwrap() {
                for line in step["lines"].as_array().unwrap() {
                    if reducer.feed(line.as_str().unwrap()).is_err() {
                        refused.push(id);
                        break 'steps;
                    }
                }
                for one in foes(step, corrected) {
                    let want = expected(absent, one);
                    let (_, sides) = reducer.view();
                    let mut found = sides[1].roster.as_slice().iter().filter(|mon| {
                        mon.name.as_ref().map(FixedStr::as_str) == want["name"].as_str()
                            && Some(mon.phantom) == want["phantom"].as_bool()
                    });
                    let Some(mon) = found.next() else {
                        // Shown only as a disguise: the reducer takes its name off again.
                        let mut nothing = absent.clone();
                        nothing.insert("name".to_owned(), want["name"].clone());
                        if want != expected(&nothing, &json!({})) {
                            wrong.insert(id);
                        }
                        continue;
                    };
                    assert!(found.next().is_none(), "{id}: two of one name");
                    let given = json!({
                        "item": mon.item.as_ref().map(FixedStr::as_str),
                        "item_known": mon.item_known,
                        "item_lost": mon.item_lost,
                        "ability": mon.ability.as_ref().map(FixedStr::as_str),
                    });
                    let mut all = given.as_object().unwrap().iter();
                    if !all.all(|(key, value)| value == &want[key]) {
                        wrong.insert(id);
                    }
                    let moves = mon.moves_base.as_ref().unwrap_or(&mon.moves_revealed);
                    let own_moves: Vec<&str> = moves
                        .as_slice()
                        .iter()
                        .map(FixedStr::as_str)
                        .filter(|one| *one != "struggle") // a revealed move to the reducer; no set holds it
                        .collect();
                    let set = one.get("own_moves").unwrap_or(&absent["own_moves"]);
                    if &json!(own_moves) != set {
                        wrong.insert(id);
                    }
                    compared += 1;
                }
            }
        }
    })
    .unwrap();
    assert_eq!(refused, REFUSED_BY_THE_REDUCER);
    let known: &[&str] = if corrected {
        &WRONG_AFTER_A_REVIVAL
    } else {
        &WRONG_BEFORE_THE_CORRECTION
    };
    assert_eq!(wrong, known.iter().copied().collect::<BTreeSet<_>>());
    assert!(compared > 80, "{compared}");
}

/// The moves the reducer gives the Pokemon `name` of a side (0 the own one) after these lines.
fn moves_after(side: usize, name: &str, lines: &[&str]) -> Vec<String> {
    let start = [
        "|switch|p1a: Persian|Persian, L50, F|100/100",
        "|switch|p2a: Snorlax|Snorlax, L50, M|100/100",
    ];
    let case = json!({ "steps": [{ "lines": start }] });
    let data = ReducerData::load(&root()).unwrap();
    data.with_vocab(|vocab| {
        let mut reducer = make_reducer("p1", &own_team(&case, "p1"), vocab).unwrap();
        let before = [
            "|gametype|doubles",
            "|poke|p2|Snorlax, L50|",
            "|poke|p2|Zoroark, L50|",
        ];
        for line in before.iter().chain(&start).chain(lines) {
            reducer.feed(line).unwrap();
        }
        let (_, sides) = reducer.view();
        let roster = sides[side].roster.as_slice();
        let mon = roster
            .iter()
            .find(|mon| shown_name(mon) == Some(name))
            .unwrap();
        let moves = mon.moves_revealed.as_slice().iter();
        moves.map(|one| one.as_str().to_owned()).collect()
    })
    .unwrap()
}

fn shown_name(mon: &Mon) -> Option<&str> {
    mon.name.as_ref().map(FixedStr::as_str)
}

#[test]
fn a_called_move_that_goes_on_is_no_own_move_of_a_foe() {
    let foe = [
        "|move|p2a: Snorlax|Copycat|p2a: Snorlax",
        "|move|p2a: Snorlax|Dig||[from] move: Copycat|[still]",
        "|move|p2a: Snorlax|Screech|p1a: Persian|[from] ability: Magic Bounce",
        "|move|p2a: Snorlax|Struggle|p1a: Persian",
        "|move|p2a: Snorlax|Dig||[still]",
        "|-fail|p2a: Snorlax",
    ];
    assert_eq!(moves_after(1, "Snorlax", &foe), ["copycat", "struggle"]);
    // The Illusion user takes what was called with it.
    let shown = [
        foe[0],
        foe[1],
        "|replace|p2a: Zoroark|Zoroark, L50, M",
        "|move|p2a: Zoroark|Dig||[still]",
    ];
    assert_eq!(moves_after(1, "Zoroark", &shown), ["copycat"]);
    // An own Pokemon is read as before: its request states its moves.
    let own = [
        "|move|p1a: Persian|Copycat|p1a: Persian",
        "|move|p1a: Persian|Dig||[from] move: Copycat|[still]",
        "|move|p1a: Persian|Dig||[still]",
    ];
    assert_eq!(moves_after(0, "Persian", &own), ["copycat", "dig"]);
}

#[test]
fn an_entry_on_two_positions_is_given_at_the_first_by_letter() {
    // No battle prints these lines; the order is still the same in every implementation.
    let mut tracker = HeldFacts::new("p1", &[]).unwrap();
    for line in [
        "|switch|p2a: Snorlax|Snorlax, L50|100/100",
        "|switch|p2b: Zoroark|Zoroark, L50|100/100",
        "|switch|p2a: Snorlax|Snorlax, L50|100/100",
        "|replace|p2a: Zoroark|Zoroark, L50",
    ] {
        tracker.feed(line).unwrap();
    }
    assert_eq!(tracker.named("Zoroark").unwrap().position, Some(0));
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
