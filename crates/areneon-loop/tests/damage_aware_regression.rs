//! The native `damage-aware@v3` scorer against the TypeScript actor's recorded decisions (ADR-032 L4b, #1588).
//!
//! `fixtures/loop/<format>/damage-aware-v3/regression.json` is written by
//! `packages/showdown-bridge/scripts/damage-aware-regression.ts`: for each decision the scorer's inputs (the legal set,
//! the request's moves, the foes), every probe answer in the order it was asked, the choice and the nine counts after it.
//! The port replays the answers and must reproduce every choice and every count, and ask exactly the queries the TypeScript
//! actor asked. A regression set drawn from committed corpora: it is not admission evidence (ADR-030 rule 7).
//!
//! `branches.json` (the same script with `--branches`) records games with faults injected through the actor's own seams, so
//! the branches the honest corpora never reach are replayed too: refused probe answers, a foe build that fails (a refused
//! `stats` query, a set that cannot be built), flagged lines and a speed-order tie group.
//! The tie group is a TypeScript-parity case, not a real probe tie: the honest probe never gave one, so the recorder's probe
//! seam merges a speed order's groups.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::Path;

use areneon_loop::damage_aware::{
    Actor, Asked, Counts, CritChance, DamageAnswer, DamageQ, Decision, Defect, Fail, Foe, Move,
    OrderQ, Phase, Port, Reply, Revealed, Scoring, SpeedOrder, ViewDelta,
};
use serde_json::Value;

/// The record's weights (`config/baselines/damage-aware.v3.json`).
const SCORING: Scoring = Scoring {
    ko_weight_ppm: 1_000_000,
    turn_order_discount_ppm: 500_000,
    crit_weight_ppm: 1_000_000,
};

fn int(value: &Value) -> i64 {
    value.as_i64().expect("an integer")
}

fn uint(value: &Value) -> u64 {
    value.as_u64().expect("an unsigned integer")
}

fn text(value: &Value) -> String {
    value.as_str().expect("a string").to_string()
}

fn list(value: &Value) -> &Vec<Value> {
    value.as_array().expect("an array")
}

fn delta(value: &Value) -> ViewDelta {
    ViewDelta {
        queries: uint(&value["queries"]),
        probe_runs: uint(&value["probe_runs"]),
        unsupported_queries: uint(&value["unsupported_queries"]),
    }
}

fn counts_of(value: &Value) -> Counts {
    Counts {
        decisions: uint(&value["decisions"]),
        preview_decisions: uint(&value["preview_decisions"]),
        scored_decisions: uint(&value["scored_decisions"]),
        queries: uint(&value["queries"]),
        probe_runs: uint(&value["probe_runs"]),
        unsupported_queries: uint(&value["unsupported_queries"]),
        reader_fallbacks: uint(&value["reader_fallbacks"]),
        assumed_set_fallbacks: uint(&value["assumed_set_fallbacks"]),
        epsilon_plays: uint(&value["epsilon_plays"]),
        probe_refusals: uint(&value["probe_refusals"]),
    }
}

fn reply<T>(value: &Value, computed: impl Fn(&Value) -> T) -> Reply<T> {
    match value["k"].as_str().expect("a reply kind") {
        "computed" => Reply::Computed(computed(&value["answer"])),
        "unsupported" => Reply::Unsupported,
        "limit" => Reply::Limit,
        "refused" => Reply::Refused,
        other => panic!("unknown reply kind {other}"),
    }
}

fn damage_answer(value: &Value) -> DamageAnswer {
    let chance = &value["crit_chance"];
    DamageAnswer {
        no_crit: list(&value["no_crit"]).iter().map(int).collect(),
        crit: list(&value["crit"]).iter().map(int).collect(),
        crit_chance: match chance["kind"].as_str().expect("a crit kind") {
            "never" => CritChance::Never,
            "always" => CritChance::Always,
            _ => CritChance::Fraction {
                numerator: int(&chance["numerator"]),
                denominator: int(&chance["denominator"]),
            },
        },
        hp_current: int(&value["hp_current"]),
    }
}

fn speed_order(value: &Value) -> SpeedOrder {
    SpeedOrder {
        groups: list(&value["groups"])
            .iter()
            .map(|group| {
                list(group)
                    .iter()
                    .map(|a| usize::try_from(int(a)).expect("an action"))
                    .collect()
            })
            .collect(),
    }
}

/// One recorded answer: the reply as JSON and whether the probe ran.
type Recorded = (Value, bool);

/// A port that replays one decision's recorded answers, in the order they were asked, per query key.
struct Replay {
    gap: bool,
    foes: Option<(Result<Vec<Foe>, Fail>, ViewDelta)>,
    asks: HashMap<String, VecDeque<Recorded>>,
}

impl Replay {
    fn of(record: &Value) -> Self {
        let foes = match &record["foes"] {
            Value::Null => None,
            built => {
                let counted = delta(&built["delta"]);
                let result = if built["ok"].as_bool().expect("ok") {
                    Ok(list(&built["foes"])
                        .iter()
                        .map(|foe| Foe {
                            loc: int(&foe["loc"]),
                            revealed: list(&foe["revealed"])
                                .iter()
                                .map(|m| Revealed {
                                    id: text(&m["id"]),
                                    status: m["status"].as_bool().expect("status"),
                                })
                                .collect(),
                        })
                        .collect())
                } else {
                    Err(match built["fail"].as_str().expect("fail") {
                        "assumed_set" => Fail::AssumedSet,
                        "probe_refusal" => Fail::ProbeRefusal,
                        _ => Fail::ReaderGap,
                    })
                };
                Some((result, counted))
            }
        };
        let mut asks: HashMap<String, VecDeque<Recorded>> = HashMap::new();
        for ask in list(&record["asks"]) {
            asks.entry(text(&ask["key"]))
                .or_default()
                .push_back((ask["reply"].clone(), ask["ran"].as_bool().expect("ran")));
        }
        Self {
            gap: record["own_gap"].as_bool().expect("own_gap"),
            foes,
            asks,
        }
    }

    fn take(&mut self, key: &str) -> Result<Recorded, Defect> {
        self.asks
            .get_mut(key)
            .and_then(VecDeque::pop_front)
            .ok_or_else(|| Defect(format!("the recorded actor never asked {key}")))
    }

    fn unasked(&self) -> usize {
        self.asks.values().map(VecDeque::len).sum()
    }
}

impl Port for Replay {
    fn own_slots(&mut self) -> Result<(), Fail> {
        if self.gap {
            Err(Fail::ReaderGap)
        } else {
            Ok(())
        }
    }

    fn foes(&mut self) -> (Result<Vec<Foe>, Fail>, ViewDelta) {
        self.foes.clone().unwrap_or_else(|| {
            (
                Err(Fail::Defect(Defect(
                    "the recorded actor never built the foes".to_string(),
                ))),
                ViewDelta::default(),
            )
        })
    }

    fn damage(&mut self, query: &DamageQ<'_>) -> Result<Asked<DamageAnswer>, Defect> {
        let (value, ran) = self.take(&query.key())?;
        Ok(Asked {
            reply: reply(&value, damage_answer),
            ran,
        })
    }

    fn order(&mut self, query: &OrderQ<'_>) -> Result<Asked<SpeedOrder>, Defect> {
        let (value, ran) = self.take(&query.key())?;
        Ok(Asked {
            reply: reply(&value, speed_order),
            ran,
        })
    }
}

fn phase_of(name: &str) -> Phase {
    match name {
        "preview" => Phase::Preview,
        "move" => Phase::Move,
        _ => Phase::Other,
    }
}

fn load_file(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/loop")
        .join(areneon_loop::active::format_id().unwrap())
        .join("damage-aware-v3")
        .join(name);
    serde_json::from_slice(&fs::read(path).expect("the regression fixture")).expect("valid JSON")
}

fn load() -> Value {
    load_file("regression.json")
}

/// Replay every game; `scoring` is the record's weights (a changed one is the negative control).
fn replay(fixture: &Value, scoring: Scoring) -> (usize, usize, Vec<String>) {
    let mut decisions = 0;
    let mut scored = 0;
    let mut mismatches = Vec::new();
    for game in list(&fixture["games"]) {
        let mut actor = Actor::new(scoring, 0, None).expect("an actor");
        for record in list(&game["decisions"]) {
            let choices: Vec<String> = list(&record["choices"]).iter().map(text).collect();
            let pending: Vec<String> = list(&record["pending"]).iter().map(text).collect();
            let active: Vec<Vec<Move>> = match &record["active"] {
                Value::Null => Vec::new(),
                moves => list(moves)
                    .iter()
                    .map(|slot| {
                        list(slot)
                            .iter()
                            .map(|m| Move {
                                id: text(&m["id"]),
                                target: m["target"].as_str().map(ToString::to_string),
                                damaging: m["damaging"].as_bool().expect("damaging"),
                            })
                            .collect()
                    })
                    .collect(),
            };
            let decision = Decision {
                phase: phase_of(record["phase"].as_str().expect("a phase")),
                choices: &choices,
                pending: &pending,
                flagged: record["flagged"].as_bool().expect("flagged"),
                active: &active,
            };
            let mut port = Replay::of(record);
            decisions += 1;
            let at = format!(
                "{}/{} request {}",
                text(&game["corpus"]),
                text(&game["battle"]),
                uint(&record["request_seq"])
            );
            // a defect here is a query the recorded actor never asked: the game cannot be followed any further
            let Ok(chosen) = actor.decide(&decision, &mut port) else {
                mismatches.push(format!(
                    "{at}: the native actor asked a query the recorded one did not"
                ));
                break;
            };
            if record["scored"].as_bool().expect("scored") {
                scored += 1;
            }
            if chosen != text(&record["choice"]) {
                mismatches.push(format!(
                    "{at}: chose {chosen}, the actor chose {}",
                    text(&record["choice"])
                ));
            }
            if *actor.counts() != counts_of(&record["counts"]) {
                mismatches.push(format!(
                    "{at}: counts {:?} against {:?}",
                    actor.counts(),
                    counts_of(&record["counts"])
                ));
            }
            if port.unasked() != 0 {
                mismatches.push(format!(
                    "{at}: {} recorded queries were never asked",
                    port.unasked()
                ));
            }
        }
        if mismatches.is_empty() && *actor.counts() != counts_of(&game["counts"]) {
            mismatches.push(format!(
                "{}: the game's final counts differ",
                text(&game["battle"])
            ));
        }
    }
    (decisions, scored, mismatches)
}

#[test]
fn reproduces_every_choice_and_every_count_of_the_typescript_actor() {
    let fixture = load();
    assert_eq!(fixture["policy_id"], "damage-aware@v3");
    let (decisions, scored, mismatches) = replay(&fixture, SCORING);
    assert!(
        mismatches.is_empty(),
        "{} differences, first: {:?}",
        mismatches.len(),
        mismatches.first()
    );
    assert_eq!(decisions as u64, uint(&fixture["decisions"]));
    // the set has teeth: it holds scored decisions in numbers, a threat order query, an unsupported answer and a limit
    assert!(
        decisions >= 200 && scored >= 150,
        "{decisions} decisions, {scored} scored"
    );
}

#[test]
fn the_record_covers_the_scorers_branches() {
    let fixture = load();
    let mut kinds: HashMap<String, usize> = HashMap::new();
    let mut not_first = 0;
    for game in list(&fixture["games"]) {
        for record in list(&game["decisions"]) {
            if record["scored"].as_bool() == Some(true) && record["choice"] != record["choices"][0]
            {
                not_first += 1;
            }
            for ask in list(&record["asks"]) {
                let key = text(&ask["key"]);
                *kinds
                    .entry(format!("{}:{}", &key[..1], text(&ask["reply"]["k"])))
                    .or_default() += 1;
            }
        }
    }
    for wanted in ["d:computed", "d:unsupported", "s:computed", "s:limit"] {
        assert!(
            kinds.get(wanted).copied().unwrap_or(0) > 0,
            "no recorded {wanted} answer: {kinds:?}"
        );
    }
    // the scorer, not the first candidate, decides in many requests
    assert!(
        not_first >= 20,
        "only {not_first} scored requests did not play the first candidate"
    );
}

#[test]
fn a_changed_weight_is_caught_by_the_record() {
    // negative control: the record is held to the weights it was made with
    let fixture = load();
    let changed = Scoring {
        ko_weight_ppm: 0,
        turn_order_discount_ppm: 0,
        crit_weight_ppm: 0,
    };
    let (_, _, mismatches) = replay(&fixture, changed);
    assert!(
        !mismatches.is_empty(),
        "other weights reproduced the actor on every decision"
    );
}

#[test]
fn the_fault_injected_games_are_reproduced_too() {
    let fixture = load_file("branches.json");
    assert_eq!(fixture["policy_id"], "damage-aware@v3");
    let (decisions, scored, mismatches) = replay(&fixture, SCORING);
    assert!(
        mismatches.is_empty(),
        "{} differences, first: {:?}",
        mismatches.len(),
        mismatches.first()
    );
    assert_eq!(decisions as u64, uint(&fixture["decisions"]));
    assert!(scored >= 150, "{scored} scored decisions");
    // the branches this record exists for are all in it, with the counts they move
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut tie_groups = 0;
    for game in list(&fixture["games"]) {
        let finals = counts_of(&game["counts"]);
        for (name, moved) in [
            ("reader_fallbacks", finals.reader_fallbacks),
            ("assumed_set_fallbacks", finals.assumed_set_fallbacks),
            ("probe_refusals", finals.probe_refusals),
        ] {
            *seen.entry(name.to_string()).or_default() += usize::try_from(moved).expect("a count");
        }
        for record in list(&game["decisions"]) {
            if record["flagged"].as_bool() == Some(true) {
                *seen.entry("flagged".to_string()).or_default() += 1;
            }
            if let Some(fail) = record["foes"]["fail"].as_str() {
                *seen.entry(format!("foes:{fail}")).or_default() += 1;
            }
            for ask in list(&record["asks"]) {
                let kind = text(&ask["reply"]["k"]);
                if kind == "refused" {
                    *seen.entry("refused".to_string()).or_default() += 1;
                }
                if text(&ask["key"]).starts_with("s:")
                    && kind == "computed"
                    && list(&ask["reply"]["answer"]["groups"])
                        .iter()
                        .any(|group| list(group).len() > 1)
                {
                    tie_groups += 1;
                }
            }
        }
    }
    for wanted in [
        "reader_fallbacks",
        "assumed_set_fallbacks",
        "probe_refusals",
        "flagged",
        "foes:assumed_set",
        "foes:probe_refusal",
        "refused",
    ] {
        assert!(
            seen.get(wanted).copied().unwrap_or(0) > 0,
            "the branch record never reaches {wanted}: {seen:?}"
        );
    }
    // a TypeScript-parity case: the recorded tie groups come from the recorder's probe seam, not from the probe
    assert!(
        tie_groups > 0,
        "the branch record holds no speed-order tie group"
    );
}
